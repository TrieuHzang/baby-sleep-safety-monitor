#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
STEP 42 - XÁC MINH TOÀN PIPELINE YAMNET + CLASSIFIER V2 TRÊN RASPBERRY PI

Pipeline:
WAV mono 16 kHz
    -> yamnet_embedding_frontend_float32.tflite
    -> embeddings (N, 1024)
    -> classifier_v2_dynamic.tflite
    -> P(cry) từng frame
    -> aggregation
    -> threshold

Mặc định đọc:
- deployment_config_primary.json
- aggregation = mean
- threshold = 0.53

Ví dụ:
python step42_verify_yamnet_pipeline_pi.py \
  --deploy-dir /home/pi4/yamnet_cry_pipeline_v2 \
  --input /home/pi4/yamnet_cry_pipeline_v2/tests \
  --recursive \
  --threads 4 \
  --output-csv /home/pi4/yamnet_cry_pipeline_v2/pi_results/step42_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


SUPPORTED_SUFFIXES = {".wav"}
EXPECTED_SAMPLE_RATE = 16000
EXPECTED_EMBEDDING_DIM = 1024


def import_interpreter():
    errors: List[str] = []

    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter, "ai_edge_litert"
    except Exception as exc:
        errors.append(f"ai_edge_litert: {exc}")

    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter, "tflite_runtime"
    except Exception as exc:
        errors.append(f"tflite_runtime: {exc}")

    try:
        from tensorflow.lite import Interpreter
        return Interpreter, "tensorflow.lite"
    except Exception as exc:
        errors.append(f"tensorflow.lite: {exc}")

    raise RuntimeError(
        "Không import được TFLite/LiteRT Interpreter.\n"
        + "\n".join(errors)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Xác minh YAMNet + cry classifier V2 trên Raspberry Pi."
    )
    parser.add_argument(
        "--deploy-dir",
        required=True,
        help="Thư mục chứa hai model TFLite và deployment_config_primary.json",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Một WAV hoặc thư mục WAV",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Tìm WAV trong toàn bộ thư mục con",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Số thread cho mỗi Interpreter",
    )
    parser.add_argument(
        "--aggregation",
        choices=["mean", "median", "top3_mean", "top5_mean", "max"],
        default="",
        help="Ghi đè aggregation trong config",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Ghi đè threshold trong config",
    )
    parser.add_argument(
        "--output-csv",
        default="",
        help="Đường dẫn CSV kết quả",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def discover_wavs(input_path: Path, recursive: bool) -> List[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Không phải WAV: {input_path}")
        return [input_path.resolve()]

    if not input_path.is_dir():
        raise FileNotFoundError(f"Không tìm thấy input: {input_path}")

    iterator = input_path.rglob("*") if recursive else input_path.glob("*")
    files = sorted(
        path.resolve()
        for path in iterator
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )

    if not files:
        raise RuntimeError(f"Không tìm thấy WAV trong: {input_path}")

    return files


def decode_pcm(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        return (data - 128.0) / 128.0

    if sample_width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        return data / 32768.0

    if sample_width == 3:
        byte_data = np.frombuffer(raw, dtype=np.uint8)
        if len(byte_data) % 3 != 0:
            raise ValueError("PCM24 có số byte không hợp lệ.")

        triples = byte_data.reshape(-1, 3).astype(np.int32)
        values = (
            triples[:, 0]
            | (triples[:, 1] << 8)
            | (triples[:, 2] << 16)
        )
        sign_mask = 1 << 23
        values = (values ^ sign_mask) - sign_mask
        return values.astype(np.float32) / float(1 << 23)

    if sample_width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32)
        return data / float(1 << 31)

    raise ValueError(f"Sample width chưa hỗ trợ: {sample_width} byte")


def load_wav_mono_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frame_count = wav.getnframes()
        compression = wav.getcomptype()
        raw = wav.readframes(frame_count)

    if compression != "NONE":
        raise ValueError(
            f"WAV nén chưa hỗ trợ: {path}, compression={compression}"
        )

    if sample_rate != EXPECTED_SAMPLE_RATE:
        raise ValueError(
            f"WAV phải là {EXPECTED_SAMPLE_RATE} Hz: "
            f"{path}, thực tế={sample_rate}"
        )

    samples = decode_pcm(raw, sample_width)

    if channels < 1:
        raise ValueError(f"Số kênh không hợp lệ: {channels}")

    if samples.size % channels != 0:
        raise ValueError(f"Dữ liệu kênh không hợp lệ: {path}")

    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    samples = np.asarray(samples, dtype=np.float32)

    if samples.size == 0:
        raise ValueError(f"WAV rỗng: {path}")

    if not np.isfinite(samples).all():
        raise ValueError(f"WAV có NaN/Inf: {path}")

    samples = np.clip(samples, -1.0, 1.0)
    return samples


def create_interpreter(
    Interpreter,
    model_path: Path,
    threads: int,
):
    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy model: {model_path}")

    interpreter = Interpreter(
        model_path=str(model_path),
        num_threads=max(1, int(threads)),
    )
    return interpreter


def run_yamnet(
    interpreter,
    waveform: np.ndarray,
) -> Tuple[np.ndarray, float]:
    input_details = interpreter.get_input_details()

    if len(input_details) != 1:
        raise RuntimeError(
            f"YAMNet frontend phải có 1 input, thực tế={len(input_details)}"
        )

    input_index = input_details[0]["index"]

    interpreter.resize_tensor_input(
        input_index,
        [int(len(waveform))],
        strict=False,
    )
    interpreter.allocate_tensors()

    input_detail = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()

    if input_detail["dtype"] != np.float32:
        raise RuntimeError(
            f"YAMNet input dtype sai: {input_detail['dtype']}"
        )

    if len(output_details) != 1:
        raise RuntimeError(
            f"YAMNet wrapper phải có 1 output, thực tế={len(output_details)}"
        )

    interpreter.set_tensor(
        input_detail["index"],
        waveform.astype(np.float32, copy=False),
    )

    start = time.perf_counter()
    interpreter.invoke()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    output_detail = interpreter.get_output_details()[0]
    embeddings = interpreter.get_tensor(
        output_detail["index"]
    ).astype(np.float32)

    if embeddings.ndim != 2:
        raise RuntimeError(
            f"Embedding phải 2 chiều, thực tế={embeddings.shape}"
        )

    if embeddings.shape[1] != EXPECTED_EMBEDDING_DIM:
        raise RuntimeError(
            f"Embedding phải có {EXPECTED_EMBEDDING_DIM} chiều, "
            f"thực tế={embeddings.shape}"
        )

    return embeddings, elapsed_ms


def run_classifier_batch(
    interpreter,
    embeddings: np.ndarray,
) -> Tuple[np.ndarray, float]:
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    if len(input_details) != 1 or len(output_details) != 1:
        raise RuntimeError(
            "Classifier phải có đúng 1 input và 1 output."
        )

    input_detail = input_details[0]
    shape_signature = tuple(
        int(value) for value in input_detail.get(
            "shape_signature",
            input_detail["shape"],
        )
    )

    batch_supported = (
        len(shape_signature) == 2
        and shape_signature[1] == EXPECTED_EMBEDDING_DIM
        and shape_signature[0] in (-1, embeddings.shape[0])
    )

    if batch_supported:
        interpreter.resize_tensor_input(
            input_detail["index"],
            list(embeddings.shape),
            strict=False,
        )
        interpreter.allocate_tensors()

        input_detail = interpreter.get_input_details()[0]
        output_detail = interpreter.get_output_details()[0]

        batch = embeddings.astype(input_detail["dtype"], copy=False)
        interpreter.set_tensor(input_detail["index"], batch)

        start = time.perf_counter()
        interpreter.invoke()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        probabilities = interpreter.get_tensor(
            output_detail["index"]
        ).reshape(-1).astype(np.float32)

        if len(probabilities) != len(embeddings):
            raise RuntimeError(
                f"Classifier batch output sai: {probabilities.shape}"
            )

        return probabilities, elapsed_ms

    probabilities: List[float] = []
    elapsed_ms = 0.0

    for embedding in embeddings:
        interpreter.resize_tensor_input(
            input_detail["index"],
            [1, EXPECTED_EMBEDDING_DIM],
            strict=False,
        )
        interpreter.allocate_tensors()

        input_detail = interpreter.get_input_details()[0]
        output_detail = interpreter.get_output_details()[0]

        batch = embedding.reshape(
            1,
            EXPECTED_EMBEDDING_DIM,
        ).astype(input_detail["dtype"], copy=False)

        interpreter.set_tensor(input_detail["index"], batch)

        start = time.perf_counter()
        interpreter.invoke()
        elapsed_ms += (time.perf_counter() - start) * 1000.0

        value = interpreter.get_tensor(
            output_detail["index"]
        ).reshape(-1)[0]
        probabilities.append(float(value))

    return np.asarray(probabilities, dtype=np.float32), elapsed_ms


def aggregate(probabilities: np.ndarray, method: str) -> float:
    values = np.asarray(probabilities, dtype=np.float32)

    if values.size == 0:
        raise ValueError("Không có frame probability.")

    if method == "mean":
        return float(values.mean())

    if method == "median":
        return float(np.median(values))

    if method == "max":
        return float(values.max())

    if method == "top3_mean":
        count = min(3, values.size)
        return float(
            np.partition(values, values.size - count)[-count:].mean()
        )

    if method == "top5_mean":
        count = min(5, values.size)
        return float(
            np.partition(values, values.size - count)[-count:].mean()
        )

    raise ValueError(f"Aggregation chưa hỗ trợ: {method}")


def infer_expected_class(path: Path) -> str:
    parts = [part.casefold() for part in path.parts]

    if "non_cry" in parts:
        return "non_cry"

    if "cry" in parts:
        return "cry"

    parent = path.parent.name.casefold()
    if parent == "non_cry":
        return "non_cry"
    if parent == "cry":
        return "cry"

    return ""


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        raise ValueError("Không có kết quả để ghi CSV.")

    fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    deploy_dir = Path(args.deploy_dir).expanduser().resolve()
    input_path = Path(args.input).expanduser().resolve()

    config_path = deploy_dir / "deployment_config_primary.json"
    config = load_json(config_path)

    yamnet_path = deploy_dir / config["yamnet_frontend"]["file"]
    classifier_path = deploy_dir / config["classifier"]["file"]

    config_rule = config["clip_decision"]
    aggregation_method = (
        args.aggregation
        if args.aggregation
        else str(config_rule["aggregation"])
    )
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(config_rule["threshold"])
    )

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Threshold không hợp lệ: {threshold}")

    wav_files = discover_wavs(input_path, args.recursive)

    Interpreter, runtime_name = import_interpreter()

    print("=" * 108)
    print("STEP 42 - XÁC MINH YAMNET + CLASSIFIER V2 TRÊN RASPBERRY PI")
    print("=" * 108)
    print(f"Runtime       : {runtime_name}")
    print(f"Python        : {sys.version.split()[0]}")
    print(f"Deploy dir    : {deploy_dir}")
    print(f"YAMNet        : {yamnet_path.name}")
    print(f"Classifier    : {classifier_path.name}")
    print(f"Aggregation   : {aggregation_method}")
    print(f"Threshold     : {threshold:.4f}")
    print(f"Threads       : {max(1, args.threads)}")
    print(f"Số WAV        : {len(wav_files)}")
    print()

    yamnet_interpreter = create_interpreter(
        Interpreter,
        yamnet_path,
        args.threads,
    )
    classifier_interpreter = create_interpreter(
        Interpreter,
        classifier_path,
        args.threads,
    )

    rows: List[Dict[str, Any]] = []
    successful = 0
    failed = 0

    total_start = time.perf_counter()

    for index, wav_path in enumerate(wav_files, start=1):
        file_start = time.perf_counter()

        try:
            waveform = load_wav_mono_16k(wav_path)
            embeddings, yamnet_ms = run_yamnet(
                yamnet_interpreter,
                waveform,
            )
            frame_probabilities, classifier_ms = run_classifier_batch(
                classifier_interpreter,
                embeddings,
            )

            clip_probability = aggregate(
                frame_probabilities,
                aggregation_method,
            )
            predicted_class = (
                "cry"
                if clip_probability >= threshold
                else "non_cry"
            )

            expected_class = infer_expected_class(wav_path)
            correct = (
                ""
                if not expected_class
                else int(predicted_class == expected_class)
            )

            total_ms = (time.perf_counter() - file_start) * 1000.0
            duration_seconds = len(waveform) / EXPECTED_SAMPLE_RATE

            row = {
                "status": "OK",
                "file_name": wav_path.name,
                "absolute_path": str(wav_path),
                "expected_class": expected_class,
                "predicted_class": predicted_class,
                "correct": correct,
                "clip_probability_cry": clip_probability,
                "threshold": threshold,
                "aggregation": aggregation_method,
                "audio_duration_seconds": duration_seconds,
                "waveform_samples": int(len(waveform)),
                "yamnet_frames": int(embeddings.shape[0]),
                "embedding_dimension": int(embeddings.shape[1]),
                "frame_probability_min": float(
                    np.min(frame_probabilities)
                ),
                "frame_probability_mean": float(
                    np.mean(frame_probabilities)
                ),
                "frame_probability_median": float(
                    np.median(frame_probabilities)
                ),
                "frame_probability_max": float(
                    np.max(frame_probabilities)
                ),
                "yamnet_inference_ms": yamnet_ms,
                "classifier_inference_ms": classifier_ms,
                "total_processing_ms": total_ms,
                "error": "",
            }
            successful += 1

            print(
                f"[{index:02d}/{len(wav_files):02d}] "
                f"{wav_path.name:<24} "
                f"P(cry)={clip_probability:.4f} "
                f"-> {predicted_class:<7} "
                f"frames={embeddings.shape[0]:2d} "
                f"YAMNet={yamnet_ms:8.2f} ms "
                f"CLS={classifier_ms:7.2f} ms "
                f"TOTAL={total_ms:8.2f} ms"
            )

        except Exception as exc:
            total_ms = (time.perf_counter() - file_start) * 1000.0
            row = {
                "status": "ERROR",
                "file_name": wav_path.name,
                "absolute_path": str(wav_path),
                "expected_class": infer_expected_class(wav_path),
                "predicted_class": "",
                "correct": "",
                "clip_probability_cry": "",
                "threshold": threshold,
                "aggregation": aggregation_method,
                "audio_duration_seconds": "",
                "waveform_samples": "",
                "yamnet_frames": "",
                "embedding_dimension": "",
                "frame_probability_min": "",
                "frame_probability_mean": "",
                "frame_probability_median": "",
                "frame_probability_max": "",
                "yamnet_inference_ms": "",
                "classifier_inference_ms": "",
                "total_processing_ms": total_ms,
                "error": f"{type(exc).__name__}: {exc}",
            }
            failed += 1

            print(
                f"[{index:02d}/{len(wav_files):02d}] "
                f"LỖI {wav_path}: {type(exc).__name__}: {exc}"
            )

        rows.append(row)

    elapsed_seconds = time.perf_counter() - total_start

    if args.output_csv:
        output_csv = Path(args.output_csv).expanduser().resolve()
    else:
        output_csv = deploy_dir / "pi_results" / "step42_results.csv"

    write_csv(output_csv, rows)

    ok_rows = [row for row in rows if row["status"] == "OK"]
    labeled_rows = [
        row for row in ok_rows
        if row["expected_class"] in {"cry", "non_cry"}
    ]

    accuracy_text = "N/A"
    if labeled_rows:
        accuracy = sum(
            int(row["correct"])
            for row in labeled_rows
        ) / len(labeled_rows)
        accuracy_text = f"{accuracy:.4f}"

    mean_yamnet_ms = (
        float(np.mean([
            float(row["yamnet_inference_ms"])
            for row in ok_rows
        ]))
        if ok_rows else float("nan")
    )
    mean_classifier_ms = (
        float(np.mean([
            float(row["classifier_inference_ms"])
            for row in ok_rows
        ]))
        if ok_rows else float("nan")
    )
    mean_total_ms = (
        float(np.mean([
            float(row["total_processing_ms"])
            for row in ok_rows
        ]))
        if ok_rows else float("nan")
    )

    print()
    print("=" * 108)
    print("HOÀN TẤT")
    print(f"Thành công           : {successful}/{len(wav_files)}")
    print(f"Lỗi                  : {failed}")
    print(f"Accuracy có nhãn     : {accuracy_text}")
    print(f"YAMNet trung bình    : {mean_yamnet_ms:.2f} ms")
    print(f"Classifier trung bình: {mean_classifier_ms:.2f} ms")
    print(f"Tổng trung bình      : {mean_total_ms:.2f} ms")
    print(f"Tổng thời gian       : {elapsed_seconds:.3f} giây")
    print(f"CSV kết quả          : {output_csv}")
    print("=" * 108)

    if failed > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
