#!/usr/bin/env python3

import argparse
import csv
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from event_store import EventStore
from alert_manager import AlertManager
from telegram_sender import TelegramBotSender
from soothing_audio_player import (
    DryRunSoothingAudioPlayer,
)


# ============================================================
# CẤU HÌNH ĐÃ ĐÓNG BĂNG
# Không thay đổi bằng các tập test cũ.
# ============================================================

SAMPLE_RATE = 16000
WINDOW_SECONDS = 5
STEP_SECONDS = 1

WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SECONDS
STEP_SAMPLES = SAMPLE_RATE * STEP_SECONDS

THRESHOLD = 0.53
TEMPORAL_HISTORY_SIZE = 3
TEMPORAL_REQUIRED_POSITIVE = 2
DEFAULT_COOLDOWN_SECONDS = 45.0
NUM_THREADS = 4


def load_wav_pcm16(wav_path: Path) -> np.ndarray:
    """
    Đọc WAV PCM 16-bit.

    Đầu ra:
        NumPy float32 trong khoảng gần [-1, 1].

    Yêu cầu:
        - 16 kHz
        - PCM 16-bit
        - Mono hoặc stereo
    """

    with wave.open(str(wav_path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()

        raw_audio = wav_file.readframes(frame_count)

    if sample_width != 2:
        raise ValueError(
            f"File phải là PCM 16-bit, nhưng sample width = {sample_width} byte."
        )

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"File phải có sample rate {SAMPLE_RATE} Hz, "
            f"nhưng file hiện tại là {sample_rate} Hz."
        )

    audio = np.frombuffer(raw_audio, dtype="<i2").astype(np.float32)

    if channels == 2:
        audio = audio.reshape(-1, 2).mean(axis=1)
    elif channels != 1:
        raise ValueError(
            f"Chỉ hỗ trợ mono hoặc stereo, nhưng file có {channels} kênh."
        )

    audio /= 32768.0

    return np.ascontiguousarray(audio, dtype=np.float32)


def resize_and_run(interpreter: Interpreter, input_array: np.ndarray):
    """
    Resize tensor đầu vào nếu cần, sau đó chạy TFLite.
    """

    input_detail = interpreter.get_input_details()[0]
    desired_shape = tuple(input_array.shape)
    current_shape = tuple(int(v) for v in input_detail["shape"])

    if current_shape != desired_shape:
        interpreter.resize_tensor_input(
            input_detail["index"],
            desired_shape,
            strict=False,
        )
        interpreter.allocate_tensors()
        input_detail = interpreter.get_input_details()[0]

    expected_dtype = input_detail["dtype"]
    input_array = np.asarray(input_array, dtype=expected_dtype)

    interpreter.set_tensor(input_detail["index"], input_array)
    interpreter.invoke()

    outputs = []

    for output_detail in interpreter.get_output_details():
        outputs.append(
            interpreter.get_tensor(output_detail["index"])
        )

    return outputs


class YamnetCryPipeline:
    def __init__(
        self,
        frontend_path: Path,
        classifier_path: Path,
    ):
        if not frontend_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy YAMNet frontend: {frontend_path}"
            )

        if not classifier_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy classifier: {classifier_path}"
            )

        print("Đang nạp YAMNet frontend...")

        self.frontend = Interpreter(
            model_path=str(frontend_path),
            num_threads=NUM_THREADS,
        )
        self.frontend.allocate_tensors()

        print("Đang nạp classifier V2...")

        self.classifier = Interpreter(
            model_path=str(classifier_path),
            num_threads=NUM_THREADS,
        )
        self.classifier.allocate_tensors()

        print("Đã nạp xong hai model.")

    def _prepare_frontend_input(
        self,
        waveform: np.ndarray,
    ) -> np.ndarray:
        """
        Tự nhận biết frontend nhận:
        - waveform dạng (80000,)
        - hoặc waveform dạng (1, 80000)
        """

        input_detail = self.frontend.get_input_details()[0]
        input_rank = len(input_detail["shape"])

        if input_rank == 1:
            return waveform.astype(np.float32)

        if input_rank == 2:
            return waveform[np.newaxis, :].astype(np.float32)

        raise RuntimeError(
            "Không hỗ trợ input rank của YAMNet frontend: "
            f"{input_rank}"
        )

    @staticmethod
    def _find_embeddings(frontend_outputs) -> np.ndarray:
        """
        Tìm output có chiều cuối bằng 1024.
        """

        for output in frontend_outputs:
            output = np.asarray(output)

            if output.ndim >= 2 and output.shape[-1] == 1024:
                return output.reshape(-1, 1024).astype(np.float32)

        output_shapes = [
            tuple(np.asarray(output).shape)
            for output in frontend_outputs
        ]

        raise RuntimeError(
            "Không tìm thấy output embedding 1024 chiều. "
            f"Các output hiện tại: {output_shapes}"
        )

    def predict(self, waveform: np.ndarray):
        """
        Chạy pipeline:

        waveform 5 giây
        -> YAMNet embeddings
        -> classifier từng frame
        -> mean P(cry)
        """

        if waveform.shape != (WINDOW_SAMPLES,):
            raise ValueError(
                f"Waveform phải có shape ({WINDOW_SAMPLES},), "
                f"nhưng nhận được {waveform.shape}."
            )

        total_start = time.perf_counter()

        frontend_input = self._prepare_frontend_input(waveform)

        yamnet_start = time.perf_counter()

        frontend_outputs = resize_and_run(
            self.frontend,
            frontend_input,
        )

        yamnet_ms = (
            time.perf_counter() - yamnet_start
        ) * 1000.0

        embeddings = self._find_embeddings(frontend_outputs)

        classifier_start = time.perf_counter()

        classifier_outputs = resize_and_run(
            self.classifier,
            embeddings,
        )

        classifier_ms = (
            time.perf_counter() - classifier_start
        ) * 1000.0

        frame_probabilities = np.asarray(
            classifier_outputs[0],
            dtype=np.float32,
        ).reshape(-1)

        if frame_probabilities.size == 0:
            raise RuntimeError(
                "Classifier không trả về xác suất frame."
            )

        clip_probability = float(
            np.mean(frame_probabilities)
        )

        total_ms = (
            time.perf_counter() - total_start
        ) * 1000.0

        return {
            "probability": clip_probability,
            "frame_count": int(frame_probabilities.size),
            "yamnet_ms": yamnet_ms,
            "classifier_ms": classifier_ms,
            "total_ms": total_ms,
        }


def build_simulated_stream(
    audio: np.ndarray,
    repeat_count: int,
) -> np.ndarray:
    """
    Lặp lại WAV nhiều lần để tạo luồng dài hơn 5 giây.

    Đây chỉ là dữ liệu mô phỏng luồng, không phải tập đánh giá.
    """

    if repeat_count < 1:
        raise ValueError("repeat_count phải lớn hơn hoặc bằng 1.")

    return np.tile(audio, repeat_count).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Mô phỏng giám sát tiếng khóc thời gian thực "
            "bằng WAV có sẵn."
        )
    )

    parser.add_argument(
        "--wav",
        required=True,
        help="Đường dẫn file WAV 16 kHz PCM 16-bit.",
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=4,
        help=(
            "Số lần lặp WAV để tạo luồng dài. "
            "Mặc định: 4."
        ),
    )

    parser.add_argument(
        "--cooldown",
        type=float,
        default=DEFAULT_COOLDOWN_SECONDS,
        help="Cooldown cảnh báo theo thời gian audio.",
    )

    parser.add_argument(
        "--realtime",
        action="store_true",
        help=(
            "Ngủ 1 giây giữa mỗi cửa sổ để mô phỏng đúng thời gian thật."
        ),
    )

    parser.add_argument(
        "--database",
        default=None,
        help=(
            "Đường dẫn SQLite database. "
            "Mặc định dùng data/"
            "baby_monitor_step45_test.db."
        ),
    )

    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent

    frontend_path = (
        project_dir
        / "yamnet_embedding_frontend_float32.tflite"
    )

    classifier_path = (
        project_dir
        / "classifier_v2_dynamic.tflite"
    )

    wav_path = Path(args.wav).expanduser().resolve()

    if args.database is None:
        database_path = (
            project_dir
            / "data"
            / "baby_monitor_step56_test.db"
        )
    else:
        database_path = (
            Path(args.database)
            .expanduser()
            .resolve()
        )

    if not wav_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy WAV: {wav_path}"
        )

    print("=" * 72)
    print("STEP 56 - REAL TELEGRAM WITH DRY-RUN SOOTHING")
    print("=" * 72)
    print(f"WAV               : {wav_path}")
    print(f"Sample rate       : {SAMPLE_RATE} Hz")
    print(f"Window            : {WINDOW_SECONDS} giây")
    print(f"Step              : {STEP_SECONDS} giây")
    print(f"Aggregation       : mean")
    print(f"Threshold         : {THRESHOLD:.2f}")
    print(
        "Temporal confirm  : "
        f"{TEMPORAL_REQUIRED_POSITIVE}/"
        f"{TEMPORAL_HISTORY_SIZE}"
    )
    print(f"Cooldown          : {args.cooldown:.1f} giây")
    print(f"Repeat WAV        : {args.repeat}")
    print("=" * 72)

    audio = load_wav_pcm16(wav_path)

    original_duration = len(audio) / SAMPLE_RATE

    simulated_stream = build_simulated_stream(
        audio,
        args.repeat,
    )

    stream_duration = len(simulated_stream) / SAMPLE_RATE

    print(f"Thời lượng WAV gốc: {original_duration:.2f} giây")
    print(f"Luồng mô phỏng    : {stream_duration:.2f} giây")

    if len(simulated_stream) < WINDOW_SAMPLES:
        raise ValueError(
            "Luồng mô phỏng ngắn hơn cửa sổ 5 giây. "
            "Hãy tăng --repeat."
        )

    pipeline = YamnetCryPipeline(
        frontend_path,
        classifier_path,
    )

    decision_history = deque(
        maxlen=TEMPORAL_HISTORY_SIZE
    )

    cry_episode_active = False

    output_dir = (
        project_dir
        / "pi_results"
        / "step56_offline_real_telegram_dryrun_soothing"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    output_csv = (
        output_dir
        / f"{wav_path.stem}_{timestamp}.csv"
    )

    store = EventStore(database_path)

    alert_manager = AlertManager(
        store=store,
        sender=TelegramBotSender(),
        cooldown_seconds=args.cooldown,
    )

    soothing_player = DryRunSoothingAudioPlayer()

    print(f"SQLite database   : {database_path}")
    print("Soothing audio    : DRY-RUN")

    rows = []

    window_index = 0
    total_alerts = 0
    total_cry_episodes = 0
    total_soothing_triggers = 0
    confirmed_window_count = 0
    raw_cry_window_count = 0

    print()
    print(
        "idx | audio_time | P(cry) | raw | vote | "
        "confirmed | alert | total_ms"
    )
    print("-" * 82)

    for end_sample in range(
        WINDOW_SAMPLES,
        len(simulated_stream) + 1,
        STEP_SAMPLES,
    ):
        start_sample = end_sample - WINDOW_SAMPLES

        window_audio = simulated_stream[
            start_sample:end_sample
        ]

        result = pipeline.predict(window_audio)

        probability = result["probability"]
        raw_prediction = int(probability >= THRESHOLD)

        decision_history.append(raw_prediction)

        vote_sum = int(sum(decision_history))

        confirmed = (
            len(decision_history)
            == TEMPORAL_HISTORY_SIZE
            and vote_sum
            >= TEMPORAL_REQUIRED_POSITIVE
        )

        audio_time = end_sample / SAMPLE_RATE
        alert_triggered = False
        episode_started = False
        cooldown_remaining = 0.0
        alert_decision_reason = "not_applicable"

        if raw_prediction == 1:
            raw_cry_window_count += 1

        if confirmed:
            confirmed_window_count += 1

            # Pipeline AI chỉ xác định một phiên cry mới.
            # Việc kiểm tra cooldown và gửi cảnh báo
            # được giao cho AlertManager.
            if not cry_episode_active:
                episode_started = True
                total_cry_episodes += 1

            cry_episode_active = True

        else:
            cry_episode_active = False

        event_id = None
        alert_id = None
        soothing_triggered = False

        if episode_started:
            event_id = store.add_detection_event(
                event_type="cry",
                source="step56_real_telegram_dryrun_soothing",
                probability=probability,
                threshold=THRESHOLD,
                temporal_rule=(
                    f"{TEMPORAL_REQUIRED_POSITIVE}"
                    f"_of_{TEMPORAL_HISTORY_SIZE}"
                ),
                confirmed=True,
                metadata={
                    "source_wav": str(wav_path),
                    "window_index": window_index,
                    "window_start_seconds": (
                        start_sample / SAMPLE_RATE
                    ),
                    "window_end_seconds": audio_time,
                    "vote_history": "".join(
                        str(value)
                        for value in decision_history
                    ),
                    "vote_positive_count": vote_sum,
                    "window_seconds": WINDOW_SECONDS,
                    "step_seconds": STEP_SECONDS,
                    "cooldown_seconds": args.cooldown,
                    "aggregation": "mean",
                    "model_profile": (
                        "balanced_primary"
                    ),
                    "test_mode": True,
                },
            )

            decision = (
                alert_manager.process_cry_episode(
                    event_id=event_id,
                    probability=probability,
                    clock_seconds=audio_time,
                    recipient="caregiver_1",
                )
            )

            alert_triggered = decision.sent
            alert_id = decision.alert_id
            alert_decision_reason = decision.reason
            cooldown_remaining = (
                decision.cooldown_remaining_seconds
            )

            if alert_triggered:
                total_alerts += 1

            soothing_triggered = (
                soothing_player.play()
            )

            if soothing_triggered:
                total_soothing_triggers += 1

            store.update_detection_metadata(
                event_id=event_id,
                metadata_updates={
                    "alert_triggered": (
                        alert_triggered
                    ),
                    "alert_id": alert_id,
                    "alert_decision_reason": (
                        alert_decision_reason
                    ),
                    "alert_suppressed_by_cooldown": (
                        alert_decision_reason
                        == "suppressed_by_cooldown"
                    ),
                    "cooldown_remaining_seconds": (
                        cooldown_remaining
                    ),
                    "soothing_triggered": (
                        soothing_triggered
                    ),
                    "soothing_mode": "dry_run",
                },
            )

            if decision.sent:
                print(
                    f"      AlertManager: "
                    f"event_id={event_id}, "
                    f"alert_id={alert_id}, "
                    f"reason={decision.reason}"
                )

            elif (
                decision.reason
                == "suppressed_by_cooldown"
            ):
                print(
                    f"      AlertManager: "
                    f"event_id={event_id}, "
                    "cảnh báo bị chặn, "
                    f"còn {cooldown_remaining:.1f} giây"
                )

            else:
                print(
                    f"      AlertManager: "
                    f"event_id={event_id}, "
                    f"reason={decision.reason}"
                )

        history_text = "".join(
            str(value)
            for value in decision_history
        )

        alert_text = (
            "TELEGRAM_SENT"
            if alert_triggered
            else "-"
        )

        print(
            f"{window_index:3d} | "
            f"{audio_time:10.1f}s | "
            f"{probability:6.4f} | "
            f" {raw_prediction}  | "
            f"{history_text:>4s} | "
            f"{str(confirmed):>9s} | "
            f"{alert_text:14s} | "
            f"{result['total_ms']:8.2f}"
        )

        rows.append(
            {
                "source_wav": str(wav_path),
                "window_index": window_index,
                "window_start_seconds": (
                    start_sample / SAMPLE_RATE
                ),
                "window_end_seconds": audio_time,
                "probability_cry": probability,
                "threshold": THRESHOLD,
                "raw_prediction": raw_prediction,
                "vote_history": history_text,
                "vote_positive_count": vote_sum,
                "confirmed_cry": int(confirmed),
                "cry_episode_active": int(
                    cry_episode_active
                ),
                "alert_triggered": int(
                    alert_triggered
                ),
                "episode_started": int(
                    episode_started
                ),
                "alert_suppressed_by_cooldown": int(
                    alert_decision_reason
                    == "suppressed_by_cooldown"
                ),
                "alert_decision_reason": (
                    alert_decision_reason
                ),
                "soothing_triggered": int(
                    soothing_triggered
                ),
                "database_event_id": event_id,
                "database_alert_id": alert_id,
                "cooldown_remaining_seconds": (
                    cooldown_remaining
                ),
                "embedding_frame_count": result[
                    "frame_count"
                ],
                "yamnet_ms": result["yamnet_ms"],
                "classifier_ms": result[
                    "classifier_ms"
                ],
                "total_inference_ms": result[
                    "total_ms"
                ],
            }
        )

        window_index += 1

        if args.realtime:
            time.sleep(STEP_SECONDS)

    fieldnames = list(rows[0].keys())

    with output_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    store.close()

    average_total_ms = float(
        np.mean(
            [
                row["total_inference_ms"]
                for row in rows
            ]
        )
    )

    print()
    print("=" * 72)
    print("KẾT QUẢ MÔ PHỎNG")
    print("=" * 72)
    print(f"Tổng cửa sổ             : {len(rows)}")
    print(
        f"Cửa sổ raw cry          : "
        f"{raw_cry_window_count}"
    )
    print(
        f"Cửa sổ confirmed cry    : "
        f"{confirmed_window_count}"
    )
    print(f"Tổng số phiên cry       : {total_cry_episodes}")
    print(
        f"Số lần kích hoạt dỗ trẻ : "
        f"{total_soothing_triggers}"
    )
    print(f"Số cảnh báo Telegram    : {total_alerts}")
    print(
        f"Inference trung bình    : "
        f"{average_total_ms:.2f} ms"
    )
    print(f"CSV kết quả             : {output_csv}")
    print(f"SQLite database         : {database_path}")
    print("=" * 72)

    print()
    print("Lưu ý:")
    print(
        "- Đây là bài kiểm tra luồng chương trình, "
        "không phải đánh giá độ chính xác cuối cùng."
    )
    print(
        "- Không dùng kết quả này để thay đổi model, "
        "threshold hoặc aggregation."
    )


if __name__ == "__main__":
    main()
