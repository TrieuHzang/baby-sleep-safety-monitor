#!/usr/bin/env python3

import argparse
import csv
import math
import subprocess
import sys
import wave
from datetime import datetime
from pathlib import Path

import numpy as np


SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
CHUNK_SECONDS = 1

SAMPLES_PER_CHUNK = SAMPLE_RATE * CHUNK_SECONDS
BYTES_PER_CHUNK = (
    SAMPLES_PER_CHUNK
    * CHANNELS
    * SAMPLE_WIDTH_BYTES
)

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "pi_results" / "step59_live_mic_monitor"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Thu microphone USB và theo dõi "
            "mức âm lượng theo từng giây."
        )
    )

    parser.add_argument(
        "--device",
        default="plughw:CARD=Device,DEV=0",
        help=(
            "Thiết bị ALSA. Mặc định: "
            "plughw:CARD=Device,DEV=0"
        ),
    )

    parser.add_argument(
        "--seconds",
        type=int,
        default=20,
        help="Thời gian theo dõi, mặc định 20 giây.",
    )

    return parser.parse_args()


def read_exact(
    stream,
    required_bytes: int,
) -> bytes:
    """
    Đọc đủ số byte của một khối âm thanh.
    """

    buffer = bytearray()

    while len(buffer) < required_bytes:
        data = stream.read(
            required_bytes - len(buffer)
        )

        if not data:
            break

        buffer.extend(data)

    return bytes(buffer)


def calculate_level(
    pcm_data: np.ndarray,
) -> dict:
    """
    Tính RMS, dBFS, peak và số mẫu clipping.
    """

    samples_float = pcm_data.astype(
        np.float32
    )

    if samples_float.size == 0:
        return {
            "rms": 0.0,
            "dbfs": -120.0,
            "peak": 0,
            "peak_percent": 0.0,
            "clipped_samples": 0,
        }

    rms = float(
        np.sqrt(
            np.mean(
                samples_float * samples_float
            )
        )
    )

    if rms <= 0:
        dbfs = -120.0
    else:
        dbfs = 20.0 * math.log10(
            rms / 32768.0
        )

    peak = int(
        np.max(
            np.abs(
                samples_float
            )
        )
    )

    peak_percent = (
        peak / 32768.0
    ) * 100.0

    clipped_samples = int(
        np.count_nonzero(
            np.abs(samples_float) >= 32760
        )
    )

    return {
        "rms": rms,
        "dbfs": dbfs,
        "peak": peak,
        "peak_percent": peak_percent,
        "clipped_samples": clipped_samples,
    }


def level_label(
    dbfs: float,
    peak_percent: float,
    clipped_samples: int,
) -> str:
    """
    Nhãn chỉ phục vụ quan sát kỹ thuật,
    không phải ngưỡng nhận dạng tiếng khóc.
    """

    if (
        clipped_samples > 0
        or peak_percent >= 99.0
    ):
        return "CLIPPING"

    if dbfs < -60.0:
        return "RẤT NHỎ"

    if dbfs < -45.0:
        return "NHỎ"

    if dbfs < -30.0:
        return "TRUNG BÌNH"

    return "LỚN"


def main() -> int:
    args = parse_args()

    if args.seconds <= 0:
        print(
            "Lỗi: --seconds phải lớn hơn 0.",
            file=sys.stderr,
        )
        return 1

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    wav_path = (
        OUTPUT_DIR
        / f"live_mic_{timestamp}.wav"
    )

    csv_path = (
        OUTPUT_DIR
        / f"live_mic_{timestamp}.csv"
    )

    command = [
        "arecord",
        "-q",
        "-D",
        args.device,
        "-t",
        "raw",
        "-f",
        "S16_LE",
        "-r",
        str(SAMPLE_RATE),
        "-c",
        str(CHANNELS),
    ]

    print("=" * 78)
    print("STEP 59 - LIVE MICROPHONE LEVEL MONITOR")
    print("=" * 78)
    print(f"ALSA device : {args.device}")
    print(f"Sample rate : {SAMPLE_RATE} Hz")
    print("Định dạng   : PCM 16-bit little-endian")
    print(f"Số kênh     : {CHANNELS}")
    print(f"Khối đọc    : {CHUNK_SECONDS} giây")
    print(f"Thời gian   : {args.seconds} giây")
    print(f"WAV output  : {wav_path}")
    print(f"CSV output  : {csv_path}")
    print("=" * 78)
    print()
    print(
        "sec | RMS       | dBFS     | peak     | peak %  | clip | mức"
    )
    print("-" * 78)

    process = None
    audio_frames: list[bytes] = []
    rows: list[dict] = []

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        if process.stdout is None:
            raise RuntimeError(
                "Không mở được luồng âm thanh."
            )

        for second_index in range(
            1,
            args.seconds + 1,
        ):
            raw_data = read_exact(
                process.stdout,
                BYTES_PER_CHUNK,
            )

            if len(raw_data) != BYTES_PER_CHUNK:
                stderr_message = ""

                if process.stderr is not None:
                    stderr_message = (
                        process.stderr.read()
                        .decode(
                            "utf-8",
                            errors="replace",
                        )
                        .strip()
                    )

                raise RuntimeError(
                    "Không nhận đủ dữ liệu từ arecord. "
                    f"Đã nhận {len(raw_data)}/"
                    f"{BYTES_PER_CHUNK} byte. "
                    f"ALSA: {stderr_message}"
                )

            audio_frames.append(raw_data)

            pcm_data = np.frombuffer(
                raw_data,
                dtype="<i2",
            )

            metrics = calculate_level(
                pcm_data
            )

            label = level_label(
                metrics["dbfs"],
                metrics["peak_percent"],
                metrics["clipped_samples"],
            )

            row = {
                "second": second_index,
                "rms": round(
                    metrics["rms"],
                    4,
                ),
                "dbfs": round(
                    metrics["dbfs"],
                    4,
                ),
                "peak": metrics["peak"],
                "peak_percent": round(
                    metrics["peak_percent"],
                    4,
                ),
                "clipped_samples": (
                    metrics["clipped_samples"]
                ),
                "level_label": label,
            }

            rows.append(row)

            print(
                f"{second_index:3d} | "
                f"{metrics['rms']:9.2f} | "
                f"{metrics['dbfs']:8.2f} | "
                f"{metrics['peak']:8d} | "
                f"{metrics['peak_percent']:7.2f} | "
                f"{metrics['clipped_samples']:4d} | "
                f"{label}"
            )

    except KeyboardInterrupt:
        print()
        print(
            "Đã dừng bằng Ctrl+C."
        )

    except Exception as error:
        print()
        print(
            f"LỖI STEP 59: {error}",
            file=sys.stderr,
        )
        return_code = 1

    else:
        return_code = 0

    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    if audio_frames:
        with wave.open(
            str(wav_path),
            "wb",
        ) as wav_file:
            wav_file.setnchannels(
                CHANNELS
            )
            wav_file.setsampwidth(
                SAMPLE_WIDTH_BYTES
            )
            wav_file.setframerate(
                SAMPLE_RATE
            )
            wav_file.writeframes(
                b"".join(audio_frames)
            )

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "second",
                    "rms",
                    "dbfs",
                    "peak",
                    "peak_percent",
                    "clipped_samples",
                    "level_label",
                ],
            )

            writer.writeheader()
            writer.writerows(rows)

    print()
    print("=" * 78)
    print("KẾT QUẢ STEP 59")
    print("=" * 78)
    print(
        f"Số giây đã thu : {len(audio_frames)}"
    )

    if rows:
        average_dbfs = sum(
            row["dbfs"]
            for row in rows
        ) / len(rows)

        maximum_peak_percent = max(
            row["peak_percent"]
            for row in rows
        )

        total_clipped = sum(
            row["clipped_samples"]
            for row in rows
        )

        print(
            f"dBFS trung bình: {average_dbfs:.2f}"
        )
        print(
            "Peak lớn nhất  : "
            f"{maximum_peak_percent:.2f}%"
        )
        print(
            f"Mẫu clipping  : {total_clipped}"
        )

    if audio_frames:
        print(f"WAV đã lưu    : {wav_path}")
        print(f"CSV đã lưu    : {csv_path}")

    print("=" * 78)

    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
