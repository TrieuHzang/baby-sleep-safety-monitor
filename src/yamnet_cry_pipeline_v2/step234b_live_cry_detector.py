#!/usr/bin/env python3

from collections import deque
from datetime import datetime
from pathlib import Path

import csv
import importlib.util
import json
import subprocess
import time

import numpy as np


# ============================================================
# CONFIG
# ============================================================

PROJECT_DIR = Path(
    "/home/pi4/yamnet_cry_pipeline_v2"
)

STEP42_PATH = (
    PROJECT_DIR
    / "step42_verify_yamnet_pipeline_pi.py"
)

CONFIG_PATH = (
    PROJECT_DIR
    / "deployment_config_primary.json"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "pi_results"
    / "step234b_live_cry"
)

ALSA_DEVICE = "plughw:4,0"

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2

WINDOW_SECONDS = 5
STEP_SECONDS = 1

WINDOW_SAMPLES = (
    SAMPLE_RATE
    * WINDOW_SECONDS
)

STEP_SAMPLES = (
    SAMPLE_RATE
    * STEP_SECONDS
)

STEP_BYTES = (
    STEP_SAMPLES
    * SAMPLE_WIDTH_BYTES
)

THREADS = 4

# Locked temporal policy
CONFIRM_REQUIRED = 2
CONFIRM_WINDOW = 3

COOLDOWN_SECONDS = 45.0


# ============================================================
# LOAD STEP42 MODULE
# ============================================================

def load_step42():

    spec = importlib.util.spec_from_file_location(
        "step42",
        STEP42_PATH,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            "Không load được STEP42."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


# ============================================================
# AUDIO READ
# ============================================================

def read_exact(
    stream,
    required_bytes,
):

    data = bytearray()

    while len(data) < required_bytes:

        chunk = stream.read(
            required_bytes
            - len(data)
        )

        if not chunk:
            break

        data.extend(
            chunk
        )

    return bytes(
        data
    )


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    step42 = load_step42()

    # --------------------------------------------------------
    # Load frozen config
    # --------------------------------------------------------

    config = json.loads(
        CONFIG_PATH.read_text(
            encoding="utf-8"
        )
    )

    yamnet_path = (
        PROJECT_DIR
        / config[
            "yamnet_frontend"
        ]["file"]
    )

    classifier_path = (
        PROJECT_DIR
        / config[
            "classifier"
        ]["file"]
    )

    decision_cfg = config[
        "clip_decision"
    ]

    aggregation_method = str(
        decision_cfg[
            "aggregation"
        ]
    )

    threshold = float(
        decision_cfg[
            "threshold"
        ]
    )

    # --------------------------------------------------------
    # LiteRT
    # --------------------------------------------------------

    Interpreter, runtime_name = (
        step42.import_interpreter()
    )

    yamnet_interpreter = (
        step42.create_interpreter(
            Interpreter,
            yamnet_path,
            THREADS,
        )
    )

    classifier_interpreter = (
        step42.create_interpreter(
            Interpreter,
            classifier_path,
            THREADS,
        )
    )

    # --------------------------------------------------------
    # ALSA
    # --------------------------------------------------------

    command = [
        "arecord",
        "-q",

        "-D",
        ALSA_DEVICE,

        "-t",
        "raw",

        "-f",
        "S16_LE",

        "-r",
        str(
            SAMPLE_RATE
        ),

        "-c",
        str(
            CHANNELS
        ),
    ]

    print("=" * 92)
    print(
        "STEP234B-2 - LIVE CRY DETECTOR"
    )
    print("=" * 92)

    print(
        f"Runtime       : {runtime_name}"
    )

    print(
        f"ALSA device   : {ALSA_DEVICE}"
    )

    print(
        f"Sample rate   : {SAMPLE_RATE} Hz"
    )

    print(
        f"Window        : {WINDOW_SECONDS} s"
    )

    print(
        f"Step          : {STEP_SECONDS} s"
    )

    print(
        f"Aggregation   : {aggregation_method}"
    )

    print(
        f"Threshold     : {threshold:.4f}"
    )

    print(
        f"Confirm       : "
        f"{CONFIRM_REQUIRED}/{CONFIRM_WINDOW}"
    )

    print(
        f"Cooldown      : "
        f"{COOLDOWN_SECONDS:.0f} s"
    )

    print("=" * 92)

    print()
    print(
        "Bắt đầu thu microphone..."
    )

    print(
        "Ctrl+C để dừng."
    )

    print()

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    csv_path = (
        OUTPUT_DIR
        / f"live_cry_{timestamp}.csv"
    )

    csv_handle = csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    )

    writer = csv.writer(
        csv_handle
    )

    writer.writerow([
        "second",
        "p_cry",
        "raw",
        "positive_in_last3",
        "confirmed",
        "alert",
        "yamnet_ms",
        "classifier_ms",
    ])

    # --------------------------------------------------------
    # State
    # --------------------------------------------------------

    rolling_audio = deque(
        maxlen=WINDOW_SAMPLES
    )

    recent_raw = deque(
        maxlen=CONFIRM_WINDOW
    )

    second_index = 0

    last_alert_time = None

    confirmed_state = False

    process = None

    try:

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        if process.stdout is None:

            raise RuntimeError(
                "Không mở được stream arecord."
            )

        while True:

            raw_bytes = read_exact(
                process.stdout,
                STEP_BYTES,
            )

            if (
                len(raw_bytes)
                != STEP_BYTES
            ):

                stderr_text = ""

                if (
                    process.stderr
                    is not None
                ):

                    stderr_text = (
                        process.stderr
                        .read()
                        .decode(
                            "utf-8",
                            errors="replace",
                        )
                    )

                raise RuntimeError(
                    "Không nhận đủ dữ liệu microphone. "
                    f"ALSA={stderr_text}"
                )

            second_index += 1

            pcm = np.frombuffer(
                raw_bytes,
                dtype="<i2",
            )

            for value in pcm:

                rolling_audio.append(
                    int(value)
                )

            # -----------------------------------------------
            # First 5 seconds = fill buffer
            # -----------------------------------------------

            if (
                len(rolling_audio)
                < WINDOW_SAMPLES
            ):

                print(
                    f"sec={second_index:03d}"
                    f" | buffer="
                    f"{len(rolling_audio)}/{WINDOW_SAMPLES}"
                )

                continue

            # -----------------------------------------------
            # PCM -> float32 [-1, 1]
            # -----------------------------------------------

            waveform = np.asarray(
                rolling_audio,
                dtype=np.float32,
            )

            waveform /= 32768.0

            waveform = np.clip(
                waveform,
                -1.0,
                1.0,
            )

            # -----------------------------------------------
            # YAMNet
            # -----------------------------------------------

            embeddings, yamnet_ms = (
                step42.run_yamnet(
                    yamnet_interpreter,
                    waveform,
                )
            )

            # -----------------------------------------------
            # Cry classifier
            # -----------------------------------------------

            frame_probs, classifier_ms = (
                step42.run_classifier_batch(
                    classifier_interpreter,
                    embeddings,
                )
            )

            p_cry = step42.aggregate(
                frame_probs,
                aggregation_method,
            )

            raw_cry = (
                p_cry
                >= threshold
            )

            recent_raw.append(
                bool(raw_cry)
            )

            positive_count = sum(
                recent_raw
            )

            confirmed = (
                len(recent_raw)
                == CONFIRM_WINDOW
                and
                positive_count
                >= CONFIRM_REQUIRED
            )

            # -----------------------------------------------
            # Alert event with cooldown
            # -----------------------------------------------

            alert_now = False

            now = time.monotonic()

            if confirmed:

                # Trigger when entering confirmed state.
                if not confirmed_state:

                    if (
                        last_alert_time
                        is None
                        or
                        (
                            now
                            - last_alert_time
                        )
                        >= COOLDOWN_SECONDS
                    ):

                        alert_now = True

                        last_alert_time = now

                confirmed_state = True

            else:

                confirmed_state = False

            raw_text = (
                "CRY"
                if raw_cry
                else "NON_CRY"
            )

            state_text = (
                "CRY_CONFIRMED"
                if confirmed
                else "NORMAL"
            )

            print(
                f"sec={second_index:03d}"
                f" | P(cry)={p_cry:.4f}"
                f" | raw={raw_text:7s}"
                f" | recent="
                f"{positive_count}/"
                f"{len(recent_raw)}"
                f" | STATE={state_text}"
            )

            if alert_now:

                print()
                print(
                    ">>> CRY ALERT CONFIRMED <<<"
                )
                print()

            writer.writerow([
                second_index,
                round(
                    p_cry,
                    6,
                ),
                raw_text,
                positive_count,
                int(
                    confirmed
                ),
                int(
                    alert_now
                ),
                round(
                    yamnet_ms,
                    3,
                ),
                round(
                    classifier_ms,
                    3,
                ),
            ])

            csv_handle.flush()

    except KeyboardInterrupt:

        print()
        print(
            "Đã dừng bằng Ctrl+C."
        )

    finally:

        if process is not None:

            process.terminate()

            try:

                process.wait(
                    timeout=2
                )

            except subprocess.TimeoutExpired:

                process.kill()

        csv_handle.close()

        print()
        print(
            "CSV:",
            csv_path,
        )


if __name__ == "__main__":
    main()
