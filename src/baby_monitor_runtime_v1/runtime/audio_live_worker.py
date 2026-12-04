"""Audio-venv worker. Writes one JSON object per valid 5-second window."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

from cry_engine import CryEngine


def read_exact(stream, required):
    data = bytearray()
    while len(data) < required:
        block = stream.read(required - len(data))
        if not block:
            break
        data.extend(block)
    return bytes(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--alsa-device", default="plughw:4,0")
    args = parser.parse_args()
    engine = CryEngine(args.model_dir)
    command = ["arecord", "-q", "-D", args.alsa_device, "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    rolling = deque(maxlen=80000)
    second = 0
    try:
        if process.stdout is None:
            raise RuntimeError("arecord stdout unavailable")
        while True:
            raw = read_exact(process.stdout, 32000)
            if len(raw) != 32000:
                detail = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
                raise RuntimeError(f"arecord ended early: {detail}")
            second += 1
            rolling.extend(np.frombuffer(raw, dtype="<i2").tolist())
            if len(rolling) < 80000:
                continue
            waveform = np.asarray(rolling, dtype=np.float32) / 32768.0
            result = engine.infer_window(waveform)
            result["second"] = second
            print(json.dumps(result, separators=(",", ":")), flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()


if __name__ == "__main__":
    main()
