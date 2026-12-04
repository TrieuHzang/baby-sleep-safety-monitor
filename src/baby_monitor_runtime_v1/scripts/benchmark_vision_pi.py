from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import cv2
import psutil


PACKAGE = Path(__file__).resolve().parents[1]
(PACKAGE / ".runtime_state" / "ultralytics").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(PACKAGE / ".runtime_state" / "ultralytics"))
sys.path.insert(0, str(PACKAGE / "runtime"))
from vision_engine import VisionEngine


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction)))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", default=str(PACKAGE / "evidence" / "pi_vision_benchmark.json"))
    args = parser.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise RuntimeError("Cannot read benchmark image")
    started = time.perf_counter()
    engine = VisionEngine(PACKAGE / "config" / "system_config.json")
    startup = time.perf_counter() - started
    engine.infer(image)  # warm-up, excluded
    process = psutil.Process()
    latencies = []
    for _ in range(args.iterations):
        t0 = time.perf_counter(); engine.infer(image)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    result = {
        "platform": "RASPBERRY_PI" if sys.platform.startswith("linux") else sys.platform,
        "iterations": args.iterations,
        "startup_seconds": startup,
        "mean_latency_ms": statistics.mean(latencies),
        "p95_latency_ms": percentile(latencies, 0.95),
        "approximate_fps": 1000.0 / statistics.mean(latencies),
        "rss_mib": process.memory_info().rss / 1048576.0,
        "scope": "full vision engine: baby + one pose + official posture + calibrator + dynamic ROI + face",
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
