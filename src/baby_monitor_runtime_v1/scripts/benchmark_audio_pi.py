from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "runtime"))
import yamnet_helper
from cry_engine import CryEngine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", default=str(PACKAGE / "evidence" / "pi_audio_benchmark.json"))
    args = parser.parse_args()
    waveform = yamnet_helper.load_wav_mono_16k(Path(args.wav))
    if len(waveform) < 80000:
        raise RuntimeError("WAV must contain at least five seconds")
    waveform = waveform[:80000]
    started = time.perf_counter()
    engine = CryEngine(PACKAGE / "models" / "audio")
    startup = time.perf_counter() - started
    engine.infer_window(waveform)
    latencies = []
    for _ in range(args.iterations):
        t0 = time.perf_counter(); engine.infer_window(waveform)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    result = {"platform": sys.platform, "iterations": args.iterations,
              "startup_seconds": startup, "mean_latency_ms": statistics.mean(latencies),
              "max_latency_ms": max(latencies), "runtime": engine.runtime_name,
              "scope": "YAMNet frontend plus cry classifier on one 5-second window"}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
