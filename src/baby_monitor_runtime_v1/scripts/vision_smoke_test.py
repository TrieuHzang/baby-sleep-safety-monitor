from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
ULTRALYTICS_CONFIG = PACKAGE / ".runtime_state" / "ultralytics"
ULTRALYTICS_CONFIG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(ULTRALYTICS_CONFIG))
sys.path.insert(0, str(PACKAGE / "runtime"))

import cv2
from vision_engine import VisionEngine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--output", default=str(PACKAGE / "evidence" / "vision_smoke_test.json"))
    args = parser.parse_args()
    frame = cv2.imread(str(Path(args.image).resolve()), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Cannot read {args.image}")
    engine = VisionEngine(PACKAGE / "config" / "system_config.json")
    result = engine.infer(frame)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "scope": "CONTROLLED_DOLL_RUNTIME_SMOKE",
        "source": str(Path(args.image).resolve()),
        "result": result,
        "pass": bool(result["baby_present"] and result["posture"] is not None and result["face"] is not None),
        "claim_limit": "Load/interface smoke test only; not an accuracy evaluation."
    }, indent=2), encoding="utf-8")
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
