from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timedelta, timezone
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
GENERATED = {"FINAL_DEPLOYMENT_MANIFEST.json", "FINAL_SHA256SUMS.txt", "FINAL_PROJECT_LOCK.json"}
EXCLUDED_PARTS = {"__pycache__", ".runtime_state", ".ultralytics", "data"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def payload_files():
    files = []
    for path in PACKAGE.rglob("*"):
        if not path.is_file() or path.name in GENERATED:
            continue
        relative = path.relative_to(PACKAGE)
        if any(part in EXCLUDED_PARTS for part in relative.parts):
            continue
        files.append(path)
    return sorted(files, key=lambda item: item.relative_to(PACKAGE).as_posix())


def main():
    files = payload_files()
    hashes = {path.relative_to(PACKAGE).as_posix(): sha256(path) for path in files}
    manifest = {
        "release": "FINAL_DEPLOYMENT_PACKAGE_V1",
        "created_at": datetime.now(timezone(timedelta(hours=7))).isoformat(),
        "overall_status": "BEST_EFFORT_FROZEN_HARDWARE_VALIDATION_PENDING",
        "medical_device": False,
        "alert_policy": {"PRONE": False, "FACE_COVERED": False, "CRY": True},
        "component_decisions": {
            "posture": "REJECT_INDEPENDENT_TEST",
            "face": "CONTROLLED_ONLY",
            "cry": "PASS_CONTROLLED",
            "event_store": "PASS_CONTROLLED",
            "telegram": "PASS_FUNCTIONAL_NETWORK_DEPENDENT",
            "soothing": "PARTIAL_MOTHER_VOICE_ASSET_MISSING",
            "unified_runtime": "SOURCE_COMPLETE_PI_HARDWARE_PENDING"
        },
        "validation": {
            "controlled_logic": "10/10 PASS",
            "head_roi_unit": "PASS",
            "vision_clear_smoke": "PASS",
            "vision_covered_smoke": "PASS",
            "fresh_test2": "CONSUMED_REJECT_NO_RERUN"
        },
        "runtime_entrypoint": "runtime/pi_live_runtime.py",
        "secret_files_included": False,
        "payload_file_count": len(hashes),
        "payload_sha256": hashes,
    }
    manifest_path = PACKAGE / "FINAL_DEPLOYMENT_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = [f"{value}  {name}" for name, value in hashes.items()]
    lines.append(f"{sha256(manifest_path)}  FINAL_DEPLOYMENT_MANIFEST.json")
    sums_path = PACKAGE / "FINAL_SHA256SUMS.txt"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    lock = {
        "release": manifest["release"],
        "status": manifest["overall_status"],
        "manifest_sha256": sha256(manifest_path),
        "sha256sums_sha256": sha256(sums_path),
        "payload_file_count": len(hashes),
        "fresh_test2": "CONSUMED_REJECT_NO_RERUN",
        "default_visual_alerts_enabled": False,
        "pi_hardware_validation": "PENDING",
        "host_used_for_freeze": platform.platform(),
        "mutation_policy": "Any payload change requires a new release version and regenerated manifest."
    }
    lock_path = PACKAGE / "FINAL_PROJECT_LOCK.json"
    lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
