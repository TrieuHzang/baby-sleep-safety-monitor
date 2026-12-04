from __future__ import annotations

import hashlib
import json
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    failures = []
    checked = 0
    for line in (PACKAGE / "FINAL_SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = PACKAGE / relative
        actual = sha256(path) if path.exists() else "MISSING"
        checked += 1
        if actual != expected:
            failures.append({"path": relative, "expected": expected, "actual": actual})
    lock = json.loads((PACKAGE / "FINAL_PROJECT_LOCK.json").read_text(encoding="utf-8"))
    if sha256(PACKAGE / "FINAL_DEPLOYMENT_MANIFEST.json") != lock["manifest_sha256"]:
        failures.append({"path": "FINAL_DEPLOYMENT_MANIFEST.json", "actual": "LOCK_MISMATCH"})
    if sha256(PACKAGE / "FINAL_SHA256SUMS.txt") != lock["sha256sums_sha256"]:
        failures.append({"path": "FINAL_SHA256SUMS.txt", "actual": "LOCK_MISMATCH"})
    result = {"checked": checked, "failures": failures, "status": "PASS" if not failures else "FAIL"}
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
