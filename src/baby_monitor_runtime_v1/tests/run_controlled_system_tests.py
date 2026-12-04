from __future__ import annotations

import csv
import json
import sqlite3
import sys
import tempfile
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "runtime"))

from monitoring_core import EventStore, MonitoringCore
from soothing import SoothingController


def main():
    rows = []

    def check(name, expected, condition, actual):
        rows.append({"scenario": name, "expected": expected, "actual": actual,
                     "status": "PASS" if condition else "FAIL"})

    with tempfile.TemporaryDirectory(prefix="baby_monitor_test_") as temporary:
        db = Path(temporary) / "events.db"
        store = EventStore(db)
        core = MonitoringCore(store, cooldown_seconds=45.0, enabled_alerts={"CRY"})

        # 1 SAFE + CLEAR + quiet
        outputs = [core.observe(kind, False, 0, 0.01, "test") for kind in ("PRONE", "FACE_COVERED", "CRY")]
        check("SAFE_CLEAR_QUIET", "no transition", all(not x["transitions"] for x in outputs), str(outputs))

        # 2 PRONE only; stored but alert disabled due rejected independent test.
        out = core.observe("PRONE", True, 1, 0.9, "posture_v1")
        check("PRONE_ONLY", "one START, no alert", len(out["transitions"]) == 1 and out["alert"] is None, str(out))

        # 3 FACE_COVERED only; stored but alert disabled due controlled-only status.
        out = core.observe("FACE_COVERED", True, 2, 0.99, "face_v2")
        check("FACE_COVERED_ONLY", "one START, no alert", len(out["transitions"]) == 1 and out["alert"] is None, str(out))

        # 4 CRY only.
        out = core.observe("CRY", True, 3, 0.8, "cry_v2")
        check("CRY_ONLY", "one START and alert", len(out["transitions"]) == 1 and out["alert"] is not None, str(out))

        # 5 Multiple risks remain represented independently.
        active = set(core.active)
        check("MULTI_RISK", "three independent active events", active == {"PRONE", "FACE_COVERED", "CRY"}, str(active))

        # 6 Finite soothing sequence without infinite loop.
        soothing = SoothingController("white.wav", "mother.wav", listen_seconds=1, audio_window_seconds=1)
        actions = soothing.cry_started(0)
        actions += soothing.playback_finished(1)
        actions += soothing.tick(3, True)
        actions += soothing.playback_finished(4)
        actions += soothing.tick(6, True)
        kinds = [action.kind for action in actions]
        check("CRY_SOOTHING", "PLAY white, PLAY voice, then ESCALATE once",
              kinds.count("PLAY") == 2 and kinds.count("ESCALATE") == 1 and soothing.stage == "DONE", str(kinds))

        # 7 Clear then repeated event inside cooldown is stored but suppressed.
        core.observe("CRY", False, 10, 0.1, "cry_v2")
        out = core.observe("CRY", True, 20, 0.8, "cry_v2")
        check("COOLDOWN_DUPLICATE", "new event, alert suppressed", len(out["transitions"]) == 1 and out["alert"] is None, str(out))

        # 8 Clear transitions have duration and do not send alerts.
        out = core.observe("PRONE", False, 21, 0.1, "posture_v1")
        check("EVENT_CLEAR", "one CLEAR, no alert", out["transitions"][0]["transition"] == "CLEAR" and out["alert"] is None, str(out))

        # 9 A transient that never reaches upstream temporal confirmation is absent.
        before = store.connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        core.observe("PRONE", False, 22, 0.7, "posture_v1", {"raw_transient": True})
        after = store.connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        check("TRANSIENT_FALSE_ACTIVATION", "no confirmed event", before == after, f"before={before}, after={after}")

        # 10 Restart recovery: active CRY is loaded and not duplicated.
        event_count = store.connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        store.close()
        store2 = EventStore(db)
        recovered = MonitoringCore(store2, cooldown_seconds=45.0, enabled_alerts={"CRY"})
        out = recovered.observe("CRY", True, 23, 0.85, "cry_v2")
        event_count2 = store2.connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        check("RESTART_RECOVERY", "active event recovered without duplicate", "CRY" in recovered.active and not out["transitions"] and event_count == event_count2, str(out))

        database_rows = {
            "events": store2.connection.execute("SELECT COUNT(*) FROM events").fetchone()[0],
            "alerts": store2.connection.execute("SELECT COUNT(*) FROM alerts").fetchone()[0],
            "open_events": store2.connection.execute("SELECT COUNT(*) FROM events WHERE cleared_at IS NULL").fetchone()[0],
        }
        store2.close()

    out_dir = PACKAGE / "evidence" / "controlled_system_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "FINAL_SYSTEM_TEST_MATRIX.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    report = {
        "evaluation": "CONTROLLED_LOGIC_VALIDATION",
        "hardware_in_loop": False,
        "scenarios": rows,
        "database_rows": database_rows,
        "passed": sum(row["status"] == "PASS" for row in rows),
        "total": len(rows),
        "overall": "PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL",
        "claim_limit": "Validates orchestration logic only; it is not sensor/model accuracy evidence."
    }
    (out_dir / "FINAL_SYSTEM_TEST_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["overall"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
