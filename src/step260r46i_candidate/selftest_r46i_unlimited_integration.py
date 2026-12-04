#!/usr/bin/env python3
"""Offline integration test for unlimited Real Baby event routing."""

import importlib.util
import math
import runpy
import sys
import tempfile
from pathlib import Path

ROOT = Path("/home/pi4")
R46I = ROOT / "step260r46i_candidate"

for directory in (
    "step260r46f_candidate",
    "step260r44_candidate",
    "step260r27_candidate",
    "yamnet_cry_pipeline_v2",
):
    sys.path.insert(0, str(ROOT / directory))

import step260r46f_full_live as continuous
from step260r44_lifecycle_candidate import LifecycleCoordinator
from step260r27_delivery_coordinator import UPSTREAM
from event_store import EventStore

spec = importlib.util.spec_from_file_location(
    "r46i_unlimited_adapter",
    R46I / "r46i_unlimited_boot.py",
)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)

calls = []
acks = {}


class FakeTransport:
    def send_photo(self, *, event_id, risk, image_path):
        calls.append(("TG", event_id))
        return "API_ACCEPTED"

    def send_sms(self, *, event_id, risk, recipient):
        calls.append(("SMS", event_id, recipient))
        return "SUBMISSION_UNCERTAIN"


def main():
    with tempfile.TemporaryDirectory(prefix="r46i_offline_") as temp:
        folder = Path(temp)

        snapshots = folder / "snapshots"
        snapshots.mkdir()

        picture = snapshots / "frame.jpg"
        picture.write_bytes(b"\xff\xd8TEST_OFFLINE\xff\xd9")

        with EventStore(folder / "events.sqlite3") as store:

            def offline_factory(
                store_arg, folder_arg, session, max_events, alerts
            ):
                assert alerts == "real"
                assert store_arg is store

                return LifecycleCoordinator(
                    store,
                    session=session,
                    transport_factory=lambda: FakeTransport(),
                    ack_lookup=lambda eid: acks.get(
                        eid, "WAITING_ACK"
                    ),
                    max_events=max_events,
                )

            def simulated_launch(path, run_name=None):
                assert Path(path).name == "r46l_real_live_candidate.py"
                assert run_name == "__main__"

                router = continuous.create_router(
                    store, folder, "R46ITEST", 10, "real"
                )

                try:
                    assert math.isinf(router.max_events)
                    print("PASS: REAL_LIFECYCLE_UNLIMITED")

                    event_ids = []

                    for i in range(15):
                        event_id = store.add_detection_event(
                            event_type="FACE_COVERED",
                            source=UPSTREAM["FACE_COVERED"],
                            probability=0.9,
                            threshold=0.53,
                            temporal_rule="OFFLINE_SYNTHETIC",
                            confirmed=True,
                            metadata={
                                "shadow_only": True,
                                "snapshot": str(picture),
                            },
                        )

                        result = router.start(
                            event_id, now=100 + i
                        )

                        assert result == "TELEGRAM_QUEUED", (
                            f"EVENT_{i + 1}: {result}"
                        )

                        event_ids.append(event_id)

                        # Simulate caregiver acknowledgement.
                        acks[
                            router.external_id(event_id)
                        ] = "ACKNOWLEDGED"

                    print("PASS: EVENTS_1_TO_15_ACCEPTED")

                    duplicate = router.start(
                        event_ids[0], now=120
                    )
                    assert duplicate == "DUPLICATE_IGNORED"
                    print("PASS: DUPLICATE_IGNORED")

                    for future, *_ in list(router.pending):
                        future.result(timeout=10)

                    router.tick(now=120)
                    router.tick(now=1000)

                    count = store.connection.execute(
                        "SELECT COUNT(*) "
                        "FROM step260r27_routes"
                    ).fetchone()[0]

                    assert count == 15, (
                        f"EXPECTED_15_ROUTES_GOT_{count}"
                    )

                    print("PASS: SQLITE_15_ROUTES")

                    telegram_calls = [
                        c for c in calls if c[0] == "TG"
                    ]
                    sms_calls = [
                        c for c in calls if c[0] == "SMS"
                    ]

                    assert len(telegram_calls) == 15, (
                        f"EXPECTED_15_FAKE_TG_GOT_"
                        f"{len(telegram_calls)}"
                    )
                    print("PASS: FAKE_TELEGRAM_15_CALLS")

                    assert len(sms_calls) == 0, (
                        f"UNEXPECTED_SMS_CALLS: {sms_calls}"
                    )
                    print("PASS: ACK_PREVENTS_SMS")

                finally:
                    router.close()

                return {}

            saved_factory = continuous.create_router
            saved_run_path = runpy.run_path

            try:
                # Replace real transport factory before adapter starts.
                continuous.create_router = offline_factory

                # Prevent camera/microphone runtime from launching.
                runpy.run_path = simulated_launch

                adapter.main()

                assert continuous.create_router is offline_factory
                print("PASS: ORIGINAL_FACTORY_RESTORED")

            finally:
                runpy.run_path = saved_run_path
                continuous.create_router = saved_factory

    print("PASS: TEMP_DATABASE_CLEANED")
    print("R46I_UNLIMITED_INTEGRATION_PASS")


if __name__ == "__main__":
    main()
