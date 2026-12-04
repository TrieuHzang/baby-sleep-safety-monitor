#!/usr/bin/env python3

from pathlib import Path

from alert_manager import (
    AlertManager,
    SimulatedTelegramSender,
)
from event_store import EventStore


PROJECT_DIR = Path(__file__).resolve().parent

DATABASE_PATH = (
    PROJECT_DIR
    / "data"
    / "baby_monitor_step49_test.db"
)


def create_cry_event(
    store: EventStore,
    *,
    probability: float,
    audio_time: float,
) -> int:
    return store.add_detection_event(
        event_type="cry",
        source="step49_alert_manager_test",
        probability=probability,
        threshold=0.53,
        temporal_rule="2_of_3",
        confirmed=True,
        metadata={
            "audio_time_seconds": audio_time,
            "test_mode": True,
        },
    )


def main():
    print("=" * 72)
    print("STEP 49 - TEST ALERT MANAGER")
    print("=" * 72)

    if DATABASE_PATH.exists():
        DATABASE_PATH.unlink()

    with EventStore(DATABASE_PATH) as store:
        manager = AlertManager(
            store=store,
            sender=SimulatedTelegramSender(),
            cooldown_seconds=45.0,
        )

        test_episodes = [
            {
                "audio_time": 14.0,
                "probability": 0.7142,
            },
            {
                "audio_time": 34.0,
                "probability": 0.7142,
            },
            {
                "audio_time": 74.0,
                "probability": 0.7142,
            },
        ]

        decisions = []

        for index, episode in enumerate(
            test_episodes,
            start=1,
        ):
            event_id = create_cry_event(
                store,
                probability=episode["probability"],
                audio_time=episode["audio_time"],
            )

            decision = manager.process_cry_episode(
                event_id=event_id,
                probability=episode["probability"],
                clock_seconds=episode["audio_time"],
                recipient="caregiver_1",
            )

            decisions.append(decision)

            print(
                f"Phiên {index}: "
                f"audio_time={episode['audio_time']:.1f}s | "
                f"event_id={event_id} | "
                f"sent={decision.sent} | "
                f"alert_id={decision.alert_id} | "
                f"reason={decision.reason} | "
                f"cooldown_remaining="
                f"{decision.cooldown_remaining_seconds:.1f}s"
            )

        event_count = len(
            store.get_recent_events(limit=100)
        )

        alert_count = len(
            store.get_recent_alerts(limit=100)
        )

    print()
    print("=" * 72)
    print("KẾT QUẢ STEP 49")
    print("=" * 72)
    print(f"Tổng phiên cry đã lưu : {event_count}")
    print(f"Tổng cảnh báo đã gửi  : {alert_count}")
    print(
        "Quyết định            : "
        f"{[item.reason for item in decisions]}"
    )

    passed = (
        event_count == 3
        and alert_count == 2
        and decisions[0].sent
        and not decisions[1].sent
        and decisions[1].reason
        == "suppressed_by_cooldown"
        and decisions[2].sent
    )

    if passed:
        print(
            "KẾT QUẢ: ĐẠT - AlertManager xử lý "
            "cooldown đúng."
        )
    else:
        print(
            "KẾT QUẢ: CHƯA ĐẠT - cần kiểm tra "
            "AlertManager."
        )

    print(f"Database: {DATABASE_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
