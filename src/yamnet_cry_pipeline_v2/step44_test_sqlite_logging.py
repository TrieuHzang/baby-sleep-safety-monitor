#!/usr/bin/env python3

from pathlib import Path

from event_store import EventStore, current_local_time


PROJECT_DIR = Path(__file__).resolve().parent

TEST_DATABASE_PATH = (
    PROJECT_DIR
    / "data"
    / "baby_monitor_step44_test.db"
)


def main():
    print("=" * 72)
    print("STEP 44 - TEST SQLITE EVENT LOGGING")
    print("=" * 72)

    # Xóa database thử cũ để mỗi lần chạy đều có kết quả rõ ràng.
    if TEST_DATABASE_PATH.exists():
        TEST_DATABASE_PATH.unlink()

    with EventStore(TEST_DATABASE_PATH) as store:
        print(f"Database: {store.database_path}")

        event_id = store.add_detection_event(
            event_type="cry",
            source="step43_offline_simulation",
            probability=0.5927,
            threshold=0.53,
            temporal_rule="2_of_3",
            confirmed=True,
            metadata={
                "window_seconds": 5,
                "step_seconds": 1,
                "cooldown_seconds": 45,
                "aggregation": "mean",
                "model_profile": "balanced_primary",
                "source_wav": "cry_unseen_04.wav",
                "test_mode": True,
            },
        )

        print(f"Đã tạo detection event ID: {event_id}")

        alert_id = store.add_alert(
            event_id=event_id,
            channel="telegram",
            recipient="caregiver_1",
            status="simulated",
            sent_at=current_local_time(),
            message=(
                "[GIẢ LẬP] Hệ thống phát hiện tiếng khóc "
                "của trẻ."
            ),
        )

        print(f"Đã tạo alert history ID: {alert_id}")

        print()
        print("DANH SÁCH DETECTION EVENTS")
        print("-" * 72)

        events = store.get_recent_events(limit=10)

        for event in reversed(events):
            print(
                f"id={event['id']} | "
                f"type={event['event_type']} | "
                f"P={event['probability']:.4f} | "
                f"threshold={event['threshold']:.2f} | "
                f"confirmed={event['confirmed']} | "
                f"time={event['detected_at']}"
            )

            print(
                f"metadata={event['metadata_json']}"
            )

        print()
        print("DANH SÁCH ALERT HISTORY")
        print("-" * 72)

        alerts = store.get_recent_alerts(limit=10)

        for alert in reversed(alerts):
            print(
                f"id={alert['id']} | "
                f"event_id={alert['event_id']} | "
                f"channel={alert['channel']} | "
                f"recipient={alert['recipient']} | "
                f"status={alert['status']} | "
                f"event_type={alert['event_type']} | "
                f"time={alert['created_at']}"
            )

            print(
                f"message={alert['message']}"
            )

    print()
    print("=" * 72)
    print("KẾT QUẢ STEP 44")
    print("=" * 72)
    print("Detection events tạo thành công : 1")
    print("Alert history tạo thành công    : 1")
    print(f"Database thử nghiệm             : {TEST_DATABASE_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
