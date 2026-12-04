#!/usr/bin/env python3

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


DEFAULT_DATABASE_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "baby_monitor.db"
)


def current_local_time() -> str:
    """
    Trả về thời gian địa phương theo ISO 8601.

    Ví dụ:
        2026-08-06T14:55:00+07:00
    """

    return datetime.now().astimezone().isoformat(
        timespec="seconds"
    )


class EventStore:
    def __init__(
        self,
        database_path: Path | str = DEFAULT_DATABASE_PATH,
    ):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.connection = sqlite3.connect(
            str(self.database_path)
        )

        self.connection.row_factory = sqlite3.Row

        self.connection.execute(
            "PRAGMA foreign_keys = ON;"
        )

        self.connection.execute(
            "PRAGMA journal_mode = WAL;"
        )

        self.create_tables()

    def create_tables(self) -> None:
        """
        Tạo các bảng nếu chưa tồn tại.
        """

        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS detection_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                event_type TEXT NOT NULL,

                source TEXT NOT NULL,

                detected_at TEXT NOT NULL,

                probability REAL,

                threshold REAL,

                temporal_rule TEXT,

                confirmed INTEGER NOT NULL
                    CHECK (confirmed IN (0, 1)),

                metadata_json TEXT
            );

            CREATE TABLE IF NOT EXISTS alert_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,

                event_id INTEGER NOT NULL,

                channel TEXT NOT NULL,

                recipient TEXT,

                status TEXT NOT NULL,

                created_at TEXT NOT NULL,

                sent_at TEXT,

                message TEXT,

                error_message TEXT,

                FOREIGN KEY (event_id)
                    REFERENCES detection_events(id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS
                idx_detection_events_detected_at
            ON detection_events(detected_at);

            CREATE INDEX IF NOT EXISTS
                idx_detection_events_type
            ON detection_events(event_type);

            CREATE INDEX IF NOT EXISTS
                idx_alert_history_event_id
            ON alert_history(event_id);

            CREATE INDEX IF NOT EXISTS
                idx_alert_history_created_at
            ON alert_history(created_at);
            """
        )

        self.connection.commit()

    def add_detection_event(
        self,
        *,
        event_type: str,
        source: str,
        probability: Optional[float],
        threshold: Optional[float],
        temporal_rule: Optional[str],
        confirmed: bool,
        metadata: Optional[dict[str, Any]] = None,
        detected_at: Optional[str] = None,
    ) -> int:
        """
        Ghi một sự kiện phát hiện vào detection_events.

        Trả về ID của sự kiện vừa tạo.
        """

        if detected_at is None:
            detected_at = current_local_time()

        metadata_json = None

        if metadata is not None:
            metadata_json = json.dumps(
                metadata,
                ensure_ascii=False,
                sort_keys=True,
            )

        cursor = self.connection.execute(
            """
            INSERT INTO detection_events (
                event_type,
                source,
                detected_at,
                probability,
                threshold,
                temporal_rule,
                confirmed,
                metadata_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                source,
                detected_at,
                probability,
                threshold,
                temporal_rule,
                int(confirmed),
                metadata_json,
            ),
        )

        self.connection.commit()

        return int(cursor.lastrowid)

    def update_detection_metadata(
        self,
        *,
        event_id: int,
        metadata_updates: dict[str, Any],
    ) -> None:
        """
        Bổ sung hoặc cập nhật metadata của một detection event.
        """

        cursor = self.connection.execute(
            """
            SELECT metadata_json
            FROM detection_events
            WHERE id = ?
            """,
            (event_id,),
        )

        row = cursor.fetchone()

        if row is None:
            raise ValueError(
                f"Không tìm thấy detection event ID {event_id}."
            )

        existing_metadata: dict[str, Any] = {}

        if row["metadata_json"]:
            try:
                parsed_metadata = json.loads(
                    row["metadata_json"]
                )
            except json.JSONDecodeError as error:
                raise RuntimeError(
                    "metadata_json hiện tại không hợp lệ."
                ) from error

            if isinstance(parsed_metadata, dict):
                existing_metadata = parsed_metadata

        existing_metadata.update(metadata_updates)

        metadata_json = json.dumps(
            existing_metadata,
            ensure_ascii=False,
            sort_keys=True,
        )

        self.connection.execute(
            """
            UPDATE detection_events
            SET metadata_json = ?
            WHERE id = ?
            """,
            (
                metadata_json,
                event_id,
            ),
        )

        self.connection.commit()

    def add_alert(
        self,
        *,
        event_id: int,
        channel: str,
        status: str,
        recipient: Optional[str] = None,
        message: Optional[str] = None,
        sent_at: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> int:
        """
        Ghi lịch sử một lần gửi cảnh báo.

        status có thể dùng:
            pending
            sent
            failed
            simulated
        """

        cursor = self.connection.execute(
            """
            INSERT INTO alert_history (
                event_id,
                channel,
                recipient,
                status,
                created_at,
                sent_at,
                message,
                error_message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                channel,
                recipient,
                status,
                current_local_time(),
                sent_at,
                message,
                error_message,
            ),
        )

        self.connection.commit()

        return int(cursor.lastrowid)

    def get_recent_events(
        self,
        limit: int = 20,
    ) -> list[sqlite3.Row]:
        """
        Lấy các sự kiện mới nhất.
        """

        cursor = self.connection.execute(
            """
            SELECT
                id,
                event_type,
                source,
                detected_at,
                probability,
                threshold,
                temporal_rule,
                confirmed,
                metadata_json
            FROM detection_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )

        return cursor.fetchall()

    def get_recent_alerts(
        self,
        limit: int = 20,
    ) -> list[sqlite3.Row]:
        """
        Lấy lịch sử cảnh báo mới nhất.
        """

        cursor = self.connection.execute(
            """
            SELECT
                alert_history.id,
                alert_history.event_id,
                alert_history.channel,
                alert_history.recipient,
                alert_history.status,
                alert_history.created_at,
                alert_history.sent_at,
                alert_history.message,
                alert_history.error_message,
                detection_events.event_type,
                detection_events.probability
            FROM alert_history

            INNER JOIN detection_events
                ON detection_events.id
                = alert_history.event_id

            ORDER BY alert_history.id DESC
            LIMIT ?
            """,
            (limit,),
        )

        return cursor.fetchall()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(
        self,
        exception_type,
        exception_value,
        traceback,
    ):
        self.close()


if __name__ == "__main__":
    with EventStore() as store:
        print(
            "Đã khởi tạo cơ sở dữ liệu:",
            store.database_path,
        )
