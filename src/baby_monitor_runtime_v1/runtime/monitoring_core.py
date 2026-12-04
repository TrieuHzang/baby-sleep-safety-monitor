"""Event, persistence, alert-cooldown and soothing state for the final build."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


RISK_NAMES = ("PRONE", "FACE_COVERED", "CRY")


@dataclass(frozen=True)
class Transition:
    event_id: str
    event_type: str
    transition: str
    timestamp: float
    probability: float | None
    model_version: str
    metadata: dict


class EventStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(str(self.path))
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS events(
              event_id TEXT PRIMARY KEY, event_type TEXT NOT NULL,
              started_at REAL NOT NULL, cleared_at REAL, duration_seconds REAL,
              start_probability REAL, clear_probability REAL,
              model_version TEXT NOT NULL, metadata_json TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS alerts(
              id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT NOT NULL,
              channel TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL,
              detail TEXT, FOREIGN KEY(event_id) REFERENCES events(event_id));
            CREATE TABLE IF NOT EXISTS system_meta(
              key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """
        )
        self.connection.commit()

    def record(self, item: Transition):
        if item.transition == "START":
            self.connection.execute(
                "INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?)",
                (item.event_id, item.event_type, item.timestamp, None, None,
                 item.probability, None, item.model_version,
                 json.dumps(item.metadata, ensure_ascii=False, sort_keys=True)),
            )
        else:
            self.connection.execute(
                "UPDATE events SET cleared_at=?,duration_seconds=?-started_at,clear_probability=? WHERE event_id=?",
                (item.timestamp, item.timestamp, item.probability, item.event_id),
            )
        self.connection.commit()

    def record_alert(self, event_id, channel, status, timestamp, detail=""):
        self.connection.execute(
            "INSERT INTO alerts(event_id,channel,status,created_at,detail) VALUES(?,?,?,?,?)",
            (event_id, channel, status, timestamp, detail),
        )
        self.connection.commit()

    def active_events(self):
        return {
            row[0]: row[1]
            for row in self.connection.execute(
                "SELECT event_type,event_id FROM events WHERE cleared_at IS NULL"
            )
        }

    def last_alert_times(self):
        return {
            row[0]: float(row[1])
            for row in self.connection.execute(
                "SELECT e.event_type,MAX(a.created_at) FROM alerts a "
                "JOIN events e ON e.event_id=a.event_id GROUP BY e.event_type"
            )
        }

    def close(self):
        self.connection.close()


class MonitoringCore:
    """Creates one DB event per state transition, never one event per frame."""

    def __init__(self, store: EventStore, *, cooldown_seconds=45.0, enabled_alerts=None):
        self.store = store
        self.cooldown_seconds = float(cooldown_seconds)
        self.enabled_alerts = set(enabled_alerts or {"CRY"})
        # Persisted recovery prevents duplicate START/alert records after a
        # process restart while a risk remains active.
        self.active: dict[str, str] = store.active_events()
        self.last_alert: dict[str, float] = store.last_alert_times()

    def observe(self, event_type, active, timestamp, probability, model_version, metadata=None):
        if event_type not in RISK_NAMES:
            raise ValueError(event_type)
        metadata = dict(metadata or {})
        transitions, alert = [], None
        if active and event_type not in self.active:
            event_id = uuid.uuid4().hex
            self.active[event_type] = event_id
            item = Transition(event_id, event_type, "START", float(timestamp), probability, model_version, metadata)
            self.store.record(item)
            transitions.append(asdict(item))
            previous = self.last_alert.get(event_type)
            if event_type in self.enabled_alerts and (previous is None or timestamp - previous >= self.cooldown_seconds):
                self.last_alert[event_type] = float(timestamp)
                alert = {"event_id": event_id, "event_type": event_type, "timestamp": float(timestamp)}
                self.store.record_alert(event_id, "telegram", "PENDING", float(timestamp))
        elif not active and event_type in self.active:
            event_id = self.active.pop(event_type)
            item = Transition(event_id, event_type, "CLEAR", float(timestamp), probability, model_version, metadata)
            self.store.record(item)
            transitions.append(asdict(item))
        return {"transitions": transitions, "alert": alert}

    def mark_alert(self, event_id, status, timestamp, detail=""):
        self.store.record_alert(event_id, "telegram", status, timestamp, detail)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
