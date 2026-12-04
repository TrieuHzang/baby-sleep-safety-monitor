"""Telegram sender. Credentials are read only from environment variables."""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request


TITLES = {
    "PRONE": "Phát hiện tư thế nằm sấp",
    "FACE_COVERED": "Phát hiện nguy cơ khuôn mặt bị che",
    "CRY": "Phát hiện trẻ khóc",
}


def send_alert(alert, *, dry_run=False):
    event_type = alert["event_type"]
    text = f"🚨 BABY MONITOR\n\n{TITLES[event_type]}\nMã sự kiện: {alert['event_id']}"
    if dry_run:
        return {"ok": True, "dry_run": True, "event_id": alert["event_id"]}
    token = os.environ.get("BABY_MONITOR_TELEGRAM_TOKEN", "").strip()
    chat_id = os.environ.get("BABY_MONITOR_TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("Telegram credentials are missing from environment")
    body = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode("utf-8")
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage", data=body, method="POST"
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not result.get("ok"):
        raise RuntimeError("Telegram API rejected the alert")
    return {"ok": True, "message_id": result.get("result", {}).get("message_id")}
