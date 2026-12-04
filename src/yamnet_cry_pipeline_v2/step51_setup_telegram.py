#!/usr/bin/env python3

import getpass
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent

CONFIG_PATH = (
    PROJECT_DIR
    / "config"
    / "telegram_config.json"
)


def telegram_api_call(
    *,
    token: str,
    method: str,
    payload: dict[str, Any] | None = None,
) -> Any:
    """
    Gọi Telegram Bot API bằng HTTPS.

    Không cần cài thêm thư viện requests.
    """

    url = (
        f"https://api.telegram.org/"
        f"bot{token}/{method}"
    )

    data = None
    headers = {}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        url=url,
        data=data,
        headers=headers,
        method="POST" if data is not None else "GET",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=20,
        ) as response:
            result = json.load(response)

    except urllib.error.HTTPError as error:
        error_body = error.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"Telegram HTTP {error.code}: "
            f"{error_body}"
        ) from error

    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Không kết nối được Telegram: "
            f"{error.reason}"
        ) from error

    if not result.get("ok"):
        raise RuntimeError(
            "Telegram trả về lỗi: "
            f"{result}"
        )

    return result.get("result")


def find_latest_chat(
    updates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """
    Tìm chat mới nhất đã gửi tin nhắn cho bot.
    """

    message_keys = (
        "message",
        "edited_message",
        "channel_post",
        "edited_channel_post",
    )

    sorted_updates = sorted(
        updates,
        key=lambda item: item.get(
            "update_id",
            0,
        ),
        reverse=True,
    )

    for update in sorted_updates:
        for key in message_keys:
            message = update.get(key)

            if not isinstance(message, dict):
                continue

            chat = message.get("chat")

            if isinstance(chat, dict):
                return chat

    return None


def save_config(
    *,
    token: str,
    chat_id: int | str,
    bot_username: str,
) -> None:
    CONFIG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "bot_token": token,
        "chat_id": chat_id,
        "bot_username": bot_username,
    }

    CONFIG_PATH.write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Chỉ chủ sở hữu được đọc và ghi file.
    os.chmod(CONFIG_PATH, 0o600)


def main():
    print("=" * 72)
    print("STEP 51 - THIẾT LẬP TELEGRAM BOT")
    print("=" * 72)

    print(
        "Hãy chắc chắn em đã mở bot và gửi /start."
    )

    token = getpass.getpass(
        "Nhập Telegram bot token "
        "(ký tự sẽ không hiển thị): "
    ).strip()

    if not token:
        raise ValueError(
            "Bot token không được để trống."
        )

    print()
    print("Đang kiểm tra bot token...")

    bot_info = telegram_api_call(
        token=token,
        method="getMe",
    )

    bot_username = str(
        bot_info.get("username", "")
    )

    print(
        f"Bot hợp lệ: "
        f"@{bot_username}"
    )

    print("Đang tìm tin nhắn /start...")

    updates = telegram_api_call(
        token=token,
        method="getUpdates",
        payload={
            "timeout": 0,
            "limit": 100,
        },
    )

    if not isinstance(updates, list):
        raise RuntimeError(
            "Dữ liệu getUpdates không hợp lệ."
        )

    latest_chat = find_latest_chat(updates)

    if latest_chat is None:
        print()
        print(
            "Không tìm thấy cuộc trò chuyện nào."
        )
        print(
            "Em hãy mở bot trên Telegram, "
            "nhấn Start hoặc gửi /start, "
            "sau đó chạy lại script."
        )
        return

    chat_id = latest_chat.get("id")
    chat_type = latest_chat.get("type", "unknown")

    display_name = (
        latest_chat.get("title")
        or " ".join(
            value
            for value in [
                latest_chat.get("first_name"),
                latest_chat.get("last_name"),
            ]
            if value
        )
        or latest_chat.get("username")
        or "Không xác định"
    )

    if chat_id is None:
        raise RuntimeError(
            "Không lấy được chat_id."
        )

    print()
    print(f"Chat ID   : {chat_id}")
    print(f"Loại chat : {chat_type}")
    print(f"Tên chat  : {display_name}")

    save_config(
        token=token,
        chat_id=chat_id,
        bot_username=bot_username,
    )

    print()
    print("Đã lưu cấu hình an toàn tại:")
    print(CONFIG_PATH)

    print()
    print("Đang gửi tin nhắn kiểm tra...")

    send_result = telegram_api_call(
        token=token,
        method="sendMessage",
        payload={
            "chat_id": chat_id,
            "text": (
                "✅ Raspberry Pi đã kết nối "
                "Telegram Bot thành công.\n\n"
                "Đây là tin nhắn kiểm tra "
                "của hệ thống giám sát "
                "an toàn giấc ngủ cho trẻ."
            ),
        },
    )

    message_id = send_result.get("message_id")

    print()
    print("=" * 72)
    print("KẾT QUẢ STEP 51")
    print("=" * 72)
    print(f"Bot username : @{bot_username}")
    print(f"Chat ID      : {chat_id}")
    print(f"Message ID   : {message_id}")
    print("Gửi Telegram : THÀNH CÔNG")
    print(f"Config       : {CONFIG_PATH}")
    print("=" * 72)


if __name__ == "__main__":
    main()
