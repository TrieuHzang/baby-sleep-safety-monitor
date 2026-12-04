#!/usr/bin/env python3

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional


DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parent
    / "config"
    / "telegram_config.json"
)


class TelegramBotSender:
    """
    Gửi cảnh báo thật qua Telegram Bot API.

    Không in bot token ra màn hình.
    """

    channel_name = "telegram"
    alert_status = "sent"
    is_simulated = False

    def __init__(
        self,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
    ):
        self.config_path = Path(config_path)

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy cấu hình Telegram: "
                f"{self.config_path}"
            )

        config = json.loads(
            self.config_path.read_text(
                encoding="utf-8"
            )
        )

        self.bot_token = str(
            config.get("bot_token", "")
        ).strip()

        self.default_chat_id = config.get(
            "chat_id"
        )

        self.bot_username = str(
            config.get("bot_username", "")
        ).strip()

        if not self.bot_token:
            raise ValueError(
                "Cấu hình thiếu bot_token."
            )

        if self.default_chat_id is None:
            raise ValueError(
                "Cấu hình thiếu chat_id."
            )

        self.last_error: Optional[str] = None
        self.last_message_id: Optional[int] = None

    def _api_call(
        self,
        *,
        method: str,
        payload: dict[str, Any],
    ) -> Any:
        url = (
            "https://api.telegram.org/"
            f"bot{self.bot_token}/{method}"
        )

        request = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode(
                "utf-8"
            ),
            headers={
                "Content-Type": "application/json"
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=20,
            ) as response:
                result = json.load(response)

        except urllib.error.HTTPError as error:
            body = error.read().decode(
                "utf-8",
                errors="replace",
            )

            raise RuntimeError(
                f"Telegram HTTP {error.code}: {body}"
            ) from error

        except urllib.error.URLError as error:
            raise RuntimeError(
                "Không kết nối được Telegram: "
                f"{error.reason}"
            ) from error

        if not result.get("ok"):
            raise RuntimeError(
                f"Telegram API trả về lỗi: {result}"
            )

        return result.get("result")

    def send(
        self,
        *,
        recipient: str | int | None,
        message: str,
    ) -> bool:
        """
        Gửi tin nhắn Telegram.

        Nếu recipient là caregiver_1 hoặc để trống,
        chương trình dùng chat_id trong file cấu hình.
        """

        self.last_error = None
        self.last_message_id = None

        if recipient in (
            None,
            "",
            "caregiver_1",
        ):
            chat_id = self.default_chat_id
        else:
            chat_id = recipient

        try:
            result = self._api_call(
                method="sendMessage",
                payload={
                    "chat_id": chat_id,
                    "text": message,
                },
            )

            if isinstance(result, dict):
                message_id = result.get(
                    "message_id"
                )

                if message_id is not None:
                    self.last_message_id = int(
                        message_id
                    )

            print(
                "[TELEGRAM] Gửi thành công | "
                f"message_id={self.last_message_id}"
            )

            return True

        except Exception as error:
            self.last_error = str(error)

            print(
                "[TELEGRAM] Gửi thất bại | "
                f"error={self.last_error}"
            )

            return False
