#!/usr/bin/env python3

from dataclasses import dataclass
from typing import Any, Optional

from event_store import EventStore, current_local_time


@dataclass(frozen=True)
class AlertDecision:
    sent: bool
    alert_id: Optional[int]
    reason: str
    cooldown_remaining_seconds: float


class SimulatedTelegramSender:
    """
    Kênh Telegram giả lập.

    Không dùng Internet, bot token hoặc chat ID.
    """

    channel_name = "telegram"
    alert_status = "simulated"
    is_simulated = True

    def send(
        self,
        *,
        recipient: str,
        message: str,
    ) -> bool:
        print(
            f"[TELEGRAM GIẢ LẬP] "
            f"recipient={recipient} | "
            f"message={message}"
        )

        return True


class AlertManager:
    """
    Quản lý cooldown và gửi cảnh báo.

    clock_seconds:
        - Khi mô phỏng offline: dùng audio_time.
        - Khi chạy thời gian thực: dùng time.monotonic().
    """

    def __init__(
        self,
        *,
        store: EventStore,
        sender: Any,
        cooldown_seconds: float = 45.0,
    ):
        if cooldown_seconds < 0:
            raise ValueError(
                "cooldown_seconds không được âm."
            )

        self.store = store
        self.sender = sender
        self.cooldown_seconds = float(
            cooldown_seconds
        )

        self.last_successful_alert_clock: Optional[
            float
        ] = None

    def process_cry_episode(
        self,
        *,
        event_id: int,
        probability: float,
        clock_seconds: float,
        recipient: str = "caregiver_1",
    ) -> AlertDecision:
        """
        Xử lý một phiên cry mới đã được temporal voting xác nhận.
        """

        if event_id <= 0:
            raise ValueError(
                "event_id phải là số nguyên dương."
            )

        if clock_seconds < 0:
            raise ValueError(
                "clock_seconds không được âm."
            )

        if self.last_successful_alert_clock is None:
            cooldown_remaining = 0.0
        else:
            elapsed = (
                clock_seconds
                - self.last_successful_alert_clock
            )

            if elapsed < 0:
                raise ValueError(
                    "clock_seconds phải tăng dần."
                )

            cooldown_remaining = max(
                0.0,
                self.cooldown_seconds - elapsed,
            )

        if cooldown_remaining > 0:
            return AlertDecision(
                sent=False,
                alert_id=None,
                reason="suppressed_by_cooldown",
                cooldown_remaining_seconds=(
                    cooldown_remaining
                ),
            )

        if getattr(
            self.sender,
            "is_simulated",
            False,
        ):
            message = (
                "[GIẢ LẬP] Hệ thống phát hiện "
                "tiếng khóc của trẻ. "
                f"P(cry)={probability:.4f}."
            )
        else:
            message = (
                "⚠️ CẢNH BÁO TIẾNG KHÓC\n\n"
                "Hệ thống phát hiện trẻ đang khóc.\n"
                f"Xác suất nhận dạng: "
                f"{probability:.4f}.\n\n"
                "Vui lòng kiểm tra tình trạng của trẻ."
            )

        send_success = self.sender.send(
            recipient=recipient,
            message=message,
        )

        if not send_success:
            alert_id = self.store.add_alert(
                event_id=event_id,
                channel=self.sender.channel_name,
                recipient=recipient,
                status="failed",
                message=message,
                error_message=(
                    getattr(
                        self.sender,
                        "last_error",
                        None,
                    )
                    or "Kênh cảnh báo trả về thất bại."
                ),
            )

            return AlertDecision(
                sent=False,
                alert_id=alert_id,
                reason="send_failed",
                cooldown_remaining_seconds=0.0,
            )

        alert_id = self.store.add_alert(
            event_id=event_id,
            channel=self.sender.channel_name,
            recipient=recipient,
            status=getattr(
                self.sender,
                "alert_status",
                "sent",
            ),
            sent_at=current_local_time(),
            message=message,
        )

        self.last_successful_alert_clock = (
            clock_seconds
        )

        return AlertDecision(
            sent=True,
            alert_id=alert_id,
            reason="sent",
            cooldown_remaining_seconds=0.0,
        )
