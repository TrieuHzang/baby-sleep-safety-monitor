#!/usr/bin/env python3

from telegram_sender import TelegramBotSender


def main():
    print("=" * 72)
    print("STEP 52 - TEST REAL TELEGRAM SENDER")
    print("=" * 72)

    sender = TelegramBotSender()

    success = sender.send(
        recipient="caregiver_1",
        message=(
            "✅ Step 52 thành công.\n\n"
            "Module gửi cảnh báo Telegram thật "
            "trên Raspberry Pi đã hoạt động."
        ),
    )

    print()
    print("=" * 72)
    print("KẾT QUẢ STEP 52")
    print("=" * 72)
    print(f"Gửi thành công : {success}")
    print(
        f"Message ID     : "
        f"{sender.last_message_id}"
    )
    print(
        f"Lỗi            : "
        f"{sender.last_error}"
    )

    if success:
        print(
            "KẾT QUẢ: ĐẠT - TelegramBotSender "
            "hoạt động đúng."
        )
    else:
        print(
            "KẾT QUẢ: CHƯA ĐẠT - kiểm tra "
            "kết nối hoặc cấu hình Telegram."
        )

    print("=" * 72)


if __name__ == "__main__":
    main()
