#!/usr/bin/env python3

from soothing_audio_player import SoothingAudioPlayer


def main():
    print("=" * 72)
    print("STEP 54 - TEST SOOTHING AUDIO")
    print("=" * 72)

    player = SoothingAudioPlayer(
        device="plughw:4,0"
    )

    started = player.play()

    if started:
        completed = player.wait(timeout=15)
    else:
        completed = False

    print()
    print("=" * 72)
    print("KẾT QUẢ STEP 54")
    print("=" * 72)
    print(f"Bắt đầu phát : {started}")
    print(f"Phát hoàn tất: {completed}")
    print(f"Lỗi          : {player.last_error}")

    if started and completed:
        print(
            "KẾT QUẢ: ĐẠT - module phát "
            "âm thanh hoạt động đúng."
        )
    else:
        print(
            "KẾT QUẢ: CHƯA ĐẠT - kiểm tra "
            "thiết bị ALSA hoặc loa."
        )

    print("=" * 72)


if __name__ == "__main__":
    main()
