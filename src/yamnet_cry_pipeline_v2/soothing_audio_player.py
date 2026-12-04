#!/usr/bin/env python3

import subprocess
from pathlib import Path
from typing import Optional


DEFAULT_AUDIO_PATH = (
    Path(__file__).resolve().parent
    / "assets"
    / "audio"
    / "soothing_test.wav"
)


class SoothingAudioPlayer:
    """
    Điều khiển phát âm thanh qua ALSA/aplay.

    Chương trình phát ở tiến trình riêng để không chặn
    vòng lặp nhận dạng AI.
    """

    def __init__(
        self,
        *,
        audio_path: Path | str = DEFAULT_AUDIO_PATH,
        device: str = "plughw:4,0",
    ):
        self.audio_path = Path(audio_path)
        self.device = device

        self.process: Optional[
            subprocess.Popen
        ] = None

        self.last_error: Optional[str] = None

    def is_playing(self) -> bool:
        return (
            self.process is not None
            and self.process.poll() is None
        )

    def play(self) -> bool:
        """
        Bắt đầu phát âm thanh.

        Không phát chồng nếu file trước vẫn đang chạy.
        """

        self.last_error = None

        if not self.audio_path.exists():
            self.last_error = (
                f"Không tìm thấy file âm thanh: "
                f"{self.audio_path}"
            )
            print(
                f"[SOOTHING AUDIO] {self.last_error}"
            )
            return False

        if self.is_playing():
            print(
                "[SOOTHING AUDIO] Âm thanh đang phát, "
                "không phát chồng."
            )
            return False

        try:
            self.process = subprocess.Popen(
                [
                    "aplay",
                    "-q",
                    "-D",
                    self.device,
                    str(self.audio_path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )

            print(
                "[SOOTHING AUDIO] Bắt đầu phát | "
                f"device={self.device} | "
                f"file={self.audio_path.name}"
            )

            return True

        except Exception as error:
            self.last_error = str(error)

            print(
                "[SOOTHING AUDIO] Không thể phát | "
                f"error={self.last_error}"
            )

            return False

    def wait(self, timeout: float = 15.0) -> bool:
        """
        Chờ phát xong để phục vụ kiểm thử.
        """

        if self.process is None:
            self.last_error = (
                "Chưa có tiến trình phát âm thanh."
            )
            return False

        try:
            _, stderr = self.process.communicate(
                timeout=timeout
            )

        except subprocess.TimeoutExpired:
            self.stop()
            self.last_error = (
                "Phát âm thanh vượt quá thời gian chờ."
            )
            return False

        return_code = self.process.returncode

        if return_code != 0:
            self.last_error = (
                stderr.strip()
                or f"aplay trả mã lỗi {return_code}."
            )

            print(
                "[SOOTHING AUDIO] Phát thất bại | "
                f"error={self.last_error}"
            )

            return False

        print(
            "[SOOTHING AUDIO] Đã phát xong."
        )

        return True

    def stop(self) -> None:
        if not self.is_playing():
            return

        assert self.process is not None

        self.process.terminate()

        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

        print(
            "[SOOTHING AUDIO] Đã dừng phát."
        )


class DryRunSoothingAudioPlayer:
    """
    Bộ phát âm thanh mô phỏng.

    Dùng để kiểm tra logic khi chưa kết nối loa.
    Không gọi aplay và không phát âm thanh thật.
    """

    def __init__(self):
        self.play_count = 0
        self.last_error = None

    def is_playing(self) -> bool:
        return False

    def play(self) -> bool:
        self.last_error = None
        self.play_count += 1

        print(
            "[SOOTHING AUDIO GIẢ LẬP] "
            f"Kích hoạt lần {self.play_count}"
        )

        return True

    def wait(self, timeout: float = 15.0) -> bool:
        return True

    def stop(self) -> None:
        pass
