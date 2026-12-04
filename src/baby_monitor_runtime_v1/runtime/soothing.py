"""Finite two-stage soothing controller with playback-contamination guard."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SoothingAction:
    kind: str
    asset: str | None = None


class SoothingController:
    """White noise -> listen -> mother voice -> listen -> escalate, then stop."""

    def __init__(self, white_noise, mother_voice=None, *, listen_seconds=10.0, audio_window_seconds=5.0):
        self.white_noise = str(white_noise)
        self.mother_voice = None if mother_voice is None else str(mother_voice)
        self.listen_seconds = float(listen_seconds)
        self.audio_window_seconds = float(audio_window_seconds)
        self.reset()

    def reset(self):
        self.stage = "IDLE"
        self.deadline = 0.0
        self.discard_until = 0.0

    def cry_started(self, now):
        if self.stage != "IDLE":
            return []
        self.stage = "WHITE_PLAYING"
        self.discard_until = float("inf")
        return [SoothingAction("PLAY", self.white_noise)]

    def playback_finished(self, now):
        now = float(now)
        self.discard_until = now + self.audio_window_seconds
        if self.stage == "WHITE_PLAYING":
            self.stage = "LISTEN_AFTER_WHITE"
            self.deadline = self.discard_until + self.listen_seconds
        elif self.stage == "VOICE_PLAYING":
            self.stage = "LISTEN_AFTER_VOICE"
            self.deadline = self.discard_until + self.listen_seconds
        return [SoothingAction("DISCARD_AUDIO_UNTIL", str(self.discard_until))]

    def should_accept_audio(self, now):
        return float(now) >= self.discard_until

    def tick(self, now, cry_confirmed):
        now = float(now)
        if self.stage not in {"LISTEN_AFTER_WHITE", "LISTEN_AFTER_VOICE"} or now < self.deadline:
            return []
        if not cry_confirmed:
            self.reset()
            return [SoothingAction("RESOLVED")]
        if self.stage == "LISTEN_AFTER_WHITE" and self.mother_voice:
            self.stage = "VOICE_PLAYING"
            self.discard_until = float("inf")
            return [SoothingAction("PLAY", self.mother_voice)]
        self.stage = "DONE"
        return [SoothingAction("ESCALATE")]
