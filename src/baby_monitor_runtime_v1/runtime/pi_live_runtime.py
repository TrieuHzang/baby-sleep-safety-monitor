"""Unified Raspberry Pi runtime: camera + audio worker + events + alert + soothing.

Visual states whose evaluation status is insufficient are logged but their
Telegram alerts are disabled by system_config.json.  This is deliberate.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2

PACKAGE = Path(__file__).resolve().parents[1]
_ultralytics_config = PACKAGE / ".runtime_state" / "ultralytics"
_ultralytics_config.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_ultralytics_config))

from monitoring_core import EventStore, MonitoringCore
from soothing import SoothingController
from telegram_alert import send_alert
from vision_engine import VisionEngine


class AudioWorker:
    def __init__(self, python, alsa_device):
        self.python = python
        self.alsa_device = alsa_device
        self.items = queue.Queue()
        self.process = None
        self.start()

    def start(self):
        self.stop()
        while not self.items.empty():
            try:
                self.items.get_nowait()
            except queue.Empty:
                break
        command = [self.python, "-u", str(PACKAGE / "runtime" / "audio_live_worker.py"),
                   "--model-dir", str(PACKAGE / "models" / "audio"),
                   "--alsa-device", self.alsa_device]
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, encoding="utf-8", bufsize=1)
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        if self.process is None or self.process.stdout is None:
            return
        for line in self.process.stdout:
            try:
                self.items.put(json.loads(line))
            except json.JSONDecodeError:
                continue

    def latest(self):
        value = None
        while True:
            try:
                value = self.items.get_nowait()
            except queue.Empty:
                return value

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-python", required=True, help="Python in the audio virtual environment")
    parser.add_argument("--alsa-input", default="plughw:4,0")
    parser.add_argument("--alsa-output", default="default")
    parser.add_argument("--database", default=str(PACKAGE / "data" / "baby_monitor.db"))
    parser.add_argument("--cycle-seconds", type=float, default=0.8)
    parser.add_argument("--telegram-real", action="store_true")
    args = parser.parse_args()

    # Picamera2 is installed by Raspberry Pi OS outside this venv.
    system_packages = "/usr/lib/python3/dist-packages"
    if system_packages not in sys.path:
        sys.path.append(system_packages)

    from picamera2 import Picamera2

    config = json.loads((PACKAGE / "config" / "system_config.json").read_text(encoding="utf-8"))
    enabled = {name for name, section in (("PRONE", "posture"), ("FACE_COVERED", "face"), ("CRY", "cry"))
               if config[section]["alert_enabled"]}
    store = EventStore(args.database)
    core = MonitoringCore(store, cooldown_seconds=config["alerts"]["cooldown_seconds"], enabled_alerts=enabled)
    vision = VisionEngine(PACKAGE / "config" / "system_config.json")
    audio = AudioWorker(args.audio_python, args.alsa_input)
    soothing = SoothingController(PACKAGE / config["soothing"]["white_noise"],
                                  config["soothing"]["mother_voice"], listen_seconds=10,
                                  audio_window_seconds=config["soothing"]["audio_window_flush_seconds"])
    playback = None
    last_audio = None

    noir_tuning_dir = "/usr/share/libcamera/ipa/rpi/vc4"
    noir_tuning_path = Path(noir_tuning_dir) / "imx219_noir.json"

    if noir_tuning_path.exists():
        tuning = Picamera2.load_tuning_file(
            "imx219_noir.json",
            dir=noir_tuning_dir,
        )
        camera = Picamera2(tuning=tuning)
        print("CAMERA_TUNING: imx219_noir.json", flush=True)
    else:
        camera = Picamera2()
        print("CAMERA_TUNING: system default", flush=True)
    camera.configure(camera.create_video_configuration(main={"size": (1280, 960), "format": "RGB888"}, buffer_count=3, queue=False))
    camera.start()
    time.sleep(3)
    try:
        while True:
            cycle_start = time.monotonic()
            request = camera.capture_request(flush=True)
            try:
                frame = request.make_array("main")
            finally:
                request.release()
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            result = vision.infer(frame)
            now = time.monotonic()

            audio_update = audio.latest()
            if audio_update is not None and soothing.should_accept_audio(now):
                last_audio = audio_update

            observations = []
            if result["posture"] is not None:
                observations.append(("PRONE", result["posture"]["temporal_confirmed"],
                                     result["posture"]["p_prone"], "posture_step242c_v1"))
            if result["face"] is not None:
                observations.append(("FACE_COVERED", result["face"]["confirmed"],
                                     result["face"]["p_covered"], "face_v2_dynamic_roi"))
            if last_audio is not None and soothing.should_accept_audio(now):
                observations.append(("CRY", bool(last_audio["confirmed"]),
                                     float(last_audio["p_cry"]), "yamnet_cry_v2"))

            for event_type, active, probability, version in observations:
                outcome = core.observe(event_type, active, now, probability, version)
                if outcome["alert"]:
                    try:
                        sent = send_alert(outcome["alert"], dry_run=not args.telegram_real)
                        status = "DRY_RUN" if sent.get("dry_run") else "SENT"
                        core.mark_alert(outcome["alert"]["event_id"], status, now, status.lower())
                    except Exception as error:
                        core.mark_alert(outcome["alert"]["event_id"], "FAILED", now, type(error).__name__)
                        print(f"TELEGRAM_ALERT_FAILED:{type(error).__name__}", flush=True)
                if event_type == "CRY" and outcome["transitions"] and active:
                    for action in soothing.cry_started(now):
                        if action.kind == "PLAY":
                            audio.stop()
                            playback = subprocess.Popen(["aplay", "-q", "-D", args.alsa_output, action.asset])

            if playback is not None and playback.poll() is not None:
                playback = None
                audio.start()
                soothing.playback_finished(now)
                last_audio = None

            cry_now = bool(last_audio and last_audio.get("confirmed") and soothing.should_accept_audio(now))
            for action in soothing.tick(now, cry_now):
                if action.kind == "PLAY":
                    audio.stop()
                    playback = subprocess.Popen(["aplay", "-q", "-D", args.alsa_output, action.asset])
                elif action.kind == "ESCALATE":
                    print("SOOTHING_ESCALATION_REQUIRED", flush=True)

            print(json.dumps({"time": now, "vision": result, "audio": last_audio,
                              "soothing_stage": soothing.stage}, ensure_ascii=False), flush=True)
            time.sleep(max(0.0, args.cycle_seconds - (time.monotonic() - cycle_start)))
    except KeyboardInterrupt:
        pass
    finally:
        if playback is not None and playback.poll() is None:
            playback.terminate()
        audio.stop()
        camera.stop(); camera.close()
        store.close()


if __name__ == "__main__":
    main()
