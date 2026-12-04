# Baby Monitor — Final Best-Effort Deployment Package V1

This package is reproducible and deployable, but it is **not a medical device**. The default configuration enables only cry alerts. Posture and covered-face predictions are logged while their alerts remain disabled because their evidence gates were not met.

## Architecture

Camera → Baby Detector V4 → one RTMPose inference → (official posture + frozen calibrator) and (dynamic head ROI → Face V2). Microphone runs in a separate audio virtual environment: 16 kHz → YAMNet → cry classifier. Confirmed states feed the event store, Telegram cooldown and finite soothing controller.

## Raspberry Pi setup

Create separate environments because the frozen audio and vision NumPy versions differ:

```bash
python -m venv ~/baby_monitor_venvs/vision
python -m venv ~/baby_monitor_venvs/audio
~/baby_monitor_venvs/vision/bin/pip install -r requirements/requirements-vision.txt
~/baby_monitor_venvs/audio/bin/pip install -r requirements/requirements-audio.txt
```

Picamera2 and ALSA are system packages and should be installed from Raspberry Pi OS. Torch CPU wheels may require the platform-specific official index used by the existing Pi environment.

Verify immutable files against `FINAL_SHA256SUMS.txt`, then run:

```bash
~/baby_monitor_venvs/vision/bin/python runtime/pi_live_runtime.py \
  --audio-python ~/baby_monitor_venvs/audio/bin/python \
  --alsa-input plughw:4,0
```

The default is Telegram dry-run. For a real send, export credentials in the process environment and add `--telegram-real`. Never place a token in a tracked JSON file.

## Validation

```bash
python tests/run_controlled_system_tests.py
python scripts/vision_smoke_test.py /path/to/controlled_frame.jpg
python scripts/benchmark_vision_pi.py /path/to/controlled_frame.jpg
~/baby_monitor_venvs/audio/bin/python scripts/benchmark_audio_pi.py /path/to/5s.wav
```

## Important default safety policy

- `PRONE alert_enabled=false`: one-time independent TEST2 rejected.
- `FACE_COVERED alert_enabled=false`: controlled doll only; no real-infant covered-face set.
- `CRY alert_enabled=true`: controlled stored-audio evidence; room acoustics remain environment-specific.

Do not enable the visual alerts merely for a demonstration. New independent evidence is required.

## Soothing assets

White noise is included. A mother-voice recording is intentionally not fabricated and is not present; set `soothing.mother_voice` only after the family supplies an authorized WAV. Playback windows and the following five seconds are excluded from cry decisions to prevent speaker feedback contamination.
