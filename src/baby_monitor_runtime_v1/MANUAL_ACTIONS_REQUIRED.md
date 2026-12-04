# Manual actions still required

1. Copy the package to the Raspberry Pi and verify `FINAL_SHA256SUMS.txt`.
2. Run the vision and audio benchmark scripts on the target Pi; retain their JSON outputs.
3. Run `pi_live_runtime.py` with the actual camera, microphone and speaker for at least 30 minutes, checking clean shutdown and sustained memory/temperature.
4. Validate the ALSA input/output device names and camera orientation.
5. Validate cry detection using safe natural recordings in the intended room; do not create hazardous infant scenarios.
6. If desired, supply an authorized mother-voice WAV and update the config/hash manifest.
7. Export Telegram credentials only in the service environment, then perform one network send test. Do not paste the token into reports or JSON.
8. Keep posture and face alerts disabled unless new evidence satisfies a newly frozen protocol.
9. For posture improvement, collect new development sessions covering the `baby_prone_02` geometry and create a new independent test set; never rerun TEST2 as fresh.
