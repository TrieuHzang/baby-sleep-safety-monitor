# Real Baby Source Notes

Main thesis branch: STEP260R46E.

This repository contains a source snapshot of the
Real Baby monitoring system.

## Deployment notes

- Several modules use absolute paths under /home/pi4.
- R46E verifies SHA256 hashes of frozen source modules.
- R24 loads shared Telegram/ACK and SIM7600 transport
  implementations from the original Pi workspace.
- R26 references a shared camera session lock.

The Doll Demo application is not included.

The source snapshot is not yet a standalone runnable
deployment package.

## Model files used on Raspberry Pi

Vision:
- baby_detector_v4.onnx
- rtmpose_m_body17_256x192.onnx
- posture_v31.joblib
- face_v2.onnx

Audio:
- yamnet_embedding_frontend_float32.tflite
- classifier_v2_dynamic.tflite

Model weights are not published in this repository
until redistribution rights have been verified.
