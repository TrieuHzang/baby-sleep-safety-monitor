# Baby Sleep Safety Monitoring System

Graduation thesis project:
Design of an Infant Sleep Safety Monitoring and Alert System.

## Hardware
- Raspberry Pi 4
- Raspberry Pi NoIR Camera V2
- USB Microphone
- USB Speaker
- SIM7600CE 4G Module
- External IR Illumination

## Main Features
- Baby presence detection
- Sleep posture recognition (SAFE / PRONE)
- Face coverage recognition (CLEAR / COVERED)
- Cry detection using YAMNet and TFLite
- Telegram alerts and acknowledgement (ACK)
- SMS fallback via SIM7600
- SQLite event logging

## Source Code
The src/ directory contains Real Baby development
and integration modules, including the R46E branch.

Doll Demo modules are excluded.

## Datasets and Models
See docs/DATASETS_AND_MODELS.md.

## Privacy
No private infant images, personal phone numbers,
Telegram credentials or runtime databases are published.

## Limitations
The system is a research prototype and is not a
certified medical or infant safety device.
