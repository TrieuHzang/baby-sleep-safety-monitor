<p align="center">
  <img src="https://visitor-badge.laobi.icu/badge?page_id=TrieuHzang.baby-sleep-safety-monitor&left_text=Repo%20Traffic" alt="Repo Traffic">
</p>

<h1 align="center">Baby Sleep Safety Monitoring and Alert System</h1>

<p align="center"><strong>Baby Sleep Safety Monitor - Raspberry Pi 4</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Raspberry%20Pi%204-C51A4A?logo=raspberrypi&logoColor=white" alt="Raspberry Pi 4">
  <img src="https://img.shields.io/badge/Language-Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/OS-Linux-FCC624?logo=linux&logoColor=black" alt="Linux">
  <img src="https://img.shields.io/badge/Technology-Edge%20AI-007ACC" alt="Edge AI">
</p>

**Graduation Thesis - Embedded Systems Development, Academy of Cryptography Techniques.**

<p align="center">
  <img src="./docs/images/san_pham.jpg" width="850" alt="System prototype">
</p>

<p align="center"><i>Figure 1. Baby sleep safety monitoring system prototype</i></p>

## 1. Introduction

This project develops an infant sleep monitoring system based on the **Raspberry Pi 4**, combining computer vision, audio processing, and communication capabilities to detect situations that require caregiver attention. AI models run directly on the device (Edge AI), without requiring data to be sent to a remote server for inference.

The system focuses on three types of events: **prone sleeping posture**, **face covering**, and **infant crying**. When an event meets the monitoring policy, the system coordinates Telegram notifications, uses SMS as a fallback alert channel, manages white noise playback, and records event history in SQLite.

Key features:

- Detect and confirm the presence of an infant in the camera frame.
- Recognize sleeping posture using images and body keypoints.
- Analyze the head region to identify face covering.
- Detect infant crying using microphone input.
- Confirm states over time to reduce alerts triggered by isolated predictions.
- Send Telegram alerts, support alert acknowledgment, and provide fallback SMS notifications.
- Control white noise playback according to system operating conditions.
- Record events and alert information in an SQLite database.
- Support low-light monitoring using a NoIR camera and infrared illumination.
- Support continuous monitoring without a per-session limit on the total number of alert events in the appropriately configured Real Baby mode.
- Support application lifecycle management through systemd on Raspberry Pi OS.

## 2. Hardware Design

| No. | Component | Function | Connection |
| :---: | --- | --- | --- |
| 1 | Raspberry Pi 4 | Data processing, AI inference, and system coordination | Central processor |
| 2 | Raspberry Pi NoIR V2 Camera | Image acquisition | CSI |
| 3 | 850 nm infrared LED, 5 V - 3 W | Auxiliary illumination for low-light camera operation | Separate power supply |
| 4 | USB microphone | Audio acquisition | USB |
| 5 | USB speaker | White noise playback | USB |
| 6 | SIM7600CE 4G HAT | Fallback SMS alerts | USB |
| 7 | Mounting brackets and power supplies | Mount and power the components | Device-specific |

The **Raspberry Pi 4** handles camera and microphone data acquisition, preprocessing, model inference, state confirmation, and alert coordination.

The **NoIR V2 Camera** uses an 8 MP Sony IMX219 sensor and connects via CSI. Without an infrared-cut filter, the camera can be used with an 850 nm infrared LED to capture images in low-light conditions. The infrared LED uses a **separate power supply** rather than GPIO power.

The **microphone and speaker** connect via USB. The system uses ALSA to interface with audio devices on the Raspberry Pi.

The **SIM7600CE** connects to the Raspberry Pi via **USB**, which provides both data communication and power. The application communicates with the module through a USB serial port using AT commands. GPIO is not used for data communication with the SIM7600CE in this deployment configuration.

## 3. Software Architecture

### 3.1. Technology Stack

| Component | Technology |
| --- | --- |
| Operating system | Raspberry Pi OS / Linux |
| Programming language | Python |
| Object detection | YOLO |
| Pose estimation | RTMPose-m |
| Cry detection | YAMNet-based audio model |
| Model inference | ONNX Runtime, TensorFlow Lite |
| Image processing | OpenCV |
| Audio capture and playback | ALSA |
| Notifications | Telegram Bot API |
| SMS notifications | SIM7600CE, AT commands |
| Event storage | SQLite |
| Process management | systemd |
| Version control | Git, GitHub |

### 3.2. Operating Principle

The system consists of two main processing pipelines:

- **Vision pipeline:** Camera -> infant detection -> subject confirmation -> region extraction -> keypoint estimation -> sleeping posture and face covering analysis.
- **Audio pipeline:** Microphone -> signal preprocessing -> cry detection model inference -> temporal confirmation.

The results from both pipelines are passed to the event coordinator. This component determines when to send notifications, handles acknowledgments, triggers fallback SMS alerts, controls white noise playback, and records events.

<p align="center">
  <img src="./docs/images/luudo_tongquat.jpg" width="450" alt="Overall system flowchart">
</p>

<p align="center"><i>Figure 2. Overall system flowchart</i></p>

### 3.3. Real Baby R46I Integrated Application

The Real Baby R46I application builds on processing components developed during earlier stages of the project.

`run_live.py` serves as the launcher, manages the main processing process, and logs runtime activity.

`r46l_real_live_candidate.py` integrates a mechanism for sharing vision inference results to reduce redundant computations on the same frame.

The underlying components continue to perform data acquisition, infant detection, posture inference, face covering analysis, cry detection, and alert coordination.

For unlimited-event operation, the application also uses `r46i_unlimited_boot.py`. This component adjusts the alert coordinator's per-session limit in Real Baby mode without directly modifying source files locked by SHA256 hashes.

## 4. Key Features

### 4.1. Infant Detection and Confirmation

The **YOLO** model detects infants in the camera frame and returns bounding boxes with confidence scores. The system applies a **Baby Gate** mechanism to confirm the subject to be monitored before proceeding to subsequent processing stages.

Using the detected bounding box, the application extracts a **Region of Interest (ROI)** containing the infant as input to the posture analysis model. This is an image cropping operation for further processing, not a second infant detection step.

When the confirmation criteria are not met, the system applies an **Unknown Policy** rather than automatically classifying the state as safe.

<p align="center">
  <img src="./docs/images/baby_detect.jpg" width="550" alt="Infant detection results">
</p>

<p align="center"><i>Figure 3. Infant detection results using YOLO</i></p>

### 4.2. Keypoint Estimation and Posture Recognition

The **RTMPose-m** model extracts infant body keypoints from the cropped image region. These features are used to support sleeping posture analysis.

<p align="center">
  <img src="./docs/images/rtmpose_results.jpg" width="800" alt="Keypoint estimation results">
</p>

<p align="center"><i>Figure 4. Body keypoint estimation results</i></p>

Posture states are represented as follows:

| State | Description |
| --- | --- |
| `SAFE` | A non-prone posture within the model's recognition scope. |
| `PRONE` | Prone sleeping posture. |
| `UNKNOWN` | Insufficient information to determine the state. |

The system uses a **sequence of five frames** to support posture analysis and confirmation, reducing the impact of noise and momentary movements. The number of frames was selected to balance stability, latency, and the computational resources of the Raspberry Pi 4.

> `SAFE` is a posture classification label and does not guarantee medical safety.

### 4.3. Face Covering Detection

The application identifies the Region of Interest containing the infant's head (**Head ROI**) and analyzes it for potential face covering. Isolating the head region reduces the influence of the background and unrelated body regions.

<p align="center">
  <img src="./docs/images/roi_head.jpg" width="600" alt="Infant head region of interest">
</p>

<p align="center"><i>Figure 5. Head region localization results</i></p>

<p align="center">
  <img src="./docs/images/face_covered.jpg" width="600" alt="Face covering detection results">
</p>

<p align="center"><i>Figure 6. Face covering detection results</i></p>

| State | Description |
| --- | --- |
| `CLEAR` | No face covering detected. |
| `COVERED` | Signs of face covering detected. |
| `UNKNOWN` | Insufficient information to determine the state. |

This feature relies on image data and **does not directly measure breathing rate or vital signs**.

### 4.4. Infant Cry Detection

Audio from the microphone is captured at **16 kHz, mono, 16-bit PCM**, then preprocessed and passed to a YAMNet-based TensorFlow Lite model.

The processing pipeline includes audio acquisition, data normalization, model inference, confidence evaluation, and temporal confirmation. The output states are `CRY` (crying detected) and `NO CRY` (no crying detected).

Confirmation across multiple audio windows helps reduce triggers caused by noise or brief signals. Detection thresholds and confirmation policies are managed in the source code for each experimental version.

### 4.5. Temporal State Confirmation

Individual inference results can be affected by changes in lighting, movement, occlusion, or noise. The system therefore combines results over time before confirming events that require action. It also includes mechanisms to limit repeated alerts.

### 4.6. Telegram and SMS Alerts

**Telegram** is the primary alert channel. Notifications may include the event type, timestamp, and a snapshot for vision-related events. The system supports **alert acknowledgment (ACK)** to manage alert processing states.

**SMS via SIM7600CE** serves as a fallback alert channel, coordinated according to alert conditions and the status of the primary channel. Message submission and module responses are handled using AT commands.

<p align="center">
  <img src="./docs/images/telegram_alert.jpg" width="750" alt="Telegram alerts">
</p>

<p align="center"><i>Figure 7. Telegram notifications and alert acknowledgment</i></p>

<p align="center">
  <img src="./docs/images/sms_alert.jpg" width="650" alt="Fallback SMS alert">
</p>

<p align="center"><i>Figure 8. Fallback SMS alert message</i></p>

### 4.7. White Noise Playback

The system supports white noise playback through a USB speaker as a caregiver assistance feature. Playback is coordinated according to monitoring states and activation conditions; **detecting crying does not necessarily trigger immediate playback**.

### 4.8. Event Storage

An **SQLite** database stores event information, alert states, and data used for monitoring and testing. For applicable vision events, the system can also save snapshots captured at the time of detection.

### 4.9. Event Management and Continuous Operation

In earlier experimental versions, the system used the `max-events` parameter to limit the total number of alert routes created during a session.

For continuous monitoring in Real Baby R46I mode, the application introduces a mechanism that supports:

`--seconds 0 --max-events 0`

Where:

- `--seconds 0`: removes the time limit on the monitoring loop.
- `--max-events 0`: enables unlimited alert routes per session through the R46I adapter.

This mechanism removes the coordinator's total event limit without disabling event validation, duplicate prevention, ACK handling, or repeated-alert suppression policies.

The application also supports process management through systemd, including stop signals, exit code monitoring, and limited restart attempts in the event of a failure.

## 5. Algorithm Flowcharts

### 5.1. Vision Processing

<p align="center">
  <img src="./docs/images/luudo_hinhanh.jpg" width="750" alt="Vision processing flowchart">
</p>

<p align="center"><i>Figure 9. Vision processing flowchart</i></p>

### 5.2. Cry Detection

<p align="center">
  <img src="./docs/images/luudo_tiengkhoc.jpg" width="450" alt="Cry detection flowchart">
</p>

<p align="center"><i>Figure 10. Cry detection flowchart</i></p>

### 5.3. Alert Coordination

<p align="center">
  <img src="./docs/images/luudo_canhbao.jpg" width="750" alt="Alert processing flowchart">
</p>

<p align="center"><i>Figure 11. Alert processing and coordination flowchart</i></p>

## 6. Repository Structure

```text
baby-sleep-safety-monitor/
├── configs/                         # Dataset and model configurations
├── datasets/
│   └── posture_v4/                  # Published posture dataset
├── deployment/
│   └── systemd/
│       ├── baby-real-r46i.service   # Real Baby automatic startup service
│       └── README.md                # Service deployment guide
├── docs/
│   ├── images/                      # System images, results, and flowcharts
│   ├── DATASETS_AND_MODELS.md
│   └── SOURCE_NOTES.md
├── models/                          # AI models
├── src/
│   ├── step260r46i_candidate/
│   │   ├── run_live.py              # Application launcher
│   │   ├── r46l_real_live_candidate.py
│   │   ├── r46i_unlimited_boot.py   # Unlimited-event adapter
│   │   ├── selftest_r46i_unlimited_integration.py
│   │   └── ...                      # Related integration modules
│   ├── step260r46f_candidate/       # Related integration components
│   ├── real_baby_unified_v31/       # Vision and posture processing
│   ├── baby_monitor_runtime_v1/     # Core processing components
│   ├── yamnet_cry_pipeline_v2/      # Cry detection and alert processing
│   └── research/                   # V2/V3 posture research source code
├── results/
│   ├── system_tests/               # End-to-end system tests
│   ├── vision/                     # Vision and head region tests
│   └── research/                   # Research results by development stage
├── .gitattributes
├── .gitignore
└── README.md
```

The tree shows only the main directories. The repository also contains directories for individual development and experimental stages.

**Integrated application source code:** [`src/step260r46i_candidate/run_live.py`](src/step260r46i_candidate/run_live.py).

**Event limit adapter:** [`src/step260r46i_candidate/r46i_unlimited_boot.py`](src/step260r46i_candidate/r46i_unlimited_boot.py).

**Integration test:** [`src/step260r46i_candidate/selftest_r46i_unlimited_integration.py`](src/step260r46i_candidate/selftest_r46i_unlimited_integration.py).

**systemd configuration and deployment guide:** [`deployment/systemd/`](deployment/systemd/).

**Posture research stages:** [`src/research/posture_candidate_v2/`](src/research/posture_candidate_v2/) and [`src/research/posture_candidate_v3/`](src/research/posture_candidate_v3/), including data selection, dataset preparation, training, comparison of approaches, and evaluation.

## 7. Datasets and Models

The [DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md) document describes the datasets and models used during system development.

- [`datasets/posture_v4/`](datasets/posture_v4/): published posture data and related documentation.
- [`models/`](models/): AI models for research and deployment.
- [`configs/`](configs/): dataset and model configurations and related documentation.
- [`src/research/`](src/research/): data processing, training, and evaluation scripts.

Some original datasets, private information, and deployment-specific resources are not included in the public repository.

## 8. Testing and Experimental Results

The system was tested at both functional and integration levels, including infant detection, posture recognition, face covering detection, cry detection, low-light data acquisition, alert delivery, audio control, and event logging.

Depending on the task, model evaluation metrics include accuracy, precision, recall, F1 score, confusion matrix, and inference time.

### 8.1. System Testing

| Document | Description |
| --- | --- |
| [Test matrix](results/system_tests/FINAL_SYSTEM_TEST_MATRIX.csv) | Functional test cases. |
| [Test report](results/system_tests/FINAL_SYSTEM_TEST_REPORT.json) | System test results. |
| [Deployment manifest](results/system_tests/FINAL_DEPLOYMENT_MANIFEST.json) | Recorded deployment components and resources. |
| [Vision processing tests](results/vision/) | Test results for vision recognition, face covering, and head region processing. |

### 8.2. Model Research and Evaluation

| Description | Result file |
| --- | --- |
| Comparison of BODY8 and ALL17 posture features | [summary.json](results/research/posture_candidate_v2/results/step245e_compare_body8_all17/summary.json) |
| Evaluation of the complete posture pipeline | [STEP250B_RESULT.json](results/research/posture_candidate_v3/evidence/step250b_full_pipeline/STEP250B_RESULT.json) |
| V3.1 posture model evaluation | [STEP250C_RESULT.json](results/research/posture_candidate_v3/evidence/step250c_candidate_v3_1/STEP250C_RESULT.json) |
| Vision software testing on Raspberry Pi | [STEP257D_RESULT.json](results/research/real_baby_unified_v31/evidence/step257d/STEP257D_RESULT.json) |
| Cry detection evaluation | [step42_unseen_live_eval_v1.csv](results/research/yamnet_cry_pipeline_v2/pi_results/unseen_live_eval_v1/step42_unseen_live_eval_v1.csv) |
| All published research results | [results/research/](results/research/) |

Files in `results/research/` retain their original branch and research stage names to preserve provenance. **Intermediate experimental results do not represent the final performance of the system**, as datasets, models, and evaluation conditions may differ.

### 8.3. Continuous Operation and Process Management Testing

For Real Baby R46I, a mechanism for removing the per-session limit on the total number of alert routes was implemented and tested.

The integration test uses `LifecycleCoordinator`, a temporary SQLite database, and a mock alert transport. It does not require access to the camera or microphone and does not send real notifications.

Results:

| Test case | Result |
| --- | --- |
| Initialize the coordinator in unlimited-event mode | PASS |
| Accept 15 consecutive events | PASS |
| Events 11–15 are not blocked by the total event limit | PASS |
| Check duplicate `event_id` prevention | PASS |
| SQLite records all 15 alert routes | PASS |
| Mock transport handles 15 Telegram sends | PASS |
| ACK prevents fallback SMS during the test | PASS |
| Integration testing through `systemd-run` | PASS |
| Propagate child process exit codes to the launcher | PASS |
| Simulated SIGINT forwarding and graceful shutdown | PASS |
| systemd sends SIGINT when stopping the test service | PASS |
| Validate systemd unit file syntax | PASS |

The integration test completes with the following status:

```text
R46I_UNLIMITED_INTEGRATION_PASS
```

This test confirms that the coordinator no longer blocks test events after the previous limit of 10 events, while ACK handling and duplicate prevention remain functional within the scope of the test.

These results **do not establish that the system can operate continuously without interruption for multiple days**, nor do they establish that recovery and real alert delivery after a restart have been fully tested.

The integration test source code is available at:

[`src/step260r46i_candidate/selftest_r46i_unlimited_integration.py`](src/step260r46i_candidate/selftest_r46i_unlimited_integration.py).

## 9. Installation and Startup

### 9.1. Software Requirements

- Raspberry Pi OS and Python 3.
- OpenCV, NumPy, ONNX Runtime, TensorFlow Lite Runtime.
- ALSA, PySerial, and SQLite.
- Models, peripherals, and configurations appropriate for the deployment version.
- systemd for monitoring service management when automatic startup is deployed.

The repository contains both research and deployment components. Not all components can be run immediately on a new device simply by cloning the repository. The appropriate Python environment, model paths, module dependencies, and device configurations must be prepared.

### 9.2. Device Verification

```bash
lsusb
arecord -l
aplay -l
ls /dev/ttyUSB*
```

Required configuration includes model paths, camera and audio devices, Telegram settings, the SMS recipient phone number, and the SIM7600CE serial port. Do not publish Telegram access tokens or personal information in the source code.

### 9.3. Manual Startup

On a fully configured Raspberry Pi, the Real Baby integrated application is located at:

`/home/pi4/step260r46i_candidate/run_live.py`

Launch the application in continuous monitoring mode:

```bash
cd /home/pi4/step260r46i_candidate

python3 -u run_live.py \
  --real \
  --speaker-real \
  --volume-checked \
  --seconds 0 \
  --max-events 0
```

The `--real` flag enables real alert channels, while `--speaker-real --volume-checked` indicates that the operator has verified the speaker volume before use.

**Note:** This command is intended only for a fully configured and verified device. The application may send real alerts when running. Do not simultaneously run another application that uses the same camera, microphone, or alert devices.

### 9.4. Automatic Startup with systemd

The system provides a systemd configuration file to support automatic startup of the monitoring application after Raspberry Pi OS has booted.

Service configuration:

[`deployment/systemd/baby-real-r46i.service`](deployment/systemd/baby-real-r46i.service)

Deployment guide:

[`deployment/systemd/README.md`](deployment/systemd/README.md)

Main configuration:

| Property | Value |
| --- | --- |
| Application launcher | `run_live.py` |
| Time limit | `--seconds 0` |
| Total event limit | `--max-events 0` |
| Restart policy | `Restart=on-failure` |
| Restart delay | `RestartSec=30s` |
| Startup rate-limit interval | `StartLimitIntervalSec=600s` |
| Maximum startup attempts within the interval | `StartLimitBurst=3` |
| Stop signal | `SIGINT` |
| Stop timeout | `TimeoutStopSec=90s` |

After deploying the correct source code and dependency environment on the Raspberry Pi, the operator can install the service file in `/etc/systemd/system/`, reload the configuration, and enable the service according to the instructions in `deployment/systemd/README.md`.

The service file uses absolute paths specific to the project's Raspberry Pi configuration. When deploying to another device, the paths and runtime environment must be adjusted accordingly.

**Test status:** The systemd configuration and process management mechanisms have passed offline tests. In the current deployment configuration, the Real Baby service has not been enabled, and automatic startup after power-on has not yet been verified.

### 9.5. Offline Testing

Integration test for unlimited-event operation:

```bash
PYTHONPATH=/usr/lib/python3/dist-packages \
/home/pi4/baby_monitor_venvs/vision/bin/python \
-u /home/pi4/step260r46i_candidate/selftest_r46i_unlimited_integration.py
```

The test uses test events, a test database, and a mock transport. It does not access the camera or microphone or send real Telegram or SMS notifications.

## 10. Achievements and Limitations

### 10.1. Achievements

- Completed a monitoring system prototype on Raspberry Pi 4.
- Integrated image and audio acquisition with peripheral devices.
- Deployed AI models directly on an embedded device.
- Developed infant detection, posture analysis, and face covering detection mechanisms.
- Implemented cry detection and temporal confirmation.
- Integrated Telegram alerts, alert acknowledgment, and fallback SMS.
- Integrated white noise playback and SQLite event logging.
- Added unlimited-event operation per session to the Real Baby R46I coordinator.
- Completed integration testing with 15 events using SQLite and a mock alert transport.
- Developed a systemd configuration to support automatic startup and restart on application failure.
- Completed offline tests for exit code propagation, SIGINT forwarding, and graceful shutdown.
- Conducted individual and integration tests on the physical system, supplemented by offline software tests.

### 10.2. Limitations

- Recognition performance depends on camera angle, lighting, and the degree of occlusion.
- The dataset does not cover every situation that may occur in real-world environments.
- The Raspberry Pi 4 has limited computational resources.
- Cry detection performance depends on background noise and microphone placement.
- Alert delivery is affected by network connectivity and communication module status.
- Unlimited-event operation has only been verified through offline integration testing; further evaluation is required with the complete system operating over extended periods.
- Automatic startup after power-on and recovery from real hardware failures have not yet been verified for the Real Baby service.
- Log storage management and the continuity of alert states across process restarts require further evaluation.

## 11. Future Work

- Expand training and testing datasets.
- Improve AI model accuracy and robustness.
- Optimize processing speed and resource usage on the Raspberry Pi.
- Explore model quantization to reduce inference costs.
- Improve automatic fault detection and recovery when the camera, microphone, or services encounter errors.
- Continue testing automatic startup, failure recovery, and alert coordination under real-world operating conditions.
- Introduce storage management mechanisms for logs, databases, and event snapshots during long-term monitoring.
- Improve hardware arrangement, monitoring interface, and event history retrieval.
- Extend evaluation across more monitoring conditions and longer operating periods.

## 12. References

- [Raspberry Pi Documentation](https://www.raspberrypi.com/documentation/)
- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [OpenMMLab MMPose](https://github.com/open-mmlab/mmpose)
- [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
- [YAMNet](https://www.tensorflow.org/hub/tutorials/yamnet)
- [ONNX Runtime](https://onnxruntime.ai/)
- [TensorFlow Lite](https://www.tensorflow.org/lite)
- [OpenCV](https://docs.opencv.org/)
- [Telegram Bot API](https://core.telegram.org/bots/api)
- [SQLite](https://www.sqlite.org/docs.html)

## Contact & Support

**Trieu Ha Giang** - Embedded Systems Engineering Student

```text
Thank you for visiting this repository.
If you have any questions or feedback about the system design or embedded software, feel free to reach out directly.
```

**My contact:**

[![Email](https://img.shields.io/badge/Email-trieuhagiang1312%40gmail.com-EA4335?style=flat&logo=gmail&logoColor=white)](mailto:trieuhagiang1312@gmail.com)
[![GitHub](https://img.shields.io/badge/GitHub-TrieuHzang-181717?style=flat&logo=github&logoColor=white)](https://github.com/TrieuHzang)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-haazangg-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/haazangg/)

> **Note:** This system is a research prototype developed as part of a graduation thesis. It is not a certified medical device and is not intended to replace direct caregiver supervision. Some datasets, deployment resources, and private configurations are not publicly available in this repository.
