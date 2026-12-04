# Defense key results

## One-minute summary

The project implements a Raspberry Pi infant-monitoring prototype combining camera and microphone signals. It detects a baby, estimates pose, localizes the head dynamically, classifies controlled face coverage, detects crying, stores state transitions, suppresses repeated alerts and runs a finite soothing sequence.

The key scientific result is honest: posture looked strong in scoped grouped development CV (BA 0.9587) but failed the one-time independent test (BA 0.7342). The system therefore does not enable posture alerts by default. This demonstrates correct evaluation discipline rather than metric chasing.

## Likely questions

**Why exclude `old_prone_tummy`?**  Visual audit showed an awake, active tummy-time session with raised head, outside the declared sleep-posture target. The exclusion is documented and not based on model error.

**Why not tune after TEST2 failed?**  That would leak the independent test. TEST2 is locked as consumed. Improvement requires development-only work and a new fresh test.

**What caused the failure?**  Baby detection and pose validity were both 1.0. In the worst prone video, the official classifier called every sampled frame STANDING, showing an upstream pose-geometry/domain mismatch.

**Is face coverage validated on real infants?**  No. The classifier and dynamic ROI pass controlled doll tests only. The report states this explicitly.

**Why separate audio and vision environments?**  Their frozen LiteRT/ONNX/PyTorch stacks require different NumPy versions. Separate processes avoid dependency conflict and isolate faults.

**How do you prevent one event per frame?**  Only confirmed START and CLEAR transitions create DB updates. Active event IDs survive restart.

**How is speaker feedback handled?**  Cry decisions are suppressed during playback, the audio worker is restarted afterward, and a full five-second window is flushed before listening.

**Is this a medical device?**  No. It is a limited-domain engineering prototype and does not replace supervision.

## Demonstration order

1. Show artifact hashes and the default alert policy.
2. Run the 10-scenario controlled logic test.
3. Demonstrate dynamic ROI on clear/covered doll captures.
4. Demonstrate a cry event, one DB START, one alert candidate and white-noise playback.
5. Show event clear, cooldown suppression and DB rows.
6. Close with the independent posture rejection and limitations slide.
