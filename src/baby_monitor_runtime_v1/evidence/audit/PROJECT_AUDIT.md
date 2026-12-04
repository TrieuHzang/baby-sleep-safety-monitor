# PROJECT AUDIT — DATN_PI_SNAPSHOT_20261004

Audit date: 2026-10-04 (Asia/Bangkok). This file reports the strongest evidence actually present in the snapshot. `PASS` never means medical-grade validation.

## Executive result

The snapshot is well isolated and reproducible. The system core (baby detection, audio file inference, temporal/event logic, SQLite, alert cooldown and a finite soothing workflow) is implementable and controlled-testable. Two visual safety branches are not eligible for unrestricted real-infant alerts:

- Posture candidate V1 passed scoped development CV but **failed the one-time independent TEST2** (raw BA 0.7342; temporal BA 0.7136; worst video 0.0 temporal). TEST2 is permanently consumed and was not used for tuning.
- Face V2 plus dynamic head ROI passes controlled-doll checks, but no credible real-infant covered-face evaluation exists. Its status remains `CONTROLLED_ONLY`.

The deployable package therefore logs posture/face outputs but disables their Telegram alerts by default. Cry alerts remain enabled, with an explicit controlled-evidence claim. This is the safest honest final configuration.

## Sources of truth

- Posture freeze: `extracted/real_baby_fix_v1/results/step242c_posture_candidate_v1/`
- Posture independent result: `extracted/real_baby_fix_v1/results/step242d_independent_posture_test2/`
- TEST2 consume/result locks: `extracted/real_baby_fix_v1/locks/STEP242D_*.json`
- Face model/locks: `extracted/baby_monitor_v2_2_candidate/models/face_coverage_classifier_v2.onnx` and `locks/face_v2_*`
- Dynamic ROI audit: `extracted/real_baby_fix_v1/results/step244a_face_dynamic_roi_audit/`
- Cry pipeline/evidence: `extracted/yamnet_cry_pipeline_v2/`
- Final best-effort runtime/package: `FINAL_DEPLOYMENT_PACKAGE_V1/`

## Evidence boundaries

| Evidence tier | What it supports |
|---|---|
| Development grouped CV | Model selection only; not independent generalization |
| Fresh TEST2 | One-time real-infant posture evaluation; now consumed and rejected |
| Controlled doll | Functional baby/face/posture demo only |
| Recorded audio / live microphone clips | Controlled cry inference; not clinical robustness |
| Logic validation | State, event, DB, cooldown, soothing and restart behavior; not sensor accuracy |

## Component status

| Component | Status | Evidence and decision |
|---|---|---|
| Baby Detector V4 | FROZEN | SHA256 `8d0437…187dd`; TEST2 detection rate 1.0 on all videos |
| RTMPose-M body17 | FROZEN | SHA256 `5c0a4b…683e3`; interfaces pass, but representation contributes to posture domain gap |
| Official Classifier_kpts | FROZEN | SHA256 `91420b…a048`; `baby_prone_02` mapped entirely to STANDING |
| STEP242C calibrator | REJECT | Development BA 0.9587 after semantic scope exclusion; independent raw BA 0.7342 |
| Posture temporal 3/3 | FROZEN_POLICY | Correct transition behavior, but cannot repair upstream class mismatch |
| Dynamic head ROI | CONTROLLED_ONLY | Landmark first, shoulder/hip-axis fallback, two-frame hold; controlled crop audit passed |
| Face V2 ONNX | CONTROLLED_ONLY | SHA256 `5965e7…9f08a`; doll evidence only, no real-infant covered-face claim |
| YAMNet + cry classifier | PASS_CONTROLLED | Frozen 16 kHz/5 s/1 s/mean/0.53/2-of-3; 20/20 unseen stored clips, live acoustic coverage still limited |
| SQLite events | PASS_CONTROLLED | Transition-level schema, start/clear/duration/model metadata and restart recovery tested |
| Telegram | PASS_FUNCTIONAL | Prior send evidence exists; newest V2.2 real test was blocked by DNS, so network availability remains external |
| Soothing | PARTIAL | White-noise stage and finite state machine complete; mother-voice asset is absent |
| SIM7600 | OPEN_OPTIONAL | Not allowed to block the core build |
| Unified final runtime | HARDWARE_PENDING | Source complete and controlled logic 10/10; Pi camera/mic/speaker run still required |

## Posture methodology and result

`old_prone_tummy` was excluded from Development V2 only after visual audit showed awake, active tummy-time with raised head. This is a semantic task-scope exclusion, not a performance-based deletion. Exact sklearn 1.9.0 was required to reproduce the grouped split.

Development V2 (11 sessions, 311 samples): BA 0.9587, SAFE recall 0.9348, PRONE recall 0.9827, worst session 0.8182.

One-time TEST2 (141 hard samples): raw BA 0.7342, SAFE recall 0.8382, PRONE recall 0.6301; temporal BA 0.7136, SAFE recall 0.8382, PRONE recall 0.5890. The transition video had no SAFE-segment false confirmation and zero-second latency at the declared 13 s PRONE boundary. Failure is localized but severe: `baby_prone_02` is almost entirely classified as SAFE because the official four-class model emits STANDING.

## Face conclusion

Fixed right-side head cropping is deprecated. The package uses pose-based dynamic localization. Frozen Face V2 correctly classified all 20 saved controlled crops across landmark and shoulder variants. Visual inspection confirms these are doll captures, including artificial paper/tissue occlusion. Without a safe, credible real-infant covered-face dataset, the only defensible claim is controlled functional detection.

## Audio, events and soothing

The frozen audio rule is 16 kHz mono, 5 s window, 1 s step, mean aggregation, threshold 0.53, and 2 positives in 3 windows. Stored unseen-clip evidence is 20/20. A separate loudspeaker-to-microphone cry playback was missed (`p_cry=0.3279`), so room/acoustic generalization is a limitation.

The final core creates an event only on START/CLEAR transitions, stores duration and model metadata, suppresses duplicate alerts within 45 s, and restores open events after restart. Soothing is bounded: white noise → flush contaminated 5 s audio → listen → optional mother voice → flush/listen → escalate. It cannot loop forever.

## Final release decision

`FINAL_DEPLOYMENT_PACKAGE_V1` is a reproducible engineering package, not a fully validated safety product. Its default alert policy is deliberately:

- CRY: enabled;
- PRONE: disabled (`ONE_TIME_FRESH_TEST2_REJECT`);
- FACE_COVERED: disabled (`NO_REAL_INFANT_COVERED_FACE_EVALUATION`).

Enabling either visual alert requires new development evidence and a newly protected independent test, not a TEST2 rerun.
