# Report evidence summary

Use four distinct labels throughout the thesis: **development**, **independent test**, **controlled demo**, and **logic validation**.

The final architecture shares a single baby detector and RTMPose result per camera cycle. The posture branch applies the official four-class infant-posture model and a frozen posterior calibrator. The face branch maps pose landmarks into an expanded baby ROI, chooses a dynamic head crop, and applies Face V2. Audio runs separately to preserve the frozen LiteRT environment. Confirmed state transitions drive SQLite, cooldown-aware Telegram and bounded soothing.

The strongest positive posture result is a conditional development result after excluding an awake tummy-time session outside the sleep-monitoring task. The independent result is negative and must be reported prominently. The technical contribution is therefore also methodological: frozen protocol, hashes, one-time consumption, honest rejection and root-cause localization.

Face results support a controlled-doll demonstration only. Describe dynamic localization as an integration improvement, not evidence of real-infant accuracy.

Cry results support functional controlled operation. Include both the 20/20 stored-clip result and the failed room playback to avoid overstating robustness.

The event/alert/soothing contribution is software-engineering evidence: transition-based events, persistence, restart recovery, cooldown, credential isolation and speaker-contamination handling. The 10/10 matrix is not an AI accuracy metric.

Recommended result wording:

> The posture pipeline achieved BA 0.9587 on a scoped development subset, but its one-time independent TEST2 BA was 0.7342 (temporal BA 0.7136), so it was not promoted for autonomous alerting. Dynamic face localization and Face V2 passed controlled-doll checks, while real-infant covered-face validation remains future work. The audio and event pipeline completed controlled functional validation.
