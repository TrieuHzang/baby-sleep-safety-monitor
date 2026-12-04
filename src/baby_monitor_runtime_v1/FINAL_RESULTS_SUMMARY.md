# Final results summary

## Posture

- Scoped development V2: BA 0.9587; SAFE recall 0.9348; PRONE recall 0.9827; worst session 0.8182.
- One-time independent TEST2: raw BA 0.7342; temporal BA 0.7136; worst temporal video 0.0.
- Decision: REJECT for autonomous alerts; TEST2 consumed; no retuning.

## Face coverage

- Frozen Face V2 SHA256: `5965e7a95eb9c966a183684bcf7da162550971d62ced82490dae767d44b9f08a`.
- Dynamic/fallback controlled crop replay: 20/20 correct.
- Decision: CONTROLLED_ONLY; real-infant alert disabled.

## Cry

- Frozen policy: 16 kHz mono, 5 s/1 s, mean, threshold 0.53, 2-of-3 confirmation, 45 s alert cooldown.
- Stored unseen live clips: 20/20 correct.
- Acoustic playback subcheck: cry false negative at p=0.3279.
- Decision: PASS_CONTROLLED with environment limitation.

## Integrated logic

- 10/10 controlled scenarios passed: normal, each risk, multi-risk, finite soothing, cooldown suppression, clear, transient, restart recovery.
- SQLite stores transitions and duration, not frames.
- Credentials are environment-only.
- Physical final-runtime Pi validation remains pending.
