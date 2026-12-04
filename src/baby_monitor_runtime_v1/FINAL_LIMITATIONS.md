# Final limitations

1. Posture Candidate V1 failed independent TEST2, especially `baby_prone_02`; visual posture alerts are disabled.
2. TEST2 is consumed. It cannot be rerun or used for tuning. A replacement posture candidate needs a new protected independent set.
3. Face V2 and dynamic ROI have controlled-doll evidence only. No real-infant covered-face performance claim is supported.
4. The cry set is small. Stored clips passed, but a loudspeaker-to-microphone cry playback was missed, so bedroom acoustics require validation.
5. The final unified runtime was not executed on the physical Pi in this workspace. Camera, microphone, speaker, network and sustained-load testing remain hardware actions.
6. Historical Pi V2.2 replay averaged roughly 820 ms/frame for a different visual combination; it is context, not the final runtime benchmark.
7. Telegram depends on credentials and Internet/DNS availability. A recent rerun failed at DNS even though prior send evidence exists.
8. No mother-voice asset is present. The finite flow escalates after white noise if crying persists.
9. SIM7600 SMS is not integrated and is optional.
10. The project is an engineering prototype, not a substitute for caregiver supervision or certified medical monitoring.
