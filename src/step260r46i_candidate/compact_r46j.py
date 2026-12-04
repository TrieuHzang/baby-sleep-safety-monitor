import sys
import re
import time

raw_posture = "UNKNOWN"
raw_prob = "-"
raw_face = "UNKNOWN"
raw_time = 0.0
last_line = ""
last_print = 0.0

def field(line, key):
    match = re.search(
        r"\b" + re.escape(key) + r"=([^\s|]+)",
        line
    )
    return match.group(1) if match else None

for text in sys.stdin:
    line = text.strip()

    if line.startswith("R46J_RAW |"):
        raw_posture = field(line, "POSTURE") or "UNKNOWN"
        raw_prob = field(line, "P_PRONE") or "-"
        raw_face = field(line, "FACE") or "UNKNOWN"
        raw_time = time.monotonic()
        continue

    if line.startswith("R46H |") and "BABY=" in line:
        baby = field(line, "BABY") or "UNKNOWN"
        final = field(line, "UNIFIED") or "UNKNOWN"
        router = field(line, "ALERT") or "UNKNOWN"
        cry = field(line, "CRY") or "UNKNOWN"

        fresh = time.monotonic() - raw_time < 3.0

        posture = raw_posture if fresh else "UNKNOWN"
        prob = raw_prob if fresh else "-"
        face = raw_face if fresh else "UNKNOWN"

        if baby != "CONFIRMED_BABY":
            posture = "UNKNOWN"
            prob = "-"
            face = "UNKNOWN"

        status = (
            f"STATUS | BABY={baby} "
            f"| POSTURE_RAW={posture} "
            f"| P_PRONE={prob[:8]} "
            f"| FACE_RAW={face} "
            f"| FINAL={final} "
            f"| CRY={cry} "
            f"| ALERT={router}"
        )

        now = time.monotonic()

        if status != last_line or now - last_print >= 3:
            print(status, flush=True)
            last_line = status
            last_print = now

        continue

    if line.startswith((
        "DONE ", "JOURNAL ", "STATUS   ",
        "FRAMES ", "GATE ", "TRANSPORT_ATTEMPTS",
        "R46I_SHARED_CACHE_INSTALLED"
    )):
        print(line, flush=True)
        continue

    if (
        line.startswith(("TELEGRAM ", "SMS ", "ACK ", "ALERT "))
        or "CRY_CONFIRMED" in line
        or "Traceback (most recent call last)" in line
        or "R46I_ENGINE_NOT_FOUND" in line
    ):
        print("EVENT | " + line, flush=True)
