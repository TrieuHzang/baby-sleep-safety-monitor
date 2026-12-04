import sys
import re
import time
import signal

signal.signal(signal.SIGINT, signal.SIG_IGN)

last_status = None
last_time = 0
cadence_ok = False

def get(line, key, default="-"):
    m = re.search(
        r"\b" + re.escape(key) + r"=([^\s|]+)",
        line
    )
    return m.group(1) if m else default

for raw in sys.stdin:
    line = raw.strip()

    if line.startswith("STATUS | BABY="):
        baby = get(line, "BABY", "UNKNOWN")
        posture = get(line, "POSTURE_AI", "UNKNOWN")
        face = get(line, "FACE_RAW", "UNKNOWN")
        cry = get(line, "CRY_RUNTIME", "UNKNOWN")
        final = get(line, "FINAL")
        alert = get(line, "ALERT")

        status = (
            f"BABY={baby} | "
            f"POSTURE={posture} | "
            f"FACE_RAW={face} | "
            f"CRY={cry} | "
            f"FINAL={final} | "
            f"ALERT={alert}"
        )

        now = time.monotonic()

        if status != last_status or now - last_time >= 10:
            print("STATUS | " + status, flush=True)
            last_status = status
            last_time = now

    elif line.startswith("R46L_CADENCE |"):
        ok = get(line, "OK") == "1"
        if ok and not cadence_ok:
            print(
                "CADENCE | OK | HZ=" + get(line, "HZ"),
                flush=True
            )
        cadence_ok = ok

    elif line.startswith("EVENT |"):
        if not any(x in line for x in (
            "PREFLIGHT",
            "TRANSPORT MODE:",
            "SPEAKER MODE:",
            "DRY_RUN ONLY",
            "LISTENER: READY"
        )):
            print(line, flush=True)

    elif line.startswith((
        "DONE ", "JOURNAL ", "CONTROL ",
        "TRANSPORT_ATTEMPTS", "ERROR", "Traceback"
    )):
        print(line, flush=True)
