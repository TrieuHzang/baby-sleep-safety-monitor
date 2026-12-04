#!/usr/bin/env python3
import re
import signal
import sys
import threading
import time

# Cho phep runtime xu ly Ctrl+C de dung an toan.
signal.signal(signal.SIGINT, signal.SIG_IGN)

state_lock = threading.Lock()
print_lock = threading.Lock()
stop = threading.Event()

state = {
    "PRESENCE": "WAITING",
    "POSTURE": "UNKNOWN",
    "FACE": "UNKNOWN",
    "CRY": "UNKNOWN",
    "FINAL": "-",
    "ALERT": "NOT_EVALUATED",
}

last_status_at = 0.0


def emit(message):
    with print_lock:
        print(message, flush=True)


def field(line, name, default="UNKNOWN"):
    pattern = (
        r"(?:^|[\s|])" + re.escape(name) + r"=([^\s|]+)"
    )
    match = re.search(pattern, line)
    return match.group(1) if match else default


def update_status(line):
    global last_status_at

    baby = field(line, "BABY")

    presence = {
        "WAITING_FRAME": "WAITING",
        "NO_BABY": "ABSENT",
        "UNCONFIRMED": "UNCONFIRMED",
        "CONFIRMED_BABY": "PRESENT",
    }.get(baby, "UNKNOWN")

    posture = field(line, "POSTURE_AI")
    final = field(line, "FINAL", "-")
    alert = field(line, "ALERT")
    face_confirmed = field(line, "FACE_RUNTIME")
    face_raw = field(line, "FACE_RAW")
    cry = field(line, "CRY_RUNTIME")

    if presence != "PRESENT":
        posture = "UNKNOWN"
        face = "UNKNOWN"
        cry = "UNKNOWN"

    elif face_confirmed in ("CLEAR", "COVERED"):
        face = face_confirmed

    elif face_raw in ("CLEAR", "COVERED"):
        face = face_raw + "(AI)"

    else:
        face = "UNKNOWN"

    with state_lock:
        state.update(
            PRESENCE=presence,
            POSTURE=posture,
            FACE=face,
            CRY=cry,
            FINAL=final,
            ALERT=alert
        )
        last_status_at = time.monotonic()


# Luong doc lap: in moi 1 giay
def heartbeat():
    next_print = time.monotonic() + 1.0

    while not stop.wait(
        max(0.0, next_print - time.monotonic())
    ):
        with state_lock:
            current = dict(state)

            age = (
                time.monotonic() - last_status_at
                if last_status_at else None
            )

        message = "LIVE | " + " | ".join(
            f"{key}={value}"
            for key, value in current.items()
        )

        # Khong coi trang thai qua cu la du lieu moi
        if age is not None and age > 4.0:
            message += " | DATA=STALE"

        emit(message)

        next_print += 1.0
        if next_print < time.monotonic():
            next_print = time.monotonic() + 1.0


thread = threading.Thread(
    target=heartbeat,
    daemon=True
)
thread.start()

try:
    for raw in sys.stdin:
        line = raw.strip()

        if line.startswith("STATUS | BABY="):
            update_status(line)

        elif line.startswith("EVENT |"):
            if not any(x in line for x in (
                "DRY_RUN ONLY",
                "PREFLIGHT",
                "TRANSPORT MODE:",
                "SPEAKER MODE:",
                "LISTENER: READY",
            )):
                emit(line)

        elif re.match(
            r"^(ALERT|TELEGRAM|SMS|ACK|SPEAKER|ESCALATION)\s*\|",
            line
        ):
            emit(line)

        elif line.startswith("DONE ") and "|" in line:
            emit(
                "DONE | " +
                line.split("|", 1)[1].strip()
            )

        elif line.startswith("JOURNAL ") and "|" in line:
            emit(
                "SQLITE | " +
                line.split("|", 1)[1].strip()
            )

        elif line.startswith("CONTROL |"):
            code = field(line, "CHILD_EXIT", "-")
            if code not in ("0", "-"):
                emit("ERROR | " + line)

        elif (
            "Traceback (most recent call last)" in line
            or re.search(
                r"\b(?:RuntimeError|ImportError|AssertionError|OSError|FATAL)\b",
                line
            )
        ):
            emit("ERROR | " + line[:240])

finally:
    stop.set()
    thread.join(timeout=2.0)
