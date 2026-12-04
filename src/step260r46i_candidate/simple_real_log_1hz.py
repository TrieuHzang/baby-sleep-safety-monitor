import re
import signal
import sys
import threading
import time

signal.signal(signal.SIGINT, signal.SIG_IGN)

lock = threading.Lock()
stop = threading.Event()

s = {
    "posture": "UNKNOWN",
    "face": "UNKNOWN",
    "cry": "UNKNOWN",
    "alert": "NO",
    "white_noise": "OFF",
    "baby": False,
    "last_update": 0.0,
    "last_cry_yes": 0.0,
    "last_alert": 0.0,
    "real_alerts": False,
    "real_speaker": False,
}


def get(line, key, default=""):
    pattern = r"(?:^|[\s|])" + re.escape(key) + r"=([^\s|]+)"
    m = re.search(pattern, line)
    return m.group(1).upper() if m else default


def update(line):
    now = time.monotonic()

    with lock:
        if line.startswith("R46L | ALERTS="):
            s["real_alerts"] = get(line, "ALERTS") == "REAL"
            s["real_speaker"] = get(line, "SPEAKER") == "REAL"
            return

        if line.startswith("STATUS | BABY="):
            baby = get(line, "BABY") == "CONFIRMED_BABY"
            s["baby"] = baby
            s["last_update"] = now

            if not baby:
                s["posture"] = "UNKNOWN"
                s["face"] = "UNKNOWN"
                s["cry"] = "UNKNOWN"
                return

            posture = get(line, "POSTURE_AI")
            s["posture"] = (
                posture if posture in ("SAFE", "PRONE")
                else "UNKNOWN"
            )

            face = get(line, "FACE_RUNTIME")
            if face not in ("CLEAR", "COVERED"):
                face = get(line, "FACE_RAW")

            s["face"] = (
                face if face in ("CLEAR", "COVERED")
                else "UNKNOWN"
            )

            cry = get(line, "CRY_RUNTIME")

            if cry in ("YES", "CRY", "CRY_CONFIRMED", "CONFIRMED"):
                s["cry"] = "YES"
                s["last_cry_yes"] = now

            elif now - s["last_cry_yes"] < 8:
                s["cry"] = "YES"

            elif cry in ("NO", "NO_CRY", "SILENCE"):
                s["cry"] = "NO"

            else:
                s["cry"] = "UNKNOWN"

            return

        if line.startswith("MODEL |") and s["baby"]:
            posture = get(line, "POSTURE")
            face = get(line, "FACE_RAW")

            if posture in ("SAFE", "PRONE"):
                s["posture"] = posture

            if face in ("CLEAR", "COVERED"):
                s["face"] = face

            return

        event = line
        if event.startswith("EVENT |"):
            event = event.split("|", 1)[1].strip()

        upper = event.upper()

        if (
            s["baby"]
            and (
                (
                    re.match(r"^CRY\s*\|", upper)
                    and re.search(
                        r"\b(CONFIRMED|CRY_CONFIRMED|DETECTED|YES)\b",
                        upper
                    )
                    and "NOT_CONFIRMED" not in upper
                )
                or (
                    re.match(r"^ALERT\s*\|", upper)
                    and "CRY" in upper
                    and "CREATED" in upper
                )
            )
        ):
            s["cry"] = "YES"
            s["last_cry_yes"] = now

        if (
            s["real_alerts"]
            and "DRY_RUN" not in upper
            and "PREFLIGHT" not in upper
        ):
            if (
                re.match(r"^TELEGRAM\s*\|", upper)
                and re.search(
                    r"\b(API_ACCEPTED|SENT|SEND_ATTEMPT|SUBMITTED)\b",
                    upper
                )
            ):
                s["alert"] = "TELEGRAM"
                s["last_alert"] = now

            elif (
                re.match(r"^(SMS|SMS1|SMS2)\s*\|", upper)
                and re.search(
                    r"\b(SEND|SENDING|ATTEMPT|SUBMISSION_UNCERTAIN"
                    r"|SUBMITTED|CMGS|MODEM_RESPONSE_TIMEOUT|SENT|FAILED)\b",
                    upper
                )
            ):
                second = (
                    upper.startswith("SMS2")
                    or bool(re.search(
                        r"\b(ATTEMPT|SMS_INDEX|SMS_NO)=2\b", upper
                    ))
                )

                s["alert"] = "SMS2" if second else "SMS1"
                s["last_alert"] = now

        if (
            s["real_speaker"]
            and "DRY_RUN" not in upper
            and re.match(
                r"^(SPEAKER|WHITE_NOISE|WHITENOISE|SOOTHING)\s*\|",
                upper
            )
        ):
            if re.search(
                r"\b(OFF|STOP|STOPPED|END|ENDED|PAUSED|DISABLED)\b",
                upper
            ):
                s["white_noise"] = "OFF"

            elif ("PLAYING_ONCE_" in upper or re.search(
                r"\b(ON|START|STARTED|PLAY|PLAYING|RESUMED)\b",
                upper
            )):
                s["white_noise"] = "ON"


def heartbeat():
    deadline = time.monotonic() + 1.0

    while not stop.wait(max(0, deadline - time.monotonic())):
        with lock:
            now = time.monotonic()

            stale = (
                not s["last_update"]
                or now - s["last_update"] > 4
            )

            posture = (
                s["posture"]
                if s["baby"] and not stale else "UNKNOWN"
            )
            face = (
                s["face"]
                if s["baby"] and not stale else "UNKNOWN"
            )
            cry = (
                s["cry"]
                if s["baby"] and not stale else "UNKNOWN"
            )

            alert = (
                s["alert"]
                if now - s["last_alert"] < 8 else "NO"
            )
            white_noise = s["white_noise"]

        print(
            f"POSTURE={posture} | "
            f"FACE={face} | "
            f"CRY={cry} | "
            f"ALERT={alert} | "
            f"WHITE_NOISE={white_noise}",
            flush=True
        )

        deadline += 1.0

        if deadline < time.monotonic():
            deadline = time.monotonic() + 1.0


thread = threading.Thread(target=heartbeat, daemon=True)
thread.start()

try:
    for line in sys.stdin:
        update(line.strip())
finally:
    stop.set()
    thread.join(timeout=1.5)
