import sys
import time
from pathlib import Path

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
import numpy as np
from picamera2 import Picamera2


OUT = Path("/home/pi4/camera_final_live")
OUT.mkdir(parents=True, exist_ok=True)

TUNING_DIR = "/usr/share/libcamera/ipa/rpi/vc4"
TUNING_NAME = "imx219_noir.json"

WIDTH = 1280
HEIGHT = 960
NUM_FRAMES = 30


def metrics(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    sharpness = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )
    dark_pct = float(np.mean(gray < 20) * 100.0)
    bright_pct = float(np.mean(gray > 235) * 100.0)

    return (
        brightness,
        contrast,
        sharpness,
        dark_pct,
        bright_pct,
    )


print("=" * 76)
print("FINAL LIVE CAMERA FULL-FOV PRECHECK")
print("=" * 76)

tuning = Picamera2.load_tuning_file(
    TUNING_NAME,
    dir=TUNING_DIR,
)

picam2 = Picamera2(tuning=tuning)

config = picam2.create_video_configuration(
    main={
        "size": (WIDTH, HEIGHT),
        "format": "RGB888",
    },
    sensor={
        "output_size": (1640, 1232),
        "bit_depth": 10,
    },
    buffer_count=3,
    queue=False,
)

picam2.configure(config)

print()
print("===== CAMERA CONFIG =====")
print(picam2.camera_configuration())

picam2.start()

print()
print("Warm-up 5 seconds...")
time.sleep(5.0)

timestamps = []
values = []

try:
    for index in range(NUM_FRAMES):

        request = picam2.capture_request(
            flush=True
        )

        try:
            metadata = request.get_metadata()
            frame = request.make_array("main")
        finally:
            request.release()

        sensor_ts = int(
            metadata.get(
                "SensorTimestamp",
                -1
            )
        )

        exposure = metadata.get(
            "ExposureTime"
        )
        gain = metadata.get(
            "AnalogueGain"
        )

        timestamps.append(sensor_ts)

        result = metrics(frame)
        values.append(result)

        brightness, contrast, sharpness, \
            dark_pct, bright_pct = result

        print(
            f"frame={index + 1:02d} "
            f"shape={frame.shape} "
            f"ts={sensor_ts} "
            f"exp={exposure} "
            f"gain={gain} "
            f"brightness={brightness:.2f} "
            f"contrast={contrast:.2f} "
            f"sharpness={sharpness:.2f} "
            f"dark={dark_pct:.2f}% "
            f"bright={bright_pct:.2f}%"
        )

        if index in (0, 14, 29):

            bgr = cv2.cvtColor(
                frame,
                cv2.COLOR_RGB2BGR
            )

            path = (
                OUT /
                f"fullfov_frame_{index + 1:02d}.jpg"
            )

            ok = cv2.imwrite(
                str(path),
                bgr
            )

            print(
                f"SAVED: {path} | {ok}"
            )

finally:
    picam2.stop()
    picam2.close()


valid_ts = [
    ts for ts in timestamps
    if ts >= 0
]

monotonic = (
    len(valid_ts) == NUM_FRAMES
    and all(
        b > a
        for a, b in zip(
            valid_ts,
            valid_ts[1:]
        )
    )
)

arr = np.array(values)

print()
print("=" * 76)
print("SUMMARY")
print("=" * 76)

print("Frames             :", len(values))
print("Valid timestamps   :", len(valid_ts))
print("Timestamp monotonic:", monotonic)

print(
    f"Mean brightness    : {arr[:,0].mean():.2f}"
)
print(
    f"Mean contrast      : {arr[:,1].mean():.2f}"
)
print(
    f"Mean sharpness     : {arr[:,2].mean():.2f}"
)
print(
    f"Mean dark pct      : {arr[:,3].mean():.2f}%"
)
print(
    f"Mean bright pct    : {arr[:,4].mean():.2f}%"
)

print()

if monotonic:
    print("FRESH FRAME CHECK: PASS")
else:
    print("FRESH FRAME CHECK: FAIL")
