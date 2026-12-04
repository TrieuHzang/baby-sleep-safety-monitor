import sys
import time
from pathlib import Path

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
from picamera2 import Picamera2

OUT = Path("/home/pi4/camera_final_live/baby_debug")
OUT.mkdir(parents=True, exist_ok=True)

tuning = Picamera2.load_tuning_file(
    "imx219_noir.json",
    dir="/usr/share/libcamera/ipa/rpi/vc4",
)

picam2 = Picamera2(tuning=tuning)

config = picam2.create_video_configuration(
    main={
        "size": (1280, 960),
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
picam2.start()

time.sleep(3)

request = picam2.capture_request(
    flush=True
)

try:
    frame = request.make_array("main")
    metadata = request.get_metadata()
finally:
    request.release()

picam2.stop()
picam2.close()

direct = frame

swapped = cv2.cvtColor(
    frame,
    cv2.COLOR_RGB2BGR
)

p1 = OUT / "current_direct.jpg"
p2 = OUT / "current_swapped.jpg"

cv2.imwrite(str(p1), direct)
cv2.imwrite(str(p2), swapped)

print("Shape          :", frame.shape)
print(
    "SensorTimestamp:",
    metadata.get("SensorTimestamp")
)
print("Direct         :", p1)
print("Swapped        :", p2)
