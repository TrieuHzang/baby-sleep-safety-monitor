import sys
import time
from pathlib import Path

sys.path.append("/usr/lib/python3/dist-packages")

import cv2
from picamera2 import Picamera2

OUT = Path("/home/pi4/camera_final_live")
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

direct_path = OUT / "color_direct_bgr.jpg"
swapped_path = OUT / "color_swapped.jpg"

# RGB888 của Picamera2 nằm trong memory dạng [B,G,R],
# vì vậy ghi trực tiếp bằng OpenCV phải có màu đúng.
ok1 = cv2.imwrite(
    str(direct_path),
    frame,
)

swapped = cv2.cvtColor(
    frame,
    cv2.COLOR_RGB2BGR,
)

ok2 = cv2.imwrite(
    str(swapped_path),
    swapped,
)

print("Frame shape :", frame.shape)
print(
    "SensorTimestamp:",
    metadata.get("SensorTimestamp")
)
print("Direct write :", direct_path, ok1)
print("Swapped write:", swapped_path, ok2)

print()
print("COLOR ORDER TEST: COMPLETE")
