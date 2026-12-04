import sys
import cv2
import numpy as np

sys.path.insert(
    0, "/home/pi4/real_baby_unified_v31/runtime"
)
import vision_engine_v31_face_v2 as m

path = "/home/pi4/bo_probe_v4/in_roi180.jpg"
frame = cv2.imread(path)
assert frame is not None, "IMAGE_NOT_FOUND"

engine = m.UnifiedRealInfantVisionV31()
source = engine.posture.source

p_box, p_conf = source.detect_baby(
    engine.detector, frame
)

f_baby, f_conf, f_box = engine.face._detect(
    frame
)

print("POSTURE_CONF:", p_conf)
print("FACE_CONF:", f_conf)
print("FACE_BABY:", f_baby)
print("POSTURE_BOX:", p_box)
print("FACE_BOX:", f_box)

if p_box is None or f_box is None:
    print("RESULT: CANNOT_COMPARE_CROPS")
    sys.exit(0)

p_crop = source.crop_bbox(frame, p_box)

f_crop, exact_box = (
    engine.face.helpers.exact_crop(frame, f_box)
)

print("POSTURE_CROP_SHAPE:", p_crop.shape)
print("FACE_CROP_SHAPE:", f_crop.shape)
print("FACE_EXACT_BOX:", exact_box)

same_shape = p_crop.shape == f_crop.shape

same_pixels = (
    same_shape and np.array_equal(p_crop, f_crop)
)

print("SAME_CROP_SHAPE:", same_shape)
print("SAME_CROP_PIXELS:", same_pixels)

if same_pixels:
    p_kp, p_sc = source.infer_pose(
        engine.pose_module,
        engine.pose_session,
        p_crop
    )

    f_kp, f_sc = engine.face._pose(f_crop)

    p_kp = np.asarray(p_kp, dtype=np.float32)
    f_kp = np.asarray(f_kp, dtype=np.float32)
    p_sc = np.asarray(p_sc, dtype=np.float32)
    f_sc = np.asarray(f_sc, dtype=np.float32)

    compatible = (
        p_kp.shape == f_kp.shape
        and p_sc.shape == f_sc.shape
    )

    print("POSE_SHAPES_COMPATIBLE:", compatible)

    if compatible:
        print(
            "KEYPOINT_MAX_DIFF:",
            float(np.max(np.abs(p_kp - f_kp)))
        )
        print(
            "SCORE_MAX_DIFF:",
            float(np.max(np.abs(p_sc - f_sc)))
        )
    else:
        print("RESULT: POSE_OUTPUT_FORMAT_DIFFERS")
else:
    print("RESULT: POSE_CROPS_DIFFER")

print("STEP5B_COMPLETE")
