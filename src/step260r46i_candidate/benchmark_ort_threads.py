import gc
import time
import statistics
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODELS = {
    "BABY_V4": (
        "/home/pi4/baby_monitor_runtime_v1/models/baby_detector_v4.onnx",
        (1, 3, 416, 416)
    ),
    "RTMPOSE_M": (
        "/home/pi4/real_baby_unified_v31/models/rtmpose_m_body17_256x192.onnx",
        (1, 3, 256, 192)
    ),
    "FACE_V2": (
        "/home/pi4/real_baby_unified_v31/models/face_v2.onnx",
        (1, 3, 224, 224)
    ),
}

THREAD_OPTIONS = [0, 1, 2, 4]
REPEATS = 5

print("STEP12_ORT_THREAD_BENCHMARK")
print("PROVIDER: CPUExecutionProvider")
print("GRAPH_OPT: ORT_ENABLE_ALL")
print("INPUT: SYNTHETIC")
print("RESULTS: INFERENCE_ONLY", flush=True)

for name, (filename, shape) in MODELS.items():

    path = Path(filename)

    print("\nMODEL:", name, flush=True)

    if not path.is_file():
        print("MODEL_NOT_FOUND:", path, flush=True)
        continue

    tensor = np.zeros(shape, dtype=np.float32)

    for threads in THREAD_OPTIONS:

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        try:
            session = ort.InferenceSession(
                str(path),
                sess_options=options,
                providers=["CPUExecutionProvider"]
            )

            input_name = session.get_inputs()[0].name
            feed = {input_name: tensor}

            for _ in range(2):
                session.run(None, feed)

            measurements = []

            for _ in range(REPEATS):
                start = time.perf_counter()
                session.run(None, feed)
                elapsed = (
                    time.perf_counter() - start
                ) * 1000.0

                measurements.append(elapsed)

            avg = statistics.mean(measurements)
            median = statistics.median(measurements)

            print(
                f"THREADS={threads} "
                f"MEAN_MS={avg:.1f} "
                f"MEDIAN_MS={median:.1f} "
                f"MIN_MS={min(measurements):.1f} "
                f"MAX_MS={max(measurements):.1f}",
                flush=True
            )

            del session
            gc.collect()

        except Exception as exc:
            print(
                f"THREADS={threads} "
                f"ERROR={type(exc).__name__}: {exc}",
                flush=True
            )

print("\nSTEP12_COMPLETE", flush=True)
