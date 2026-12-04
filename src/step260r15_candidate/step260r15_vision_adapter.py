#!/usr/bin/env python3
"""STEP260R-15 REAL BABY V31 candidate: strict gate + temporal hygiene.

No live camera, microphone, alerts, SMS, speaker, training, or frozen writes.
"""

import copy
import hashlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path('/home/pi4')

for directory in (
    'step259j_candidate',
    'step259m_candidate',
    'step260r14_candidate',
):
    sys.path.insert(0, str(ROOT / directory))

from step259j_gate_wrapper import GatedEngine
from step259m_unknown_policy import make_sample
from step260r14_unknown_policy import apply_unknown_strict


HASHES = {
    ROOT / 'step260r14_candidate/step260r14_unknown_policy.py':
        '1f637202e7942f365cff827ba38cc38c7231ef725822f76367d022fea92c2cc1',

    ROOT / 'step259j_candidate/step259j_gate_wrapper.py':
        '9f3fbb13631cdc8d5eca3874f9e5a971f6293ab236fca0590686f06758571610',

    ROOT / 'real_baby_unified_v31/runtime/pi_live_runtime_v31_face_v2.py':
        '677dde32077187804d1915a9b86f6abd5b7d302b0701bde92a6949465d27798c',

    ROOT / 'real_baby_unified_v31/runtime/vision_engine_v31_face_v2.py':
        '00a128ff4793fbd7c27cbc6b34d5ff3d8fbe410cefe1d4d8604ab55f5e504fda',

    ROOT / 'real_baby_unified_v31/models/baby_detector_v4.onnx':
        '8d0437ff61781a7c4db7a22794c3ae96627c39553bdc74ed4690011e02d187dd',
}


def preflight():
    for path, expected in HASHES.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        if digest != expected:
            raise RuntimeError(
                'SOURCE_HASH_MISMATCH: ' + str(path)
            )

        print('HASH PASS:', path.name)


class StrictVisionAdapter:

    def __init__(self, runtime):

        if not isinstance(
            getattr(runtime, 'engine', None),
            GatedEngine
        ):
            raise RuntimeError(
                'GatedEngine required; do not use legacy VisionEngine'
            )

        if not callable(
            getattr(runtime.engine.engine, 'reset', None)
        ):
            raise RuntimeError(
                'Frozen V31 engine.reset unavailable'
            )

        if not callable(
            getattr(
                getattr(runtime, 'cadence', None),
                'reset',
                None
            )
        ):
            raise RuntimeError(
                'CadenceGuard.reset unavailable'
            )

        if not hasattr(runtime, 'last_posture_update_time'):
            raise RuntimeError(
                'Wrong V31 runtime interface'
            )

        self.runtime = runtime
        self.previous_eligible = False
        self.temporal_resets = 0

    def _clear_old_vision_state(self):

        # Reset inner V31 engine only.
        # Preserve the gate's 8-frame confirmation counter.

        self.runtime.engine.engine.reset()
        self.runtime.cadence.reset()

        self.runtime.last_posture_update_time = None

        self.temporal_resets += 1

    def process(self, frame):

        raw = self.runtime.process(frame)

        result = apply_unknown_strict(raw)

        eligible = (
            result['vision']['unknown_policy']['baby_confirmed']
            is True
        )

        transition = 'NONE'

        if eligible != self.previous_eligible:

            transition = (
                'ACQUIRED' if eligible else 'LOST'
            )

            self._clear_old_vision_state()

            if eligible:

                # Current inference was generated before reset.
                # Suppress its classification for one warmup frame.

                staging = copy.deepcopy(raw)

                staging['vision']['gate']['state'] = (
                    'UNCONFIRMED'
                )

                result = apply_unknown_strict(staging)

                result['vision']['gate'] = copy.deepcopy(
                    raw['vision']['gate']
                )

                meta = result['vision']['unknown_policy']

                meta['reason'] = 'BABY_REACQUIRE_WARMUP'
                meta['baby_confirmed'] = False

        self.previous_eligible = eligible

        result['vision']['step260r15'] = {
            'current_frame_eligible': eligible,
            'transition': transition,
            'temporal_resets': self.temporal_resets,
        }

        if (
            not eligible
            and result['unified_live_state'] != 'UNKNOWN'
        ):
            raise RuntimeError(
                'FAIL_CLOSED_INVARIANT_BROKEN'
            )

        if (
            any(result['alerts'].values())
            or result['telegram_allowed']
        ):
            raise RuntimeError(
                'ALERT_HARD_OFF_INVARIANT_BROKEN'
            )

        if (
            any(result['vision']['alerts'].values())
            or result['vision']['telegram_allowed']
        ):
            raise RuntimeError(
                'VISION_ALERT_HARD_OFF_INVARIANT_BROKEN'
            )

        return result


def selftest():

    class FakeInner:

        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    class FakeGate(GatedEngine):

        def __init__(self):

            self.engine = FakeInner()

            self.gate = type(
                'GateCounter',
                (),
                {
                    'run': 8,
                    'confirmed': True,
                }
            )()

    class FakeCadence:

        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    class FakeRuntime:

        def __init__(self, samples):

            self.engine = FakeGate()
            self.cadence = FakeCadence()
            self.last_posture_update_time = 123.0
            self.samples = samples

        def process(self, _frame):
            return self.samples.pop(0)

    def sample(face, state, score):

        item = make_sample(face, state)

        item['vision']['gate']['gated_conf'] = score

        return item

    cases = [
        (
            'NO_BABY',
            sample(False, 'NO_BABY', 0),
            'UNKNOWN', 'NONE', 0
        ),
        (
            'PENDING',
            sample(True, 'UNCONFIRMED', .1),
            'UNKNOWN', 'NONE', 0
        ),
        (
            'ACQUIRE',
            sample(True, 'CONFIRMED_BABY', .1),
            'UNKNOWN', 'ACQUIRED', 1
        ),
        (
            'STABLE',
            sample(True, 'CONFIRMED_BABY', .1),
            'MULTI_RISK', 'NONE', 1
        ),
        (
            'STALE',
            sample(True, 'CONFIRMED_BABY', 0),
            'UNKNOWN', 'LOST', 2
        ),
        (
            'REACQUIRE',
            sample(True, 'CONFIRMED_BABY', .2),
            'UNKNOWN', 'ACQUIRED', 3
        ),
        (
            'STABLE_2',
            sample(True, 'CONFIRMED_BABY', .2),
            'MULTI_RISK', 'NONE', 3
        ),
        (
            'FACE_MISSING',
            sample(False, 'CONFIRMED_BABY', .2),
            'UNKNOWN', 'LOST', 4
        ),
        (
            'RECOVER_FACE',
            sample(True, 'CONFIRMED_BABY', .2),
            'UNKNOWN', 'ACQUIRED', 5
        ),
        (
            'LOW_CONF',
            sample(True, 'CONFIRMED_BABY', .019),
            'UNKNOWN', 'LOST', 6
        ),
    ]

    samples = [item[1] for item in cases]
    original = copy.deepcopy(samples)

    runtime = FakeRuntime(list(samples))
    adapter = StrictVisionAdapter(runtime)

    print('=' * 75)
    print('STEP260R-15 - CANDIDATE SELFTEST')
    print('=' * 75)

    for name, _sample, expected, transition, resets in cases:

        result = adapter.process(None)

        meta = result['vision']['step260r15']

        assert result['unified_live_state'] == expected, name
        assert meta['transition'] == transition, name
        assert meta['temporal_resets'] == resets, name

        assert runtime.engine.gate.run == 8, name
        assert runtime.engine.gate.confirmed is True, name

        assert runtime.engine.engine.resets == resets, name
        assert runtime.cadence.resets == resets, name

        if transition == 'ACQUIRED':

            assert (
                result['vision']['unknown_policy']['reason']
                == 'BABY_REACQUIRE_WARMUP'
            ), name

            assert (
                result['vision']['gate']['state']
                == 'CONFIRMED_BABY'
            ), name

        print(
            name,
            '|', expected,
            '|', transition,
            '| PASS'
        )

    assert original == [
        case[1] for case in cases
    ], 'Source sample mutated'

    assert not runtime.samples

    print('=' * 75)
    print('RESULT:', len(cases), '/', len(cases), 'PASS')
    print('=' * 75)


def static_smoke(path):

    import cv2

    root_rt = ROOT / 'real_baby_unified_v31/runtime'

    sys.path.insert(0, str(root_rt))

    spec = importlib.util.spec_from_file_location(
        'step260r15_frozen_runtime',
        root_rt / 'pi_live_runtime_v31_face_v2.py'
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[spec.name] = module

    spec.loader.exec_module(module)

    runtime = module.LiveRuntime()

    engine = runtime.engine

    shared = (
        getattr(
            getattr(engine, 'posture', None),
            'detector',
            None
        )
        is engine.detector
    )

    if not shared:
        raise RuntimeError(
            'POSTURE_DETECTOR_NOT_SHARED'
        )

    runtime.engine = GatedEngine(engine)

    adapter = StrictVisionAdapter(runtime)

    frame = cv2.imread(str(path))

    if frame is None:
        raise RuntimeError(
            'STATIC_IMAGE_READ_FAILED'
        )

    frame = cv2.rotate(
        frame,
        cv2.ROTATE_90_CLOCKWISE
    )

    result = adapter.process(frame)

    print('=' * 75)
    print('REAL_RUNTIME_STATIC_SMOKE: PASS')
    print('POSTURE_SHARES_DETECTOR:', shared)
    print('GATE:', result['vision']['gate'])
    print('UNIFIED_LIVE:', result['unified_live_state'])
    print(
        'UNKNOWN_REASON:',
        result['vision']['unknown_policy']['reason']
    )
    print(
        'ALERTS:', result['alerts'],
        'TELEGRAM_ALLOWED:', result['telegram_allowed']
    )
    print('=' * 75)


if __name__ == '__main__':

    preflight()

    selftest()

    if len(sys.argv) > 1:

        if len(sys.argv) != 3 or sys.argv[1] != '--static':
            raise SystemExit(
                'Usage: step260r15_vision_adapter.py [--static IMAGE_PATH]'
            )

        static_smoke(Path(sys.argv[2]))

    print('TRAINING: OFF | CAMERA: OFF | MICROPHONE: OFF | ALERTS: OFF')
    print('FROZEN SOURCES: UNMODIFIED | LIVE INTEGRATION: NOT YET')
