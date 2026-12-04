#!/usr/bin/env python3
"""Unit test R46L cadence helper in isolation; no model/camera/network/SMS used."""
import ast
from pathlib import Path

setup = Path(__file__).with_name('setup_candidate.py')
tree = ast.parse(setup.read_text(encoding='utf-8'))
patch = None
for node in tree.body:
    if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == 'PATCH' for t in node.targets):
        patch = ast.literal_eval(node.value)
        break
assert patch is not None
source = '''def install(guarded, engine):
    def trace_infer(*a, **k):
        return engine.underlying(*a, **k)
    engine.infer = trace_infer
''' + patch + '\n    return guarded\n'
ns = {}
exec(compile(source, '<r46l_selftest>', 'exec'), ns)

class StubCadence:
    def update(self, ts):
        return {'ready': False, 'satisfied': False}

    def reset(self):
        pass

class Box:
    pass

def scenario(state, probability, dt, expect):
    engine, runtime, guard = Box(), Box(), Box()
    engine.underlying = lambda *_a, **_k: {'posture': {
        'updated': True, 'state': state, 'p_prone': probability,
    }}
    runtime.engine = engine
    runtime.cadence = StubCadence()
    guard.runtime = runtime
    ns['install'](guard, engine)
    satisfied = False
    for n in range(9):
        engine.infer(None)
        status = runtime.cadence.update(100.0 + n * dt)
        satisfied = bool(status['satisfied'])
    assert satisfied is expect, (state, dt, satisfied, expect)
    print(f'SELFTEST_PASS | STATE={state} | DT={dt} | OK={int(satisfied)}')

scenario('PRONE', 0.999, 0.8, True)
scenario('SAFE', 0.001, 0.8, True)
scenario('UNKNOWN', None, 0.8, False)
scenario('PRONE', 0.999, 3.0, False)
print('R46L_CADENCE_SELFTEST_PASS (synthetic; not a live validation)')
