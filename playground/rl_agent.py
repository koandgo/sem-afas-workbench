"""The benchmark's pretrained RL agent (PPO, 47 inputs, 13 actions), run live on the benchmark's own simulator.

Both come unedited from zzy-kevin/SEM-FASTGym. Two imports are worked around, so nothing large has to be installed:
its package import needs gymnasium, which the simulator doesn't use, and its policy loader needs onnxruntime, for which
OpenCV stands in when it is missing.
"""
import importlib.util
import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent / "vendor" / "zzy-kevin_SEM-FASTGym"
MAX_IMAGES = 50
AXES = {"Z": 0, "X": 1, "Y": 2}


class _Session:
    """The two onnxruntime.InferenceSession calls the agent makes, on OpenCV."""
    def __init__(self, path, providers=None):
        import cv2
        self.net = cv2.dnn.readNetFromONNX(str(path))

    def get_inputs(self):
        return [types.SimpleNamespace(name="observation")]

    def run(self, _, feed):
        self.net.setInput(next(iter(feed.values())))
        return [self.net.forward()]


@lru_cache(maxsize=1)
def load():
    """(agent module, policy)"""
    try:
        import onnxruntime                     # noqa: F401
    except ImportError:
        sys.modules["onnxruntime"] = types.SimpleNamespace(InferenceSession=_Session)
    spec = importlib.util.spec_from_file_location("afas_rl_v2", REPO / "scripts" / "afas_rl_v2.py")
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)
    return agent, agent.RLPolicy()


@lru_cache(maxsize=1)
def simulator(data):
    if "sem_fastgym" not in sys.modules:       # the bare package, without its __init__
        pkg = types.ModuleType("sem_fastgym")
        pkg.__path__ = [str(REPO / "sem_fastgym")]
        sys.modules["sem_fastgym"] = pkg
    from sem_fastgym.simulator import SEMSimulator
    return SEMSimulator(data, max_steps=MAX_IMAGES)


def play(data, vol, start_offset, features=None):
    """One episode. Returns (outcome, records); a record is (position from the start, two scores, move, its probability).

    move is None for STOP. outcome is the simulator's: success, wrong_stop, left_area or truncated.
    features(position from the label, image) can replace the score calculation, to cache it.
    """
    agent, policy = load()
    sim, builder, out = simulator(data), agent.ObservationBuilder(policy.meta), []
    img, action = sim.reset(volume_id=vol, start=start_offset), None
    while True:
        f = features(sim._pos_offset, img) if features else policy.features(img)
        obs = builder.build(f, last_action=action)
        logits = policy.session.run(None, {policy.input_name: obs.reshape(1, -1)})[0][0].astype(float)
        action = policy.act(obs)
        p = np.exp(logits - logits.max())
        move = None
        if action != policy.stop_action:
            axis, n = policy.moves[action]
            move = tuple(n if i == AXES[axis] else 0 for i in range(3))
        out.append((sim.rel_pos, tuple(f), move, float(p[action] / p.sum())))
        if move is None:
            return sim.stop().outcome, out
        img, done, _ = sim.step(*move)
        if done:
            if sim.outcome == "left_area":     # the move out is counted, as the benchmark does, but gives no image
                out.append((sim.rel_pos, None, None, None))
            return sim.outcome, out


def frame(data, vol, offset):
    """The benchmark's image at an offset from the label: recorded, or simulated up to 2 steps past the recorded settings."""
    sim = simulator(data)
    grid = sim._get_grid_images(vol)
    return grid.image(offset) if grid.inside(offset) else sim._get_synth(vol).frame(offset)[0]
