import json
import os

import numpy as np

DEFAULTS = {
    "time_penalty": 0.01,
    "reach_bonus": 10.0,
    "hit_penalty": 10.0,
    "near_penalty": 0.0,
    "near_distance": 0.6,
    "turn_penalty": 0.0,
}
WEIGHTS = DEFAULTS | json.loads(os.environ.get("DUME_REWARD", "{}"))


def reward(
    progress: float,
    nearest: float,
    action: np.ndarray,
    reached: bool,
    hit: bool,
    fallen: bool,
) -> float:
    value = progress - WEIGHTS["time_penalty"]
    value += WEIGHTS["reach_bonus"] * reached - WEIGHTS["hit_penalty"] * (hit or fallen)
    value -= WEIGHTS["near_penalty"] * max(0.0, WEIGHTS["near_distance"] - nearest)
    value -= WEIGHTS["turn_penalty"] * abs(action[2])
    return value
