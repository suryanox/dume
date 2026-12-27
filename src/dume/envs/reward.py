import numpy as np


def reward(
    progress: float,
    nearest: float,
    action: np.ndarray,
    reached: bool,
    hit: bool,
    fallen: bool,
) -> float:
    return progress - 0.01 + 10.0 * reached - 10.0 * (hit or fallen)
