import numpy as np


def scripted(observation: np.ndarray) -> np.ndarray:
    x, y = observation[:2]
    heading = np.arctan2(y, x)
    forward = 0.625 if abs(heading) < 0.5 else 0.0
    turn = np.clip(2.0 * heading, -1.0, 1.0)
    return np.array([forward, 0.0, turn], dtype=np.float32)