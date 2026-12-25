import threading
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MotionStep:
    skill: str = "walk"
    vx: float = 0.0
    vy: float = 0.0
    turn: float = 0.0
    seconds: float | None = None

    @property
    def velocity(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.turn])

    def __str__(self) -> str:
        if self.skill == "dance":
            name = "dance"
        else:
            moves = [
                (self.vx, "forward", "back"),
                (self.vy, "step left", "step right"),
                (self.turn, "turn left", "turn right"),
            ]
            names = [positive if value > 0 else negative for value, positive, negative in moves if value]
            name = " + ".join(names) or "stop"
        return name if self.seconds is None else f"{name} {self.seconds:g}s"


class MotionQueue:
    def __init__(self):
        self._steps: deque[MotionStep] = deque()
        self._started: float | None = None
        self._lock = threading.Lock()

    def replace(self, steps: list[MotionStep]) -> None:
        with self._lock:
            self._steps = deque(steps)
            self._started = None

    def current(self, now: float) -> MotionStep:
        with self._lock:
            while self._steps:
                step = self._steps[0]
                if self._started is None:
                    self._started = now
                if step.seconds is None or now - self._started < step.seconds:
                    return step
                self._steps.popleft()
                self._started = None
            return MotionStep()
