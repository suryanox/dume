from enum import Enum


class Command(Enum):
    WALK = (0.5, 0.0, 0.0)
    TURN_LEFT = (0.0, 0.0, 0.5)
    TURN_RIGHT = (0.0, 0.0, -0.5)
    STOP = (0.0, 0.0, 0.0)

    @property
    def velocity(self) -> tuple[float, float, float]:
        return self.value
