"""The simulated world."""

import mujoco
import mujoco_menagerie as mm


def load_spec() -> mujoco.MjSpec:
    """Return the editable Panda scene: arm, floor and light."""
    return mm.get("franka_emika_panda").spec("scene")
