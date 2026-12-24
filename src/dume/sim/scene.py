"""The simulated world."""

import mujoco
import mujoco_menagerie as mm


def load_spec() -> mujoco.MjSpec:
    """Return the editable Unitree G1 scene: humanoid, floor and light."""
    return mm.get("unitree_g1").spec("scene")
