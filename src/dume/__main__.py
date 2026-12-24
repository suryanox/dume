import threading
import time

import mujoco
import mujoco.viewer

from dume.intent.parser import IntentParser
from dume.motion.policy import WalkingPolicy
from dume.pipeline import VoicePipeline
from dume.sim.g1 import G1
from dume.speech.microphone import Microphone
from dume.speech.transcriber import Transcriber


def listen(robot: G1) -> None:
    pipeline = VoicePipeline(Microphone(), Transcriber(), IntentParser())
    pipeline.run(robot.execute)


def follow(camera: mujoco.MjvCamera, body_id: int) -> None:
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = body_id
    camera.distance = 3.5
    camera.azimuth = 135
    camera.elevation = -15


def main() -> None:
    robot = G1("assets/g1/scene.xml", WalkingPolicy("assets/g1/motion.pt"))
    threading.Thread(target=listen, args=(robot,), daemon=True).start()

    with mujoco.viewer.launch_passive(
        robot.model, robot.data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        follow(viewer.cam, robot.model.body("pelvis").id)

        while viewer.is_running():
            start = time.time()
            robot.step()
            viewer.sync()
            time.sleep(max(0, robot.TIMESTEP - (time.time() - start)))


if __name__ == "__main__":
    main()
