import faulthandler
import threading
import time

import mujoco
import mujoco.viewer

from dume.intent.parser import IntentParser
from dume.pipeline import VoicePipeline
from dume.sim.stage import TICK, Stage
from dume.speech.microphone import Microphone
from dume.speech.transcriber import Transcriber


def listen(stage: Stage) -> None:
    pipeline = VoicePipeline(Microphone(), Transcriber(), IntentParser())
    pipeline.run(stage.execute, stage.show)


def follow(camera: mujoco.MjvCamera, body_id: int) -> None:
    camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    camera.trackbodyid = body_id
    camera.distance = 3.5
    camera.azimuth = 135
    camera.elevation = -15


def main() -> None:
    faulthandler.enable()
    stage = Stage()
    threading.Thread(target=listen, args=(stage,), daemon=True).start()

    with mujoco.viewer.launch_passive(
        stage.model, stage.data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        follow(viewer.cam, stage.model.body("pelvis").id)

        while viewer.is_running():
            start = time.time()
            with viewer.lock():
                stage.step()
            heard, action = stage.caption
            viewer.set_texts((
                mujoco.mjtFontScale.mjFONTSCALE_200,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "Heard\nAction",
                f"{heard}\n{action}",
            ))
            viewer.sync()
            time.sleep(max(0, TICK - (time.time() - start)))


if __name__ == "__main__":
    main()
