"""Walking the G1 by voice."""

import threading
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

# (forward, sideways, turn)
COMMANDS = {
    "walk": (0.5, 0.0, 0.0),
    "turn_left": (0.0, 0.0, 0.5),
    "turn_right": (0.0, 0.0, -0.5),
    "stop": (0.0, 0.0, 0.0),
}
DEFAULT = np.array([-0.1, 0, 0, 0.3, -0.2, 0] * 2, dtype=np.float32)
KP = np.array([100, 100, 100, 150, 40, 40] * 2)
KD = np.array([2, 2, 2, 4, 2, 2] * 2)

cmd = np.zeros(3, dtype=np.float32)


def listen_forever():
    # Imported here so the MLX models load and run on this thread.
    from dume.intent.parse import parse
    from dume.speech.listen import record, transcribe

    while True:
        print("Listening...")
        text = transcribe(record())
        action = parse(text)
        print(f"{text!r} -> {action}")
        if action:
            cmd[:] = COMMANDS[action]


def observe(data, action, t):
    w, x, y, z = data.qpos[3:7]
    gravity = [2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)]
    phase = 2 * np.pi * (t % 0.8) / 0.8
    return np.concatenate([
        data.qvel[3:6] * 0.25,
        gravity,
        cmd * [2.0, 2.0, 0.25],
        data.qpos[7:] - DEFAULT,
        data.qvel[6:] * 0.05,
        action,
        [np.sin(phase), np.cos(phase)],
    ]).astype(np.float32)


def main():
    model = mujoco.MjModel.from_xml_path("assets/g1/scene.xml")
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    policy = torch.jit.load("assets/g1/motion.pt")

    action = np.zeros(12, dtype=np.float32)
    target = DEFAULT.copy()
    step = 0

    threading.Thread(target=listen_forever, daemon=True).start()

    with mujoco.viewer.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        # Stand back and follow the robot's pelvis.
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = model.body("pelvis").id
        viewer.cam.distance = 3.5
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -15

        while viewer.is_running():
            start = time.time()
            data.ctrl[:] = (target - data.qpos[7:]) * KP - data.qvel[6:] * KD
            mujoco.mj_step(model, data)
            step += 1

            if step % 10 == 0:  # the policy runs at 50 Hz
                obs = torch.from_numpy(observe(data, action, step * 0.002))
                with torch.no_grad():
                    action = policy(obs.unsqueeze(0)).numpy().squeeze()
                target = action * 0.25 + DEFAULT

            viewer.sync()
            time.sleep(max(0, model.opt.timestep - (time.time() - start)))


if __name__ == "__main__":
    main()