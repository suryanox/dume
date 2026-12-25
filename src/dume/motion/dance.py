import mujoco
import numpy as np
import onnxruntime as ort

FOLDER = "assets/dance"
TIMESTEP = 0.005
DECIMATION = 4
EFFORT_LIMITS = {88: ("hip_pitch", "hip_yaw", "waist_yaw"), 139: ("hip_roll", "knee"),
                 50: ("waist_pitch", "waist_roll", "ankle"), 5: ("wrist_pitch", "wrist_yaw")}
ARMATURE = {88: 0.01017752, 139: 0.025101925, 50: 0.00721945, 5: 0.00425, 25: 0.003609725}


def multiply(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def conjugate(q):
    return q * np.array([1, -1, -1, -1])


def axis_angle(axis, angle):
    out = np.zeros(4)
    mujoco.mju_axisAngle2Quat(out, np.array(axis, dtype=float), angle)
    return out


def heading(q):
    w, x, y, z = q
    return axis_angle((0, 0, 1), np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class Dance:
    def __init__(self):
        self.session = ort.InferenceSession(f"{FOLDER}/policy.onnx", providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        numbers = lambda key: np.array(meta[key].split(","), dtype=float)
        names = meta["joint_names"].split(",")
        self.kp, self.kd = numbers("joint_stiffness"), numbers("joint_damping")
        self.default, self.scale = numbers("default_joint_pos"), numbers("action_scale")

        self.model = mujoco.MjModel.from_xml_path(f"{FOLDER}/scene_g1.xml")
        self.model.opt.timestep = TIMESTEP
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(name) for name in names]
        self.qpos = np.array([joint.qposadr[0] for joint in joints])
        self.qvel = np.array([joint.dofadr[0] for joint in joints])
        self.limits = np.array([next((v for v, keys in EFFORT_LIMITS.items() if any(k in n for k in keys)), 25)
                                for n in names], dtype=float)
        self.model.dof_armature[self.qvel] = [ARMATURE[limit] for limit in self.limits]

        motion = np.load(f"{FOLDER}/motion.npz")
        self.fps = float(np.ravel(motion["fps"])[0])
        self.positions, self.velocities = motion["joint_pos"], motion["joint_vel"]
        self.root_positions = motion["body_pos_w"][:, 0]
        self.root_rotations = motion["body_quat_w"][:, 0]
        self.reset()

    def reset(self):
        self.tick = 0
        self.action = np.zeros(len(self.default))
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = self.root_positions[0] + [0, 0, 0.03]
        self.data.qpos[3:7] = self.root_rotations[0]
        self.data.qpos[self.qpos] = self.positions[0]
        mujoco.mj_forward(self.model, self.data)
        torso = self.data.body("torso_link").xquat
        self.offset = multiply(heading(torso), conjugate(heading(self._reference(0))))

    def step(self, velocity=None):
        frame = min(int(self.tick * TIMESTEP * DECIMATION * self.fps), len(self.positions) - 1)
        target = self.default + self.scale * self._act(frame)
        for _ in range(DECIMATION):
            torque = self.kp * (target - self.data.qpos[self.qpos]) - self.kd * self.data.qvel[self.qvel]
            self.data.qfrc_applied[self.qvel] = np.clip(torque, -self.limits, self.limits)
            mujoco.mj_step(self.model, self.data)
        self.tick += 1

    def _reference(self, frame):
        quat = self.root_rotations[frame]
        for axis, joint in (((0, 0, 1), 12), ((1, 0, 0), 13), ((0, 1, 0), 14)):
            quat = multiply(quat, axis_angle(axis, self.positions[frame][joint]))
        return quat

    def _act(self, frame):
        target = multiply(self.offset, self._reference(frame))
        relative = multiply(conjugate(target), self.data.body("torso_link").xquat)
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix, relative)
        orientation = matrix.reshape(3, 3).T[:, :2].flatten()
        observation = np.concatenate([
            self.positions[frame], self.velocities[frame], orientation, self.data.qvel[3:6],
            self.data.qpos[self.qpos] - self.default, self.data.qvel[self.qvel], self.action,
        ]).astype(np.float32)
        self.action = self.session.run(None, {"obs": observation[None]})[0][0]
        return self.action
