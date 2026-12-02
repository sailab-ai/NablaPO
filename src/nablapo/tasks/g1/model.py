"""The G1 control model: the mjlab G1 (robot.py) with mjlab's PD gains, the 4 x 5 ms physics substeps of 50 Hz
control, its knees-bent default pose and the widened setpoint range."""

import numpy as np

from . import robot

SUBSTEPS, TIMESTEP, DT = 4, 0.005, 0.02
OMEGA = 10 * 2.0 * np.pi
# mjlab knees-bent keyframe (joint name substring -> angle); other joints 0.
Q0 = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363, "elbow": 0.6,
      "left_shoulder_roll": 0.2, "right_shoulder_roll": -0.2, "shoulder_pitch": 0.2}
MODEL_ID = "mjlab_g1@menagerie-f3b6013"
# left-right mirror (reflection of the world y axis) of body-frame vectors; joints: mirror_maps
PSEUDO = np.array([-1.0, 1.0, -1.0], np.float32)   # axial vector (angular velocity)
POLAR = np.array([1.0, -1.0, 1.0], np.float32)    # polar vector (gravity, linear velocity)


def build_model(scene_xml, solver_iterations=10):
    """(MjModel, kp): kp = armature * (2 pi 10 Hz)^2, kd = 4 * armature * 2 pi 10 Hz on every actuator."""
    m = robot.build(scene_xml)
    m.opt.iterations = solver_iterations
    m.opt.timestep = TIMESTEP
    kp = np.empty(m.nu)
    for i in range(m.nu):
        dof = m.jnt_dofadr[m.actuator_trnid[i, 0]]
        arm = m.dof_armature[dof]
        kp[i] = arm * OMEGA ** 2
        m.actuator_gainprm[i, 0] = kp[i]
        m.actuator_biasprm[i, 1] = -kp[i]
        m.actuator_biasprm[i, 2] = -2.0 * 2.0 * arm * OMEGA
    robot.widen_ctrlrange(m, kp)
    return m, kp


def joint_names(m):
    return [m.joint(m.actuator_trnid[i, 0]).name for i in range(m.nu)]


def default_pose(m):
    q0 = np.zeros(m.nu)
    for i, n in enumerate(joint_names(m)):
        for k, v in Q0.items():
            if k in n:
                q0[i] = v
    return q0


def effort_limits(m):
    return np.array([m.jnt_actfrcrange[m.actuator_trnid[i, 0], 1] for i in range(m.nu)])


def mirror_maps(m):
    """(perm, sign) of the left-right mirror (reflection of the world y axis) over the actuated joints: each joint maps
    onto its left / right counterpart; joints about a pitch (y) axis keep their sign, roll and yaw joints flip it. The
    one joint mirror of the G1 tasks (tracking, joystick and terrain mirrors and WM mirror augmentation)."""
    names = joint_names(m)
    perm, sign = [], []
    for nm in names:
        other = nm.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        perm.append(names.index(other))
        ax = m.jnt_axis[m.actuator_trnid[names.index(nm), 0]]
        sign.append(1.0 if abs(ax[1]) > 0.5 else -1.0)
    return np.asarray(perm), np.asarray(sign, np.float32)
