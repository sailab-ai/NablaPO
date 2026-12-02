"""HoiConfig: the [task] section of the hoi family (G1 + one box object along a reference clip)."""

from dataclasses import dataclass

from ...config.schema import group, opt

ONOFF = ("on", "off")
CONTACT_GEOMS = ("left_hand_collision", "right_hand_collision", "left_wrist_collision", "right_wrist_collision",
                 "left_elbow_yaw_collision", "right_elbow_yaw_collision", "left_shoulder_yaw_collision",
                 "right_shoulder_yaw_collision", "torso_collision", "head_collision", "pelvis_collision")


@dataclass(frozen=True)
class HoiReward:
    """Weights of the reward terms (each term is multiplied by the control timestep 0.02 s): the tracking terms of the
    tracking family (rotation errors |R1 - R2|_F^2 / 2, velocities at the body origins), contact matching and object
    tracking. The defaults are recommended values for box push and lift clips (the box demo uses them), not a published
    definition of the task; a config may override any of them."""
    body_pos: float = opt(1.0, "exp(-mean body position error^2 / 0.3^2), the reference re-anchored to the robot "
                                     "anchor in xy and yaw", bitwise=True)
    body_ori: float = opt(1.0, "exp(-mean |R - R_ref|_F^2 / 2 / 0.4^2) over the tracked bodies", bitwise=True)
    body_lin_vel: float = opt(1.0, "exp(-mean body linear velocity error^2 / 1.0^2)", bitwise=True)
    body_ang_vel: float = opt(1.0, "exp(-mean body angular velocity error^2 / 3.14^2)", bitwise=True)
    root_pos: float = opt(0.5, "exp(-anchor position error^2 / 0.3^2)", bitwise=True)
    root_ori: float = opt(0.5, "exp(-|R - R_ref|_F^2 / 2 / 0.4^2) of the anchor", bitwise=True)
    action_rate: float = opt(-0.1, "sum of squared changes of the previous-action observation", bitwise=True)
    joint_limit: float = opt(-2.0, "sum of joint-angle excursions beyond 90% of the joint range (rad)",
                             bitwise=True)
    contact: float = opt(0.5, "contact matching: weighted mean over the contact-feature pairs of 1 - (c - c_ref)^2, "
                                   "c the in-contact indicator, c_ref the reference label; weight 1 on the pairs of "
                                   "task.contact.required and on pairs the clip labels, else 0", bitwise=True)
    object_pos: float = opt(1.0, "exp(-object position error^2 / object_pos_std^2)", bitwise=True)
    object_pos_std: float = opt(0.15, "length scale of the object position term (m)", min=1e-6, bitwise=True)
    object_ori: float = opt(0.5, "object orientation term (object_ori_kernel)", bitwise=True)
    object_ori_kernel: str = opt("peak_linear", "peak = exp(-|R - R_ref|_F^2 / 2 / 0.4^2); peak_linear = 0.5 peak + "
                                           "0.5 (1 - angle / pi)", choices=("peak", "peak_linear"), bitwise=True)
    hooks: tuple[str, ...] = opt((), "registered reward hooks applied to the terms in order "
                                     "(nablapo.tasks.hoi.register_reward_hook)", bitwise=True)


@dataclass(frozen=True)
class HoiTermination:
    """Termination tests; per-clip values take one entry per clip (one entry: every clip)."""
    height: float = opt(0.25, "|z_root - z_ref| above this (m)", min=0.0, bitwise=True)
    tilt: float = opt(0.8, "|g_z - g_z,ref| of the pelvis above this", min=0.0, bitwise=True)
    object_pos: tuple[float, ...] = opt((0.5,), "object position error above this (m; 0: off), per clip", min=0.0,
                                        bitwise=True)
    object_tilt_deg: tuple[float, ...] = opt((45.0,), "angle between the object's and the reference's up direction "
                                                      "above this (deg; 0: off), per clip", min=0.0, bitwise=True)
    contact_absence: int = opt(0, "end the episode after this many consecutive steps in which the reference labels a "
                                  "task.contact.required pair and none of them is in contact (0: off)", min=0,
                               bitwise=True)
    survival_factors: tuple[str, ...] = opt((), "registered survival factors multiplied into TaskEnv.survival "
                                                "(nablapo.tasks.hoi.register_survival_factor)", bitwise=True)


@dataclass(frozen=True)
class HoiSuccess:
    """The per-clip success definition of the evaluation: no fall over the clip, and at every step the object position
    error below object_pos and its orientation error below object_ori_deg (per clip)."""
    object_pos: tuple[float, ...] = opt((0.2,), "object position error bound (m), per clip", min=0.0)
    object_ori_deg: tuple[float, ...] = opt((30.0,), "object orientation error bound (deg), per clip", min=0.0)
    late_share: float = opt(0.25, "the late variant counts only this last share of the clip", min=0.0, max=1.0)


@dataclass(frozen=True)
class HoiContact:
    geoms: tuple[str, ...] = opt(CONTACT_GEOMS, "robot collision geoms (capsules or spheres) of the contact features: "
                                                "one pair per geom and source", bitwise=True)
    sources: tuple[str, ...] = opt(("object",), "what the geoms' contact features are taken against: object, floor",
                                   bitwise=True)
    label_dist: float = opt(0.03, "a pair is in contact (and labelled in contact in the reference) below this signed "
                                  "distance (m)", min=0.0, bitwise=True)
    required: tuple[str, ...] = opt(("left_hand_collision", "right_hand_collision", "left_wrist_collision",
                                     "right_wrist_collision"),
                                    "geoms whose object pairs are always weighted in the contact term and tested by "
                                    "the contact-absence termination", bitwise=True)
    force_geoms: tuple[str, ...] = opt(("left_hand_collision", "right_hand_collision", "left_wrist_collision",
                                        "right_wrist_collision", "left_elbow_yaw_collision",
                                        "right_elbow_yaw_collision"),
                                       "geoms whose normal force on the object the object_force block sums",
                                       bitwise=True)
    reset_min_dist: float = opt(0.005, "start frames: every object pair of the reference at least this far apart (m)",
                                bitwise=True)
    backward_surrogate: str = opt("", "registered backward surrogate of the in-contact indicator "
                                      "(nablapo.tasks.hoi.register_backward_surrogate): the forward values stay exact, "
                                      "the backward takes the surrogate's derivative; empty: off (the exact indicator, "
                                      "zero derivative)", bitwise=True)


@dataclass(frozen=True)
class HoiContactStarts:
    """Start frames whose reference has the robot touching the object: admitted when no contact-feature pair of the
    reference penetrates the object deeper than tol, and when a settle check passes: settle_substeps physics substeps
    from the reference state with zero action and the object held at its reference pose and velocity, after which the
    deepest robot-object penetration of the engine's contacts is at most max_penetration and no robot velocity
    differs from the reference by more than max_speed. The start state is the reference state."""
    enabled: bool = opt(False, "admit such frames (false: only frames with every pair at least "
                               "task.contact.reset_min_dist apart)", bitwise=True)
    tol: float = opt(0.005, "largest penetration of a contact-feature pair in the reference (m)", min=0.0,
                     bitwise=True)
    settle_substeps: int = opt(4, "physics substeps of the settle check (5 ms each)", min=1, bitwise=True)
    max_penetration: float = opt(0.005, "largest robot-object penetration after the settle check (m)", min=0.0,
                                 bitwise=True)
    max_speed: float = opt(2.0, "largest change of a robot velocity (m/s, rad/s) in the settle check", min=0.0,
                           bitwise=True)


@dataclass(frozen=True)
class HoiObs:
    actor: tuple[str, ...] = opt(("object_pose", "object_vel", "contact_dist", "object_force"),
                                 "observation blocks of the current step appended to the proprioception history "
                                 "(nablapo.tasks.hoi.blocks)", bitwise=True)
    goal: tuple[str, ...] = opt(("ref_frames", "anchor_ori", "ref_object", "ref_contacts"), "goal blocks (the "
                                                                                           "encoder input)",
                                bitwise=True)
    critic: tuple[str, ...] = opt(("task_state",), "blocks the critic sees besides the clean proprioception, the goal "
                                                   "and the actor blocks", bitwise=True)


@dataclass(frozen=True)
class HoiDR:
    """Reset and observation noise of training; off unless a config turns them on."""
    reset_noise: str = opt("off", "perturbation of the start state (nablapo.tasks.hoi.starts.perturb)", choices=ONOFF,
                           bitwise=True)
    obs_noise: str = opt("off", "uniform noise on the proprioception (joint angles 0.01 rad, joint velocities 0.5 "
                                "rad/s, angular velocity 0.2 rad/s, gravity 0.05)", choices=ONOFF, bitwise=True)


@dataclass(frozen=True)
class HoiConfig:
    family: str = opt("hoi", "task family", choices=("hoi",))
    dataset: str = opt("omniretarget", "reference dataset", choices=("omniretarget",), bitwise=True)
    data_dir: str = opt("", "directory of the dataset's clip files (empty: $OMNIRETARGET_DIR)")
    clips: tuple[str, ...] = opt(("sub12_largebox_036_original",), "clip names (file stems)", bitwise=True)
    start: str = opt("clip", "start-state sampler (nablapo.tasks.hoi.starts)", bitwise=True)
    solver_iterations: int = opt(5, "Newton iterations of the physics solver", min=1, bitwise=True)
    engine_clamp_kv: int = opt(1, "engine: actuator-damping rule of force-clamped actuators in the backward (1: exact)",
                               choices=(0, 1), bitwise=True)
    engine_normal: int = opt(0, "engine: derivative rule of the self-contact normal (0: exact)", choices=(0, 1, 2, 3),
                             bitwise=True)
    engine_cone_mu: float = opt(0.0, "engine: contact-gradient surrogate of the friction cone in the backward (NablaEngine "
                                     "cone_mu; 0: exact)", min=0.0, bitwise=True)
    engine_impulse_clip: float = opt(0.0, "engine: contact-gradient surrogate, per-contact impulse clip of the "
                                          "backward's explicit partials (NablaEngine impulse_clip, N s; 0: off)",
                                     min=0.0, bitwise=True)
    object_mass: float = opt(2.0, "mass of the box (kg)", min=1e-3, bitwise=True)
    object_floor_mu: float = opt(0.6, "box-floor friction coefficient", min=0.0, bitwise=True)
    object_robot_mu: float = opt(1.0, "robot-box friction coefficient", min=0.0, bitwise=True)
    residual_action: bool = opt(False, "joint setpoints = the next reference frame's joint angles + scale x action "
                                       "(instead of the default pose + scale x action)", bitwise=True)
    obs_applied_action: bool = opt(False, "the previous-action observation is the action as applied (clipped to the "
                                          "setpoint range, in action units) instead of the raw policy output",
                                   bitwise=True)
    bin_seconds: float = opt(1.0, "length of the reset-space bins of the reset sampler (s)", min=0.02, bitwise=True)
    reward: HoiReward = group(HoiReward, "reward weights")
    termination: HoiTermination = group(HoiTermination, "termination tests")
    success: HoiSuccess = group(HoiSuccess, "evaluation success")
    contact: HoiContact = group(HoiContact, "contact features")
    contact_starts: HoiContactStarts = group(HoiContactStarts, "start frames with the robot touching the object")
    obs: HoiObs = group(HoiObs, "observation blocks")
    dr: HoiDR = group(HoiDR, "reset and observation noise")
