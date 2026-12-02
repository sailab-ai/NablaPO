"""TerrainConfig: the [task] section of the terrain family."""

from dataclasses import dataclass

from ...config.schema import group, opt

ONOFF = ("on", "off")


@dataclass(frozen=True)
class TerrainReward:
    """Weights of the terrain reward terms (each multiplied by the control timestep 0.02 s); v_par / v_perp: the base
    velocity along / across the commanded planar direction (heading frame), c the command."""
    progress: float = opt(1.0, "clip(v_par / |c_xy|, -1, 1)", bitwise=True)
    track: float = opt(1.0, "exp(-((v_par - |c_xy|) / 0.3)^2)", bitwise=True)
    lateral: float = opt(-1.0, "v_perp^2 (m^2/s^2)", bitwise=True)
    yaw: float = opt(0.5, "exp(-((w_z - c_wz) / 0.5)^2), w_z the base yaw rate", bitwise=True)
    upright: float = opt(0.5, "exp(-|g_xy|^2 / 0.1), g the gravity direction in the pelvis frame", bitwise=True)
    height: float = opt(0.5, "tolerance of the base height above the ground (mean scan height within 0.2 m): 1 above "
                             "z_stand - 0.12 m, Gaussian below with 0.1 at a 0.25 m margin", bitwise=True)
    clock: float = opt(0.75, "gait clock (task.clock; default period 0.72 s, feet half a period apart, swing share "
                             "0.4) summed over the feet, times the clock's gate: in swing, tolerance of the sole's clearance over the ground ahead of it (ground "
                             "under it after 70 % of the swing) against 0.09 sin(pi swing progress) m (margin 0.06 "
                             "m); in stance exp(-(clearance over the ground under it / 0.03)^2); both feet in stance "
                             "while |c_xy| + 0.25 |c_wz| < 0.05", bitwise=True)
    slip: float = opt(-0.5, "sum over stance feet of the squared horizontal foot speed (m^2/s^2)", bitwise=True)
    posture: float = opt(-0.2, "weighted squared deviation of every joint from the default pose (arms, wrists 0.5, "
                               "waist 1, hip roll / yaw and ankle roll 0.3, hip / knee / ankle pitch 0.02, others "
                               "0.1)",
                         bitwise=True)
    ang_vel: float = opt(-0.05, "squared base roll and pitch rates (rad^2/s^2)", bitwise=True)
    action_rate: float = opt(-0.01, "sum of squared action changes", bitwise=True)
    energy: float = opt(-2e-4, "sum of |torque x joint velocity| of the PD torques at the start of the step (W)",
                        bitwise=True)
    joint_limit: float = opt(-2.0, "sum of joint-angle excursions beyond 90% of the joint range (rad)", bitwise=True)


@dataclass(frozen=True)
class TerrainDR:
    """Domain randomisation, per episode; every term is off unless a config turns it on."""
    friction: str = opt("off", "tangential friction of the foot contacts drawn from friction_range (off: 1.0)",
                        choices=ONOFF, bitwise=True)
    friction_range: tuple[float, ...] = opt((0.3, 1.2), "uniform range of the foot friction", bitwise=True)
    enc_bias: str = opt("off", "constant joint-encoder bias added to the observed joint angles", choices=ONOFF,
                        bitwise=True)
    enc_bias_range: tuple[float, ...] = opt((-0.01, 0.01), "uniform range of the encoder bias (rad)", bitwise=True)
    com: str = opt("off", "offset of the torso centre of mass", choices=ONOFF, bitwise=True)
    com_range: tuple[float, ...] = opt((0.025, 0.05, 0.05), "half-widths of the uniform torso CoM offset in x, y, z "
                                                            "(m)", bitwise=True)
    obs_noise: str = opt("off", "uniform noise on the proprioception (joint angles 0.01 rad, joint velocities 0.5 "
                                "rad/s, angular velocity 0.2 rad/s, gravity 0.05)", choices=ONOFF, bitwise=True)


@dataclass(frozen=True)
class TerrainConfig:
    family: str = opt("terrain", "task family", choices=("terrain",))
    source: str = opt("basic", "terrain source (registered name; basic = nablapo.tasks.terrain.generator)",
                      bitwise=True)
    types: tuple[str, ...] = opt(("flat", "rough", "stairs"), "terrain types, one row of tiles each", bitwise=True)
    levels: int = opt(10, "levels per type, one tile each", min=1, bitwise=True)
    seed: int = opt(0, "seed of the terrain's random parts (rough-ground bumps)", min=0, bitwise=True)
    tile_length: float = opt(8.0, "tile length along the lane (m)", min=1.0, bitwise=True)
    tile_width: float = opt(4.0, "tile width (m)", min=1.0, bitwise=True)
    pad: float = opt(2.0, "flat start and end pad of a tile (m)", min=0.5, bitwise=True)
    rough_range: tuple[float, ...] = opt((0.02, 0.10), "rough: peak bump amplitude at the first and the last level (m)",
                                         bitwise=True)
    stairs_range: tuple[float, ...] = opt((0.05, 0.23), "stairs: riser height at the first and the last level (m)",
                                          bitwise=True)
    stair_tread: float = opt(0.30, "stairs: tread depth (m)", min=0.1, bitwise=True)
    stair_steps: int = opt(5, "stairs: risers up (and the same down) per tile", min=1, bitwise=True)
    box_sink: float = opt(0.05, "obstacle boxes reach this far below the ground they stand on (no two boxes share a "
                                "face; stairs are nested boxes); 0: boxes stacked on their supports", min=0.0,
                          bitwise=True)
    command: str = opt("lane", "command source (registered name; lane = walk the tile's lane)", bitwise=True)
    cmd_range: tuple[float, ...] = opt((0.5, 1.0), "lane: forward speed command range (m/s), uniform per episode",
                                       bitwise=True)
    lane_exit: str = opt("truncate", "leaving the lane sideways or backwards: truncate (bootstrapped) or terminate",
                         choices=("truncate", "terminate"), bitwise=True)
    time_limit: int = opt(0, "episode length in control steps (0: 1.3 x the lane length at the lowest command)", min=0,
                          bitwise=True)
    clock: str = opt("fixed", "gait clock (registered name; fixed = nablapo.tasks.terrain.hooks.GaitClock)",
                     bitwise=True)
    gait_period: float = opt(0.72, "gait clock: stride period (s)", min=0.1, bitwise=True)
    gait_swing: float = opt(0.4, "gait clock: swing share of a foot's period", min=0.05, max=0.95, bitwise=True)
    gait_period_table: tuple[float, ...] = opt((), "gait clock: (command speed m/s, period s) pairs, linear in between "
                                                   "and held outside, instead of gait_period; empty: fixed period",
                                               bitwise=True)
    clock_gate_steps: int = opt(0, "gait clock: the clock reward is off for this many steps after the commanded "
                                   "velocity changes (0: never off)", min=0, bitwise=True)
    clock_reset_on_command: bool = opt(False, "gait clock: the phase restarts at 0 when the commanded velocity "
                                              "changes", bitwise=True)
    start_rows: str = opt("", "npz of saved start states (TerrainEnv.start_rows: qpos, qvel, warm in world "
                              "coordinates, tile type and level per row); empty: none", bitwise=True)
    start_rows_share: float = opt(0.0, "share of the resets that start from a saved row (its tile, robot state; "
                                       "components reset and sensors re-run) instead of the start pool", min=0.0,
                                  max=1.0, bitwise=True)
    levels_schedule: str = opt("static", "level schedule (registered name; static = no adaptation)", bitwise=True)
    open_levels: int = opt(-1, "static: highest level open to training on every type (-1: all)", bitwise=True)
    holdout_types: tuple[str, ...] = opt((), "types never sampled for training (the evaluation covers them)",
                                         bitwise=True)
    holdout_levels: tuple[str, ...] = opt((), "entries type:level: that type's levels from this one on are never "
                                              "sampled for training", bitwise=True)
    components: tuple[str, ...] = opt((), "extra per-env state components (registered names), after the command and "
                                          "the height scan", bitwise=True)
    extra_terms: tuple[str, ...] = opt((), "extra reward terms (registered names), each name or name:weight",
                                       bitwise=True)
    heights: str = opt("engine", "height-query backend of the sensors: engine = NablaEngine's terrain rays (GPU), "
                                 "source = the terrain source's JAX surface (any device)",
                       choices=("engine", "source"), bitwise=True)
    scan_grad: str = opt("first_order", "gradient of the height scan with respect to the base pose: first_order (the "
                                        "slope of the surface hit) or none", choices=("first_order", "none"),
                         bitwise=True)
    foot_grad: str = opt("first_order", "gradient of the ground heights under and ahead of the soles with respect to "
                                        "the foot positions: first_order or none", choices=("first_order", "none"),
                         bitwise=True)
    physics: str = opt("engine", "simulator backend of training: engine = NablaEngine with a terrain build",
                       choices=("engine",), bitwise=True)
    solver_iterations: int = opt(10, "Newton iterations of the physics solver", min=1, bitwise=True)
    engine: str = opt("forest", "NablaEngine's engine for the G1: forest or tree", choices=("forest", "tree"),
                      bitwise=True)
    engine_normal: int = opt(3, "engine: derivative rule of the self-contact normal (see the tracking family)",
                             choices=(0, 1, 2, 3), bitwise=True)
    engine_clamp_kv: int = opt(0, "engine: actuator-damping rule of force-clamped actuators in the backward",
                               choices=(0, 1), bitwise=True)
    terrain_geoms: str = opt("body", "robot geoms that collide with the terrain: body = every geom with a floor pair, "
                                     "feet = the foot geoms", choices=("body", "feet"), bitwise=True)
    hfield_mode: str = opt("analytic", "heightfield contacts of the terrain build: analytic or native",
                           choices=("analytic", "native"), bitwise=True)
    max_rows: int = opt(320, "constraint-row capacity per world of the terrain build", min=1, bitwise=True)
    pool_size: int = opt(4096, "start states generated for the start pool", min=1, bitwise=True)
    settle_steps: int = opt(5, "control steps of the standing PD controller that settle the start states on the "
                               "nursery tile (0: none)", min=0, bitwise=True)
    hist_len: int = opt(10, "proprioception frames in the policy input", min=1, bitwise=True)
    reward: TerrainReward = group(TerrainReward, "reward weights")
    dr: TerrainDR = group(TerrainDR, "domain randomisation")
