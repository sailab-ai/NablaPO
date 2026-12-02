# Joystick demo: reward terms and their approval items

Config: `configs/demos/joystick_early.toml`. Every term below is computed per control step and multiplied by
dt = 0.02 s and its weight (`[task.reward]`); code defaults are 0 (off). Notation: c = (c_x, c_y, c_wz) the command,
v the pelvis velocity in the heading frame, w_z the yaw rate, "walking rows" = nonzero command, "still" = zero command,
q0 the default pose, z_foot the ankle height above standing, contact c_f = sigmoid((0.01 - lowest sole point) / 0.003)
(a foot is in swing only when the whole sole is off the floor), s_f the gait clock's stance indicator, h* the gait's
lift target (low-lift table x the segment's lift multiplier), p_f the swing progress.

Approval items (owner, 2026-11-25):

- **A** gait clock and the human step-frequency / foot-lift tables, including the velocity error averaged over the last stride period on steady rows,
  full-foot-off swing and tiny commands;
- **B** arm-term group: envelope, common-mode lateral hand speed, anti-phase swing, elbow follows shoulder, their ramp,
  the arm-to-body distance penalty;
- **C** anti-trip / symmetry: ankle spacing, steady-walking mirror loss 0.1, torque saturation;
- **D** learner: the ∇PO core with the flat schedule (constant step, no boost, no per-weight step control).

Approval item (owner, 2026-11-29):

- **E** the task's base definition: command tracking (`v_lin`, `v_yaw`, `v_yaw_fine`), posture (`v_upright`,
  `v_height`, `v_pose_upper`, `v_pose_leg`), foot terms (`v_slip`, `v_clear`, `v_flight`, `v_impact`), `action_rate`,
  `joint_limit`, the value bound and the |qvel| > 100 termination. `v_impact` penalises the absolute downward foot
  speed near the floor (not a landing impact measured relative to the centre of mass).

| Term | Formula (value before dt x weight) | Weight | Item |
|---|---|---|---|
| `v_lin` | exp(-\|c_xy - v_xy\|^2 / 0.25^2) | 1.5 | E |
| `v_lin_fine` | exp(-\|c_xy - v'\|^2 / s_v^2), s_v = min(0.03 + 0.25 \|c_xy\|, 0.08); v' = displacement over the last stride period / its time once the command is held >= 1 stride period, else v_xy | 0.5 | A (velocity averaged over the last stride period) |
| `v_yaw` | exp(-(c_wz - w_z)^2 / 0.3^2) | 0.75 | E |
| `v_yaw_fine` | exp(-(c_wz - w_z)^2 / s_w^2), s_w = min(0.05 + 0.25 \|c_wz\|, 0.1) | 0.25 | E |
| `v_upright` | exp(-\|g_xy\|^2 / 0.15^2), g gravity in the torso frame | 0.5 | E |
| `v_height` | exp(-(z - z_stand)^2 / 0.08^2) | 0.25 | E |
| `v_pose_upper` | still rows only: exp(-mean_upper (q - q0)^2 / 0.25^2) | 0.5 | E |
| `v_pose_leg` | exp(-mean_leg (q - q0)^2 / s^2), s = 0.15 still, 0.5 walking | 0.5 | E |
| `v_slip` | sum_f c_f \|v_foot,xy\|^2 | -1 | E (contact test A) |
| `v_clear` | walking: m sum_f relu(h* - z_foot)^2 \|v_foot,xy\|, m = clip(\|c_xy\|/0.3 + \|c_wz\|/0.6, 0, 1) | -20 | E (lift table A) |
| `v_flight` | prod_f (1 - c_f) | -1 | E |
| `v_impact` | sum_f sigmoid((0.04 - z_foot)/0.01) relu(-v_foot,z)^2 | -2 | E |
| `v_gait` | walking: mean_f (s_f c_f + (1 - s_f)(1 - c_f)) | 1.0 | A |
| `v_swing_h` | walking: mean_f (1 - s_f) exp(-(z_foot - h* sin(pi p_f))^2 / 0.02^2) | 0.5 | A |
| `v_sep` | relu(0.13 - d_y)^2, d_y left - right ankle spacing (heading frame) | -100 | C |
| `v_arm_body` | sum_pairs clip((0.04 - d)/0.04, 0, 2)^2, d arm-capsule (elbow, wrist, hand) to pelvis / hip / thigh capsule distance | -2 | B |
| `v_arm_env` | ramp x sum_hands (relu(y_out - 0.26)/0.10)^2, y_out outward hand offset from the pelvis | -0.8 | B |
| `v_arm_latcm` | ramp x walking: (mean lateral hand velocity relative to the pelvis)^2 | -1 | B |
| `v_arm_swing` | ramp x walking: 1 - exp(-((d_sh - sg(-0.7 d_hip))/0.5)^2), d = left - right pitch | -0.4 | B |
| `v_arm_elbow` | ramp x walking: (1 - exp(-((d_el - sg(0.5 d_sh - 0.03 d_sh'))/0.5)^2) + 1 - exp(-((e - 0.68)/0.3)^2)) / 2 | -2 | B |
| ramp | linear 0 -> 1 over updates 2000-6000 on the four terms above | - | B |
| `sat` | sum_j relu(\|tau_j\|/tau_max,j - 0.8)^2, tau the PD torque of the applied setpoint | -2 | C |
| `action_rate` | sum (a_t - a_{t-1})^2 | -0.1 | E |
| `joint_limit` | sum relu beyond 90 % of the joint range | -2 | E |
| `term_pen` | termination penalty, weight 2, offsets 0.08 / 0.10 (height, tilt) | 2 | D (technique block of ∇Mimic) |
| `v_arm_pose` | walking: 1 - exp(-mean (q - q_ref)^2 / 0.25^2) over shoulder roll / yaw and wrists | **0 (off)** | not approved; implemented, off |

Task settings that are not reward terms: commands (vx -0.8..1.2 m/s, vy +-0.5 m/s, wz +-1.2 rad/s; 20 % zero, 40 % slow
band, each axis zeroed with p 0.3, 10 % tiny one-axis commands: item A; held 2-6 s); gait multipliers per segment
(30 % table gait, else log-uniform cadence 0.75-1.3, lift 0.6-1.6, double support 0.3-2.0; part of the gait-clock
interface in the goal: item A); the eight generic DR terms (brief); learner: PODS targets, cotangent clip 3, replay
starts, pre-state critic, actor EMA 0.999, bf16 products, value bound, mirror loss 0.1 on steady walking rows (C), a
100-update warmup then constant learning rate and target step (D), Adam on the actor (D); termination also at |qvel| > 100 (E).

Every term of the demo maps to an approved item; `v_arm_pose` is implemented, off and not approved.

Left out of the demo: terms and goal inputs that are constant in a standing-start joystick task (emergency stop, lift,
safety strap and settle terms; constant standing reference frames, a torso-tilt anchor and mode / emergency-stop goal
bits); the goal here is the 8-d command / clock / gait-target part.
