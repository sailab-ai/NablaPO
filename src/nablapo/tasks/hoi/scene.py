"""The G1 + box scene of the hoi family: the mjlab G1 (tasks.g1.robot, all 29 joints) and one free box with explicit
contact pairs between the box and the floor and between the box and every robot collision geom.

Visual meshes and keyframes are dropped (mesh geoms carry no mass; the bodies have explicit inertials). The PD gains,
damping and the widened setpoint range are those of the tracking family (tasks.g1.model). The box is a box primitive
with a free joint; its size, centre and axes in the body frame are the object's geometry (ObjectSpec), its mass, the
box-floor and robot-box friction are scene options.

OmniRetarget's `largebox` object (OMOMO) is modelled by the minimum-volume oriented box of its mesh
(models/largebox/largebox.obj): half sizes BOX_HALF, centre BOX_CENTER and axes BOX_QUAT in the object frame.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from ..g1 import model as g1
from ..g1 import robot

BOX_HALF = (0.16887, 0.16228, 0.18169)
BOX_CENTER = (0.00055, -0.00205, 0.0086)
BOX_QUAT = (0.09049, 0.51766, 0.85052, -0.02134)  # w x y z
BOX_BODY, BOX_GEOM, BOX_JOINT, FLOOR = "box", "box_collision", "box_free", "floor"


def build_spec(scene_xml, *, iterations, box_mass, box_floor_mu, box_robot_mu, box_half=BOX_HALF,
               box_center=BOX_CENTER, box_quat=BOX_QUAT):
    """MjSpec of the scene (the box body after the robot: qpos = robot (7 + nu), box (7); qvel = robot (6 + nu), box
    (6)). The solver iterations, box mass and friction come from the task config (HoiConfig)."""
    spec = robot.build_spec(scene_xml)
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            spec.delete(g)
    for me in list(spec.meshes):
        spec.delete(me)
    for k in list(spec.keys):
        spec.delete(k)
    for j in spec.joints:  # robot.finish, on the spec
        j.frictionloss = 0.0
        j.solref_limit = list(robot.SOLREF)
        j.solimp_limit = list(robot.SOLIMP)
    spec.option.timestep = g1.TIMESTEP
    spec.option.iterations = int(iterations)
    body = spec.worldbody.add_body(name=BOX_BODY, pos=[1.0, 0.0, box_half[2]])
    body.add_freejoint(name=BOX_JOINT)
    body.add_geom(name=BOX_GEOM, type=mujoco.mjtGeom.mjGEOM_BOX, size=list(box_half), pos=list(box_center),
                  quat=list(box_quat), mass=float(box_mass), contype=0, conaffinity=0, condim=3)
    m0 = spec.compile()
    geoms = [m0.geom(g).name for g in range(m0.ngeom)
             if m0.geom(g).name.endswith("_collision") and m0.geom(g).name != BOX_GEOM]

    def pair(name, g1_, g2_, mu):
        spec.add_pair(name=name, geomname1=g1_, geomname2=g2_, condim=3, friction=[mu, mu, 0.005, 0.0001, 0.0001],
                      solref=list(robot.SOLREF), solimp=list(robot.SOLIMP))

    pair("box__floor", FLOOR, BOX_GEOM, box_floor_mu)
    for n in geoms:  # geom2 = the box: the contact force is the force on the box
        pair(f"{n}__box", n, BOX_GEOM, box_robot_mu)
    m0 = spec.compile()
    for i, a in enumerate(spec.actuators):  # tasks.g1.model.build_model and robot.widen_ctrlrange, on the spec
        jid = int(m0.actuator_trnid[i, 0])
        arm = float(m0.dof_armature[m0.jnt_dofadr[jid]])
        kp = arm * g1.OMEGA ** 2
        gp, bp = np.array(a.gainprm), np.array(a.biasprm)
        gp[0], bp[1], bp[2] = kp, -kp, -2.0 * 2.0 * arm * g1.OMEGA
        a.gainprm, a.biasprm = gp, bp
        ext = float(m0.jnt_actfrcrange[jid, 1]) / kp
        a.inheritrange = 0.0
        a.ctrllimited = 1
        a.ctrlrange = [float(m0.jnt_range[jid, 0]) - ext, float(m0.jnt_range[jid, 1]) + ext]
    return spec


@dataclass
class Scene:
    model: mujoco.MjModel    # the physics model (NablaEngine's conversion)
    mc: mujoco.MjModel       # the source model (the same qpos / qvel layout), for kinematics and geometry
    xml: str

    @property
    def nu(self):
        return int(self.model.nu)

    @property
    def box_qadr(self):
        return int(self.model.jnt_qposadr[self.model.joint(BOX_JOINT).id])

    @property
    def box_dadr(self):
        return int(self.model.jnt_dofadr[self.model.joint(BOX_JOINT).id])

    def pair_source(self):
        """(npair,) int: 0 robot-robot, 1 robot-object, 2 object-floor, 3 robot-floor."""
        m = self.model
        box, floor = m.geom(BOX_GEOM).id, m.geom(FLOOR).id
        out = np.zeros(m.npair, np.int32)
        for p in range(m.npair):
            g = {int(m.pair_geom1[p]), int(m.pair_geom2[p])}
            out[p] = (2 if floor in g else 1) if box in g else (3 if floor in g else 0)
        return out


def scene_options(cfg):
    """build_spec's keyword arguments from a HoiConfig."""
    return dict(iterations=cfg.solver_iterations, box_mass=cfg.object_mass, box_floor_mu=cfg.object_floor_mu,
                box_robot_mu=cfg.object_robot_mu)


def build_scene(scene_xml, cfg):
    """The scene of a HoiConfig converted for NablaEngine (nablaengine.envs.convert.to_engine) and its source model."""
    from nablaengine.envs import convert
    iterations = cfg.solver_iterations
    xml = build_spec(scene_xml, **scene_options(cfg)).to_xml()
    conv = convert.to_engine(xml)
    m, mc = conv.model, conv.original
    m.opt.iterations = mc.opt.iterations = int(iterations)
    return Scene(m, mc, xml)


def wm_proxy_model(scene_xml, cfg):
    """The world model's layout model: the scene with the box's free joint replaced by three slides and three hinges
    (box position, then its rotation vector), so that the robot's free root is the only free joint."""
    spec = build_spec(scene_xml, **scene_options(cfg))
    b = spec.body(BOX_BODY)
    spec.delete(spec.joint(BOX_JOINT))
    for k, ax in enumerate(np.eye(3)):
        b.add_joint(name=f"box_slide_{k}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=list(ax))
    for k, ax in enumerate(np.eye(3)):
        b.add_joint(name=f"box_hinge_{k}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=list(ax))
    return spec.compile()
