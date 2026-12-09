"""Build the MuJoCo model: Allegro hand (palm down) + cylinder (hinge or free).

The hand comes from MuJoCo Menagerie. Instead of hard-coding how the Menagerie
file orients the palm, we compute the palm normal from the hand's own kinematics
(fingertips move toward the palm side when the fingers close) and rotate the hand
so the palm faces world -z (down) and the fingers point along +x.
"""
import os

import mujoco
import numpy as np

from .geometry import mat_to_quat, palm_down_rotation

CYL = "cylinder"


# ---------------------------------------------------------------- MjSpec compat
def _spec_from_file(path):
    if hasattr(mujoco.MjSpec, "from_file"):
        return mujoco.MjSpec.from_file(path)
    spec = mujoco.MjSpec()
    spec.from_file(path)
    return spec


def _spec_body(spec, name):
    for fn in ("body", "find_body"):
        f = getattr(spec, fn, None)
        if f is not None:
            b = f(name)
            if b is not None:
                return b
    raise KeyError(f"body '{name}' not found in spec")


def _clear_keyframes(spec):
    """Menagerie keyframes would no longer match nq once the cylinder is added."""
    for key in list(getattr(spec, "keys", []) or []):
        for attempt in (lambda: spec.delete(key), lambda: key.delete()):
            try:
                attempt()
                break
            except Exception:
                continue
        else:
            try:
                key.qpos = []
                key.qvel = []
                key.ctrl = []
                key.act = []
            except Exception:
                pass


# ---------------------------------------------------------------- hand structure
class HandInfo:
    """Fingers, fingertips and actuators of the hand, discovered from the model tree."""

    def __init__(self, model):
        self.model = model
        nb = model.nbody
        parent = model.body_parentid
        names = [model.body(i).name for i in range(nb)]

        def subtree(b):
            out = [b]
            for i in range(nb):
                j = i
                while j > 0 and j != b:
                    j = parent[j]
                if j == b and i != b:
                    out.append(i)
            return out

        def depth(b):
            d = 0
            while b > 0:
                b = parent[b]
                d += 1
            return d

        roots = [i for i in range(1, nb) if parent[i] == 0 and names[i] != CYL]
        self.palm = max(roots, key=lambda b: len(subtree(b)))
        self.palm_name = names[self.palm]

        jnt_bodies = set(model.jnt_bodyid.tolist())
        self.fingers = []  # list of body-id lists
        for r in [i for i in range(nb) if parent[i] == self.palm]:
            bodies = subtree(r)
            if any(b in jnt_bodies for b in bodies):
                self.fingers.append(bodies)
        self.tip_bodies = [max(f, key=depth) for f in self.fingers]

        is_th = [any(("th" in names[b].lower()) for b in f) for f in self.fingers]
        if sum(is_th) == 1:
            self.thumb = is_th.index(True)
        else:  # fallback: the finger whose base is farthest from the other bases
            base = np.array([model.body_pos[f[0]] for f in self.fingers])
            dist = [np.linalg.norm(base[i] - np.delete(base, i, 0).mean(0)) for i in range(len(base))]
            self.thumb = int(np.argmax(dist))

        self.body_finger = {b: k for k, f in enumerate(self.fingers) for b in f}

        nu = model.nu
        self.act_joint = model.actuator_trnid[:, 0].copy()
        self.act_qadr = model.jnt_qposadr[self.act_joint].copy()
        lo, hi = model.actuator_ctrlrange[:, 0].copy(), model.actuator_ctrlrange[:, 1].copy()
        for a in range(nu):
            if not model.actuator_ctrllimited[a]:
                lo[a], hi[a] = model.jnt_range[self.act_joint[a]]
        self.ctrl_lo, self.ctrl_hi = lo, hi
        self.act_finger = np.array([self.body_finger.get(model.jnt_bodyid[j], -1) for j in self.act_joint])
        self.act_rank = np.zeros(nu, int)
        for k in range(len(self.fingers)):
            idx = [a for a in range(nu) if self.act_finger[a] == k]
            idx.sort(key=lambda a: (depth(model.jnt_bodyid[self.act_joint[a]]), self.act_joint[a]))
            for r, a in enumerate(idx):
                self.act_rank[a] = r
        self.abduction = np.abs(lo + hi) < 0.2 * (hi - lo)
        self.is_thumb = self.act_finger == self.thumb
        self.thumb_base = self.is_thumb & (self.act_rank == 0)

    def pose(self, alpha_f, alpha_th, alpha_th0=0.9):
        """Joint targets: flexion joints at a fraction alpha of their range, abduction at 0."""
        lo, hi = self.ctrl_lo, self.ctrl_hi
        u = lo + alpha_f * (hi - lo)
        u = np.where(self.is_thumb, lo + alpha_th * (hi - lo), u)
        u = np.where(self.abduction & ~self.is_thumb, np.clip(0.0, lo, hi), u)
        u = np.where(self.thumb_base, lo + alpha_th0 * (hi - lo), u)
        return u

    def finger_of_geom(self, g):
        return self.body_finger.get(int(self.model.geom_bodyid[g]), -1)


def _palm_axes(model, info):
    """Palm normal and finger direction, both in the palm body frame."""
    d = mujoco.MjData(model)
    fingers = [k for k in range(len(info.fingers)) if k != info.thumb]

    def tips_local(u):
        mujoco.mj_resetData(model, d)
        d.qpos[info.act_qadr] = u
        mujoco.mj_kinematics(model, d)
        R = d.xmat[info.palm].reshape(3, 3)
        p = d.xpos[info.palm]
        tips = d.xipos[[info.tip_bodies[k] for k in fingers]]
        return (tips - p) @ R

    open_ = tips_local(info.pose(0.05, 0.05, 0.5)).mean(0)
    closed = tips_local(info.pose(0.75, 0.05, 0.5)).mean(0)
    f = open_ / np.linalg.norm(open_)
    n = closed - open_
    n = n - np.dot(n, f) * f
    return n / np.linalg.norm(n), f


def _tip_radius(model, tip_bodies):
    """Fingertip pad radius: sphere/capsule radius of the colliding geoms on the tip bodies."""
    G = mujoco.mjtGeom
    radii = []
    for b in tip_bodies:
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != b or (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0):
                continue
            if model.geom_type[g] in (G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER):
                radii.append(model.geom_size[g, 0])
            else:
                radii.append(min(model.geom_rbound[g], 0.015))
    return float(np.mean(radii)) if radii else 0.01


# ---------------------------------------------------------------- build
def build_model(cfg, kind="free", center=None):
    """Return (model, info). kind: 'free' (6-DoF), 'slide' (vertical slide + hinge) or 'hinge'."""
    hand_xml = cfg["hand_xml"]
    if not os.path.isfile(hand_xml):
        raise FileNotFoundError(
            f"{hand_xml} not found. Clone MuJoCo Menagerie into third_party/ (see README).")
    spec = _spec_from_file(hand_xml)
    _clear_keyframes(spec)
    m0 = spec.compile()
    info0 = HandInfo(m0)

    # --- palm down
    n, f = _palm_axes(m0, info0)
    R = palm_down_rotation(n, f)
    palm = _spec_body(spec, info0.palm_name)
    try:
        palm.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
    except Exception:
        pass
    palm.quat = mat_to_quat(R)
    H = cfg["hand"]["palm_height"]
    palm.pos = [0.0, 0.0, H]

    # --- fingertip sites at each tip body's centre of mass
    for i, b in enumerate(info0.tip_bodies):
        body = _spec_body(spec, m0.body(b).name)
        body.add_site(name=f"tip{i}", pos=m0.body_ipos[b].tolist(), size=[0.004, 0, 0],
                      rgba=[1, 0.2, 0.2, 1])

    # --- cylinder
    c = cfg["cylinder"]
    r, hh = c["radius"], c["half_height"]
    if center is None:
        center = [0.05, 0.0, H - 0.08]
    cyl = spec.worldbody.add_body(name=CYL, pos=list(map(float, center)))
    if kind == "hinge":
        cyl.add_joint(name="cyl_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                      damping=c.get("hinge_damping", 0.0005))
    elif kind == "slide":  # vertical slide + rotation about z: can slip down and fall, cannot tip
        cyl.add_joint(name="cyl_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
        cyl.add_joint(name="cyl_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                      damping=c.get("hinge_damping", 0.0005))
    elif kind == "free":
        if hasattr(cyl, "add_freejoint"):
            cyl.add_freejoint(name="cyl_free")
        else:
            cyl.add_joint(name="cyl_free", type=mujoco.mjtJoint.mjJNT_FREE)
    else:
        raise ValueError(kind)
    shape = c.get("shape", "cylinder")
    common = dict(friction=list(c["friction"]), condim=int(c.get("condim", 4)), rgba=[0.25, 0.55, 0.9, 1])
    if shape == "cylinder":
        cyl.add_geom(name=CYL, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, hh, 0], mass=c["mass"], **common)
        circum = r
    elif shape == "box":      # square prism, faces at distance r from the axis
        cyl.add_geom(name=CYL, type=mujoco.mjtGeom.mjGEOM_BOX, size=[r, r, hh], mass=c["mass"], **common)
        circum = r * np.sqrt(2)
    elif shape == "hexagon":  # hexagonal prism (apothem r) as the union of three rotated boxes
        R = r / np.cos(np.pi / 6)
        for k in range(3):
            a = k * np.pi / 3
            cyl.add_geom(name=CYL if k == 0 else f"{CYL}_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=[r, R / 2, hh], quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)],
                         mass=c["mass"] / 3, **common)
        circum = R
    else:
        raise ValueError(f"unknown shape '{shape}' (cylinder, box, hexagon)")
    # visual stripe so the rotation is visible in videos (no collision, no mass)
    cyl.add_geom(name="cyl_marker", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.003, 0.006, 0.9 * hh],
                 pos=[r, 0, 0], contype=0, conaffinity=0, density=0, rgba=[0.95, 0.6, 0.1, 1])

    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.05],
                            rgba=[0.85, 0.85, 0.85, 1])
    try:
        spec.worldbody.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1])
    except Exception:
        pass

    # --- sensors (layout documented in cost.py)
    S, O = mujoco.mjtSensor, mujoco.mjtObj
    spec.add_sensor(name="cyl_pos", type=S.mjSENS_FRAMEPOS, objtype=O.mjOBJ_XBODY, objname=CYL)
    spec.add_sensor(name="cyl_quat", type=S.mjSENS_FRAMEQUAT, objtype=O.mjOBJ_XBODY, objname=CYL)
    spec.add_sensor(name="cyl_angvel", type=S.mjSENS_FRAMEANGVEL, objtype=O.mjOBJ_XBODY, objname=CYL)
    for i in range(len(info0.tip_bodies)):
        spec.add_sensor(name=f"tip{i}_pos", type=S.mjSENS_FRAMEPOS, objtype=O.mjOBJ_SITE, objname=f"tip{i}")

    # --- physics options
    s = cfg["sim"]
    spec.option.timestep = s["timestep"]
    spec.option.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + s["integrator"].upper())
    spec.option.cone = getattr(mujoco.mjtCone, "mjCONE_" + s["cone"].upper())
    spec.option.impratio = s["impratio"]
    spec.option.gravity = [0.0, 0.0, -s["gravity"]]

    model = spec.compile()

    k = cfg["hand"].get("kp_scale", 1.0)
    if k != 1.0:  # stiffer position servos (gain and bias both scale with kp)
        model.actuator_gainprm[:, 0] *= k
        model.actuator_biasprm[:, 1] *= k
    fr = cfg["hand"].get("force_scale", 1.0)
    if fr != 1.0:
        model.actuator_forcerange[:] *= fr

    info = HandInfo(model)
    info.n_tips = len(info.tip_bodies)
    info.tip_radius = _tip_radius(model, info.tip_bodies)
    info.cyl_body = model.body(CYL).id
    info.cyl_geom = model.geom(CYL).id
    info.obj_geoms = {g for g in range(model.ngeom)
                      if model.geom_bodyid[g] == info.cyl_body and model.geom_contype[g] != 0}
    info.shape = shape
    info.contact_radius = 0.5 * (r + circum)  # used by the contact cost for non-round shapes
    info.kind = kind
    expected = 10 + 3 * info.n_tips
    if model.nsensordata != expected:
        raise RuntimeError(f"sensor layout mismatch: {model.nsensordata} != {expected}")
    return model, info
