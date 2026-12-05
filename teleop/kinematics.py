"""
Robot-side kinematics used by the retargeter: a private MjData on the hand model, with the
forearm/wrist at zero so the palm frame is the world frame.

Conventions (same as hand/params.py): +X wrist -> fingertips, +Y thumb side, +Z back of hand.
"""
import os
import json
import numpy as np
import mujoco

from hand import build_mjcf

FINGERS4 = ("index", "middle", "ring", "little")
HAND_JOINTS = ([f"{n}_{j}" for n in FINGERS4 for j in ("mcp", "pip", "dip")]
               + ["index_abd", "ring_abd", "little_abd", "thumb_rot", "thumb_flex", "thumb_mcp", "thumb_ip"])
HERE = os.path.dirname(os.path.abspath(__file__))


class HandKinematics:
    def __init__(self, model=None):
        if model is None:
            path = os.path.join(build_mjcf.OUT_DIR, "hand_showcase.xml")
            if not os.path.exists(path):
                os.makedirs(build_mjcf.OUT_DIR, exist_ok=True)
                with open(path, "w") as fh:
                    fh.write(build_mjcf.build("showcase"))
            model = mujoco.MjModel.from_xml_path(path)
        self.m = model
        self.d = mujoco.MjData(model)
        m = model
        self.jid = {n: m.joint(n).id for n in HAND_JOINTS if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0}
        self.qadr = {n: m.jnt_qposadr[j] for n, j in self.jid.items()}
        self.range = {n: tuple(m.jnt_range[j]) for n, j in self.jid.items()}
        self.palm = m.body("palm").id
        self._thumb_table = None

    # ------------------------------------------------------------------ FK
    def fk(self, pose):
        """pose: {joint: rad}. Everything else zero. Returns MjData after kinematics, palm frame."""
        d = self.d
        d.qpos[:] = 0
        for n, v in pose.items():
            if n in self.qadr:
                d.qpos[self.qadr[n]] = v
        mujoco.mj_kinematics(self.m, d)
        # express in the palm frame (identity when forearm/wrist are zero, but be safe)
        return d

    def _to_palm(self, v, point=True):
        d = self.d
        R = d.xmat[self.palm].reshape(3, 3)
        if point:
            v = v - d.xpos[self.palm]
        return R.T @ v

    def body_axis(self, body, axis=0):
        R = self.d.xmat[self.m.body(body).id].reshape(3, 3)
        return self._to_palm(R[:, axis], point=False)

    def body_pos(self, body):
        return self._to_palm(self.d.xpos[self.m.body(body).id])

    def tip(self, finger):
        """Fingertip pad point (palm frame) for the current FK state."""
        s = self.m.site(f"{finger}_tactile").id
        p = self.d.site_xpos[s] + self.d.site_xmat[s].reshape(3, 3) @ np.array([0, 0, -0.006])
        return self._to_palm(p)

    # ------------------------------------------------------------------ thumb lookup
    def thumb_table(self, step_deg=1.0):
        """Metacarpal direction and flexion axis (palm frame) on a (thumb_rot, thumb_flex) grid."""
        if self._thumb_table is None:
            lo_r, hi_r = self.range["thumb_rot"]
            lo_f, hi_f = self.range["thumb_flex"]
            rs = np.arange(lo_r, hi_r + 1e-9, np.radians(step_deg))
            fs = np.arange(lo_f, hi_f + 1e-9, np.radians(step_deg))
            dirs, yax, ang = [], [], []
            for r in rs:
                for f in fs:
                    self.fk({"thumb_rot": r, "thumb_flex": f})
                    dirs.append(self.body_axis("thumb_meta", 0))
                    yax.append(self.body_axis("thumb_meta", 1))
                    ang.append((r, f))
            self._thumb_table = (np.array(dirs), np.array(yax), np.array(ang))
        return self._thumb_table

    def thumb_from_direction(self, u, bends=(), prev=None, w_plane=1.0, w_prev=0.002):
        """Robot (thumb_rot, thumb_flex) that best explains the human thumb.

        u      unit direction of the human metacarpal (palm frame)
        bends  unit directions of the next bones: the robot's MCP/IP flex about the metacarpal's
               y axis, so these should lie in the plane normal to it. That resolves the twist of
               the thumb, which the metacarpal direction alone leaves ambiguous.
        prev   previous (rot, flex): a small pull toward it keeps the solution continuous."""
        dirs, yax, ang = self.thumb_table()
        cost = 1.0 - dirs @ u
        for b in bends:
            cost = cost + w_plane * (yax @ b) ** 2
        if prev is not None:
            cost = cost + w_prev * np.sum((ang - np.asarray(prev)) ** 2, 1)
        k = int(np.argmin(cost))
        return ang[k], yax[k], float(dirs[k] @ u)


def pinch_poses(cache=os.path.join(HERE, "pinch_poses.json"), rebuild=False):
    """Thumb-to-fingertip pinch pose for each finger (radians), solved once and cached."""
    if os.path.exists(cache) and not rebuild:
        with open(cache) as fh:
            return {k: {j: float(v) for j, v in p.items()} for k, p in json.load(fh).items()}
    import sys
    sys.path.insert(0, os.path.dirname(HERE))
    from tools_pinch import solve
    out = {}
    xml = os.path.join(build_mjcf.OUT_DIR, "hand_showcase.xml")
    for f in FINGERS4:
        pose, gap, dot = solve(xml=xml, finger=f, seeds=24)
        out[f] = {k: float(v) for k, v in pose.items()}
        print(f"  pinch {f}: gap {gap * 1000:.1f} mm, pads facing {dot:+.2f}")
    with open(cache, "w") as fh:
        json.dump(out, fh, indent=1)
    return out
