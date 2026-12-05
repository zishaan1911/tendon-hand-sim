"""
Grasp planner for the palm-down hand on the gantry (teleop / pick scenes).

Given an object (sphere, upright cylinder or box) at a known pose, find the gantry offset and
the joint angles at which:
  * the five fingertip pads touch the surface (signed distance ~ 0),
  * the thumb opposes the fingers (contact normals point at each other: force closure),
  * contacts sit at or below the object's centre, so closing lifts rather than squeezes it out,
  * no finger, the palm or the thumb goes into the object or the table.
Solved with L-BFGS-B over 15 variables using MuJoCo forward kinematics (no dynamics).

The returned grasp is a CONTACT pose. The demo commands a pose a little beyond it (SQUEEZE),
and the firmware's contact-force limit decides how hard the fingers actually press.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

D = math.pi / 180
FING = ("index", "middle", "ring", "little")
SQUEEZE = 18.0           # deg commanded past contact on each flexion joint


def sdf(p, shape):
    kind, c, size = shape["kind"], np.asarray(shape["pos"]), shape["size"]
    q = p - c
    if kind == "sphere":
        return np.linalg.norm(q) - size[0]
    if kind == "cylinder":                    # upright, size = (radius, half height)
        dr = math.hypot(q[0], q[1]) - size[0]
        dz = abs(q[2]) - size[1]
        return min(max(dr, dz), 0.0) + math.hypot(max(dr, 0.0), max(dz, 0.0))
    if kind == "box":                         # axis-aligned, size = half extents
        d = np.abs(q) - np.asarray(size)
        return min(max(d[0], d[1], d[2]), 0.0) + np.linalg.norm(np.maximum(d, 0.0))
    raise ValueError(kind)


def normal(p, shape, h=1e-4):
    g = np.array([(sdf(p + h * e, shape) - sdf(p - h * e, shape)) / (2 * h) for e in np.eye(3)])
    return g / max(np.linalg.norm(g), 1e-9)


class Planner:
    VARS = ["gx", "gy", "gz"] + [f"{f}_{j}" for f in FING for j in ("mcp", "pip")] + \
           ["spread", "thumb_rot", "thumb_flex", "thumb_mcp", "thumb_ip"]

    def __init__(self, model=None):
        import mujoco
        from hand import build_mjcf
        if model is None:
            model = mujoco.MjModel.from_xml_string(build_mjcf.build("teleop"))
        self.mj = mujoco
        self.m = model
        self.d = mujoco.MjData(model)
        m = model
        self.qadr = {j: m.jnt_qposadr[m.joint(j).id] for j in
                     [f"{f}_{k}" for f in FING for k in ("mcp", "pip", "dip")] +
                     ["index_abd", "ring_abd", "little_abd", "thumb_rot", "thumb_flex", "thumb_mcp", "thumb_ip",
                      "gantry_x", "gantry_y", "gantry_z", "forearm_roll"]}
        self.rng = {j: tuple(m.jnt_range[m.joint(j).id]) for j in self.qadr}
        self.tip_sites = {f: m.site(f"{f}_tactile").id for f in ("thumb",) + FING}
        # points that must stay outside the object: palm pad corners and every phalanx midpoint
        self.body_ids = {b: m.body(b).id for b in
                         [f"{f}_{s}" for f in FING for s in ("prox", "mid", "dist")] + ["thumb_meta", "thumb_prox", "thumb_dist", "palm"]}
        self.pad = m.geom("palm_pad").id
        self.roll = 0.0
        self.side = False

    def bounds(self):
        b = []
        for v in self.VARS:
            if v == "gx":
                b.append(self.rng["gantry_x"])
            elif v == "gy":
                b.append(self.rng["gantry_y"])
            elif v == "gz":
                b.append(self.rng["gantry_z"])
            elif v == "spread":
                b.append((0.0, 1.0))
            else:
                b.append(self.rng[v])
        return b

    def pose(self, x):
        v = dict(zip(self.VARS, x))
        p = {}
        for f in FING:
            p[f"{f}_mcp"] = v[f"{f}_mcp"]
            p[f"{f}_pip"] = v[f"{f}_pip"]
            p[f"{f}_dip"] = min(0.75 * v[f"{f}_pip"], self.rng[f"{f}_dip"][1])
        s = v["spread"]
        p.update(index_abd=18 * D * s, ring_abd=-10 * D * s, little_abd=-22 * D * s)
        for j in ("thumb_rot", "thumb_flex", "thumb_mcp", "thumb_ip"):
            p[j] = v[j]
        return p, (v["gx"], v["gy"], v["gz"])

    def fk(self, x):
        p, g = self.pose(x)
        d = self.d
        d.qpos[:] = self.m.qpos0
        for j, val in p.items():
            d.qpos[self.qadr[j]] = val
        for a, val in zip("xyz", g):
            d.qpos[self.qadr[f"gantry_{a}"]] = val
        d.qpos[self.qadr["forearm_roll"]] = self.roll
        self.mj.mj_kinematics(self.m, d)
        return d

    def tip(self, f):
        s = self.tip_sites[f]
        return self.d.site_xpos[s] + self.d.site_xmat[s].reshape(3, 3) @ np.array([0, 0, -0.006])

    def cost(self, x, shape, nat):
        d = self.fk(x)
        c = np.asarray(shape["pos"])
        J = 0.0
        tips = {f: self.tip(f) for f in ("thumb",) + FING}
        ns = {}
        for f, p in tips.items():
            sd = sdf(p, shape)
            w = 3e4 if f in ("thumb", "index", "middle") else 1e4
            J += w * sd * sd
            ns[f] = normal(p, shape)
            if not self.side:
                # top grasp: contacts at/below the centre, or for tall objects within reach of the top
                z_top = c[2] + (shape["size"][1] if shape["kind"] == "cylinder" else shape["size"][-1])
                z_ok = max(c[2], z_top - 0.035)
                J += 4e3 * max(p[2] - z_ok - 0.004, 0.0) ** 2
            else:
                J += 4e3 * (p[2] - c[2] - 0.01) ** 2               # side grasp: around mid-height
            J += 1e5 * max(0.004 - p[2], 0.0) ** 2                 # stay off the table
        nf = sum(ns[f] for f in FING) / 4
        J += 2.0 * (1.0 + float(np.dot(ns["thumb"], nf / max(np.linalg.norm(nf), 1e-9))))   # opposition
        for b in self.body_ids.values():                            # no part inside the object
            sd = sdf(d.xpos[b], shape)
            J += 1e5 * max(0.006 - sd, 0.0) ** 2
        pad = d.geom_xpos[self.pad] - d.geom_xmat[self.pad].reshape(3, 3)[:, 2] * 0.004
        J += 1e5 * max(0.002 - sdf(pad, shape), 0.0) ** 2
        J += nat * float(np.sum((np.asarray(x[3:]) - self._x0[3:]) ** 2))
        return J

    def solve(self, shape, seeds=8, nat=0.02, verbose=False, roll_deg=0.0):
        """roll_deg = 0: top-down grasp (palm down). roll_deg = 90: side grasp, palm facing +Y,
        the hand beside the object (how you pick up a glass)."""
        from scipy.optimize import minimize
        c = np.asarray(shape["pos"])
        self.roll = math.radians(roll_deg)
        self.side = abs(roll_deg) > 45
        b = self.bounds()
        lo = np.array([a for a, _ in b]); hi = np.array([z for _, z in b])
        if self.side:
            # palm pad (beside the forearm axis after the roll) a little off the object's -Y side
            base = np.array([c[0] - 0.090, c[1] - 0.060, c[2] + 0.01 - 0.195] + [40 * D, 40 * D] * 4 + [0.0, 80 * D, 10 * D, 20 * D, 20 * D])
        else:
            # start: palm centre (x ~ 0.065 + 0.02 at home) over the object, fingers half curled, thumb opposed
            base = np.array([c[0] - 0.085, c[1] + 0.006, -0.10] + [40 * D, 40 * D] * 4 + [0.3, 80 * D, 10 * D, 20 * D, 20 * D])
        base = np.clip(base, lo, hi)
        self._x0 = base.copy()
        best = None
        rng = np.random.default_rng(0)
        for k in range(seeds):
            x0 = np.clip(base + (rng.normal(0, 1, len(base)) * np.r_[0.01, 0.01, 0.02, [15 * D] * 8, 0.2, [15 * D] * 4] if k else 0), lo, hi)
            r = minimize(self.cost, x0, args=(shape, nat), bounds=b, method="L-BFGS-B", options={"maxiter": 400})
            if best is None or r.fun < best.fun:
                best = r
            if verbose:
                print(f"  seed {k}: cost {r.fun:.4f}")
        self.fk(best.x)
        report = {f: round(sdf(self.tip(f), shape) * 1000, 1) for f in ("thumb",) + FING}
        pose, g = self.pose(best.x)
        return pose, g, best.fun, report

    def body_clear(self, others):
        """Smallest distance (m) from any hand body origin to other objects' surfaces (for checks)."""
        return min(sdf(self.d.xpos[b], o) for b in self.body_ids.values() for o in others)


def squeeze(pose, deg=SQUEEZE):
    """Command a little past the contact pose: the contact-force limit sets the actual grip."""
    out = dict(pose)
    for f in FING:
        for j in ("mcp", "pip"):
            out[f"{f}_{j}"] = pose[f"{f}_{j}"] + deg * D
        out[f"{f}_dip"] = pose[f"{f}_dip"] + 0.75 * deg * D
    out["thumb_mcp"] = pose["thumb_mcp"] + deg * D
    out["thumb_ip"] = pose["thumb_ip"] + deg * D
    out["thumb_flex"] = pose["thumb_flex"] + 0.5 * deg * D
    return out


def opened(pose, deg=30.0):
    """Pre-grasp: same thumb opposition, fingers and thumb opened up."""
    out = dict(pose)
    for f in FING:
        out[f"{f}_mcp"] = max(pose[f"{f}_mcp"] - deg * D, 0.0)
        out[f"{f}_pip"] = max(pose[f"{f}_pip"] - deg * D, 0.0)
        out[f"{f}_dip"] = 0.75 * out[f"{f}_pip"]
    out["thumb_mcp"] = pose["thumb_mcp"] - deg * D
    out["thumb_ip"] = pose["thumb_ip"] - 0.5 * deg * D
    out["thumb_flex"] = pose["thumb_flex"] - 0.5 * deg * D
    return out


OBJECTS = {   # must match hand/build_mjcf.py:teleop_objects
    "ball": {"kind": "sphere", "pos": (0.150, 0.110, 0.0335), "size": (0.0335,)},
    "can": {"kind": "cylinder", "pos": (0.150, -0.015, 0.0577), "size": (0.033, 0.0575)},
    "cube": {"kind": "box", "pos": (0.140, -0.175, 0.0251), "size": (0.025, 0.025, 0.025)},
}

if __name__ == "__main__":
    import json
    pl = Planner()
    out = {}
    for name, shape in OBJECTS.items():
        pose, g, J, rep = pl.solve(shape, verbose=False)
        print(f"{name}: cost {J:.4f} gantry {np.round(np.array(g) * 1000).astype(int)} mm  tip gaps mm {rep}")
        print("   ", {k: round(v / D, 1) for k, v in pose.items()})
        out[name] = {"pose": pose, "gantry": list(g), "cost": J, "gaps_mm": rep}
    json.dump(out, open(os.path.join(HERE, "sim", "grasps.json"), "w"), indent=1)
