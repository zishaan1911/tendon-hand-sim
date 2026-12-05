"""Round-trip tests: synthetic human landmarks from known robot angles -> retargeter -> same angles.

Run:  .venv\\Scripts\\python -m pytest tests -q      (or python tests/test_retarget.py)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from teleop.kinematics import HandKinematics, FINGERS4
from teleop.retarget import Retargeter, SPREAD_FULL
from teleop.synth import landmarks, rot

D = math.pi / 180
KIN = HandKinematics()


def random_pose(rng, spread=0.0):
    p = {}
    for f in FINGERS4:
        p[f"{f}_mcp"] = rng.uniform(-10, 80) * D
        pip = rng.uniform(5, 95) * D
        p[f"{f}_pip"] = pip
        p[f"{f}_dip"] = min(0.75 * pip, 75 * D)
    for j, v in SPREAD_FULL.items():
        p[j] = v * spread
    p["thumb_rot"] = rng.uniform(0, 90) * D
    p["thumb_flex"] = rng.uniform(-10, 60) * D
    p["thumb_mcp"] = rng.uniform(0, 50) * D
    p["thumb_ip"] = rng.uniform(0, 70) * D
    return p


def run(mirror, seed=0, n=60):
    rng = np.random.default_rng(seed)
    rt = Retargeter(kin=KIN, use_pinch=False, smooth=False, spread_range=(0.0, 40.0))
    errs = {}
    for k in range(n):
        p = random_pose(rng)
        R = rot(rng.normal(size=3), rng.uniform(0, math.pi))
        W, I = landmarks(p, KIN, R=R, mirror=mirror)
        out = rt(W, I, t=k / 30)
        if k < 5:                     # chirality evidence settles over the first frames
            continue
        for j in ("index_mcp", "index_pip", "middle_mcp", "ring_pip", "little_dip",
                  "thumb_rot", "thumb_flex", "thumb_mcp", "thumb_ip"):
            errs.setdefault(j, []).append(abs(out.pose[j] - p[j]))
    return {j: math.degrees(float(np.max(e))) for j, e in errs.items()}, rt


def test_roundtrip_right():
    e, rt = run(mirror=False)
    assert rt.chirality == 1
    for j, v in e.items():
        assert v < (5.0 if j in ("thumb_rot", "thumb_flex") else 3.0), (j, v)


def test_roundtrip_mirrored():
    e, rt = run(mirror=True)
    assert rt.chirality == -1
    for j, v in e.items():
        assert v < (5.0 if j in ("thumb_rot", "thumb_flex") else 3.0), (j, v)


def test_spread():
    rt = Retargeter(kin=KIN, use_pinch=False, smooth=False, spread_range=(0.0, 40.0))
    for s in (0.0, 0.5, 1.0):
        p = {"index_abd": SPREAD_FULL["index_abd"] * s, "ring_abd": SPREAD_FULL["ring_abd"] * s,
             "little_abd": SPREAD_FULL["little_abd"] * s, "index_pip": 0.3, "middle_pip": 0.3}
        W, I = landmarks(p, KIN)
        out = rt(W, I)
        assert abs(out.spread - s) < 0.05, (s, out.spread)


def test_wrist_and_roll():
    rt = Retargeter(kin=KIN, use_pinch=False, smooth=False)
    p = {"index_pip": 0.5, "middle_pip": 0.5, "ring_pip": 0.5, "little_pip": 0.5}
    base = rot((1, 0, 0), 0.3)
    for mirror in (False, True):
        rt.calibrate()
        rt.chirality = -1 if mirror else 1
        W, I = landmarks(p, KIN, R=base, mirror=mirror)
        rt(W, I)
        for (ax, ang, field) in (((0, 1, 0), 0.5, "wrist_flex"), ((0, 0, 1), 0.3, "wrist_dev"), ((1, 0, 0), 0.8, "roll")):
            W, I = landmarks(p, KIN, R=base @ rot(ax, ang), mirror=mirror)
            out = rt(W, I)
            assert abs(getattr(out, field) - ang) < 1e-3, (mirror, field, getattr(out, field))


def test_pinch_assist():
    from teleop.kinematics import pinch_poses
    rt = Retargeter(kin=KIN, use_pinch=True, smooth=False)
    pp = pinch_poses()
    W, I = landmarks(pp["index"], KIN)
    out = rt(W, I)
    assert out.pinch == "index" and out.pinch_w > 0.9, (out.pinch, out.pinch_w, out.debug)


if __name__ == "__main__":
    for mirror in (False, True):
        e, rt = run(mirror)
        print("mirror" if mirror else "right ", "chirality", rt.chirality, {k: round(v, 2) for k, v in e.items()})
    test_spread(); test_wrist_and_roll(); test_pinch_assist()
    print("all ok")
