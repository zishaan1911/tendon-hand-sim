"""Whole-arm teleop: arm kinematics, arm retargeting, and closed-loop picks through the co-simulation."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from teleop.arm import ArmModel, ArmRetargeter, JOINTS, LO, HI


def test_arm_fk_matches_mujoco():
    """The retargeter's analytic arm must be the MJCF arm: wrist position and palm frame."""
    import mujoco
    from hand import build_mjcf
    m = mujoco.MjModel.from_xml_string(build_mjcf.build("teleop_arm"))
    d = mujoco.MjData(m)
    am = ArmModel()
    rng = np.random.default_rng(0)
    adr = lambda n: m.jnt_qposadr[m.joint(n).id]
    for _ in range(100):
        q = rng.uniform(LO, HI)
        roll, dev, flex = rng.uniform(-0.2, 3.3), rng.uniform(-0.3, 0.5), rng.uniform(-1.0, 1.0)
        d.qpos[:] = 0
        for n, v in zip(JOINTS, q):
            d.qpos[adr(n)] = v
        d.qpos[adr("forearm_roll")], d.qpos[adr("wrist_dev")], d.qpos[adr("wrist_flex")] = roll, dev, flex
        mujoco.mj_kinematics(m, d)
        R, w = am.palm_frame(q, roll, dev, flex)
        assert np.allclose(d.xpos[m.body("forearm").id], w, atol=1e-9)
        assert np.allclose(d.xmat[m.body("palm").id].reshape(3, 3), R, atol=1e-9)
        # and the inverse recovers the joints away from the singularities
        el, F, wr = am.fk(q)
        if np.sin(q[3]) > 0.3 and np.cos(q[1]) > 0.3:
            q2, wv = am.inverse((el - am.S) / am.L1, (wr - el) / am.L2, R)
            assert np.allclose(q2, q, atol=1e-6) and np.allclose(wv, (roll, dev, flex), atol=1e-6)


def _roundtrip(side=1, depth_scale=1.0, noise=0.0, **kw):
    from teleop.kinematics import HandKinematics
    from teleop.synth import ScriptedArmUser
    u = ScriptedArmUser(HandKinematics(), side=side)
    rt = ArmRetargeter(smooth=noise > 0, **kw)
    rng = np.random.default_rng(1)
    eq, ew = [], []
    for k in range(int(u.T * 30)):
        t = k / 30
        pw, pimg, hw, himg, tr = u.sample(t, noise=noise, depth_scale=depth_scale, rng=rng)
        a = rt(pw, None, hw, himg, pimg, t=t)
        if k > 15:
            eq.append(np.abs(a.q - tr["q"]))
            ew.append(np.abs(np.array([a.roll, a.wrist_dev, a.wrist_flex]) - [tr["roll"], tr["dev"], tr["flex"]]))
        assert a.side == side
    return np.degrees(np.array(eq)), np.degrees(np.array(ew))


@pytest.mark.parametrize("side", [1, -1])
def test_arm_retarget_roundtrip(side):
    """Exact landmarks (either arm, selfie-mirrored) -> the robot makes the same joint angles."""
    eq, ew = _roundtrip(side)
    # not exact: the depth assist's forearm-length prior (0.86 x upper arm) is 2 % short for
    # this synthetic person, as it will be for real people of other proportions
    assert np.median(eq, 0).max() < 0.5 and np.percentile(eq, 95) < 2.0, np.percentile(eq, 95, 0)
    assert np.median(ew, 0).max() < 2.0 and np.percentile(ew, 95) < 2.0, np.percentile(ew, 95, 0)


def test_depth_assist_recovers_flattened_depth():
    """MediaPipe underestimates depth; bone-length depth must recover most of it."""
    raw, _ = _roundtrip(depth_scale=0.6, depth_assist=0.0)
    fixed, _ = _roundtrip(depth_scale=0.6)
    assert np.percentile(fixed, 95, 0).max() < 0.5 * np.percentile(raw, 95, 0).max()
    assert np.median(fixed, 0).max() < 2.0
    # and it costs nothing when the depth is right
    exact, _ = _roundtrip(depth_scale=1.0)
    assert np.percentile(exact, 95) < 2.0


def test_arm_retarget_noise():
    """4 mm landmark noise (filtered): arm joints within a few degrees."""
    eq, _ = _roundtrip(noise=0.004)
    assert np.median(eq, 0).max() < 3.0, np.median(eq, 0)


@pytest.mark.parametrize("side", [1, -1])
def test_arm_teleop_picks_ball(side):
    """Closed loop through the full co-simulation: a synthetic operator reaches over the ball with
    their arm, grasps it, lifts it, carries it to the tray and lets go. Nothing else is disturbed."""
    from teleop.app import run_headless
    r = run_headless("teleop_arm", seconds=17.5, hz=4000, verbose=False, side=side)
    assert r["max_lift_mm"]["ball"] > 80, r
    assert max(v for k, v in r["max_lift_mm"].items() if k != "ball") < 3.0, r
    bx, by, bz = r["final_pos_mm"]["ball"]
    assert abs(bx - (-20)) < 50 and abs(by) < 50 and bz < 60, r          # in the tray
    assert max(r["arm_err_deg_median"]) < 3.0, r
