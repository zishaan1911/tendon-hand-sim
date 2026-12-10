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


