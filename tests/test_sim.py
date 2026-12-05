"""Fast regression tests for the co-simulation and the teleop loop (~30 s total)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_jit_matches_numpy_electrics():
    """The numba fast path must give the same physics as the numpy reference (same seed/noise model,
    so compare statistics, not samples)."""
    from sim.cosim import CoSim
    from sim.motion import HumanPlayer
    out = []
    for jit in (True, False):
        s = CoSim("showcase", current_loop_hz=10000)
        s.use_jit = s.fw.use_jit = jit
        p = HumanPlayer(s, "showcase")
        while s.time < 4.5:                      # through the fist
            p.update(s.time); s.step()
        T = s.tel.arrays()
        out.append((T["T_w"].max(), T["v_bus"].min(), np.abs(T["i"]).mean(), T["q"][-1]))
    (tw1, vb1, i1, q1), (tw2, vb2, i2, q2) = out
    assert abs(tw1 - tw2) < 0.3 and abs(vb1 - vb2) < 0.05 and abs(i1 - i2) / i2 < 0.1
    assert np.max(np.abs(q1 - q2)) < np.radians(3)


def test_contact_force_limit_curls_finger():
    """A gentle grip limit must still close the finger against its return springs."""
    from sim.cosim import CoSim
    from sim.demos import curl, D
    s = CoSim("showcase", current_loop_hz=4000)
    pose = {k: v * D for k, v in curl(80, 90).items()}
    x = s.joint_targets_to_x(pose)
    lim = s.fw.f_limit_hw.copy(); lim[:13] = 5.0
    s.fw.set_force_limit(lim)
    while s.time < 1.0:
        s.fw.x_ref = x; s.fw.v_ref = np.zeros_like(x); s.step()
    q = s.d.qpos[s.m.jnt_qposadr[s.m.joint("index_pip").id]]
    assert q > np.radians(60), np.degrees(q)


def test_teleop_tracks_synthetic_user():
    from teleop.app import run_headless
    r = run_headless("teleop", seconds=4.0, hz=4000, verbose=False)
    assert r["mean_mcp_err_deg"] is not None and r["mean_mcp_err_deg"] < 8.0, r
    assert r["bus_min_V"] > 11.0


def test_stalled_grip_never_overheats():
    """20 minutes of full-force stall: firmware derating must keep every winding under t_max.
    (Plant = the same two-node thermal model with the true, unit-varied resistance.)"""
    from electronics.firmware import Firmware
    from hand.actuation import ACTUATORS
    from hand import params as P
    fw = Firmware(ACTUATORS)
    if os.environ.get("CHECK_OLD_FLOOR"):
        fw.i_cont = fw.i_cont_datasheet
    n = fw.n
    fw.home(np.zeros(n))
    fw.x_ref = np.full(n, 0.05)                   # far beyond reach: force command saturates
    R20 = np.array([a.motor.R20 for a in ACTUATORS]) * 1.03          # a worst-case (hot-running) unit
    Cw = np.array([a.motor.tau_w / a.motor.rth_wh for a in ACTUATORS])
    Ch = np.array([a.motor.tau_h / a.motor.rth_ha for a in ACTUATORS])
    rwh = np.array([a.motor.rth_wh for a in ACTUATORS]); rha = np.array([a.motor.rth_ha for a in ACTUATORS])
    tmax = np.array([a.motor.t_max for a in ACTUATORS])
    Tw = np.full(n, P.AMBIENT_C); Th = Tw.copy()
    dt = 0.01
    peak = -np.inf
    for k in range(int(1200 / dt)):
        fw.position_tick(np.zeros(n), dt)
        i = fw.i_ref
        R = R20 * (1 + P.COPPER_ALPHA * (Tw - 20))
        q_wh = (Tw - Th) / rwh; q_ha = (Th - P.AMBIENT_C) / rha
        Tw = Tw + dt * (i * i * R - q_wh) / Cw
        Th = Th + dt * (q_wh - q_ha) / Ch
        peak = max(peak, float(np.max(Tw - tmax)))
    assert peak < 0.0, f"winding exceeded t_max by {peak:.1f} C"
    print(f"hottest winding margin to t_max: {-peak:.1f} C")
