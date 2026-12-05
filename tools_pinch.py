"""Dev helper: solve the thumb-index tip-pinch pose by kinematic optimisation."""
import numpy as np, mujoco, sys
from scipy.optimize import minimize
D = np.pi / 180
NAMES = ["thumb_rot", "thumb_flex", "thumb_mcp", "thumb_ip", "index_mcp", "index_pip", "index_dip"]

def solve(xml="hand/out/hand_showcase.xml", finger="index", nat=(50, 45), w_nat=0.05, seeds=40):
    m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
    names = [n.replace("index", finger) for n in NAMES]
    adr = [m.jnt_qposadr[m.joint(n).id] for n in names]
    lo = np.array([m.jnt_range[m.joint(n).id][0] for n in names]); hi = np.array([m.jnt_range[m.joint(n).id][1] for n in names])
    ts, fs = m.site("thumb_tactile").id, m.site(f"{finger}_tactile").id
    tip = lambda s: d.site_xpos[s] + d.site_xmat[s].reshape(3, 3) @ np.array([0, 0, -0.006])
    nrm = lambda s: -d.site_xmat[s].reshape(3, 3)[:, 2]
    def cost(x, w):
        d.qpos[:] = 0; d.qpos[adr] = x; mujoco.mj_kinematics(m, d)
        c = 1e5 * np.sum((tip(ts) - tip(fs)) ** 2) + 0.5 * (1 + nrm(ts) @ nrm(fs))
        c += 0.05 * (x[6] - 0.75 * x[5]) ** 2
        return c + w * ((x[4] - nat[0] * D) ** 2 + (x[5] - nat[1] * D) ** 2)
    best = None
    for seed in range(seeds):
        x0 = lo + np.random.default_rng(seed).uniform(0.15, 0.85, len(lo)) * (hi - lo)
        r = minimize(cost, x0, args=(w_nat,), bounds=list(zip(lo, hi)), method="L-BFGS-B")
        if best is None or r.fun < best.fun: best = r
    cost(best.x, 0)
    return dict(zip(names, best.x)), np.linalg.norm(tip(ts) - tip(fs)), nrm(ts) @ nrm(fs)

if __name__ == "__main__":
    for f in ("index", "middle"):
        pose, gap, dot = solve(finger=f)
        print(f, "gap %.2f mm, facing %.2f" % (gap * 1000, dot), {k: round(float(np.degrees(v)), 1) for k, v in pose.items()})
