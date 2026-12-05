"""
Benchmark: run every demo through the full co-simulation and score it, so each change to the
plant, firmware or choreography is measured instead of eyeballed.

    python run.py bench              all demos, in parallel processes
    python run.py bench ball egg     just these

Writes output/bench.json and prints a table. Metrics
  held           object stayed > 80 mm above the floor until "release"
  drop_mm        lowest object height while it should be held, relative to its start
  slip_mm        object travel relative to the palm while rolled/held (lower = firmer grasp)
  peak_tip_N     highest fingertip load-cell reading (sensor saturates at TACTILE_RANGE)
  peak_load_N    highest total normal force on the object (egg cracks at ~25-35 N)
  chatter_N      RMS of the 50-500 Hz content of the cable forces (stalled-grip buzz)
  bus_min_V      lowest bus voltage;  E_J energy from the supply;  Tw_max hottest winding
  self_mm        worst hand self-penetration
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def _highpass_rms(x, dt, f_lo=50.0):
    """RMS of content above f_lo (first-difference of a 1-pole smoothed signal)."""
    a = dt / (dt + 1 / (2 * np.pi * f_lo))
    y = np.empty_like(x)
    acc = x[0].copy()
    for k in range(len(x)):
        acc += a * (x[k] - acc)
        y[k] = x[k] - acc
    return float(np.sqrt(np.mean(y ** 2)))


def perturb(sim, rng, demo):
    """Monte-Carlo variation of the things a real setup never gets exactly right."""
    import mujoco
    m = sim.m
    if sim.obj_body >= 0:
        jid = m.body_jntadr[sim.obj_body]
        adr = m.jnt_qposadr[jid]
        sim.d.qpos[adr:adr + 2] += rng.uniform(-0.004, 0.004, 2)          # placement +/- 4 mm
        m.body_mass[sim.obj_body] *= rng.uniform(0.85, 1.15)              # mass +/- 15 %
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == sim.obj_body:
                m.geom_friction[g, 0] *= rng.uniform(0.85, 1.15)        # friction +/- 15 %
        mujoco.mj_forward(m, sim.d)


def run_one(demo, hz=20000, seed=0, mc=False):
    import mujoco
    from sim.cosim import CoSim
    from sim.motion import HumanPlayer
    sim = CoSim(demo, current_loop_hz=hz, seed=seed)
    if mc:
        perturb(sim, np.random.default_rng(1000 + seed), demo)
    player = HumanPlayer(sim, demo)
    m = sim.m
    hand_bodies = set(range(m.body("carpal").id, m.nbody)) - ({sim.obj_body} if sim.obj_body >= 0 else set())
    worst = 0.0
    palm = m.body("palm").id
    rel = []
    pick = demo.startswith("pick_")
    if pick:
        pb = m.body("obj_" + demo[5:]).id
        z_start, z_max = float(sim.d.xpos[pb][2]), 0.0
    t0 = time.perf_counter()
    while sim.time < player.duration:
        player.update(sim.time)
        sim.step()
        if pick and sim._step_count % 20 == 0:
            z_max = max(z_max, float(sim.d.xpos[pb][2]) - z_start)
        if sim._step_count % 4 == 0:
            d = sim.d
            for c in range(d.ncon):
                con = d.contact[c]
                if m.geom_bodyid[con.geom1] in hand_bodies and m.geom_bodyid[con.geom2] in hand_bodies:
                    worst = min(worst, con.dist)
            if sim.obj_body >= 0:
                R = d.xmat[palm].reshape(3, 3)
                rel.append((sim.time, R.T @ (d.xpos[sim.obj_body] - d.xpos[palm])))
    wall = time.perf_counter() - t0
    T = sim.tel.arrays()
    t = T["t"]
    res = {"demo": demo, "sim_s": round(player.duration, 2), "wall_s": round(wall, 1),
           "bus_min_V": round(float(T["v_bus"].min()), 3), "E_J": round(sim.bus.e_supplied, 1),
           "Tw_max": round(float(T["T_w"].max()), 1), "self_mm": round(-worst * 1000, 2),
           "peak_tip_N": round(float(T["tactile"].max()), 1)}
    fingers = [i for i, a in enumerate(sim.acts) if a.kind == "tendon"]
    res["reflexes"] = int(sim.fw.reflex_count)
    res["chatter_N"] = round(_highpass_rms(T["F"][:, fingers], float(np.median(np.diff(t)))), 2)
    if pick:
        p = sim.d.xpos[pb]
        in_tray = (-0.085 < p[0] < 0.045) and (-0.063 < p[1] < 0.063) and p[2] < 0.08
        res["held"] = bool(z_max > 0.08 and in_tray)
        res["drop_mm"] = None
        res["lift_mm"] = round(z_max * 1000, 1)
    if sim.obj_body >= 0:
        t_rel = next((t0_ for k, t0_ in zip(player.keys, player.t0) if "release" in k["label"]), player.duration)
        t_grip = next((t0_ + k["T"] for k, t0_ in zip(player.keys, player.t0) if k["flim"]), 0.0)
        held = (t > t_grip) & (t < t_rel)
        z = T["obj"][:, 2]
        res["held"] = bool(z[held].min() > 0.08)
        res["drop_mm"] = round(float((z[0] - z[held].min()) * 1000), 1)
        res["peak_load_N"] = round(float(T["obj_load"][held].max()), 1)
        tr = np.array([r[0] for r in rel]); pr = np.array([r[1] for r in rel])
        hm = (tr > t_grip + 0.3) & (tr < t_rel)
        res["slip_mm"] = round(float(np.linalg.norm(pr[hm] - pr[hm][0], axis=1).max() * 1000), 1) if hm.any() else None
    return res


COLS = ["demo", "held", "lift_mm", "drop_mm", "slip_mm", "peak_tip_N", "peak_load_N", "chatter_N", "bus_min_V", "E_J", "Tw_max", "self_mm", "reflexes", "wall_s"]


def table(rows):
    w = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in COLS}
    lines = ["  ".join(c.rjust(w[c]) for c in COLS)]
    for r in rows:
        lines.append("  ".join(str(r.get(c, "")).rjust(w[c]) for c in COLS))
    return "\n".join(lines)


def _mc(args):
    demo, seed = args
    r = run_one(demo, hz=10000, seed=seed, mc=True)
    r["seed"] = seed
    return r


def monte_carlo(demos=("ball", "can", "egg"), n=12):
    """Grasp success rate and load spread under perturbation (10 kHz current loop to save time)."""
    jobs = [(d, s) for d in demos for s in range(n)]
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
        rows = list(ex.map(_mc, jobs))
    summary = {}
    for d in demos:
        rr = [r for r in rows if r["demo"] == d]
        loads = np.array([r["peak_load_N"] for r in rr])
        summary[d] = {"n": len(rr), "success": sum(r["held"] for r in rr) / len(rr),
                      "peak_load_N_mean": round(float(loads.mean()), 1), "peak_load_N_max": round(float(loads.max()), 1),
                      "slip_mm_max": max((r["slip_mm"] or 0) for r in rr),
                      "failed_seeds": [r["seed"] for r in rr if not r["held"]]}
        print(f"{d:5s} success {summary[d]['success'] * 100:5.1f} %  peak load {summary[d]['peak_load_N_mean']:6.1f} N "
              f"(max {summary[d]['peak_load_N_max']:6.1f})  worst slip {summary[d]['slip_mm_max']} mm  failed {summary[d]['failed_seeds']}")
    return summary, rows


def main(demos=None, out=None, label=""):
    from sim.demos import DEMOS
    demos = demos or [d for d in DEMOS if d != "showcase_upright"]
    with ProcessPoolExecutor(max_workers=min(len(demos), os.cpu_count() or 2)) as ex:
        rows = list(ex.map(run_one, demos))
    print(table(rows))
    out = out or os.path.join(HERE, "output", "bench.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    hist = []
    if os.path.exists(out):
        try:
            hist = json.load(open(out))
        except Exception:
            hist = []
    hist.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": label, "rows": rows})
    json.dump(hist, open(out, "w"), indent=1)
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "mc":
        n = int(args[1]) if len(args) > 1 else 12
        summ, rows = monte_carlo(n=n)
        os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
        json.dump({"summary": summ, "rows": rows}, open(os.path.join(HERE, "output", "bench_mc.json"), "w"), indent=1)
        sys.exit(0)
    label = ""
    if "--label" in args:
        i = args.index("--label"); label = args[i + 1]; del args[i:i + 2]
    main(args or None, label=label)
