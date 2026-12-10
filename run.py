"""
Seventh Axis Hand - simulation entry point.

  python run.py view   [demo]     live MuJoCo viewer with electronics overlay
  python run.py record [demo]     offline run -> output/<demo>/: telemetry.npz, dashboard.png, blender.json
  python run.py specs             print the actuator/electronics budget
  python run.py bench [demo...]   score every demo (grasp held, slip, forces, chatter, power, heat)
  python run.py video <demo>      quick MuJoCo-rendered preview mp4 with a telemetry panel
  python run.py report            engineering design report -> output/design/report.md
  python run.py replay <motion.json>   re-run a saved teleop session offline at full fidelity
  python run.py teleop [--source camera|synth] [--scene teleop_arm|teleop|showcase]
                                  drive the arm and hand with your own arm through the webcam

demos: showcase (default), ball, can, egg

Viewer keys: SPACE pause, R restart, 1/2/3 = 0.25x / 0.5x / max speed
"""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from sim.cosim import CoSim, TACTILE_NAMES
from sim.demos import Player, DEMOS
from sim.motion import HumanPlayer


def view(demo):
    import mujoco
    import mujoco.viewer

    state = {"paused": False, "restart": False, "speed": 1.0}

    def key(k):
        if k == 32:
            state["paused"] = not state["paused"]
        elif k in (ord("R"), ord("r")):
            state["restart"] = True
        elif k == ord("1"):
            state["speed"] = 0.25
        elif k == ord("2"):
            state["speed"] = 0.5
        elif k == ord("3"):
            state["speed"] = 10.0

    # 10 kHz current loop keeps the viewer close to real time; record mode uses 20 kHz
    sim = CoSim(demo, current_loop_hz=10000)
    player = HumanPlayer(sim, demo)
    with mujoco.viewer.launch_passive(sim.m, sim.d, key_callback=key) as v:
        v.cam.lookat[:] = (0.02, 0.0, 0.20)
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.65, 140, -22
        v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
        fig_p = mujoco.MjvFigure(); fig_p.title = "bus power (W)"; fig_p.flg_extend = 1
        fig_t = mujoco.MjvFigure(); fig_t.title = "fingertip force (N)"; fig_t.flg_extend = 1
        hist_p, hist_t = [], []
        wall0, sim0 = time.perf_counter(), sim.time
        last_draw = 0.0
        while v.is_running():
            if state["restart"]:
                fresh = CoSim(demo, current_loop_hz=10000, rebuild=False)
                # the viewer keeps its own MjData: reset it and adopt it in the fresh co-sim
                with v.lock():
                    mujoco.mj_resetData(v.m, v.d)
                    v.d.qpos[:] = fresh.d.qpos
                    v.d.ctrl[:] = fresh.d.ctrl
                    mujoco.mj_forward(v.m, v.d)
                fresh.m, fresh.d = v.m, v.d
                sim = fresh
                player = HumanPlayer(sim, demo)
                wall0, sim0 = time.perf_counter(), sim.time
                hist_p.clear(); hist_t.clear()
                state["restart"] = False
            if state["paused"]:
                time.sleep(0.02); v.sync(); wall0, sim0 = time.perf_counter(), sim.time
                continue
            target = sim0 + (time.perf_counter() - wall0) * state["speed"]
            t_budget = time.perf_counter() + 1 / 60
            with v.lock():
                while sim.time < target and time.perf_counter() < t_budget:
                    t_demo = min(sim.time, player.duration)
                    player.update(t_demo)
                    sim.step()
            # overlays at ~30 Hz
            if time.perf_counter() - last_draw > 1 / 30:
                last_draw = time.perf_counter()
                p_bus = sim.bus.v * sim.bus.i_supply
                hist_p.append((sim.time, p_bus)); hist_t.append((sim.time, sim.tactile.copy()))
                hist_p[:] = hist_p[-200:]; hist_t[:] = hist_t[-200:]
                for fig, data, nlines in ((fig_p, hist_p, 1), (fig_t, hist_t, 5)):
                    fig.linepnt[:] = 0
                    for li in range(nlines):
                        n = len(data)
                        for k, (tt, val) in enumerate(data):
                            fig.linedata[li][2 * k] = tt
                            fig.linedata[li][2 * k + 1] = val if nlines == 1 else val[li]
                        fig.linepnt[li] = n
                        if nlines > 1:
                            fig.linename[li] = TACTILE_NAMES[li]
                vp = v.viewport
                if vp is not None:
                    w, h = vp.width // 4, vp.height // 4
                    v.set_figures([(mujoco.MjrRect(vp.width - w, vp.height - h, w, h), fig_p),
                                   (mujoco.MjrRect(vp.width - w, vp.height - 2 * h, w, h), fig_t)])
                hot = int(np.argmax(sim.motors.T_w))
                left = "\n".join(["demo", "step", "", "bus", "supply", "power", "hottest motor", "", "real-time"])
                rt = (sim.time - sim0) / max(time.perf_counter() - wall0, 1e-6)
                right = "\n".join([
                    demo, player.label_at(sim.time) or "-", "",
                    f"{sim.bus.v:5.2f} V", f"{sim.bus.i_supply:5.2f} A", f"{p_bus:5.1f} W",
                    f"{sim.acts[hot].name} {sim.motors.T_w[hot]:.1f} C", "",
                    f"{rt:.2f}x"])
                v.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right)])
            v.sync()


def record(demo, hz=20000):
    from sim.record import BlenderRecorder
    from sim.report import dashboard
    out = os.path.join(HERE, "output", demo)
    os.makedirs(out, exist_ok=True)
    sim = CoSim(demo, current_loop_hz=hz)
    player = HumanPlayer(sim, demo)
    rec = BlenderRecorder(sim, fps=60)
    t0 = time.perf_counter()
    last_print = 0
    import mujoco
    hand_bodies = set(range(sim.m.body("carpal").id, sim.m.nbody)) - ({sim.obj_body} if sim.obj_body >= 0 else set())
    self_contacts, worst = 0, 0.0
    while sim.time < player.duration:
        player.update(sim.time)
        sim.step()
        rec.maybe_capture()
        d_ = sim.d
        for c in range(d_.ncon):
            con = d_.contact[c]
            if sim.m.geom_bodyid[con.geom1] in hand_bodies and sim.m.geom_bodyid[con.geom2] in hand_bodies:
                self_contacts += 1
                worst = min(worst, con.dist)
        if sim.time - last_print >= 1.0:
            last_print = sim.time
            print(f"  t={sim.time:4.1f}/{player.duration:.1f}s  {player.label_at(sim.time)}")
    wall = time.perf_counter() - t0
    T = sim.tel.arrays()
    np.savez_compressed(os.path.join(out, "telemetry.npz"), **T, actuators=np.array([a.name for a in sim.acts]))
    labels = [(t0_, k["label"]) for k, t0_ in zip(player.keys, player.t0) if k["label"]]
    dashboard(T, sim.acts, os.path.join(out, "dashboard.png"), title=f"Seventh Axis Hand - {demo}", labels=labels)
    rec.save(os.path.join(out, "blender.json"), meta={"demo": demo, "current_loop_hz": hz})
    e = sim.bus.e_supplied
    print(f"\n{demo}: {player.duration:.1f} s simulated in {wall:.1f} s")
    print(f"  bus min {T['v_bus'].min():.2f} V | supply peak {T['i_supply'].max():.2f} A | energy {e:.1f} J "
          f"(mean {e / player.duration:.1f} W) | hottest winding {T['T_w'].max():.1f} C")
    if sim.obj_body >= 0:
        z = T["obj"][:, 2]
        t_rel = next((t0_ for k, t0_ in zip(player.keys, player.t0) if k["label"] == "release"), player.duration)
        held = T["t"] < t_rel
        print(f"  object height before release: min {z[held].min() * 1000:.0f} mm ({'HELD' if z[held].min() > 0.08 else 'DROPPED'}) "
              f"| peak fingertip force while held {T['tactile'][held].max():.1f} N | peak total grip load {T['obj_load'][held].max():.1f} N")
    print(f"  hand self-contact: {self_contacts} contact-steps, worst penetration {-worst * 1000:.2f} mm")
    print(f"  -> {out}")
    return sim, T


def specs():
    from hand.actuation import ACTUATORS
    from hand import params as P
    import mujoco
    sim = CoSim("showcase")
    m = sim.m
    hand_mass = sum(m.body_mass[m.body("carpal").id:])
    print(f"Hand (wrist onward): {hand_mass * 1000:.0f} g   forearm incl. 15 motors + electronics: {m.body_mass[m.body('forearm').id] * 1000:.0f} g")
    print(f"Joints: {len(sim.hinge_names)}   motors: {len(ACTUATORS)}   bus: {P.PSU_VOLTAGE:.0f} V, {P.PSU_CURRENT_LIMIT:.0f} A supply\n")
    print(f"{'actuator':12s}{'motor':12s}{'cont F':>9s}{'peak F':>9s}{'no-load':>10s}  joints")
    for a in ACTUATORS:
        v0 = (a.motor.v_nom / a.motor.Kt) / a.k
        print(f"{a.name:12s}{a.motor.name:12s}{a.max_force(a.motor.i_cont):8.0f}N{a.max_force(a.motor.i_peak):8.0f}N"
              f"{v0 * 1000:8.0f}mm/s  {', '.join(j for j, _ in a.joints)}")
    fs = P.FINGERS[0]
    tip = P.FINGERS[0].lengths
    f_tip = ACTUATORS[0].max_force(ACTUATORS[0].motor.i_cont) * fs.r_mcp / sum(tip)
    print(f"\nIndex fingertip force from MCP alone, finger straight, continuous: {f_tip:.1f} N")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "view"
    if cmd == "bench":
        from sim.bench import main as bench_main
        args = sys.argv[2:]
        label = ""
        if "--label" in args:
            i = args.index("--label"); label = args[i + 1]; del args[i:i + 2]
        bench_main(args or None, label=label)
        sys.exit(0)
    if cmd == "video":
        from sim.quickvideo import main as video_main
        sys.exit(video_main(sys.argv[2:]))
    if cmd == "report":
        from tools.design_report import main as report_main
        report_main()
        sys.exit(0)
    if cmd == "replay":
        from teleop.replay import main as replay_main
        sys.exit(replay_main(sys.argv[2:]))
    if cmd == "teleop":
        from teleop.app import main as teleop_main
        sys.exit(teleop_main(sys.argv[2:]))
    demo = sys.argv[2] if len(sys.argv) > 2 else "showcase"
    if cmd != "specs" and demo not in DEMOS:
        sys.exit(f"unknown demo '{demo}'. choose from: {', '.join(DEMOS)}")
    {"view": view, "record": record, "specs": lambda _=None: specs()}[cmd](demo)
