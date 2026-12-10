"""
Replay a saved teleop session offline through the full-fidelity co-simulation (20 kHz current
loop), producing the same outputs as `run.py record`: telemetry.npz, dashboard.png and the
blender.json that render/animate.py turns into a video.

    python run.py teleop --save-motion session.json      (live, with the webcam)
    python run.py replay session.json [--name my_take]   -> output/my_take/
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def replay(path, name=None, hz=20000):
    from hand import params as P
    from sim.cosim import CoSim
    from sim.record import BlenderRecorder
    from sim.report import dashboard
    from teleop.app import TeleopController, GRIP_LEVELS

    data = json.load(open(path))
    frames = data["frames"]
    scene = data.get("scene", "teleop")
    name = name or os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(HERE, "output", name)
    os.makedirs(out, exist_ok=True)
    sim = CoSim(scene, current_loop_hz=hz)
    ctl = TeleopController(sim, retargeter=None)
    rec = BlenderRecorder(sim, fps=60)
    t_first = frames[0]["t"] if frames else 0.0
    duration = (frames[-1]["t"] - t_first + 1.0) if frames else 0.0
    k = 0
    while sim.time < duration:
        while k < len(frames) and frames[k]["t"] - t_first <= sim.time:
            f = frames[k]
            if f.get("grip", ctl.grip) != ctl.grip:
                ctl.grip = f["grip"]
                ctl.apply_grip()
            ctl.set_targets(f["pose"], f.get("roll"), f.get("gantry"), f.get("arm"))
            k += 1
        if sim._step_count % 2 == 0:
            ctl.tick(P.CONTROL_DT)
        sim.step()
        rec.maybe_capture()
    T = sim.tel.arrays()
    np.savez_compressed(os.path.join(out, "telemetry.npz"), **T, actuators=np.array([a.name for a in sim.acts]))
    dashboard(T, sim.acts, os.path.join(out, "dashboard.png"), title=f"Seventh Axis Hand - teleop replay '{name}'")
    rec.save(os.path.join(out, "blender.json"), meta={"demo": name, "scene": scene, "current_loop_hz": hz, "source": "teleop"})
    print(f"replayed {len(frames)} frames ({duration:.1f} s) -> {out}")
    return out


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="run.py replay")
    ap.add_argument("motion")
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    replay(a.motion, a.name)


if __name__ == "__main__":
    main(sys.argv[1:])
