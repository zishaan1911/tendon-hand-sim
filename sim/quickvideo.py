"""
Fast preview video of any demo, straight from MuJoCo's renderer (no Blender), with a live
telemetry strip: demo step, bus voltage/current, hottest winding and fingertip forces.

    python run.py video <demo> [--seconds S] [--size 960x540] [--cam hero|close|front|side|top|below|free]

Writes output/<demo>/<demo>_preview.mp4. Runs the full co-simulation (20 kHz current loop).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def _font(size):
    from PIL import ImageFont
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make(demo, seconds=None, size=(960, 540), cam="hero", fps=30, hz=20000, out=None):
    import mujoco
    import imageio
    from PIL import Image, ImageDraw
    from sim.cosim import CoSim, TACTILE_NAMES
    from sim.motion import HumanPlayer

    sim = CoSim(demo, current_loop_hz=hz)
    player = HumanPlayer(sim, demo)
    T = min(seconds or player.duration, player.duration)
    W, H = size
    sim.m.vis.global_.offwidth = max(sim.m.vis.global_.offwidth, W)
    sim.m.vis.global_.offheight = max(sim.m.vis.global_.offheight, H)
    r = mujoco.Renderer(sim.m, H, W)
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 0
    from hand.build_mjcf import is_gantry_scene
    if cam == "hero" and is_gantry_scene(demo):
        cam = "free"                                     # the fixed hero camera is too close for the table scene
    if cam == "free" and is_gantry_scene(demo):
        camera = mujoco.MjvCamera()
        camera.lookat[:] = (0.04, 0.0, 0.07)
        camera.distance, camera.azimuth, camera.elevation = 0.95, 150, -28
    elif cam == "free":
        camera = mujoco.MjvCamera()
        camera.lookat[:] = (0.05, 0.0, 0.20) if not demo.endswith("upright") else (0.0, 0.0, 0.40)
        camera.distance, camera.azimuth, camera.elevation = 0.65, 140, -20
    else:
        camera = cam
    az0 = camera.azimuth if cam == "free" else 0.0
    out = out or os.path.join(HERE, "output", demo, f"{demo}_preview.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    wr = imageio.get_writer(out, fps=fps, quality=8, macro_block_size=8)
    f_big, f_small = _font(max(14, H // 28)), _font(max(11, H // 40))
    hist = []
    next_t = 0.0
    while sim.time < T:
        player.update(sim.time)
        sim.step()
        if sim.time >= next_t:
            next_t += 1.0 / fps
            if cam == "free":
                camera.azimuth = az0 + 20 * np.sin(sim.time * 0.25)    # slow drift around the scene
            r.update_scene(sim.d, camera, opt)
            img = Image.fromarray(r.render())
            d = ImageDraw.Draw(img, "RGBA")
            p_bus = sim.bus.v * sim.bus.i_supply
            hist.append(p_bus)
            hist = hist[-fps * 6:]
            # panel
            pw, ph = int(W * 0.34), int(H * 0.36)
            x0, y0 = 12, H - ph - 12
            d.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), 10, fill=(10, 12, 16, 170))
            d.text((x0 + 12, y0 + 8), player.label_at(sim.time) or demo, font=f_big, fill=(255, 255, 255, 255))
            hot = int(np.argmax(sim.motors.T_w))
            lines = [f"bus {sim.bus.v:5.2f} V  {sim.bus.i_supply:4.1f} A  {p_bus:5.1f} W",
                     f"hottest {sim.acts[hot].name} {sim.motors.T_w[hot]:.1f} C",
                     "tips N  " + "  ".join(f"{n[0].upper()}{v:4.1f}" for n, v in zip(TACTILE_NAMES, sim.tactile))]
            for k, ln in enumerate(lines):
                d.text((x0 + 12, y0 + 14 + f_big.size + k * (f_small.size + 4)), ln, font=f_small, fill=(200, 210, 220, 255))
            # bus power sparkline
            gy0, gy1 = y0 + ph - 10, y0 + ph - 10 - int(ph * 0.22)
            if len(hist) > 1:
                hmax = max(20.0, max(hist))
                pts = [(x0 + 12 + i * (pw - 24) / (fps * 6), gy0 - (gy0 - gy1) * v / hmax) for i, v in enumerate(hist)]
                d.line(pts, fill=(255, 170, 40, 255), width=2)
            d.text((x0 + pw - 12 - d.textlength("bus power", font=f_small), gy0 - f_small.size), "bus power", font=f_small, fill=(255, 170, 40, 255))
            d.text((W - 12 - 60, H - 12 - f_small.size), f"t {sim.time:4.1f}s", font=f_small, fill=(255, 255, 255, 200))
            wr.append_data(np.asarray(img))
    wr.close()
    print(f"wrote {out}")
    return out


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="run.py video")
    ap.add_argument("demo")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--cam", default="hero")
    a = ap.parse_args(argv)
    w, h = (int(v) for v in a.size.split("x"))
    make(a.demo, a.seconds, (w, h), a.cam)


if __name__ == "__main__":
    main(sys.argv[1:])
