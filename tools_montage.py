"""Dev helper: run a demo and render a montage of frames at given times."""
import sys, numpy as np, mujoco
from matplotlib import pyplot as plt
from sim.cosim import CoSim
from sim.demos import Player
def montage(scene, times, out, cams=("front",), demo=None, hz=10000):
    s = CoSim(scene, current_loop_hz=hz); p = Player(s, demo or scene)
    r = mujoco.Renderer(s.m, 360, 480); opt = mujoco.MjvOption(); opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1
    fig, ax = plt.subplots(len(cams), len(times), figsize=(4.8*len(times), 3.6*len(cams)), squeeze=False)
    for c, t in enumerate(times):
        while s.time < t: p.update(s.time); s.step()
        for rr, cam in enumerate(cams):
            r.update_scene(s.d, camera=cam, scene_option=opt); ax[rr, c].imshow(r.render()); ax[rr, c].axis("off")
            ax[rr, c].set_title(f"t={t:.2f} {p.label_at(t)[:28]}", fontsize=9)
    plt.tight_layout(); plt.savefig(out, dpi=50); plt.close(fig)
    return s
if __name__ == "__main__":
    montage(sys.argv[1], [float(x) for x in sys.argv[2].split(",")], sys.argv[3], tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("front",))
