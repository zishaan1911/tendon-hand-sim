"""Dev helper: render named cameras of a scene to one PNG (for geometry checks)."""
import sys, os, mujoco, numpy as np
from matplotlib import pyplot as plt
def snap(xml, cams, out, qpos=None, setup=None, w=900, h=600):
    m = mujoco.MjModel.from_xml_path(xml); d = mujoco.MjData(m)
    if setup: setup(m, d)
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, h, w); opt = mujoco.MjvOption(); opt.geomgroup[:] = 1; opt.tendongroup[:] = 1
    fig, ax = plt.subplots(1, len(cams), figsize=(7*len(cams), 4.8))
    ax = np.atleast_1d(ax)
    for a, c in zip(ax, cams):
        r.update_scene(d, camera=c, scene_option=opt); a.imshow(r.render()); a.set_title(c); a.axis("off")
    plt.tight_layout(); plt.savefig(out, dpi=60); plt.close(fig)
if __name__ == "__main__":
    snap(sys.argv[1], sys.argv[3].split(","), sys.argv[2])
