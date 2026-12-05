"""Export the hand's skeleton for Blender: every moving body's world frame for a pose, plus the
dimensions the Blender modeller needs (link lengths, radii, pulley radii, palm and forearm sizes).

    python render/export_rig.py [pose]        # pose: reference (default), open, fist, pinch ...

Writes render/rig.json. Blender builds detailed parts in these body frames, so the same parts can
later be driven by recorded simulation frames (sim/record.py uses the same body names).
"""
import json
import os
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from hand import params as P
from hand import build_mjcf
from sim import demos

D = np.pi / 180

# The pose in the reference image: relaxed reach, fingers progressively more curled toward the
# little finger, thumb dropped under the palm.
REFERENCE = demos.merge(
    {"index_mcp": 25, "index_pip": 30, "index_dip": 20},
    {"middle_mcp": 32, "middle_pip": 38, "middle_dip": 26},
    {"ring_mcp": 40, "ring_pip": 45, "ring_dip": 32},
    {"little_mcp": 48, "little_pip": 50, "little_dip": 36},
    {"index_abd": 6, "ring_abd": -4, "little_abd": -10},
    {"thumb_rot": 55, "thumb_flex": 10, "thumb_mcp": 15, "thumb_ip": 20},
    {"wrist_flex": 12},
)
POSES = {"reference": REFERENCE, "open": demos.OPEN, "fist": demos.FIST, "pinch": demos.PINCH_REST,
         "relaxed": demos.RELAXED, "point": demos.POINT}


def export(pose_name="reference", out=os.path.join(HERE, "rig.json")):
    m = mujoco.MjModel.from_xml_string(build_mjcf.build("showcase"))
    d = mujoco.MjData(m)
    for j, v in POSES[pose_name].items():
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = v * D
    mujoco.mj_forward(m, d)
    bodies = {}
    for b in range(1, m.nbody):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        bodies[nm] = {"pos": d.xpos[b].round(6).tolist(), "quat": d.xquat[b].round(6).tolist(),
                      "parent": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_parentid[b])) or "world"}
    links = {}
    for fs in P.FINGERS:
        L1, L2, L3 = fs.lengths
        r = fs.link_radius
        links[f"{fs.name}_prox"] = dict(length=L1, radius=r, pulley=fs.r_mcp, tip=False)
        links[f"{fs.name}_mid"] = dict(length=L2, radius=r * 0.94, pulley=fs.r_pip, tip=False)
        links[f"{fs.name}_dist"] = dict(length=L3, radius=r * 0.88, pulley=fs.r_dip, tip=True)
    t = P.THUMB
    L0, L1, L2 = t.lengths
    links["thumb_meta"] = dict(length=L0, radius=t.link_radius * 1.05, pulley=t.r_cmc_flex, tip=False)
    links["thumb_prox"] = dict(length=L1, radius=t.link_radius, pulley=t.r_mcp, tip=False)
    links["thumb_dist"] = dict(length=L2, radius=t.link_radius * 0.92, pulley=t.r_ip, tip=True)
    rig = {
        "pose": pose_name,
        "bodies": bodies,
        "links": links,
        "fingers": {fs.name: {"mcp_pos": list(fs.mcp_pos), "radius": fs.link_radius} for fs in P.FINGERS},
        "thumb": {"base_pos": list(t.base_pos), "radius": t.link_radius},
        "palm": {"length": P.PALM_LENGTH, "half_width": P.PALM_HALF_WIDTH, "half_thick": P.PALM_HALF_THICK},
        "forearm": {"x0": build_mjcf.FOREARM_X0, "x1": build_mjcf.FOREARM_X1,
                    "a0": build_mjcf.FOREARM_A0, "b0": build_mjcf.FOREARM_B0,
                    "a1": build_mjcf.FOREARM_A1, "b1": build_mjcf.FOREARM_B1},
        "hand_height": build_mjcf.HAND_HEIGHT,
        "stand_x": build_mjcf.STAND_X,
    }
    with open(out, "w") as fh:
        json.dump(rig, fh, indent=1)
    print("wrote", out, "pose", pose_name, "bodies", len(bodies))


if __name__ == "__main__":
    export(sys.argv[1] if len(sys.argv) > 1 else "reference")
