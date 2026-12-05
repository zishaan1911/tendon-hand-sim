"""
Captures a run for Blender: static geometry (every geom with its body, local pose, size,
material) plus per-frame body poses and tendon-cable paths, written to one JSON file.
"""
import json
import numpy as np
import mujoco


class BlenderRecorder:
    def __init__(self, sim, fps=60):
        self.sim, self.fps = sim, fps
        self.frames = []
        self.next_t = 0.0
        m = sim.m
        self.cable_ids = [i for i in range(m.ntendon) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TENDON, i) or "").startswith("cable_")]

    def maybe_capture(self):
        d = self.sim.d
        if d.time + 1e-9 < self.next_t:
            return
        self.next_t += 1.0 / self.fps
        cables = []
        for t in self.cable_ids:
            adr, num = d.ten_wrapadr[t], d.ten_wrapnum[t]
            cables.append(np.round(d.wrap_xpos[adr:adr + num].reshape(-1, 3), 5).tolist())
        self.frames.append({
            "t": round(float(d.time), 4),
            "pos": np.round(d.xpos, 5).tolist(),
            "quat": np.round(d.xquat, 6).tolist(),
            "cables": cables,
            "current": np.round(self.sim.i_mean, 4).tolist(),
            "tactile": np.round(self.sim.tactile, 3).tolist(),
            "T_w": np.round(self.sim.motors.T_w, 2).tolist(),
        })

    def static(self):
        m = self.sim.m
        name = lambda obj, i: mujoco.mj_id2name(m, obj, i) or ""
        geoms = []
        types = {0: "plane", 2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box", 7: "mesh"}
        for g in range(m.ngeom):
            t = types.get(int(m.geom_type[g]))
            if t is None:
                continue
            mat = int(m.geom_matid[g])
            geoms.append({
                "name": name(mujoco.mjtObj.mjOBJ_GEOM, g),
                "type": t, "body": int(m.geom_bodyid[g]),
                "size": np.round(m.geom_size[g], 6).tolist(),
                "pos": np.round(m.geom_pos[g], 6).tolist(),
                "quat": np.round(m.geom_quat[g], 6).tolist(),
                "material": name(mujoco.mjtObj.mjOBJ_MATERIAL, mat) if mat >= 0 else "",
                "rgba": np.round(m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g], 3).tolist(),
                "mesh": name(mujoco.mjtObj.mjOBJ_MESH, int(m.geom_dataid[g])) if t == "mesh" else "",
                "group": int(m.geom_group[g]),
            })
        meshes = {}
        for i in range(m.nmesh):
            va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]
            fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
            meshes[name(mujoco.mjtObj.mjOBJ_MESH, i)] = {
                "verts": np.round(m.mesh_vert[va:va + vn], 6).tolist(),
                "faces": m.mesh_face[fa:fa + fn].tolist(),
            }
        bodies = [name(mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
        cables = [name(mujoco.mjtObj.mjOBJ_TENDON, t) for t in self.cable_ids]
        return {"bodies": bodies, "geoms": geoms, "meshes": meshes, "cables": cables,
                "actuators": [a.name for a in self.sim.acts]}

    def save(self, path, meta=None):
        out = {"fps": self.fps, "meta": meta or {}, "static": self.static(), "frames": self.frames}
        with open(path, "w") as fh:
            json.dump(out, fh, separators=(",", ":"))
