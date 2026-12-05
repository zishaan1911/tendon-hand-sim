"""
Demo choreography. A demo is a list of keyframes; the player turns each into tendon targets for
the firmware and moves between them on minimum-jerk profiles (what a real motion planner would
stream to the hand), so the 15 motors never ask the supply for a current step.

Keyframe fields:
  T      seconds to move to this keyframe
  pose   joint angles in degrees (joints not listed go to 0)
  flim   grip force limits in N of tendon force, by actuator name or group
         ("fingers", "thumb", "all"); unset = hardware peak
  roll   forearm roll in degrees (0 = palm down, 180 = palm up); unset = keep
  label  shown in the viewer
"""
import numpy as np

from hand.actuation import ACT_INDEX

D = np.pi / 180
FINGERS4 = ("index", "middle", "ring", "little")


def curl(mcp, pip, dip=None, fingers=FINGERS4):
    dip = 0.75 * pip if dip is None else dip
    p = {}
    for n in fingers:
        p.update({f"{n}_mcp": mcp, f"{n}_pip": pip, f"{n}_dip": dip})
    return p


def merge(*ps):
    out = {}
    for p in ps:
        out.update(p)
    return out


OPEN = {}
RELAXED = merge(curl(12, 18), {"thumb_rot": 15, "thumb_mcp": 10, "thumb_ip": 10})
FIST = merge(curl(85, 100, 75), {"thumb_rot": 55, "thumb_flex": 35, "thumb_mcp": 45, "thumb_ip": 55})
POINT = merge(FIST, curl(0, 0, 0, ("index",)))
PEACE = merge(FIST, curl(0, 0, 0, ("index", "middle")), {"index_abd": 12, "ring_abd": -6})
SPREAD = {"index_abd": 18, "ring_abd": -10, "little_abd": -22}
# thumb-index tip pinch, solved by kinematic optimisation (tools_pinch.py)
PINCH = {"thumb_rot": 88.8, "thumb_flex": -13.0, "thumb_mcp": -10.0, "thumb_ip": -15.0,
         "index_mcp": 69.0, "index_pip": 13.6, "index_dip": 0.0}
PINCH_REST = merge(PINCH, curl(35, 50, None, ("middle", "ring", "little")))
WAVE = [merge(curl(80, 95, None, FINGERS4[:k]), {"thumb_rot": 20}) for k in range(1, 5)]

# Grasp shapes (palm up)
CUP = merge(curl(15, 20), {"thumb_rot": 35, "thumb_mcp": 10})
G_BALL = {"fingers": 25, "thumb": 35}
G_CAN = {"fingers": 60, "thumb": 70}
G_EGG = {"fingers": 7, "thumb": 9}
FULL = {"all": 1000.0}                  # hardware peak on every channel
POWER_PRE = merge(curl(25, 25), {"thumb_rot": 80, "thumb_flex": 0})
POWER = merge(curl(90, 100, 75), {"thumb_rot": 85, "thumb_flex": 30, "thumb_mcp": 40, "thumb_ip": 40})
TRIPOD_PRE = merge(curl(45, 10, 0, ("index", "middle")), curl(70, 80, None, ("ring", "little")),
                   {"thumb_rot": 85, "thumb_flex": -15, "thumb_mcp": -10, "thumb_ip": -10})
TRIPOD = merge(curl(80, 30, 15, ("index", "middle")), curl(70, 80, None, ("ring", "little")),
               {"thumb_rot": 92, "thumb_flex": 15, "thumb_mcp": 10, "thumb_ip": 10})


def K(T, pose, label="", flim=None, roll=None, gantry=None):
    """gantry: (x, y, z) offset of the forearm carriage in metres (teleop/pick scenes only)."""
    return dict(T=T, pose=pose, label=label, flim=flim or {}, roll=roll, gantry=gantry)


DEMOS = {
    "showcase": [
        K(0.6, RELAXED, "wake"),
        K(0.5, OPEN, "open"),
        K(0.5, SPREAD, "spread"),
        K(0.5, OPEN, ""),
        *[K(0.25, w, "finger roll") for w in WAVE],
        K(0.6, OPEN, ""),
        K(0.7, FIST, "fist"),
        K(0.4, FIST, ""),
        K(0.5, POINT, "point"),
        K(0.5, PEACE, "peace"),
        K(0.6, OPEN, ""),
        K(0.7, PINCH_REST, "pinch"),
        K(0.5, PINCH_REST, ""),
        K(0.6, merge(OPEN, {"wrist_flex": 35}), "wrist flex"),
        K(0.6, merge(OPEN, {"wrist_flex": -35}), ""),
        K(0.5, merge(OPEN, {"wrist_dev": 22}), "wrist deviation"),
        K(0.5, merge(OPEN, {"wrist_dev": -15}), ""),
        K(0.6, RELAXED, "rest"),
        K(0.5, RELAXED, ""),
    ],
    # upright display: the showcase routine, then a slow turn on the forearm roll joint and back
    "showcase_upright": [
        K(0.8, RELAXED, "wake"),
        K(0.5, OPEN, "open"),
        K(0.5, SPREAD, "spread"),
        K(0.5, OPEN, ""),
        *[K(0.25, w, "finger roll") for w in WAVE],
        K(0.6, OPEN, ""),
        K(0.7, FIST, "fist"),
        K(0.4, FIST, ""),
        K(0.5, POINT, "point"),
        K(0.5, PEACE, "peace"),
        K(0.6, OPEN, ""),
        K(0.7, PINCH_REST, "pinch"),
        K(0.5, PINCH_REST, ""),
        K(0.6, merge(OPEN, {"wrist_flex": 35}), "wrist flex"),
        K(0.6, merge(OPEN, {"wrist_flex": -35}), ""),
        K(0.5, merge(OPEN, {"wrist_dev": 22}), "wrist deviation"),
        K(0.5, merge(OPEN, {"wrist_dev": -15}), ""),
        K(2.4, RELAXED, "forearm roll 180", roll=180),
        K(0.6, RELAXED, ""),
        K(2.4, RELAXED, "", roll=0),
        K(0.6, RELAXED, "rest"),
    ],
    "ball": [
        K(0.6, CUP, "tennis ball resting in the palm"),
        K(0.9, POWER, "power grasp (25 N contact limit)", flim=G_BALL),
        K(0.4, POWER, "", flim=G_BALL),
        K(1.8, POWER, "roll palm-down: friction holds 58 g", flim=G_BALL, roll=0),
        K(1.2, POWER, "hold", flim=G_BALL),
        K(0.7, merge(POWER, {"wrist_flex": 30}), "wrist flex under load", flim=G_BALL),
        K(0.7, merge(POWER, {"wrist_flex": -25}), "", flim=G_BALL),
        K(0.5, POWER, "", flim=G_BALL),
        K(0.7, OPEN, "release"),
        K(1.0, RELAXED, ""),
    ],
    "can": [
        K(0.6, CUP, "330 ml can (0.35 kg) in the palm"),
        K(0.9, POWER, "power grasp (60 N contact limit)", flim=G_CAN),
        K(0.4, POWER, "", flim=G_CAN),
        K(1.8, POWER, "roll palm-down", flim=G_CAN, roll=0),
        K(1.5, POWER, "hold", flim=G_CAN),
        K(0.7, OPEN, "release"),
        K(1.0, RELAXED, ""),
    ],
    # power-supply stress test: everything snaps open/closed as fast as the motors allow
    "stress": [
        K(0.12, FIST, "snap fist", flim=FULL), K(0.12, merge(OPEN, SPREAD, {"wrist_flex": 40}), "snap open", flim=FULL),
        K(0.12, FIST, "", flim=FULL), K(0.12, merge(OPEN, SPREAD, {"wrist_flex": -40, "wrist_dev": 20}), "", flim=FULL),
        K(0.12, FIST, "", flim=FULL), K(0.12, OPEN, "", flim=FULL), K(0.5, RELAXED, "rest"),
    ],
    "egg": [
        K(0.6, CUP, "egg in the palm"),
        K(0.9, POWER, "gentle grasp (7 N contact limit)", flim=G_EGG),
        K(0.4, POWER, "", flim=G_EGG),
        K(1.8, POWER, "roll palm-down without crushing", flim=G_EGG, roll=0),
        K(1.5, POWER, "hold", flim=G_EGG),
        K(1.2, POWER, "roll back", flim=G_EGG, roll=180),
        K(0.7, CUP, "release"),
        K(0.6, CUP, ""),
    ],
}


# ---------------------------------------------------------------- pick-and-place (gantry scene)
# Grasps come from sim/grasp_planner.py (cached in sim/grasps.json): the gantry offset and a
# CONTACT pose for each object. The demo approaches with an opened copy of that pose, commands a
# little past contact (the firmware's contact-force limit sets the real grip), lifts, carries the
# object to the tray, lowers it and lets go.
TRAY = (-0.020, 0.000)          # tray centre on the table (hand/build_mjcf.py)
PICK_FLIM = {"ball": {"fingers": 25, "thumb": 30}, "can": {"fingers": 55, "thumb": 65},
             "cube": {"fingers": 35, "thumb": 40}}


def _load_grasps():
    import json, os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grasps.json")
    if not os.path.exists(path):
        return {}
    return json.load(open(path))


def pick_and_place(name, grasp):
    from sim.grasp_planner import squeeze, opened, OBJECTS
    deg = lambda p: {k: v / D for k, v in p.items()}
    contact = grasp["pose"]
    gx, gy, gz = grasp["gantry"]
    pre, close = deg(opened(contact)), deg(squeeze(contact))
    ox, oy = OBJECTS[name]["pos"][:2]
    # carry so the object lands on the tray centre: same hand-object offset as at the grasp
    tx, ty = gx + (TRAY[0] - ox), gy + (TRAY[1] - oy)
    zp = gz + 0.006                       # tray is 4 mm thick: put it down just above
    fl = PICK_FLIM[name]
    roll = grasp.get("roll_deg", 0.0)
    if roll:
        # side grasp: turn the palm to face the object, come down beside it, slide in
        side = -0.06
        return [
            K(0.9, merge(RELAXED), f"reach for the {name}", gantry=(gx, gy + side, gz + 0.10), roll=roll),
            K(0.7, pre, "pre-shape beside it", gantry=(gx, gy + side, gz), roll=roll),
            K(0.6, pre, "slide in", gantry=(gx, gy, gz), roll=roll),
            K(0.8, close, f"side grasp ({fl['fingers']} N contact limit)", flim=fl, gantry=(gx, gy, gz), roll=roll),
            K(0.3, close, "", flim=fl, gantry=(gx, gy, gz), roll=roll),
            K(1.0, close, "lift", flim=fl, gantry=(gx, gy, gz + 0.06), roll=roll),
            K(1.4, close, "carry to the tray", flim=fl, gantry=(tx, ty, gz + 0.06), roll=roll),
            K(0.9, close, "lower", flim=fl, gantry=(tx, ty, zp), roll=roll),
            K(0.6, pre, "release", gantry=(tx, ty, zp), roll=roll),
            K(0.6, pre, "back out", gantry=(tx, ty + side, zp), roll=roll),
            K(1.0, RELAXED, "", gantry=(0.0, 0.0, 0.0), roll=0.0),
        ]
    return [
        K(0.9, merge(RELAXED), f"reach for the {name}", gantry=(gx, gy, gz + 0.06)),
        K(0.6, pre, "pre-shape over it", gantry=(gx, gy, gz + 0.04)),
        K(0.7, pre, "descend", gantry=(gx, gy, gz)),
        K(0.8, close, f"grasp ({fl['fingers']} N contact limit)", flim=fl, gantry=(gx, gy, gz)),
        K(0.3, close, "", flim=fl, gantry=(gx, gy, gz)),
        K(1.0, close, "lift", flim=fl, gantry=(gx, gy, gz + 0.16)),
        K(1.4, close, "carry to the tray", flim=fl, gantry=(tx, ty, gz + 0.16)),
        K(0.9, close, "lower", flim=fl, gantry=(tx, ty, zp)),
        K(0.6, pre, "release", gantry=(tx, ty, zp)),
        K(0.8, OPEN, "retreat", gantry=(tx, ty, zp + 0.08)),
        K(0.9, RELAXED, "", gantry=(0.0, 0.0, 0.0)),
    ]


for _name, _g in _load_grasps().items():
    # pick_can: neither the planned top (claw) nor side (forearm roll 90) grasp holds the 0.35 kg
    # upright can yet (see CHANGELOG); the sequence code supports both, so it's one fix away.
    if _name in PICK_FLIM and _name != "can":
        DEMOS[f"pick_{_name}"] = pick_and_place(_name, _g)


def min_jerk(s):
    s = np.clip(s, 0, 1)
    return s ** 3 * (10 - 15 * s + 6 * s * s), (30 * s * s - 60 * s ** 3 + 30 * s ** 4)


class Player:
    def __init__(self, sim, demo):
        self.sim = sim
        self.keys = DEMOS[demo] if isinstance(demo, str) else demo
        acts = sim.acts
        hw = sim.fw.f_limit_hw
        groups = {"fingers": [i for i, a in enumerate(acts) if a.kind == "tendon" and not a.name.startswith("thumb")],
                  "thumb": [i for i, a in enumerate(acts) if a.name.startswith("thumb")],
                  "all": list(range(len(acts)))}
        self.x, self.fl, self.roll, self.t0 = [], [], [], []
        roll = float(np.degrees(sim.d.ctrl[sim.roll_id]))
        t = 0.0
        x_prev = sim.x0.copy()
        for k in self.keys:
            pose = {j: v * D for j, v in k["pose"].items()}
            x = sim.joint_targets_to_x(pose)
            fl = hw.copy()
            for name, val in k["flim"].items():
                idx = groups[name] if name in groups else [ACT_INDEX[name]]
                fl[idx] = val
            self.x.append(x)
            self.fl.append(fl)
            roll = roll if k["roll"] is None else k["roll"]
            self.roll.append(roll)
            self.t0.append(t)
            t += k["T"]
        self.duration = t
        self.x_start = sim.x0.copy()
        self.roll_start = float(np.degrees(sim.d.ctrl[sim.roll_id]))

    def label_at(self, t):
        lab = ""
        for k, t0 in zip(self.keys, self.t0):
            if t >= t0 and k["label"]:
                lab = k["label"]
        return lab

    def update(self, t):
        """Set firmware targets for time t (seconds since the demo started)."""
        i = int(np.searchsorted(self.t0, t, side="right") - 1)
        i = max(0, min(i, len(self.keys) - 1))
        T = self.keys[i]["T"]
        s = (t - self.t0[i]) / T
        fw = self.sim.fw
        if i != getattr(self, "_seg", None):
            # Start each move from where the encoders say the cables ARE, not from the last
            # target. A grip holds its target several mm beyond the object; starting a release
            # from there would slam all motors to peak current at once and brown out the bus.
            self._seg = i
            self._seg_start = fw.x_prev.copy()
        a = self._seg_start
        b = self.x[i]
        p, dp = min_jerk(s)
        fw.x_ref = a + (b - a) * p
        fw.v_ref = (b - a) * dp / T if s < 1 else np.zeros_like(b)
        fw.set_force_limit(self.fl[i])
        ra = self.roll_start if i == 0 else self.roll[i - 1]
        self.sim.set_roll(ra + (self.roll[i] - ra) * p)
        return i
