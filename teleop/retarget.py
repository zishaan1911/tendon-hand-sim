"""
Human hand landmarks (MediaPipe's 21 points) -> robot joint targets.

Input: 21 x 3 metric "world" landmarks (any rigid frame, either chirality) and optionally the
21 x 2 normalised image landmarks. Output: robot joint angles (radians), wrist/forearm angles
relative to a calibrated neutral pose, and a hand displacement for the gantry scene.

How each robot DOF is found
  finger MCP     elevation of the proximal bone out of the palm plane
  finger PIP/DIP signed bend between successive bones about the finger's own lateral axis
  spread         angle between index and little proximal bones in the palm plane (one motor
                 drives all three abduction joints, so only the total spread matters)
  thumb rot/flex the robot (rot, flex) whose metacarpal direction best matches the human one
                 (1 deg lookup table built from the robot's own kinematics)
  thumb MCP/IP   signed bends about the robot thumb's flexion axis at that configuration
  pinch assist   when the human thumb tip nears a fingertip, blend toward a pre-solved robot
                 pinch pose for that finger, so a human pinch becomes a robot pinch even though
                 the two hands have different proportions
  wrist, roll    palm orientation relative to the calibration pose, decomposed in the robot's
                 joint order: forearm roll (x) -> wrist deviation (z) -> wrist flexion (y)
  position       image position of the palm and its apparent scale (ratio of image size to
                 metric size, which does not depend on how the hand is turned)

Chirality: MediaPipe's world frame may be mirrored (selfie images) and the user may show a
left hand. Fingers only bend one way, so the sign of the PIP/DIP bends tells which way the palm
faces; the palm frame is flipped to match. That makes the output identical for a right hand, a
left hand (which drives the robot as its mirror image) and a mirrored camera.
"""
from dataclasses import dataclass, field
import math
import numpy as np

from teleop.kinematics import HandKinematics, FINGERS4, pinch_poses

WRIST = 0
THUMB = (1, 2, 3, 4)
FINGER_IDX = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "little": (17, 18, 19, 20)}
TIPS = {"index": 8, "middle": 12, "ring": 16, "little": 20}

D = math.pi / 180
SPREAD_FULL = {"index_abd": 18 * D, "ring_abd": -10 * D, "little_abd": -22 * D}


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def signed_angle(u, v, axis):
    return math.atan2(float(np.dot(np.cross(u, v), axis)), float(np.dot(u, v)))


def smoothstep(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


class OneEuro:
    """One-euro filter (Casiez et al. 2012): little lag when moving, little jitter when still."""

    def __init__(self, min_cutoff=1.5, beta=0.4, d_cutoff=2.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = self.dx + a_d * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))
        self.x = self.x + a * (x - self.x)
        return self.x.copy()

    def reset(self):
        self.x = None


@dataclass
class Retarget:
    pose: dict                      # robot joint -> rad (fingers, thumb, abduction)
    wrist_flex: float = 0.0         # rad
    wrist_dev: float = 0.0          # rad
    roll: float = 0.0               # rad, relative to calibration
    move: np.ndarray = field(default_factory=lambda: np.zeros(3))   # m, robot frame displacement
    chirality: int = 1
    pinch: str = ""                 # finger being pinched, if any
    pinch_w: float = 0.0
    spread: float = 0.0             # 0..1
    debug: dict = field(default_factory=dict)


class Retargeter:
    def __init__(self, kin=None, use_pinch=True, smooth=True,
                 move_gain=(0.35, 0.45, 0.45), spread_range=(10.0, 50.0)):
        self.kin = kin or HandKinematics()
        self.kin.thumb_table()
        self.pinch = pinch_poses() if use_pinch else {}
        self.use_pinch = use_pinch
        self.smooth = smooth
        self.chir_ev = 0.0
        self.chirality = 1
        self.chirality_locked = False
        self._thumb_prev = None
        self.R0 = None              # calibrated palm orientation
        self.img0 = None            # calibrated (u, v, log scale)
        self.move_gain = np.array(move_gain)   # m per unit (forward per e-fold of scale, lateral/vertical per image width)
        self.spread_range = spread_range
        names = list(self.kin.qadr)
        self.names = names
        self.f_pose = OneEuro(1.2, 0.6)
        self.f_wrist = OneEuro(0.8, 0.3)
        self.f_move = OneEuro(0.8, 1.5)
        self.lo = np.array([self.kin.range[n][0] for n in names])
        self.hi = np.array([self.kin.range[n][1] for n in names])

    # ------------------------------------------------------------------ frames
    def palm_frame(self, P):
        x = unit(P[FINGER_IDX["middle"][0]] - P[WRIST])
        y = P[FINGER_IDX["index"][0]] - P[FINGER_IDX["little"][0]]
        y = unit(y - np.dot(y, x) * x)
        z = np.cross(x, y)
        return x, y, z

    def _finger_bends(self, Q, f):
        a, b, c, d = FINGER_IDX[f]
        b1, b2, b3 = Q[b] - Q[a], Q[c] - Q[b], Q[d] - Q[c]
        m = Q[a] - Q[WRIST]
        h = np.array([b1[0], b1[1], 0.0]) + 0.3 * np.array([m[0], m[1], 0.0]) * np.linalg.norm(b1) / max(np.linalg.norm(m), 1e-9)
        lat = unit(np.cross(np.array([0.0, 0.0, 1.0]), h))
        mcp = math.atan2(-b1[2], math.hypot(b1[0], b1[1]))
        pip = signed_angle(b1, b2, lat)
        dip = signed_angle(b2, b3, lat)
        return mcp, pip, dip, b1

    def _update_chirality(self, Q, dt):
        """Fingers only flex: the sign of the PIP+DIP bends says which side the palm is on."""
        ev = 0.0
        for f in FINGERS4:
            _, pip, dip, _ = self._finger_bends(Q, f)
            ev += pip + dip
        ev = math.degrees(ev)                      # summed bend in degrees, +ve when frame is right-handed
        a = min(dt / 0.4, 1.0)
        self.chir_ev += a * (ev - self.chir_ev)
        if not self.chirality_locked and self.chir_ev < -40:
            return -1
        return 0

    # ------------------------------------------------------------------ main
    def calibrate(self):
        """Next frame's palm orientation / image position become the neutral pose."""
        self.R0 = None
        self.img0 = None
        self.f_wrist.reset()
        self.f_move.reset()

    def __call__(self, world, image=None, t=0.0, dt=1 / 30, aspect=4 / 3):
        P = np.asarray(world, float)
        x, y, z = self.palm_frame(P)
        R = np.stack([x, y, z * self.chirality], 1)
        Q = (P - P[WRIST]) @ R
        if self._update_chirality(Q, dt) == -1:
            # fingers appear to bend backwards: the frame is mirrored, so flip it
            self.chirality = -self.chirality
            self.chir_ev = -self.chir_ev
            R = np.stack([x, y, z * self.chirality], 1)
            Q = (P - P[WRIST]) @ R
            self.R0 = None
            self.f_pose.reset()

        pose = {}
        mcps = []
        b1s = {}
        for f in FINGERS4:
            mcp, pip, dip, b1 = self._finger_bends(Q, f)
            pose[f"{f}_mcp"], pose[f"{f}_pip"], pose[f"{f}_dip"] = mcp, pip, dip
            mcps.append(mcp)
            b1s[f] = b1
        # spread from the in-plane angle between index and little proximal bones
        ai = math.atan2(b1s["index"][1], b1s["index"][0])
        al = math.atan2(b1s["little"][1], b1s["little"][0])
        spread_deg = math.degrees(ai - al)
        w_flat = max(0.0, math.cos(min(max(np.mean(mcps), 0.0), math.pi / 2))) ** 2
        s0, s1 = self.spread_range
        spread = min(max((spread_deg - s0) / (s1 - s0), 0.0), 1.0) * w_flat
        for j, v in SPREAD_FULL.items():
            pose[j] = v * spread

        # thumb
        t1 = unit(Q[THUMB[1]] - Q[THUMB[0]])
        t2 = Q[THUMB[2]] - Q[THUMB[1]]
        t3 = Q[THUMB[3]] - Q[THUMB[2]]
        bends = [unit(v) for v in (t2, t3) if np.linalg.norm(v) > 1e-6]
        # weight each bone's plane constraint by how bent it is (a straight bone says nothing)
        wb = []
        prevb = t1
        for v in bends:
            wb.append(np.linalg.norm(np.cross(prevb, v)) * v)
            prevb = v
        (rot, flex), yax, match = self.kin.thumb_from_direction(t1, bends=bends, prev=self._thumb_prev)
        self._thumb_prev = (rot, flex)
        pose["thumb_rot"], pose["thumb_flex"] = float(rot), float(flex)
        pose["thumb_mcp"] = signed_angle(t1, t2, yax)
        pose["thumb_ip"] = signed_angle(t2, t3, yax)

        # pinch assist
        L = np.linalg.norm(Q[FINGER_IDX["middle"][0]])          # wrist -> middle MCP, ~85 mm
        best, best_d = "", 9.0
        for f in FINGERS4:
            dd = np.linalg.norm(Q[THUMB[3]] - Q[TIPS[f]]) / max(L, 1e-6)
            if dd < best_d:
                best, best_d = f, dd
        pw = smoothstep(0.55, 0.22, best_d) if self.use_pinch else 0.0
        if pw > 0 and best in self.pinch:
            for j, v in self.pinch[best].items():
                pose[j] = (1 - pw) * pose.get(j, 0.0) + pw * v

        vec = np.array([pose.get(n, 0.0) for n in self.names])
        vec = np.clip(vec, self.lo, self.hi)
        if self.smooth:
            vec = self.f_pose(vec, t)
        pose = dict(zip(self.names, vec))

        # wrist / forearm roll relative to calibration (mirror-invariant, see module doc)
        if self.R0 is None:
            self.R0 = R.copy()
        Rr = self.R0.T @ R
        dev = math.asin(min(max(-Rr[0, 1], -1.0), 1.0))
        flexw = math.atan2(Rr[0, 2], Rr[0, 0])
        roll = math.atan2(Rr[2, 1], Rr[1, 1])
        wr = np.array([flexw, dev, roll])
        if self.smooth:
            wr = self.f_wrist(wr, t)

        move = np.zeros(3)
        if image is not None:
            I = np.asarray(image, float)[:, :2].copy()
            I[:, 0] *= aspect                        # square pixels: x in units of image height
            palm_pts = [0, 5, 9, 13, 17]
            c = I[palm_pts].mean(0)
            # metric->image scale from all 21 points, using the world landmarks' camera-plane extent
            Wc = P[:, :2] - P[:, :2].mean(0)
            Ic = I - I.mean(0)
            scale = math.sqrt((Ic ** 2).sum() / max((Wc ** 2).sum(), 1e-12))
            cur = np.array([c[0], c[1], math.log(max(scale, 1e-6))])
            if self.img0 is None:
                self.img0 = cur.copy()
            du, dv, ds = cur - self.img0
            g = self.move_gain
            # robot frame: +X forward (toward the screen), +Y robot's left, +Z up
            move = np.array([g[0] * ds, -g[1] * du, -g[2] * dv])
            if self.smooth:
                move = self.f_move(move, t)

        return Retarget(pose=pose, wrist_flex=float(wr[0]), wrist_dev=float(wr[1]), roll=float(wr[2]),
                        move=move, chirality=self.chirality, pinch=best if pw > 0.05 else "", pinch_w=pw,
                        spread=spread, debug={"thumb_match": match, "spread_deg": spread_deg, "pinch_d": best_d,
                                              "chir_ev": self.chir_ev})
