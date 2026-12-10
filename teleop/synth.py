"""
Synthetic MediaPipe-style hand landmarks, for testing the retargeter and for running the teleop
without a camera (python run.py teleop --source synth).

Bone DIRECTIONS come from the robot's own kinematics at a given joint pose; bone LENGTHS and
knuckle positions are human (adult, ~185 mm hand), so the retargeter sees the proportions of a
real hand while the right answer is known exactly.
"""
import math
import numpy as np

from teleop.kinematics import HandKinematics, FINGERS4
from teleop.retarget import FINGER_IDX, THUMB, SPREAD_FULL

HUMAN_MCP = {"index": (0.080, 0.022, 0.0), "middle": (0.083, 0.002, 0.0),
             "ring": (0.078, -0.016, 0.0), "little": (0.070, -0.032, 0.0)}
HUMAN_LEN = {"index": (0.040, 0.024, 0.019), "middle": (0.045, 0.028, 0.020),
             "ring": (0.042, 0.026, 0.019), "little": (0.033, 0.019, 0.017)}
THUMB_CMC = (0.020, 0.022, -0.012)
THUMB_LEN = (0.042, 0.032, 0.026)


def rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def landmarks(pose, kin, R=np.eye(3), mirror=False, center=(0.0, 0.0, 0.5), focal=1.4, aspect=4 / 3,
              noise=0.0, rng=None):
    """Return (world 21x3, image 21x3) for a robot joint pose (radians).

    R rotates the palm frame into the camera frame. mirror=True reflects the world points
    (what a selfie-flipped image or a left hand looks like)."""
    kin.fk(pose)
    P = np.zeros((21, 3))
    for f in FINGERS4:
        a, b, c, d = FINGER_IDX[f]
        P[a] = HUMAN_MCP[f]
        L = HUMAN_LEN[f]
        P[b] = P[a] + L[0] * kin.body_axis(f"{f}_prox")
        P[c] = P[b] + L[1] * kin.body_axis(f"{f}_mid")
        P[d] = P[c] + L[2] * kin.body_axis(f"{f}_dist")
    P[THUMB[0]] = THUMB_CMC
    P[THUMB[1]] = P[THUMB[0]] + THUMB_LEN[0] * kin.body_axis("thumb_meta")
    P[THUMB[2]] = P[THUMB[1]] + THUMB_LEN[1] * kin.body_axis("thumb_prox")
    P[THUMB[3]] = P[THUMB[2]] + THUMB_LEN[2] * kin.body_axis("thumb_dist")
    W = (P - P.mean(0)) @ np.asarray(R).T
    if mirror:
        W[:, 0] *= -1
    if noise and rng is not None:
        W = W + rng.normal(0, noise, W.shape)
    cam = W + np.asarray(center)
    img = np.zeros((21, 3))
    img[:, 0] = (0.5 * aspect + focal * cam[:, 0] / cam[:, 2]) / aspect
    img[:, 1] = 0.5 + focal * cam[:, 1] / cam[:, 2]
    img[:, 2] = cam[:, 2] - center[2]
    return W, img


# ---------------------------------------------------------------------------- a scripted "user"
D = math.pi / 180


def _curl(m, p, fingers=FINGERS4, dip=None):
    out = {}
    for f in fingers:
        out.update({f"{f}_mcp": m * D, f"{f}_pip": p * D, f"{f}_dip": (0.75 * p if dip is None else dip) * D})
    return out


class ScriptedUser:
    """A pretend person in front of the camera: open hand, fist, pinches, waving the wrist,
    reaching down to the table, grasping, lifting. Used by --source synth."""

    def __init__(self, kin, mirror=True):
        self.kin = kin
        self.mirror = mirror
        sp = {k: v for k, v in SPREAD_FULL.items()}
        thumb_open = {"thumb_rot": 10 * D, "thumb_mcp": 5 * D}
        self.keys = [
            # (duration, pose, palm rotation (axis, deg) relative to facing the camera, hand centre offset)
            (1.5, thumb_open, None, (0, 0, 0)),
            (1.0, {**thumb_open, **sp}, None, (0, 0, 0)),
            (1.0, {**_curl(85, 100, dip=70), "thumb_rot": 55 * D, "thumb_flex": 35 * D, "thumb_mcp": 45 * D, "thumb_ip": 55 * D}, None, (0, 0, 0)),
            (1.0, thumb_open, None, (0, 0, 0)),
            (1.0, None, "index", (0, 0, 0)),
            (0.8, thumb_open, None, (0, 0, 0)),
            (1.0, None, "middle", (0, 0, 0)),
            (0.8, thumb_open, None, (0, 0, 0)),
            (1.0, thumb_open, ((0, 1, 0), 35), (0, 0, 0)),
            (1.0, thumb_open, ((0, 1, 0), -30), (0, 0, 0)),
            (1.0, thumb_open, ((1, 0, 0), 60), (0, 0, 0)),
            (1.0, thumb_open, None, (0, 0, 0)),
            # reach down and forward, close, lift, put back
            (1.5, {**_curl(20, 20), "thumb_rot": 70 * D}, None, (0.10, 0.0, -0.08)),
            (1.2, {**_curl(80, 90, dip=65), "thumb_rot": 85 * D, "thumb_flex": 30 * D, "thumb_mcp": 40 * D, "thumb_ip": 40 * D}, None, (0.10, 0.0, -0.08)),
            (1.5, {**_curl(80, 90, dip=65), "thumb_rot": 85 * D, "thumb_flex": 30 * D, "thumb_mcp": 40 * D, "thumb_ip": 40 * D}, None, (0.10, 0.0, 0.0)),
            (1.0, {**_curl(80, 90, dip=65), "thumb_rot": 85 * D, "thumb_flex": 30 * D, "thumb_mcp": 40 * D, "thumb_ip": 40 * D}, None, (0.10, 0.0, -0.08)),
            (1.0, thumb_open, None, (0.10, 0.0, -0.08)),
            (1.5, thumb_open, None, (0, 0, 0)),
        ]
        from teleop.kinematics import pinch_poses
        self.pinch = pinch_poses()
        self.T = sum(k[0] for k in self.keys)

    def _key(self, i):
        dur, pose, extra, off = self.keys[i]
        if pose is None:
            pose = dict(self.pinch[extra])
            extra = None
        rv = np.zeros(3)
        if extra is not None:
            ax, deg = extra
            rv = np.asarray(ax, float) * deg * D
        return pose, rv, np.asarray(off, float)

    def sample(self, t):
        t = t % self.T
        acc = 0.0
        for i, k in enumerate(self.keys):
            if t < acc + k[0] or i == len(self.keys) - 1:
                s = min((t - acc) / k[0], 1.0)
                break
            acc += k[0]
        s = s * s * (3 - 2 * s)
        p1, r1, o1 = self._key(i)
        p0, r0, o0 = self._key(i - 1) if i > 0 else self._key(len(self.keys) - 1)
        names = set(p0) | set(p1)
        pose = {n: (1 - s) * p0.get(n, 0.0) + s * p1.get(n, 0.0) for n in names}
        rv = (1 - s) * r0 + s * r1
        off = (1 - s) * o0 + s * o1
        # palm facing the camera, fingers up. Columns: palm x (fingers), y (thumb side), z (back)
        # in camera coordinates (x right, y down, z away from the camera).
        base = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        ang = np.linalg.norm(rv)
        R = base @ (rot(rv, ang) if ang > 1e-9 else np.eye(3))
        # off = (forward toward the screen, robot-left, up) in metres
        center = np.array([-off[1], -off[2], 0.5 - off[0]])
        world, img = landmarks(pose, self.kin, R=R, mirror=self.mirror, center=center)
        return world, img, pose


# ---------------------------------------------------------------------------- whole-arm user
HUMAN_UPPER, HUMAN_FORE = 0.290, 0.255           # adult shoulder->elbow, elbow->wrist (m)
SHOULDER_HALF, SHOULDER_Z = 0.190, 0.450         # above the hip midpoint (Pose's world origin)
CAMERA_X = 0.95                                  # laptop camera this far in front of the shoulders


def arm_ik(model, wrist, Rpalm, q0=None):
    """Robot arm + wrist angles (q[4], roll, dev, flex) that put the wrist at `wrist` with the palm
    frame Rpalm; the redundancy is settled by staying near q0."""
    from scipy.optimize import least_squares
    from teleop import arm as A
    from hand import params as HP
    q0 = np.array([A.B.ARM_HOME[n] for n in A.JOINTS] + [0.0, 0.0, 0.0]) if q0 is None else np.asarray(q0, float)
    lo = np.concatenate([A.LO, [A.ROLL_RANGE[0], HP.WRIST_DEV_RANGE[0], HP.WRIST_FLEX_RANGE[0]]])
    hi = np.concatenate([A.HI, [A.ROLL_RANGE[1], HP.WRIST_DEV_RANGE[1], HP.WRIST_FLEX_RANGE[1]]])

    def res(x):
        R, w = model.palm_frame(x[:4], x[4], x[5], x[6])
        return np.concatenate([20 * (w - wrist), (R - Rpalm).ravel(), 0.02 * (x - q0)])
    sol = least_squares(res, np.clip(q0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi))
    return sol.x


class ScriptedArmUser:
    """A pretend person using their whole arm: waves the wrist, turns the forearm, then reaches
    over the ball on the table, grasps it, lifts it, carries it to the tray and lets go.
    Keyframes are robot joint angles (solved by IK for the table targets); the landmarks are
    what a person with human limb lengths making those joint angles would show the camera."""

    def __init__(self, kin, mirror=True, side=1):
        import json
        import os
        from teleop import arm as A
        from teleop.kinematics import pinch_poses
        self.kin, self.mirror, self.side = kin, mirror, side
        self.A = A
        self.robot = A.ArmModel()
        self.human = A.ArmModel(shoulder=(0.0, -SHOULDER_HALF, SHOULDER_Z), upper=HUMAN_UPPER, forearm=HUMAN_FORE)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        g = json.load(open(os.path.join(here, "sim", "grasps.json")))["ball"]
        from sim.grasp_planner import squeeze, opened
        contact = g["pose"]
        pre, close = opened(contact), squeeze(contact)
        self.pinch = pinch_poses()
        relaxed = {**_curl(12, 18), "thumb_rot": 15 * D, "thumb_mcp": 10 * D, "thumb_ip": 10 * D}
        fist = {**_curl(85, 100, dip=70), "thumb_rot": 55 * D, "thumb_flex": 35 * D, "thumb_mcp": 45 * D, "thumb_ip": 55 * D}
        level = np.eye(3)                                  # palm down, fingers forward
        # the gantry pick's wrist position for the ball (forearm origin), now reached by the arm
        gw = np.array(g["gantry"]) + np.array([0.0, 0.0, B_HAND_HEIGHT()])
        tray = np.array([-0.020, 0.000])
        ball = np.array([0.150, 0.110])
        tw = np.array([gw[0] + tray[0] - ball[0], gw[1] + tray[1] - ball[1], gw[2] + 0.006])
        home = np.array([A.B.ARM_HOME[n] for n in A.JOINTS] + [0.0, 0.0, 0.0])
        ik = lambda w, q0=home: arm_ik(self.robot, np.asarray(w, float), level, q0)
        above = ik(gw + [0, 0, 0.07])
        at = ik(gw, above)
        lift = ik(gw + [0, 0, 0.12], at)
        carry = ik(tw + [0, 0, 0.12], lift)
        down = ik(tw, carry)
        up = ik(tw + [0, 0, 0.08], down)
        wflex = home + [0, 0, 0, 0, 0, 0, 30 * D]
        wroll = home + [0, 0, 0, 0, 70 * D, 0, 0]
        self.keys = [
            (1.5, relaxed, home), (1.0, relaxed, wflex), (1.0, relaxed, wroll), (1.0, fist, home),
            (1.0, relaxed, home),
            (1.6, pre, above), (1.2, pre, at), (1.0, close, at), (0.5, close, at), (1.3, close, lift),
            (1.6, close, carry), (1.2, close, down), (0.7, pre, down), (0.8, pre, up), (1.5, relaxed, home),
        ]
        self.T = sum(k[0] for k in self.keys)
        self.grasp_t = sum(k[0] for k in self.keys[:8])
        # hand-centroid offset in the palm frame (for the hand's image position)
        W0, _ = landmarks({}, kin, R=np.eye(3), mirror=False, center=(0, 0, 0))
        self._mean_local = -W0[0]

    def state(self, t):
        t = t % self.T
        acc = 0.0
        for i, k in enumerate(self.keys):
            if t < acc + k[0] or i == len(self.keys) - 1:
                s = min((t - acc) / k[0], 1.0)
                break
            acc += k[0]
        s = s * s * (3 - 2 * s)
        _, p1, a1 = self.keys[i]
        _, p0, a0 = self.keys[i - 1] if i > 0 else self.keys[-1]
        names = set(p0) | set(p1)
        pose = {n: (1 - s) * p0.get(n, 0.0) + s * p1.get(n, 0.0) for n in names}
        return pose, (1 - s) * a0 + s * a1

    def sample(self, t, noise=0.0, depth_scale=1.0, rng=None):
        """-> (pose_world 33x3, pose_image 33x3, hand_world 21x3, hand_image 21x3, truth dict).
        depth_scale < 1 imitates a model that underestimates depth along the camera axis."""
        A = self.A
        pose, a = self.state(t)
        q, (roll, dev, flex) = a[:4], a[4:]
        el, F, wr = self.human.fk(q)
        Rp, _ = self.human.palm_frame(q, roll, dev, flex)
        S = self.human.S
        pts = np.zeros((33, 3))
        pts[[23, 24]] = [(0, SHOULDER_HALF * 0.55, 0), (0, -SHOULDER_HALF * 0.55, 0)]
        pts[0] = (0.02, 0, SHOULDER_Z + 0.22)                                   # nose
        # chain A = the person's left (resting), chain B = right (driving); reflected below if side < 0
        lS = np.array([0.0, SHOULDER_HALF, SHOULDER_Z])
        pts[11], pts[13], pts[15] = lS, lS + (0.02, 0.01, -HUMAN_UPPER), lS + (0.03, 0.01, -HUMAN_UPPER - HUMAN_FORE)
        pts[17], pts[19], pts[21] = pts[15] + (0, 0.01, -0.07), pts[15] + (0.02, -0.01, -0.08), pts[15] + (0.03, -0.02, -0.04)
        pts[12], pts[14], pts[16] = S, el, wr
        pts[18] = wr + Rp @ np.array([0.070, -0.032, 0.0])
        pts[20] = wr + Rp @ np.array([0.080, 0.022, 0.0])
        pts[22] = wr + Rp @ np.array([0.050, 0.050, -0.010])
        Rcam_palm = A.M_CAM.T @ Rp
        hand_center = wr + Rp @ self._mean_local
        if self.side < 0:
            pts[:, 1] *= -1
            hand_center = hand_center * np.array([1, -1, 1])
        cam_pos = np.array([CAMERA_X, 0.0, SHOULDER_Z])

        to_cam = lambda p, origin: (np.atleast_2d(p) - origin) @ A.M_CAM     # rows: M_CAM.T @ (p - origin)
        world = to_cam(pts, np.zeros(3))
        world[:, 2] *= depth_scale
        c = to_cam(pts, cam_pos)
        hc = to_cam(hand_center, cam_pos)[0]
        if self.mirror:
            world[:, 0] *= -1
            c[:, 0] *= -1
            hc[0] *= -1
        aspect, focal = 4 / 3, 1.4
        img = np.zeros((33, 3))
        img[:, 0] = (0.5 * aspect + focal * c[:, 0] / c[:, 2]) / aspect
        img[:, 1] = 0.5 + focal * c[:, 1] / c[:, 2]
        img[:, 2] = c[:, 2] - CAMERA_X
        # the hand: palm rotation in camera coordinates; a left hand is the reflection of a right one
        # (left hand = right hand reflected in camera x; the selfie flip reflects it once more)
        hand_mirror = self.mirror if self.side > 0 else not self.mirror
        hw, himg = landmarks(pose, self.kin, R=Rcam_palm, mirror=hand_mirror, center=hc)
        hw[:, 2] *= depth_scale
        if noise and rng is not None:
            world = world + rng.normal(0, noise, world.shape)
            hw = hw + rng.normal(0, noise * 0.3, hw.shape)
        truth = {"pose": pose, "q": q, "roll": roll, "dev": dev, "flex": flex}
        return world, img, hw, himg, truth


def B_HAND_HEIGHT():
    from hand.build_mjcf import HAND_HEIGHT
    return HAND_HEIGHT
