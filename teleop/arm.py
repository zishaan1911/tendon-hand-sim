"""
Whole-arm retargeting: the operator's shoulder, elbow, forearm and wrist -> the robot arm.

Input: MediaPipe Pose world landmarks (33 x 3, metres) for the shoulders, elbows, wrists and the
coarse hand points, plus the hand landmarker's 21 world landmarks for an accurate palm frame.
Output: the robot's four arm joints, forearm roll and wrist flexion/deviation. Fingers still come
from teleop/retarget.py.

Mapping: joint for joint. Directions are measured in a torso frame (X forward toward the camera,
Y the operator's left, Z up), so the robot's shoulder does what yours does relative to your body:
  upper arm direction        -> shoulder_flex, shoulder_abd   (analytic inverse of the chain)
  forearm in the upper arm   -> shoulder_rot, elbow
  palm in the forearm frame  -> forearm_roll, wrist_dev, wrist_flex
The wrist is measured relative to the robot's own forearm frame at the joint angles it will
actually use (after limits and singularity handling), so whatever the shoulder can't match, the
roll absorbs, and the palm ends up pointing where yours does.

Left arms drive the robot (a right arm) as its mirror image: every point is reflected through
the torso's sagittal plane first.

Depth: monocular depth is MediaPipe's weakest axis, and the most common teleop posture (forearm
pointing at the screen) is the one where it matters most. Each bone's camera-plane length is
measured directly; the bone's true length is learned as the longest camera-plane length seen
(a bone parallel to the screen shows its full length), so the depth component is
sqrt(L^2 - planar^2), with its sign from the model. That is blended with the model's own depth.
"""
from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np

from hand import build_mjcf as B
from hand import params as P
from teleop.retarget import OneEuro, smoothstep, unit

# MediaPipe Pose landmark indices: (shoulder, elbow, wrist, pinky, index, thumb) per side.
# Which chain is the operator's left is decided from geometry, not the labels (mirrored frames).
CHAIN_A = (11, 13, 15, 17, 19, 21)
CHAIN_B = (12, 14, 16, 18, 20, 22)
ARM_LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (17, 19), (16, 18), (16, 20), (18, 20),
             (11, 23), (12, 24), (23, 24)]

# camera frame (x right, y down, z away from the camera; un-mirrored) -> robot-aligned frame
# (X forward toward the camera, Y the operator's left, Z up)
M_CAM = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

JOINTS = B.ARM_JOINTS
AX = {n: np.array(B.ARM_AXES[n], float) for n in JOINTS}
LO = np.array([B.ARM_RANGE[n][0] for n in JOINTS])
HI = np.array([B.ARM_RANGE[n][1] for n in JOINTS])
ROLL_RANGE = (-0.2, math.pi + 0.2)
FORE_RATIO = 0.86                  # adult forearm (elbow->wrist) / upper arm (shoulder->elbow)


def rot(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


R_ELBOW_MOUNT = rot((0, 1, 0), math.pi / 2)        # the elbow body's quat in the MJCF


class ArmModel:
    """Analytic forward/inverse kinematics of the robot arm; mirrors hand/build_mjcf.py exactly."""

    def __init__(self, shoulder=B.ARM_SHOULDER, upper=B.ARM_UPPER, forearm=B.ARM_FOREARM):
        self.S = np.asarray(shoulder, float)
        self.L1, self.L2 = upper, forearm

    @staticmethod
    def upper_frame(q):
        return rot(AX["shoulder_flex"], q[0]) @ rot(AX["shoulder_abd"], q[1]) @ rot(AX["shoulder_rot"], q[2])

    def fk(self, q):
        """q = (flex, abd, rot, elbow). Returns elbow point, forearm frame F (columns: forearm axis
        toward the hand, then the forearm's Y and Z before roll) and wrist point (forearm origin)."""
        Ru = self.upper_frame(q)
        elbow = self.S + Ru @ np.array([0.0, 0.0, -self.L1])
        F = Ru @ R_ELBOW_MOUNT @ rot(AX["elbow"], q[3])
        wrist = elbow + F @ np.array([self.L2, 0.0, 0.0])
        return elbow, F, wrist

    def palm_frame(self, q, roll, dev, flex):
        _, F, wrist = self.fk(q)
        return F @ rot((1, 0, 0), roll) @ rot((0, 0, 1), dev) @ rot((0, 1, 0), flex), wrist

    @staticmethod
    def solve_shoulder(u):
        """Upper-arm unit direction -> (flex, abd). Inverse of upper_frame(q) @ (0, 0, -1)."""
        abd = math.asin(min(max(-u[1], -1.0), 1.0))
        flex = math.atan2(u[0], -u[2])
        return flex, abd

    @staticmethod
    def solve_elbow(flex, abd, f):
        """Forearm unit direction (world) -> (humeral rotation, elbow flexion)."""
        R12 = rot(AX["shoulder_flex"], flex) @ rot(AX["shoulder_abd"], abd)
        fl = R12.T @ f
        elbow = math.acos(min(max(-fl[2], -1.0), 1.0))
        rot_ = math.atan2(fl[1], fl[0])
        return rot_, elbow

    @staticmethod
    def solve_wrist(F, Rpalm):
        """Palm frame relative to the forearm frame -> (roll, dev, flex), robot joint order
        roll (x) -> deviation (z) -> flexion (y). Roll is unwrapped onto the robot's range."""
        Rr = F.T @ Rpalm
        dev = math.asin(min(max(-Rr[0, 1], -1.0), 1.0))
        flex = math.atan2(Rr[0, 2], Rr[0, 0])
        roll = math.atan2(Rr[2, 1], Rr[1, 1])
        if roll < -math.pi / 2:                    # palm-up is +pi, not -pi: keep the range continuous
            roll += 2 * math.pi
        return roll, dev, flex

    def inverse(self, u, f, Rpalm=None, prev=None):
        """Directions (unit) in the robot frame -> joint angles. prev (4,) keeps the angles
        that become undefined at the singularities (arm straight out sideways, elbow straight)
        continuous."""
        flex, abd = self.solve_shoulder(u)
        if prev is not None:
            w = smoothstep(0.10, 0.35, math.cos(abd))          # flex undefined when the arm is along Y
            flex = prev[0] + w * wrap(flex - prev[0])
        abd_c = float(np.clip(abd, LO[1], HI[1]))
        flex_c = float(np.clip(flex, LO[0], HI[0]))
        rot_, elbow = self.solve_elbow(flex_c, abd_c, f)
        if prev is not None:
            w = smoothstep(0.15, 0.45, math.sin(elbow))       # humeral rotation undefined when straight
            rot_ = prev[2] + w * wrap(rot_ - prev[2])
        q = np.clip(np.array([flex_c, abd_c, rot_, elbow]), LO, HI)
        wrist = None
        if Rpalm is not None:
            _, F, _ = self.fk(q)
            wrist = self.solve_wrist(F, Rpalm)
        return q, wrist


@dataclass
class ArmTarget:
    q: np.ndarray                          # shoulder_flex, shoulder_abd, shoulder_rot, elbow (rad)
    roll: float = 0.0
    wrist_dev: float = 0.0
    wrist_flex: float = 0.0
    side: int = 1                          # +1 right arm, -1 left arm (drives the robot mirrored)
    arm_ok: bool = True
    wrist_ok: bool = True
    debug: dict = field(default_factory=dict)

    def as_dict(self):
        return dict(zip(JOINTS, (float(v) for v in self.q)))


class ArmRetargeter:
    def __init__(self, model=None, smooth=True, depth_assist=0.85, follow_torso=True, min_vis=0.4):
        self.model = model or ArmModel()
        self.smooth = smooth
        self.depth_assist = depth_assist
        self.follow_torso = follow_torso
        self.min_vis = min_vis
        self.side = 1
        self._side_known = False
        self._side_votes = 0
        self.prev_q = np.array([B.ARM_HOME[n] for n in JOINTS])
        self.prev_wrist = (0.0, 0.0, 0.0)
        self.bone = {"upper": None, "fore": None}
        self._planar = {"upper": deque(maxlen=3000), "fore": deque(maxlen=3000)}
        self.yaw = None
        self.hand_depth_sign = 1.0                 # +1 if the hand model's depth agrees with Pose's
        self._hand_sign_ev = 0.0
        self.wrist_zero = np.zeros(2)              # (dev, flex) offsets set by calibrate()
        self._calibrate = False
        self.f_q = OneEuro(1.0, 0.8)
        self.f_wrist = OneEuro(1.0, 0.5)
        self.f_yaw = OneEuro(0.15, 0.05)

    def calibrate(self):
        """The next frame's wrist flexion/deviation become zero (hold your wrist straight)."""
        self._calibrate = True

    # ------------------------------------------------------------------ helpers
    def _choose_side(self, Pr, chains, hand_img, pose_img):
        """Drive with the arm whose wrist is nearest the tracked hand (hysteresis: 5 frames)."""
        left, right = chains
        if hand_img is None or pose_img is None:
            return
        h = np.asarray(hand_img)[0, :2]
        dl = np.linalg.norm(np.asarray(pose_img)[left[2], :2] - h)
        dr = np.linalg.norm(np.asarray(pose_img)[right[2], :2] - h)
        want = 1 if dr <= dl else -1
        if not self._side_known:                 # first sight of the hand: no hysteresis
            self.side, self._side_known = want, True
        elif want != self.side:
            self._side_votes += 1
            if self._side_votes >= 5:
                self.side, self._side_votes = want, 0
                self.f_q.reset(); self.f_wrist.reset()
        else:
            self._side_votes = 0

    def _depth_fix(self, a, b, key):
        """Bone a->b in the robot-aligned frame (X = camera depth): replace part of the model's
        depth by the one implied by the learned bone length and the measured camera-plane length."""
        v = b - a
        planar = math.hypot(v[1], v[2])
        L3 = float(np.linalg.norm(v))
        # true length = a high percentile of the camera-plane length seen over the last ~100 s
        # (a bone parallel to the screen shows its full length; the percentile ignores outliers)
        hist = self._planar[key]
        hist.append(planar)
        L = float(np.percentile(hist, 97)) if len(hist) >= 30 else L3
        # anthropometric prior: elbow->wrist is ~0.86 x shoulder->elbow. The upper arm shows its
        # full length whenever it hangs down; the forearm, held toward the screen, rarely does.
        if key == "fore" and self.bone["upper"] is not None:
            L = max(L, FORE_RATIO * self.bone["upper"])
        L = max(L, planar)                                # never shorter than what the camera sees
        self.bone[key] = L
        if self.depth_assist <= 0:
            return v
        dx = math.copysign(math.sqrt(max(L * L - planar * planar, 0.0)), v[0])
        # where the model says the bone is nearly in the camera plane its depth sign is a coin
        # toss: trust the model there, and correct only bones it clearly sees out of plane
        w = self.depth_assist * smoothstep(0.04 * L, 0.18 * L, abs(v[0]))
        out = v.copy()
        out[0] = v[0] + w * (dx - v[0])
        return out

    # ------------------------------------------------------------------ main
    def __call__(self, pose_world, pose_vis=None, hand_world=None, hand_img=None, pose_img=None,
                 t=0.0, mirrored=True):
        Pw = np.asarray(pose_world, float).copy()
        if mirrored:
            Pw[:, 0] *= -1
        Pr = Pw @ M_CAM.T
        vis = np.ones(len(Pw)) if pose_vis is None else np.asarray(pose_vis, float)

        # which chain is the operator's left (larger Y after un-mirroring)
        chains = (CHAIN_A, CHAIN_B) if Pr[CHAIN_A[0], 1] >= Pr[CHAIN_B[0], 1] else (CHAIN_B, CHAIN_A)
        self._choose_side(Pr, chains, hand_img, pose_img)
        ch = chains[1] if self.side > 0 else chains[0]

        # torso yaw from the shoulder line (filtered hard: the torso turns slowly)
        lat = Pr[chains[0][0]] - Pr[chains[1][0]]
        yaw = math.atan2(-lat[0], lat[1]) if self.follow_torso else 0.0
        yaw = float(np.clip(yaw, -math.radians(60), math.radians(60)))
        if self.smooth:
            yaw = float(self.f_yaw(np.array([yaw]), t)[0])
        self.yaw = yaw
        Ry = rot((0, 0, 1), yaw)

        arm_ok = min(vis[ch[0]], vis[ch[1]], vis[ch[2]]) >= self.min_vis
        S, E, W = Pr[ch[0]], Pr[ch[1]], Pr[ch[2]]
        upper = self._depth_fix(S, E, "upper")
        fore = self._depth_fix(E, W, "fore")
        refl = np.diag([1.0, float(self.side), 1.0])           # left arm: reflect Y
        to_t = refl @ Ry.T
        u = unit(to_t @ upper)
        f = unit(to_t @ fore)

        # palm frame: hand landmarker (accurate), dorsal side checked against Pose's coarse hand
        Rpalm = None
        if hand_world is not None:
            H = np.asarray(hand_world, float).copy()
            if mirrored:
                H[:, 0] *= -1
            Hr = H @ M_CAM.T
            Hr[:, 0] *= self.hand_depth_sign
            x = unit(to_t @ (Hr[9] - Hr[0]))
            lat_h = to_t @ (Hr[5] - Hr[17])
            z = unit(np.cross(x, lat_h))
            # coarse dorsal normal from Pose (wrist, pinky, index)
            xp = to_t @ ((Pr[ch[3]] + Pr[ch[4]]) / 2 - Pr[ch[2]])
            dp = np.cross(xp, to_t @ (Pr[ch[4]] - Pr[ch[3]]))
            if np.linalg.norm(dp) > 1e-9:
                self._hand_sign_ev += 0.1 * (float(np.sign(np.dot(z, dp))) - self._hand_sign_ev)
                if self._hand_sign_ev < -0.6:          # consistently disagree: hand depth is mirrored
                    self.hand_depth_sign *= -1
                    self._hand_sign_ev = 0.0
            Rpalm = np.column_stack([x, np.cross(z, x), z])

        prev = self.prev_q
        if arm_ok:
            q, wr = self.model.inverse(u, f, Rpalm, prev=prev)
        else:                                          # elbow/wrist not visible: hold the arm
            q = prev.copy()
            wr = None
            if Rpalm is not None:
                _, F, _ = self.model.fk(q)
                wr = self.model.solve_wrist(F, Rpalm)
        if self.smooth:
            q = self.f_q(q, t)
        self.prev_q = q.copy()

        wrist_ok = wr is not None
        if wrist_ok:
            roll, dev, flex = wr
            if self._calibrate:
                self.wrist_zero = np.array([dev, flex])
                self._calibrate = False
            dev, flex = dev - self.wrist_zero[0], flex - self.wrist_zero[1]
            w = np.array([roll, dev, flex])
            if self.smooth:
                w = self.f_wrist(w, t)
            self.prev_wrist = tuple(float(v) for v in w)
        roll, dev, flex = self.prev_wrist
        roll = float(np.clip(roll, *ROLL_RANGE))
        dev = float(np.clip(dev, *P.WRIST_DEV_RANGE))
        flex = float(np.clip(flex, *P.WRIST_FLEX_RANGE))
        return ArmTarget(q=q, roll=roll, wrist_dev=dev, wrist_flex=flex, side=self.side, arm_ok=bool(arm_ok),
                         wrist_ok=wrist_ok,
                         debug={"u": u, "f": f, "yaw": yaw, "bone": dict(self.bone), "hand_sign": self.hand_depth_sign})
