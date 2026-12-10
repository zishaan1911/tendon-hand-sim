"""
Hand tracking sources for the teleop.

CameraTracker  webcam -> MediaPipe HandLandmarker, plus PoseLandmarker (shoulders, elbows, wrists)
               when the whole arm drives the robot. Runs in a background thread so the physics
               loop never waits for the camera. Frames are mirrored for display (selfie view) and
               both models see the mirrored frame; nothing is saved to disk.
SynthTracker   the scripted synthetic user from teleop/synth.py, for running without a camera.

Both expose .latest() -> Observation or None, and .frame() -> BGR preview image or None.
"""
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")          # quieten MediaPipe's C++ logging
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(os.path.dirname(HERE), "assets", "models", "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
POSE_MODEL = os.path.join(os.path.dirname(HERE), "assets", "models", "pose_landmarker_{v}.task")
POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
               (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


@dataclass
class Observation:
    world: np.ndarray        # 21 x 3, metres (None: no hand in this frame, only the arm)
    image: np.ndarray        # 21 x 3, normalised image coords (x, y in [0, 1]) of the displayed frame
    handedness: str
    score: float
    t: float                 # capture time (time.perf_counter)
    seq: int
    aspect: float = 4 / 3
    pose_world: np.ndarray = None    # 33 x 3 MediaPipe Pose world landmarks (metres, hip-centred)
    pose_image: np.ndarray = None    # 33 x 3 normalised image coords
    pose_vis: np.ndarray = None      # 33 visibility scores
    mirrored: bool = True            # landmarks come from the selfie-flipped frame


def draw_arm(img, pose_image, vis=None):
    import cv2
    from teleop.arm import ARM_LINKS
    h, w = img.shape[:2]
    pts = [(int(p[0] * w), int(p[1] * h)) for p in pose_image]
    for a, b in ARM_LINKS:
        if vis is not None and min(vis[a], vis[b]) < 0.4:
            continue
        cv2.line(img, pts[a], pts[b], (255, 255, 255), 5, cv2.LINE_AA)
        cv2.line(img, pts[a], pts[b], (255, 160, 60), 3, cv2.LINE_AA)
    for i in (11, 12, 13, 14, 15, 16):
        if vis is None or vis[i] >= 0.4:
            cv2.circle(img, pts[i], 6, (255, 120, 30), -1, cv2.LINE_AA)


def draw_landmarks(img, image_lm, color=(80, 220, 255)):
    import cv2
    h, w = img.shape[:2]
    pts = [(int(p[0] * w), int(p[1] * h)) for p in image_lm]
    for a, b in CONNECTIONS:
        cv2.line(img, pts[a], pts[b], (255, 255, 255), 3, cv2.LINE_AA)
        cv2.line(img, pts[a], pts[b], color, 1, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(img, p, 4 if i in (4, 8, 12, 16, 20) else 3, (40, 40, 240) if i in (4, 8, 12, 16, 20) else color, -1, cv2.LINE_AA)


def ensure_model(path=MODEL, url=MODEL_URL, what="hand"):
    if os.path.exists(path):
        return path
    import urllib.request
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import socket
    print(f"downloading MediaPipe {what} model -> {path}")
    tmp = path + ".part"
    old = socket.getdefaulttimeout()
    socket.setdefaulttimeout(20)                     # a stalled connection fails instead of hanging
    try:
        urllib.request.urlretrieve(url, tmp)
    finally:
        socket.setdefaulttimeout(old)
    os.replace(tmp, path)
    return path


def ensure_pose_model(variant="full"):
    try:
        return ensure_model(POSE_MODEL.format(v=variant), POSE_URL.format(v=variant), f"pose ({variant})")
    except Exception as e:
        fallback = [v for v in ("full", "lite", "heavy") if v != variant and os.path.exists(POSE_MODEL.format(v=v))]
        if not fallback:
            raise
        print(f"could not download the {variant} pose model ({e}); using {fallback[0]} instead")
        return POSE_MODEL.format(v=fallback[0])


class CameraTracker:
    def __init__(self, index=0, width=640, height=480, mirror=True, min_conf=0.5, pose=False, pose_model="full"):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        self.cv2, self.mp = cv2, mp
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open camera {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.mirror = mirror
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf)
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self.pose = None
        if pose:
            popts = vision.PoseLandmarkerOptions(
                base_options=mpt.BaseOptions(model_asset_path=ensure_pose_model(pose_model)),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=min_conf, min_pose_presence_confidence=min_conf,
                min_tracking_confidence=min_conf)
            self.pose = vision.PoseLandmarker.create_from_options(popts)
        self._obs = None
        self._frame = None
        self._lock = threading.Lock()
        self._run = True
        self.fps = 0.0
        self.seq = 0
        self.t0 = time.perf_counter()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        cv2, mp = self.cv2, self.mp
        last = time.perf_counter()
        last_ts = -1
        while self._run:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            t = time.perf_counter()
            if self.mirror:
                frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = int((t - self.t0) * 1000)
            ts = max(ts, last_ts + 1)
            last_ts = ts
            mimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self.landmarker.detect_for_video(mimg, ts)
            pw = pimg = pvis = None
            if self.pose is not None:
                pres = self.pose.detect_for_video(mimg, ts)
                if pres.pose_world_landmarks:
                    pw = np.array([[p.x, p.y, p.z] for p in pres.pose_world_landmarks[0]])
                    pimg = np.array([[p.x, p.y, p.z] for p in pres.pose_landmarks[0]])
                    pvis = np.array([p.visibility if p.visibility is not None else 1.0 for p in pres.pose_landmarks[0]])
                    draw_arm(frame, pimg, pvis)
            obs = None
            world = img = None
            hd = None
            if res.hand_landmarks:
                img = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]])
                world = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[0]])
                hd = res.handedness[0][0] if res.handedness else None
                draw_landmarks(frame, img)
            if world is not None or pw is not None:
                self.seq += 1
                obs = Observation(world, img, hd.category_name if hd else "?", hd.score if hd else 0.0, t, self.seq,
                                  frame.shape[1] / frame.shape[0], pw, pimg, pvis, self.mirror)
            dt = t - last
            last = t
            self.fps += (1.0 / max(dt, 1e-3) - self.fps) * 0.1
            with self._lock:
                if obs is not None:
                    self._obs = obs
                self._frame = frame

    def latest(self):
        with self._lock:
            return self._obs

    def frame(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def close(self):
        self._run = False
        self.thread.join(timeout=1.0)
        self.cap.release()
        self.landmarker.close()
        if self.pose is not None:
            self.pose.close()


class SynthTracker:
    """Scripted synthetic user at 30 Hz, driven by simulated time (deterministic)."""

    def __init__(self, kin, mirror=True, clock=None, arm=False, side=1, noise=0.0, depth_scale=1.0, seed=0):
        from teleop.synth import ScriptedUser, ScriptedArmUser
        self.arm = arm
        self.user = ScriptedArmUser(kin, mirror=mirror, side=side) if arm else ScriptedUser(kin, mirror=mirror)
        self.noise, self.depth_scale = noise, depth_scale
        self.rng = np.random.default_rng(seed)
        self.clock = clock or time.perf_counter
        self.t0 = self.clock()
        self.seq = 0
        self.fps = 30.0
        self._last = None
        self.truth = None

    def latest(self):
        t = self.clock() - self.t0
        k = int(t * 30)
        if self._last is None or k != self._last.seq:
            if self.arm:
                pw, pimg, world, img, truth = self.user.sample(k / 30, self.noise, self.depth_scale, self.rng)
                self.truth = truth["pose"]
                self.arm_truth = truth
                self._last = Observation(world, img, "Right", 1.0, self.t0 + k / 30, k,
                                         pose_world=pw, pose_image=pimg, pose_vis=np.ones(33))
            else:
                world, img, pose = self.user.sample(k / 30)
                self.truth = pose
                self._last = Observation(world, img, "Right", 1.0, self.t0 + k / 30, k)
        return self._last

    def frame(self):
        obs = self._last
        if obs is None:
            return None
        img = np.full((480, 640, 3), 30, np.uint8)
        try:
            if obs.pose_image is not None:
                draw_arm(img, obs.pose_image)
            draw_landmarks(img, obs.image)
        except ImportError:
            pass
        return img

    def close(self):
        pass
