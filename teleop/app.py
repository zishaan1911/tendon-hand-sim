"""
Webcam teleoperation of the simulated hand.

    python run.py teleop                     webcam, your whole arm drives a robot arm over a table of objects
    python run.py teleop --scene teleop      webcam, hand on an XYZ gantry instead (palm position moves it)
    python run.py teleop --scene showcase    webcam, hand on its stand (no arm, no objects)
    python run.py teleop --source synth      no camera: a scripted synthetic user drives it
    python run.py teleop --headless --source synth --seconds 20 --video out.mp4   (offline check)
    python run.py teleop --save-motion my_session.json    then:  python run.py replay my_session.json

Arm scene (default): sit back so the camera sees your shoulders, elbow and hand. The robot's
shoulder, elbow, forearm roll and wrist copy yours, joint for joint, relative to your torso:
reach forward and down to reach the table. Either arm works (a left arm drives it mirrored).
Press C with your wrist straight to zero the wrist.

Gantry scene: hold your hand up to the camera, palm toward the screen, fingers up. The first
second it sees your hand becomes the neutral pose; press C to re-calibrate. Move your hand
up/down/left/right and toward/away from the screen to move the gantry; turn it to turn the wrist.

Both: pinch, grab, spread, point.

Keys (camera window or MuJoCo viewer):
    C  calibrate (current pose = neutral)       W  wrist/roll follow on/off
    P  arm / gantry follow on/off               F  freeze: hold the current pose
    M  flip chirality (if fingers bend backwards; normally automatic)
    G  grip force: cycle gentle / normal / firm R  reset the scene
    Q / Esc  quit

Everything the robot does goes through the full co-simulation: the targets become cable
position references for the firmware, which runs its 1 kHz position loop and 20 kHz current loop
on quantised encoders and ADC readings, through the H-bridges, motors, gearboxes and cables.
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from hand import params as P
from sim.cosim import CoSim
from teleop.kinematics import HandKinematics
from teleop.retarget import Retargeter
from teleop.arm import ArmRetargeter, JOINTS as ARM_JOINTS
from hand import build_mjcf

# viewer camera: from behind and above the robot's shoulder, so your left/right/forward match its own
VIEW = ((0.16, 0.02, 0.02), 0.62, -28.0, -58.0)
VIEW_ARM = ((0.05, 0.0, 0.12), 1.05, -45.0, -38.0)    # behind and right of the shoulder: arm, hand and table
GRIP_LEVELS = [("gentle", 12.0, 15.0), ("normal", 45.0, 60.0), ("firm", 90.0, 110.0)]


class TeleopController:
    """Turns retargeted human poses into firmware references, smoothly and within limits."""

    def __init__(self, sim, retargeter, follow_wrist=True, follow_pos=True, grip=1, roll0_deg=None, arm_rt=None):
        self.sim, self.rt, self.arm_rt = sim, retargeter, arm_rt
        self.follow_wrist, self.follow_pos = follow_wrist, follow_pos
        self.frozen = False
        m = sim.m
        import mujoco
        aid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.gantry_ids = [aid(f"gantry_{a}") for a in "xyz"]
        self.has_gantry = all(i >= 0 for i in self.gantry_ids)
        self.gantry_lo = np.array([m.actuator_ctrlrange[i][0] for i in self.gantry_ids]) if self.has_gantry else None
        self.gantry_hi = np.array([m.actuator_ctrlrange[i][1] for i in self.gantry_ids]) if self.has_gantry else None
        self.gantry = np.zeros(3)
        self.gantry_target = np.zeros(3)
        # whole-arm scene: four position-servoed arm joints, driven through a smoothed reference
        self.has_arm = len(getattr(sim, "arm_act", {})) == len(ARM_JOINTS)
        self.arm_ids = [sim.arm_act[n] for n in ARM_JOINTS] if self.has_arm else []
        self.arm_home = np.array([build_mjcf.ARM_HOME[n] for n in ARM_JOINTS])
        self.arm_target = self.arm_home.copy()
        self.arm_f = self.arm_home.copy()
        self.arm_v = np.zeros(len(ARM_JOINTS))
        self.arm_wn = 2 * math.pi * 2.5       # arm reference bandwidth
        self.arm_vmax = 3.0                   # rad/s
        self.last_arm = None
        self.roll0 = math.radians(roll0_deg if roll0_deg is not None else float(np.degrees(sim.d.ctrl[sim.roll_id])))
        self.roll = self.roll0
        self.roll_target = self.roll0
        self.x_target = sim.x0.copy()
        self.xf = sim.fw.x_prev.copy() if sim.fw.x_prev is not None else sim.x0.copy()
        self.vf = np.zeros(sim.n)
        self.wn = 2 * math.pi * 4.0          # reference filter bandwidth (Hz -> rad/s)
        self.grip = grip
        self.last_obs_t = None
        self.last = None                     # last Retarget
        self.motion = []                     # recorded targets, for run.py replay
        self.pose = {}
        acts = sim.acts
        self.finger_idx = [i for i, a in enumerate(acts) if a.kind == "tendon" and not a.name.startswith("thumb")]
        self.thumb_idx = [i for i, a in enumerate(acts) if a.name.startswith("thumb")]
        self.apply_grip()
        wr = {j: sim.m.jnt_range[sim.m.joint(j).id] for j in ("wrist_flex", "wrist_dev")}
        self.wrist_range = wr

    def apply_grip(self):
        _, ff, ft = GRIP_LEVELS[self.grip]
        fl = self.sim.fw.f_limit_hw.copy()
        fl[self.finger_idx] = ff
        fl[self.thumb_idx] = ft
        self.sim.fw.set_force_limit(fl)

    def cycle_grip(self):
        self.grip = (self.grip + 1) % len(GRIP_LEVELS)
        self.apply_grip()
        return GRIP_LEVELS[self.grip][0]

    def on_observation(self, obs):
        r = None
        if obs.world is not None:
            r = self.rt(obs.world, obs.image, t=obs.t, aspect=getattr(obs, "aspect", 4 / 3))
            self.last = r
        a = None
        if self.has_arm and self.arm_rt is not None and getattr(obs, "pose_world", None) is not None:
            a = self.arm_rt(obs.pose_world, obs.pose_vis, obs.world, obs.image, obs.pose_image, t=obs.t,
                            mirrored=getattr(obs, "mirrored", True))
            self.last_arm = a
        self.last_obs_t = obs.t
        if self.frozen or (r is None and a is None):
            return r
        pose = dict(r.pose) if r is not None else {k: v for k, v in self.pose.items() if not k.startswith("wrist")}
        if self.follow_wrist:
            if self.has_arm:
                # absolute: the palm relative to the robot's own forearm, from the arm retargeter
                if a is not None:
                    pose["wrist_flex"], pose["wrist_dev"] = a.wrist_flex, a.wrist_dev
                    self.roll_target = a.roll
                else:
                    pose["wrist_flex"], pose["wrist_dev"] = self.pose.get("wrist_flex", 0.0), self.pose.get("wrist_dev", 0.0)
            elif r is not None:
                pose["wrist_flex"], pose["wrist_dev"] = r.wrist_flex, r.wrist_dev
                self.roll_target = float(np.clip(self.roll0 + r.roll, -0.2, math.pi + 0.2))
            for j in ("wrist_flex", "wrist_dev"):
                lo, hi = self.wrist_range[j]
                pose[j] = float(np.clip(pose[j], lo, hi))
        self.pose = pose
        self.x_target = self.sim.joint_targets_to_x(pose)
        if self.has_arm and self.follow_pos and a is not None:
            self.arm_target = a.q.copy()
        if self.has_gantry and self.follow_pos and r is not None:
            self.gantry_target = np.clip(r.move, self.gantry_lo, self.gantry_hi)
        fr = {"t": round(float(self.sim.time), 4), "pose": {k: round(float(v), 5) for k, v in pose.items()},
              "roll": round(self.roll_target, 5), "grip": self.grip}
        if self.has_gantry:
            fr["gantry"] = [round(float(g), 5) for g in self.gantry_target]
        if self.has_arm:
            fr["arm"] = [round(float(g), 5) for g in self.arm_target]
        self.motion.append(fr)
        return r

    def set_targets(self, pose, roll=None, gantry=None, arm=None):
        """Drive the controller directly (replay of a saved session)."""
        self.pose = dict(pose)
        self.x_target = self.sim.joint_targets_to_x(self.pose)
        if roll is not None:
            self.roll_target = roll
        if gantry is not None and self.has_gantry:
            self.gantry_target = np.clip(np.asarray(gantry, float), self.gantry_lo, self.gantry_hi)
        if arm is not None and self.has_arm:
            self.arm_target = np.asarray(arm, float)

    def save_motion(self, path, scene):
        import json
        with open(path, "w") as fh:
            json.dump({"scene": scene, "frames": self.motion}, fh, separators=(",", ":"))
        print(f"saved {len(self.motion)} frames of motion -> {path}")

    def tick(self, dt):
        """Called every physics step: critically damped 2nd-order reference filter (continuous
        position AND velocity references, so the firmware's derivative term sees no steps)."""
        wn = self.wn
        acc = wn * wn * (self.x_target - self.xf) - 2 * wn * self.vf
        self.vf += acc * dt
        self.xf += self.vf * dt
        fw = self.sim.fw
        fw.x_ref = self.xf.copy()
        fw.v_ref = self.vf.copy()
        if self.has_gantry:
            step = 0.6 * dt                              # 0.6 m/s max gantry speed
            self.gantry += np.clip(self.gantry_target - self.gantry, -step, step)
            for k, i in enumerate(self.gantry_ids):
                self.sim.d.ctrl[i] = self.gantry[k]
        if self.has_arm:
            # critically damped reference with a joint-speed limit: no steps into the servos
            wn = self.arm_wn
            acc = wn * wn * (self.arm_target - self.arm_f) - 2 * wn * self.arm_v
            self.arm_v = np.clip(self.arm_v + acc * dt, -self.arm_vmax, self.arm_vmax)
            self.arm_f += self.arm_v * dt
            self.sim.d.ctrl[self.arm_ids] = self.arm_f
        self.roll += float(np.clip(self.roll_target - self.roll, -3.0 * dt, 3.0 * dt))
        self.sim.d.ctrl[self.sim.roll_id] = self.roll


def make_sim(scene, hz):
    sim = CoSim(scene, current_loop_hz=hz)
    sim.log_every = 10                      # telemetry at 100 Hz is plenty for a live session
    return sim


def object_heights(sim):
    import mujoco
    m, d = sim.m, sim.d
    ids = getattr(sim, "_obj_ids", None)
    if ids is None:
        ids = {}
        for b in range(m.nbody):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if nm.startswith("obj_"):
                ids[nm[4:]] = b
        sim._obj_ids = ids
    return {k: float(d.xpos[b][2]) for k, b in ids.items()}


def hud_lines(ctl, sim, tracker, rt_factor, extra=""):
    r = ctl.last
    lines = [f"sim {rt_factor:4.2f}x real time   camera {tracker.fps:4.1f} fps   grip {GRIP_LEVELS[ctl.grip][0]}"]
    if r is not None:
        lines.append(f"pinch {r.pinch or '-':6s} {r.pinch_w:4.2f}   spread {r.spread:4.2f}   hand {'R' if r.chirality > 0 else 'L/mirror'}")
    a = ctl.last_arm
    if ctl.has_arm and a is not None:
        q = np.degrees(a.q)
        lines.append(f"{'right' if a.side > 0 else 'left (mirrored)'} arm  shoulder {q[0]:+4.0f} {q[1]:+4.0f} {q[2]:+4.0f}"
                     f"  elbow {q[3]:4.0f}  roll {math.degrees(a.roll):+4.0f}  wrist {math.degrees(a.wrist_flex):+4.0f} {math.degrees(a.wrist_dev):+4.0f}"
                     + ("" if a.arm_ok else "  ARM HIDDEN: holding"))
    elif r is not None:
        lines.append(f"wrist flex {math.degrees(r.wrist_flex):+5.0f}  dev {math.degrees(r.wrist_dev):+5.0f}  roll {math.degrees(r.roll):+5.0f}"
                     f"   move {r.move[0] * 100:+4.0f} {r.move[1] * 100:+4.0f} {r.move[2] * 100:+4.0f} cm")
    lines.append(f"bus {sim.bus.v:5.2f} V {sim.bus.i_supply:4.1f} A   fingertips " + " ".join(f"{x:4.1f}" for x in sim.tactile) + " N")
    flags = []
    if ctl.frozen:
        flags.append("FROZEN")
    if not ctl.follow_wrist:
        flags.append("wrist off")
    if not ctl.follow_pos:
        flags.append("arm off" if ctl.has_arm else "position off")
    if flags or extra:
        lines.append("  ".join(flags) + ("  " + extra if extra else ""))
    return lines


def run_live(scene="teleop_arm", source="camera", camera=0, hz=10000, record=None, save_motion=None, seconds=None,
             pose_model="full"):
    import cv2
    import mujoco
    import mujoco.viewer

    sim = make_sim(scene, hz)
    kin = HandKinematics()
    rt = Retargeter(kin=kin)
    arm = build_mjcf.is_arm_scene(scene)
    arm_rt = ArmRetargeter() if arm else None
    ctl = TeleopController(sim, rt, arm_rt=arm_rt)
    view = VIEW_ARM if arm else VIEW
    if source == "synth":
        from teleop.tracker import SynthTracker
        tracker = SynthTracker(kin, arm=arm)
    else:
        from teleop.tracker import CameraTracker
        # the whole upper body has to fit in the frame, so the hand is smaller: use more pixels
        tracker = CameraTracker(camera, *((1280, 720) if arm else (640, 480)), pose=arm, pose_model=pose_model)

    state = {"key": None}

    def key_cb(k):
        state["key"] = chr(k).lower() if 32 <= k < 127 else None

    writer = None
    if record:
        import imageio
        writer = imageio.get_writer(record, fps=30, quality=7, macro_block_size=8)
        renderer = mujoco.Renderer(sim.m, 480, 640)
        rcam = mujoco.MjvCamera()
        rcam.lookat[:] = view[0]; rcam.distance, rcam.azimuth, rcam.elevation = view[1:]
        next_rec = 0.0

    print(__doc__.split("Keys")[0].strip().split("\n\n", 1)[1])
    last_seq = -1
    msg, msg_t = "", 0.0
    with mujoco.viewer.launch_passive(sim.m, sim.d, key_callback=key_cb) as v:
        v.cam.lookat[:] = view[0]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = view[1:]
        wall0, sim0 = time.perf_counter(), sim.time
        rt_factor = 1.0
        t_start = time.perf_counter()
        while v.is_running():
            if seconds and time.perf_counter() - t_start > seconds:
                break
            obs = tracker.latest()
            if obs is not None and obs.seq != last_seq:
                last_seq = obs.seq
                ctl.on_observation(obs)
            # advance physics toward wall-clock time, at most ~16 ms of compute per frame
            target = sim0 + (time.perf_counter() - wall0)
            budget = time.perf_counter() + 1 / 60
            t_before, w_before = sim.time, time.perf_counter()
            with v.lock():
                while sim.time < target and time.perf_counter() < budget:
                    if sim._step_count % 2 == 0:
                        ctl.tick(P.CONTROL_DT)
                    sim.step()
            if target - sim.time > 0.1:                      # can't keep up: run slow-motion, don't spiral
                wall0, sim0 = time.perf_counter(), sim.time
            w = time.perf_counter() - w_before
            if w > 1e-4:
                rt_factor += ((sim.time - t_before) / max(time.perf_counter() - w_before + 1e-3, 1e-3) - rt_factor) * 0.05
            v.sync()

            if writer is not None and sim.time >= next_rec:
                next_rec = sim.time + 1 / 30
                renderer.update_scene(sim.d, rcam)
                img = renderer.render().copy()
                fr = tracker.frame()
                if fr is not None:
                    th = cv2.resize(fr, (213, 160))[:, :, ::-1]
                    img[8:168, 640 - 221:640 - 8] = th
                writer.append_data(img)

            frame = tracker.frame()
            if frame is not None:
                extra = msg if time.perf_counter() - msg_t < 2.0 else ""
                for k, line in enumerate(hud_lines(ctl, sim, tracker, rt_factor, extra)):
                    cv2.putText(frame, line, (10, 22 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, line, (10, 22 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                if obs is None or time.perf_counter() - obs.t > 0.5:
                    cv2.putText(frame, "show your arm and hand to the camera" if arm else "show your hand to the camera",
                                (10, frame.shape[0] - 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 255), 2, cv2.LINE_AA)
                cv2.imshow("Seventh Axis Hand - camera (C calibrate, Q quit)", frame)
            k = cv2.waitKey(1) & 0xFF
            key = chr(k).lower() if 32 <= k < 127 else ("q" if k == 27 else None)
            key = key or state["key"]
            state["key"] = None
            if key == "q":
                break
            elif key == "c":
                rt.calibrate()
                if arm_rt is not None:
                    arm_rt.calibrate()
                msg, msg_t = "calibrated", time.perf_counter()
            elif key == "w":
                ctl.follow_wrist = not ctl.follow_wrist
                if not ctl.follow_wrist:
                    ctl.roll_target = ctl.roll0
                    ctl.pose.update(wrist_flex=0.0, wrist_dev=0.0)
                    ctl.x_target = sim.joint_targets_to_x(ctl.pose)
            elif key == "p":
                ctl.follow_pos = not ctl.follow_pos
                if not ctl.follow_pos:
                    ctl.gantry_target = np.zeros(3)
                    ctl.arm_target = ctl.arm_home.copy()
            elif key == "f":
                ctl.frozen = not ctl.frozen
            elif key == "m":
                rt.chirality = -rt.chirality; rt.chirality_locked = True
                msg, msg_t = "chirality flipped (locked)", time.perf_counter()
            elif key == "g":
                msg, msg_t = "grip " + ctl.cycle_grip(), time.perf_counter()
            elif key == "r":
                with v.lock():
                    fresh = CoSim(scene, current_loop_hz=hz, rebuild=False)
                    mujoco.mj_resetData(v.m, v.d)
                    v.d.qpos[:] = fresh.d.qpos
                    v.d.ctrl[:] = fresh.d.ctrl
                    mujoco.mj_forward(v.m, v.d)
                    fresh.m, fresh.d = v.m, v.d
                    sim = fresh
                    sim.log_every = 10
                    ctl = TeleopController(sim, rt, arm_rt=arm_rt)
                    rt.calibrate()
                wall0, sim0 = time.perf_counter(), sim.time
    tracker.close()
    if writer is not None:
        writer.close()
        print(f"wrote {record}")
    if save_motion:
        ctl.save_motion(save_motion, scene)
    cv2.destroyAllWindows()


def run_headless(scene="teleop_arm", seconds=20.0, video=None, hz=20000, verbose=True, save_motion=None,
                 side=1, noise=0.0, depth_scale=1.0):
    """Offline run with the scripted synthetic user: deterministic, for tests and videos.
    Returns a dict of metrics. Arm scene: side=-1 drives with a left arm; noise (m) and
    depth_scale (< 1: the pose model underestimates depth) stress the arm retargeting."""
    import mujoco
    from teleop.tracker import SynthTracker
    sim = make_sim(scene, hz)
    kin = HandKinematics()
    rt = Retargeter(kin=kin)
    arm = build_mjcf.is_arm_scene(scene)
    ctl = TeleopController(sim, rt, arm_rt=ArmRetargeter() if arm else None)
    view = VIEW_ARM if arm else VIEW
    tracker = SynthTracker(kin, clock=lambda: sim.time, arm=arm, side=side, noise=noise, depth_scale=depth_scale)
    arm_qadr = [sim.arm_qadr[n] for n in ARM_JOINTS] if arm else []
    arm_errs = []
    writer = renderer = None
    if video:
        import imageio
        import cv2
        writer = imageio.get_writer(video, fps=30, quality=7, macro_block_size=8)
        renderer = mujoco.Renderer(sim.m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = view[0]; cam.distance, cam.azimuth, cam.elevation = view[1:]
    next_rec = 0.0
    last_seq = -1
    errs = []
    max_h = {}
    t0 = time.perf_counter()
    h0 = object_heights(sim)
    while sim.time < seconds:
        obs = tracker.latest()
        if obs.seq != last_seq:
            last_seq = obs.seq
            ctl.on_observation(obs)
            # free-space tracking error, robot joints vs the synthetic user's pose (fingers only)
            truth = tracker.truth
            q = {n: sim.d.qpos[sim.m.jnt_qposadr[sim.m.joint(n).id]] for n in ("index_mcp", "middle_mcp", "ring_mcp", "little_mcp")}
            errs.append(np.mean([abs(q[n] - truth.get(n, 0.0)) for n in q]))
            if arm:
                arm_errs.append(np.abs(sim.d.qpos[arm_qadr] - tracker.arm_truth["q"]))
        if sim._step_count % 2 == 0:
            ctl.tick(P.CONTROL_DT)
        sim.step()
        if sim._step_count % 20 == 0:
            for k, z in object_heights(sim).items():
                max_h[k] = max(max_h.get(k, 0.0), z - h0[k])
        if writer is not None and sim.time >= next_rec:
            next_rec = sim.time + 1 / 30
            renderer.update_scene(sim.d, cam)
            img = renderer.render().copy()
            fr = tracker.frame()
            if fr is not None:
                th = cv2.resize(fr, (213, 160))[:, :, ::-1]
                img[8:168, 640 - 221:640 - 8] = th
            writer.append_data(img)
    wall = time.perf_counter() - t0
    if writer is not None:
        writer.close()
    if save_motion:
        ctl.save_motion(save_motion, scene)
    out = {"realtime_factor": seconds / wall, "mean_mcp_err_deg": float(np.degrees(np.median(errs[30:]))) if len(errs) > 30 else None,
           "max_lift_mm": {k: round(v * 1000, 1) for k, v in max_h.items()},
           "bus_min_V": float(sim.tel.arrays()["v_bus"].min()), "T_w_max": float(sim.motors.T_w.max())}
    ids = getattr(sim, "_obj_ids", {})
    out["final_pos_mm"] = {k: [round(float(v) * 1000, 1) for v in sim.d.xpos[b]] for k, b in ids.items()}
    if arm and len(arm_errs) > 30:
        # robot arm joints vs the synthetic user's (includes the arm's ~0.25 s reference lag)
        out["arm_err_deg_median"] = [round(float(v), 1) for v in np.degrees(np.median(arm_errs[30:], 0))]
    if verbose:
        print(out)
    return out


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(prog="run.py teleop", description="webcam teleoperation of the simulated hand")
    ap.add_argument("--scene", default="teleop_arm",
                    help="teleop_arm (your whole arm drives a robot arm; default), teleop (XYZ gantry) or showcase")
    ap.add_argument("--pose-model", default="full", choices=["lite", "full", "heavy"],
                    help="MediaPipe Pose model for the arm scene (lite: faster, less accurate)")
    ap.add_argument("--source", default="camera", choices=["camera", "synth"])
    ap.add_argument("--camera", type=int, default=0, help="camera index")
    ap.add_argument("--hz", type=int, default=10000, help="current-loop rate of the co-simulation")
    ap.add_argument("--record", help="also write an mp4 of the session (sim view + camera inset)")
    ap.add_argument("--save-motion", help="save the session's targets to a JSON file (replay with run.py replay)")
    ap.add_argument("--headless", action="store_true", help="no windows (synthetic source only)")
    ap.add_argument("--seconds", type=float, default=20.0, help="headless run length; live: quit after this long")
    ap.add_argument("--video", help="headless: write an mp4")
    a = ap.parse_args(argv)
    if a.headless:
        run_headless(a.scene, a.seconds, a.video, save_motion=a.save_motion)
    else:
        run_live(a.scene, a.source, a.camera, a.hz, a.record, a.save_motion,
                 seconds=a.seconds if "--seconds" in argv else None, pose_model=a.pose_model)


if __name__ == "__main__":
    main(sys.argv[1:])
