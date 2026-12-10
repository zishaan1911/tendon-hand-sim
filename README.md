# Seventh Axis Hand

A 22-joint, 15-motor tendon-driven robot hand, simulated end to end: MuJoCo rigid-body and
contact physics, co-simulated with the motor electronics (H-bridges, windings, thermal, a 12 V
bus with a real power supply) and the firmware that would run on its microcontroller
(1 kHz position loop, 20 kHz current loop, all on quantised sensor readings). You can drive it
with your own hand through the laptop camera.

## Quick start

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run.py teleop          # control the robot arm + hand with your own arm (webcam)
.venv\Scripts\python run.py view            # watch the showcase demo live
```

## Commands

| command | what it does |
|---|---|
| `run.py teleop` | **webcam teleoperation, whole arm**: your shoulder, elbow, forearm and wrist drive a robot arm carrying the hand over a table of objects |
| `run.py teleop --scene teleop` | webcam teleop with the hand on an XYZ gantry instead (palm position moves it) |
| `run.py teleop --scene showcase` | webcam teleop of the hand on its stand |
| `run.py teleop --source synth` | same, driven by a scripted synthetic user (no camera) |
| `run.py teleop --save-motion take.json` | record your session's motion... |
| `run.py replay take.json` | ...and re-run it offline at full fidelity → dashboard + Blender data |
| `run.py view [demo]` | live viewer with electronics overlay |
| `run.py record [demo]` | offline run → `output/<demo>/` telemetry, dashboard, blender.json |
| `run.py video <demo>` | quick MuJoCo-rendered mp4 with a telemetry panel (no Blender) |
| `run.py bench [demo...]` | score every demo: held/lifted, slip, loads, chatter, bus, heat |
| `python sim/bench.py mc 12` | Monte-Carlo robustness of the grasps (motor batch, placement, mass, friction) |
| `run.py report` | engineering design report → `output/design/report.md` |
| `run.py specs` | actuator / electronics budget |

Demos: `showcase`, `showcase_upright`, `ball`, `can`, `egg` (grasp, roll palm-down, hold,
release), `pick_ball`, `pick_cube` (autonomous pick-and-place on the gantry), `stress`
(power-supply stress test).

Tests: `.venv\Scripts\python -m pytest tests -q`

## Webcam teleoperation

### Whole arm (default: `run.py teleop`)

The hand rides on an anthropomorphic arm (3-axis shoulder + elbow, then the hand's own forearm
roll and 2-axis wrist), and the arm copies yours joint for joint. Sit back far enough that the
camera sees your shoulders, your elbow and your hand (about 1 m from a laptop). Then:

* move your arm: the robot's shoulder and elbow make the same angles, relative to your torso.
  Hold your forearm level and pointing at the screen to hold the robot's forearm level over the
  table; reach forward and down to reach the objects
* turn your forearm and bend your wrist: forearm roll and wrist follow, measured relative to
  your forearm, so the robot's palm points where yours does
* curl, spread, point, pinch: the fingers follow, as below
* either arm works: a left arm drives the robot (a right arm) as its mirror image. The arm nearest
  the tracked hand drives
* press **C** with your wrist straight to zero the wrist; **P** sends the arm home and holds it

If your elbow or wrist leaves the frame the arm holds still ("ARM HIDDEN" in the camera window)
while the fingers carry on.

### Gantry (`--scene teleop`)

Hold your hand up to the camera, palm toward the screen, fingers up. The first frame it sees
becomes the neutral pose; press **C** to re-calibrate. Move your hand left/right, up/down,
toward/away from the screen and the gantry moves the forearm; turn your hand and the wrist and
forearm roll follow.

### Both

* curl, spread, point, pinch: the robot's fingers follow (a thumb-to-fingertip pinch snaps to a
  pre-solved robot pinch for that finger, so it actually closes)

Keys: **C** calibrate · **W** wrist follow · **P** arm/gantry follow · **F** freeze ·
**G** grip force (gentle / normal / firm) · **M** flip chirality · **R** reset · **Q** quit.

Left hands work too (the robot mirrors them). Everything goes through the full co-simulation, so
grabbing the can shows up as real motor current, bus sag and winding heat. The arm itself is an
idealised position-servoed arm (gravity-compensated, torque-limited), not co-simulated.

How it works: `teleop/tracker.py` runs MediaPipe's hand landmarker (and, for the arm, MediaPipe
Pose) in a background thread. `teleop/retarget.py` turns the 21 hand landmarks into finger joint
angles (bend angles, a lookup of the robot thumb's own kinematics) and, for the gantry, palm
orientation relative to calibration and palm image position and scale. `teleop/arm.py` turns
Pose's shoulder, elbow and wrist into the arm's joint angles (analytic inverse of the robot's
own chain, in a torso frame from your shoulder line) and the palm's orientation relative to the
robot's forearm into roll and wrist angles. Monocular depth is the weak axis, and it matters most
when your forearm points at the screen, so each bone's depth is partly re-derived from its
length (learned from the frames where it lies across the image) and its on-screen length.
`teleop/app.py` filters all of it into smooth references: cable positions for the firmware,
speed-limited joint references for the arm.

Tests: `tests/test_retarget.py` checks the hand retargeting round trip on synthetic hands
(fingers within 1°, thumb within 4°, mirrored hands identical). `tests/test_arm.py` checks that
the analytic arm matches the MuJoCo model, that both arms retarget within 0.5° median, that depth
flattened to 60 % is mostly recovered, and that a synthetic operator, with either arm, picks the
ball up through the full co-simulation and puts it in the tray without touching anything else.

## Layout

```
hand/          params.py (all physical numbers), actuation.py (15 motors), build_mjcf.py (model)
electronics/   models.py (motors, bus, sensors), firmware.py (MCU loops), fastpath.py (numba)
sim/           cosim.py (physics <-> electronics <-> firmware), demos.py, motion.py,
               bench.py, grasp_planner.py, quickvideo.py, record.py, report.py
teleop/        tracker.py, retarget.py, arm.py, kinematics.py, app.py, replay.py, synth.py
render/        Blender studio pipeline (animate.py, compose_video.py, ...)
tools/         design_report.py and asset helpers
tests/         pytest suite
```

See `CHANGELOG.md` for what changed and why, with measurements.
