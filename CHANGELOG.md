# Changelog

## 2026-12-10: whole-arm teleoperation

### New: `teleop_arm` scene, now the default for `run.py teleop`
* The hand rides on an anthropomorphic arm: 3-axis shoulder (flex, abduction, humeral rotation)
  and an elbow, ahead of the hand's own forearm roll and 2-axis wrist. Position servos,
  gravity-compensated and torque-limited (an idealised arm; the hand is still fully co-simulated).
  Home: upper arm down, elbow 90°, forearm level, wrist 0.20 m above the table (same as the gantry).
* MediaPipe Pose runs next to the hand landmarker (`--pose-model lite|full|heavy`). The capture
  goes up to 1280×720 so the hand keeps enough pixels with your whole upper body in frame.
* `teleop/arm.py` copies your arm joint for joint, in a torso frame from your shoulder line:
  analytic inverse of the robot's own chain (checked against MuJoCo to 1e-9), with the angles that
  become undefined at singularities (elbow straight, arm straight out sideways) held continuous.
  Forearm roll and wrist come from the palm relative to the robot's forearm *at the joint angles it
  will actually use*, so whatever the shoulder can't match, the roll absorbs. Before, wrist and
  roll were relative to a calibration pose, which would double-count arm motion.
* Either arm drives: the arm nearest the tracked hand is chosen (instantly on first sight, then with
  5-frame hysteresis); a left arm drives the robot mirrored. Elbow or wrist out of frame: the arm
  holds while the fingers carry on.
* Depth assist: a bone's depth is re-derived from its learned length (97th percentile of its
  on-screen length; forearm ≥ 0.86 × upper arm) and its on-screen length, wherever the model
  clearly sees it out of plane. On the synthetic operator with depth flattened to 60 %:
  humeral-rotation p95 error 20° → 4°, elbow 14° → 6°. With exact depth it costs < 2° p95.
* Arm references: critically damped 2.5 Hz filter, 3 rad/s joint-speed limit.
* `ScriptedArmUser` (synthetic operator with human limb lengths): reaches over the ball, grasps,
  lifts, carries to the tray, lets go. Through the full co-simulation, with either arm, the ball
  lifts ~128 mm and lands in the tray, nothing else on the table moves, and the robot arm tracks
  within 1° median. `--save-motion` / `run.py replay` record and replay the arm too.
* The pedestal is drawn translucent; the viewer looks over the robot's right shoulder so your
  left/right/forward match its own.

## 2026-12-06 (overnight session)

Every change below was measured with `run.py bench` (history in `output/bench.json`) and, for
grasps, the Monte-Carlo run `python sim/bench.py mc 12` (12 perturbed runs per grasp: motor batch
±3 % R / ±2 % Kt, sensor-noise seed, object placement ±4 mm, mass ±15 %, friction ±15 %).

### New: webcam teleoperation (`run.py teleop`)
* MediaPipe hand tracking in a background thread → landmark retargeting → firmware references.
* Retargeting handles either hand and mirrored cameras automatically (fingers only flex one way,
  so the sign of the PIP/DIP bends reveals the palm side). Thumb rotation/flexion are found from
  the robot's own kinematics, with the bend plane resolving the twist ambiguity.
* Pinch assist: a human thumb-to-fingertip pinch blends into a pre-solved robot pinch pose for
  that finger (all four solved and cached in `teleop/pinch_poses.json`).
* New `teleop` scene: forearm on an XYZ gantry above a table with a ball, can, cube, egg, peg and
  a rimmed tray. Your hand's image position and apparent scale drive the gantry.
* `--save-motion` + `run.py replay`: record a session, re-run it offline at 20 kHz, get the usual
  dashboard and Blender data. `--source synth` runs a scripted synthetic user (no camera).
* Tests: retargeting round-trip (fingers < 1°, thumb < 4°, mirrored identical), headless teleop.

### Faster co-simulation
* Numba-compiled current loop, motor/thermal update and firmware position loop
  (`electronics/fastpath.py`; `HAND_NO_JIT=1` restores the numpy path; a test checks they agree).
* The human-motion player's 15 spline evaluations per physics step replaced by a lookup table.
* Showcase: 0.46× → 1.47× real time at 20 kHz; ball demo 0.24× → 0.75×; teleop ≈ 1× at 10 kHz.

### Physics and firmware fidelity
| change | why | effect |
|---|---|---|
| grip limit = **contact** force (firmware adds its spring-load estimate from joint encoders) | the 8 N egg limit was below the ~16 N the PIP/DIP return springs need, so the fingers never closed | **egg: dropped → held**; fist no longer saturates the 30 N tip sensors; chatter 1.8 → 1.3 N |
| gearbox + brush friction as **load-dependent Coulomb friction on the cable, solved by MuJoCo's constraint solver** | the old regularised efficiency switch flipped back and forth at zero speed: 338 Hz, ±15 N buzz in stalled grips | true stiction; can-grip chatter 3.9 → 2.7 N |
| firmware **friction feed-forward** (datasheet brush/gear friction ≈ 5.9 N at the cable) | with real stiction, a gentle limit could never break the transmission free | low-force grips work; **Monte-Carlo can 92 % → 100 %** |
| firmware **bus-current budget** | 13 × 2 A + 2 × 6 A peak can far exceed the 15 A supply | stress test: supply peak 12.4 → 9.7 A, bus min 11.35 → 11.50 V |
| firmware **thermal derating floor** = thermally safe current (0.73 A) instead of the datasheet 0.85 A | the design report showed the datasheet rating settles at ~150 C in the forearm (limit 125 C): a long stalled grip would slowly cook a motor | 20-min full-force stall test fails before, passes after with 13 C margin |
| slip reflex (opt-in, `HAND_REFLEX=1`) | human-like grip boost on sudden fingertip unloading | measured: no change in grasp success, +4 N peak egg load, so **off by default** |
| egg grip 8 → 7 N fingers (with feed-forward) | keep peak load under the ~25 N crack threshold | MC egg: 100 % held, peak load 13.6 N mean / 20.1 N max |

Monte-Carlo (12 runs each), final: ball 100 %, can 100 %, egg 100 % held.

### New capabilities
* **Grasp planner** (`sim/grasp_planner.py`): optimises gantry offset + 15 joint angles so all five
  fingertip pads touch the object with thumb opposition and no penetration (sphere, cylinder, box).
* **Autonomous pick-and-place** demos `pick_ball`, `pick_cube`: approach, pre-shape, grasp to a
  contact-force limit, lift 0.16 m, carry, place in the tray, release. Both succeed in the bench.
  (`pick_can` is disabled: a 0.35 kg can needs a side grasp with forearm roll; future work.)
* `stress` demo (everything snaps at full force) for power-supply testing.
* `run.py video <demo>`: MuJoCo-rendered preview with a live telemetry panel, no Blender needed.

### Engineering realism
* `run.py report` → `output/design/report.md`: mass budget, actuator capability and joint speeds,
  fingertip force, thermal endurance curve, power budget, BOM cost estimate, Monte-Carlo
  robustness, open design issues. Generated from the same parameters the simulator uses.

### Tooling
* Local git repository (no remote), `.gitignore`, `requirements.txt`, `tests/` (pytest),
  benchmark history, atomic MJCF writes so parallel runs don't read half-written models.

### Known issues
* Stalled grips still show a micro-buzz in the motor speed estimate (µm cable motion, tens of
  rad/s at the motor): a contact-stiffness / position-loop interaction worth a closer look.
* The webcam runs at ~15 fps in low light; the retargeter's one-euro filters and the controller's
  4 Hz reference filter hide most of it.
* Depth (toward/away from the screen) comes from apparent hand scale and is the noisiest axis.
