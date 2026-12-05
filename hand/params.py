"""
Seventh Axis Hand - physical and electrical parameters.

Everything is SI (m, kg, s, N, A, V, Ohm, K) unless a name says otherwise.
Change numbers here; build_mjcf.py and the electronics models read from this file.

Frame convention (right hand):
  +X  points from the wrist toward the fingertips
  +Y  thumb side
  +Z  back of the hand (the palm faces -Z, i.e. the hand reaches palm-down)
Flexion is a positive rotation about the local +Y axis (curls the finger toward -Z, the palm).
"""
from dataclasses import dataclass, field
import math

DEG = math.pi / 180.0

# ---------------------------------------------------------------------------
# Anthropometry
# Segment lengths are fractions of hand length (wrist crease to middle fingertip),
# from Buchholz, Armstrong & Goldstein (1992), "Anthropometric data for describing
# the kinematics of the human hand", Ergonomics 35(3).
# ---------------------------------------------------------------------------
HAND_LENGTH = 0.190 * 1.08   # 50th-percentile adult male is ~190 mm; robot built 8 % oversize
                             # to make room for pulleys and sensors (Shadow-hand-like proportions)

BUCHHOLZ = {
    #          proximal  middle   distal
    "index":  (0.245,    0.143,   0.097),
    "middle": (0.266,    0.170,   0.108),
    "ring":   (0.244,    0.165,   0.107),
    "little": (0.204,    0.117,   0.093),
    #          metacarpal proximal distal
    "thumb":  (0.251,    0.196,   0.158),
}


@dataclass
class FingerSpec:
    name: str
    mcp_pos: tuple          # MCP joint centre in palm frame (m)
    link_radius: float      # radius of the phalanx shell (m)
    lengths: tuple          # proximal, middle, distal (m)
    has_abduction: bool
    abd_range: tuple = (-15 * DEG, 15 * DEG)
    mcp_range: tuple = (-20 * DEG, 90 * DEG)
    pip_range: tuple = (0.0, 105 * DEG)
    dip_range: tuple = (0.0, 80 * DEG)
    # Tendon pulley radii at each joint (m). These are the moment arms.
    r_mcp: float = 0.0085
    r_pip: float = 0.0065
    r_dip: float = 0.0050
    r_abd: float = 0.0060


def _lens(name):
    return tuple(f * HAND_LENGTH for f in BUCHHOLZ[name])


PALM_LENGTH = 0.110          # wrist joint centre to MCP line (m)
PALM_HALF_WIDTH = 0.044
PALM_HALF_THICK = 0.015

FINGERS = [
    FingerSpec("index",  (PALM_LENGTH - 0.002,  0.0295, 0.0), 0.0092, _lens("index"),  True,
               abd_range=(-10 * DEG, 20 * DEG)),
    FingerSpec("middle", (PALM_LENGTH + 0.002,  0.0095, 0.0), 0.0096, _lens("middle"), False),
    FingerSpec("ring",   (PALM_LENGTH - 0.002, -0.0105, 0.0), 0.0090, _lens("ring"),   True,
               abd_range=(-15 * DEG, 10 * DEG)),
    FingerSpec("little", (PALM_LENGTH - 0.010, -0.0300, 0.0), 0.0080, _lens("little"), True,
               abd_range=(-25 * DEG, 10 * DEG),
               r_mcp=0.0075, r_pip=0.0058, r_dip=0.0045),
]


@dataclass
class ThumbSpec:
    base_pos: tuple = (0.036, 0.030, -0.010)   # CMC joint centre in palm frame
    direction: tuple = (0.75, 0.64, -0.12)     # resting metacarpal direction (palm frame), thumb beside the palm
    pad_dir: tuple = (0.0, -0.85, -0.50)       # pad faces the index side at rest
    rot_axis: tuple = (-1.0, 0.0, -0.15)       # opposition axis, roughly along the palm
    link_radius: float = 0.0105
    lengths: tuple = field(default_factory=lambda: _lens("thumb"))
    rot_range: tuple = (-10 * DEG, 100 * DEG)  # 0 = beside the palm, ~90 = under the palm facing the fingers
    cmc_flex_range: tuple = (-15 * DEG, 70 * DEG)
    mcp_range: tuple = (-10 * DEG, 60 * DEG)
    ip_range: tuple = (-15 * DEG, 80 * DEG)
    r_rot: float = 0.0095
    r_cmc_flex: float = 0.0100
    r_mcp: float = 0.0080
    r_ip: float = 0.0065


THUMB = ThumbSpec()

WRIST_FLEX_RANGE = (-60 * DEG, 60 * DEG)
WRIST_DEV_RANGE = (-20 * DEG, 30 * DEG)
WRIST_LEVER = 0.020          # lever arm of the push-rods that drive the wrist (m)

# ---------------------------------------------------------------------------
# Passive joint properties
# ---------------------------------------------------------------------------
JOINT_DAMPING = 0.0015       # N m s/rad  (bushing + seal drag)
JOINT_FRICTION = 0.0015      # N m        (Coulomb, PTFE bushings)
JOINT_ARMATURE = 2e-6        # kg m^2     (joint-side pulley + sensor magnet)
# Torsion springs that return the under-actuated PIP/DIP pair. Their ratio sets how the
# two joints share one tendon in free air: q_dip/q_pip = (r_dip/k_dip)/(r_pip/k_pip).
# Chosen for q_dip ~= 0.75 q_pip, close to the human PIP-DIP synergy.
K_PIP = 0.060                # N m/rad
K_DIP = K_PIP * 0.0050 / (0.0065 * 0.75)
K_SINGLE = 0.010             # light pretension spring on single-joint tendons

# ---------------------------------------------------------------------------
# Materials / contact
# ---------------------------------------------------------------------------
DENSITY_SHELL = 1150.0       # nylon PA12 (SLS printed) kg/m^3, phalanx shells are ~50 % hollow
SHELL_FILL = 0.55
PAD_FRICTION = (1.1, 0.010, 0.0005)   # silicone pad on cardboard / plastic: sliding, torsional, rolling
SHELL_FRICTION = (0.35, 0.005, 0.0001)

# ---------------------------------------------------------------------------
# Motors (datasheet-style parameters at 20 C).
# Values are representative of real catalogue parts in each size class; they are
# self-consistent: no-load speed = V/Ke, stall torque = Kt*V/R.
# ---------------------------------------------------------------------------
@dataclass
class MotorSpec:
    name: str
    v_nom: float          # V
    R20: float            # terminal resistance at 20 C (Ohm)
    L: float              # terminal inductance (H)
    Kt: float             # torque constant (N m/A) == back-EMF constant (V s/rad)
    J_rotor: float        # rotor inertia (kg m^2)
    tau_coulomb: float    # gearhead + brush friction referred to motor shaft (N m)
    b_visc: float         # viscous friction at motor shaft (N m s/rad)
    i_cont: float         # max continuous current (A)
    i_peak: float         # firmware peak current limit (A)
    rth_wh: float         # thermal resistance winding->housing (K/W)
    rth_ha: float         # housing->ambient, mounted in forearm with airflow (K/W)
    tau_w: float          # winding thermal time constant (s)
    tau_h: float          # housing thermal time constant (s)
    t_max: float          # max winding temperature (C)
    diameter: float       # m (for geometry/mass)
    length: float         # motor + gearhead + encoder length (m)
    mass: float           # kg


# 16 mm coreless DC motor, precious-metal brushes, 3-stage planetary 84:1, 512 CPR magnetic encoder
CORELESS_16 = MotorSpec(
    "coreless16", v_nom=12.0, R20=4.40, L=0.22e-3, Kt=9.90e-3, J_rotor=0.90e-7,
    tau_coulomb=0.35e-3, b_visc=1.0e-7, i_cont=0.85, i_peak=2.0,
    rth_wh=5.0, rth_ha=22.0, tau_w=7.0, tau_h=380.0, t_max=125.0,
    diameter=0.016, length=0.058, mass=0.045)

# 22 mm coreless DC motor, graphite brushes, 4.4:1 planetary into a ball screw
CORELESS_22 = MotorSpec(
    "coreless22", v_nom=12.0, R20=0.90, L=0.09e-3, Kt=12.0e-3, J_rotor=4.2e-7,
    tau_coulomb=1.2e-3, b_visc=4.0e-7, i_cont=2.8, i_peak=6.0,
    rth_wh=3.2, rth_ha=12.0, tau_w=12.0, tau_h=600.0, t_max=125.0,
    diameter=0.022, length=0.070, mass=0.110)

COPPER_ALPHA = 0.00393       # 1/K, resistance tempco of copper
MAGNET_ALPHA = -0.0012       # 1/K, NdFeB torque-constant tempco
AMBIENT_C = 25.0

# ---------------------------------------------------------------------------
# Transmissions
# ratio k converts motor torque to tendon/rod force: F = eta * k * tau,  v_motor = k * v_tendon
# ---------------------------------------------------------------------------
FINGER_GEAR = 84.0           # planetary gearhead
CAPSTAN_RADIUS = 0.0050      # m, cable drum on gearhead output
FINGER_K = FINGER_GEAR / CAPSTAN_RADIUS
FINGER_ETA = 0.70            # 3-stage planetary (~0.73) x cable over pulleys (~0.96)

WRIST_GEAR = 4.4
WRIST_LEAD = 0.004           # m per rev, ground ball screw
WRIST_K = 2 * math.pi * WRIST_GEAR / WRIST_LEAD
WRIST_ETA = 0.80             # 1-stage planetary (0.9) x ball screw (0.9)

# Dyneema SK99 cable, 0.8 mm: E ~ 100 GPa on a 0.5 mm^2 effective area, ~350 mm routed length
TENDON_STIFFNESS = 100e9 * 0.5e-6 / 0.35     # ~1.4e5 N/m (used for reporting stretch)

# ---------------------------------------------------------------------------
# Electronics
# ---------------------------------------------------------------------------
@dataclass
class DriverSpec:
    name: str
    rds_on: float        # high-side + low-side on-resistance in the current path (Ohm)
    f_pwm: float         # Hz
    pwm_steps: int       # timer resolution
    i_sense_range: float # +/- A full-scale of current-sense amplifier
    adc_bits: int
    i_noise: float       # A rms noise on current sense
    quiescent: float     # A drawn from the bus per channel


# Integrated brushed-DC H-bridge, ~3.6 A peak class
DRIVER_SMALL = DriverSpec("hbridge_3A6", rds_on=0.45, f_pwm=20e3, pwm_steps=3600,
                          i_sense_range=3.0, adc_bits=12, i_noise=0.004, quiescent=0.004)
# Discrete MOSFET H-bridge for the wrist
DRIVER_LARGE = DriverSpec("hbridge_10A", rds_on=0.060, f_pwm=20e3, pwm_steps=3600,
                          i_sense_range=10.0, adc_bits=12, i_noise=0.012, quiescent=0.006)

# Bench supply feeding the hand through 1 m of 18 AWG
PSU_VOLTAGE = 12.0
PSU_CURRENT_LIMIT = 15.0     # A, constant-current mode above this
PSU_R_OUT = 0.010            # Ohm output impedance
CABLE_R = 2 * 0.021          # Ohm, 1 m out + 1 m back of 18 AWG
BUS_CAPACITANCE = 2 * 470e-6 # F, two bulk electrolytics on the power board
LOGIC_CURRENT = 0.180        # A at 12 V: MCU, sensor hub, 15 encoders, CAN transceiver

# Sensors
JOINT_ENCODER_BITS = 12      # magnetic angle sensor on every joint
JOINT_ENCODER_NOISE = 0.08 * DEG
MOTOR_ENCODER_CPR = 512 * 4  # quadrature counts per motor revolution
TACTILE_RANGE = 30.0         # N, fingertip load cell full scale
TACTILE_BITS = 12
TACTILE_NOISE = 0.015        # N rms
TACTILE_TAU = 0.002          # s, first-order response of the elastomer + sensor

# Firmware rates
PHYSICS_DT = 0.0005          # s, MuJoCo step (2 kHz)
CONTROL_DT = 0.001           # s, position/force loop (1 kHz)
CURRENT_SUBSTEPS = 10        # current loop runs 10x per physics step -> 20 kHz
