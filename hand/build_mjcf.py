"""
Generates the MuJoCo model (MJCF) of the Seventh Axis Hand from params.py.

    python -m hand.build_mjcf            # writes hand/out/hand_<scene>.xml for every scene

Scenes: showcase (hand only), ball, can, egg, teleop (hand on an XYZ gantry over a table of objects),
teleop_arm (the same table, the hand on an anthropomorphic arm: 3-axis shoulder + elbow).

Physics geoms (collide, carry mass) and visual-only geoms (pulleys, motors, PCBs, cables)
are kept separate. Visual geoms have contype=conaffinity=0 and mass 0. The forearm is
welded to a stand, so the electronics inside it don't need inertia.
"""
import math
import os
import numpy as np

from . import params as P
from .actuation import ACTUATORS

OUT_DIR = os.path.join(os.path.dirname(__file__), "out")

# Collision bits: every hand part collides with every other (parent-child pairs and the
# palm-proximal pairs below are excluded), with the thumb, and with objects/world.
HAND = 'contype="1" conaffinity="5"'    # fingers and palm collide with each other, the thumb and objects
THUMB = 'contype="4" conaffinity="5"'
WORLD = 'contype="5" conaffinity="5"'
VIS = 'contype="0" conaffinity="0" density="0" group="1"'
ELEC = 'contype="0" conaffinity="0" density="0" group="2"'


def f(*v):
    return " ".join(f"{x:.6g}" for x in v)


def quat_from_axes(x, y, z):
    """Quaternion (w,x,y,z) of the rotation whose columns are the given unit axes."""
    m = np.column_stack([x, y, z])
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif i == 1:
            s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def cam(name, pos, target, fovy=40):
    """Camera at pos looking at target, world Z up."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    fwd = unit(target - pos)
    right = unit(np.cross(fwd, [0, 0, 1]))
    up = np.cross(right, fwd)
    return f'<camera name="{name}" pos="{f(*pos)}" xyaxes="{f(*right, *up)}" fovy="{fovy}"/>'


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# Procedural meshes
# ---------------------------------------------------------------------------
FOREARM_X0, FOREARM_X1 = -0.350, -0.030      # elbow end, wrist end
FOREARM_A0, FOREARM_B0 = 0.050, 0.040        # semi-axes (y, z) at elbow end
FOREARM_A1, FOREARM_B1 = 0.042, 0.034        # at wrist end
SHELL_T = 0.0025
UPRIGHT_MOUNT_Z = 0.125                      # end-cap face height on the upright display stand
STAND_X = -0.395                             # stand post behind the elbow; roll bearing on the end cap


def forearm_cutaway_mesh(nphi=40, nx=16):
    """Elliptic tapered tube with the top cut away so the electronics show."""
    phis = np.linspace(-math.pi - 0.55, 0.55, nphi)
    xs = np.linspace(FOREARM_X0, FOREARM_X1, nx)
    verts = []
    for layer, shrink in enumerate((0.0, SHELL_T)):
        for x in xs:
            s = (x - FOREARM_X0) / (FOREARM_X1 - FOREARM_X0)
            a = FOREARM_A0 + (FOREARM_A1 - FOREARM_A0) * s - shrink
            b = FOREARM_B0 + (FOREARM_B1 - FOREARM_B0) * s - shrink
            for p in phis:
                verts.append((x, a * math.cos(p), b * math.sin(p)))
    verts = np.array(verts)
    n_layer = nx * nphi
    idx = lambda L, i, j: L * n_layer + i * nphi + j
    faces = []
    for i in range(nx - 1):
        for j in range(nphi - 1):
            a, b, c, d = idx(0, i, j), idx(0, i + 1, j), idx(0, i + 1, j + 1), idx(0, i, j + 1)
            faces += [(a, b, c), (a, c, d)]                       # outer
            a, b, c, d = idx(1, i, j), idx(1, i + 1, j), idx(1, i + 1, j + 1), idx(1, i, j + 1)
            faces += [(a, c, b), (a, d, c)]                       # inner (reversed)
    for i in (0, nx - 1):                                         # end rims
        for j in range(nphi - 1):
            a, b, c, d = idx(0, i, j), idx(0, i, j + 1), idx(1, i, j + 1), idx(1, i, j)
            faces += [(a, b, c), (a, c, d)] if i else [(a, c, b), (a, d, c)]
    for j in (0, nphi - 1):                                       # cut edges
        for i in range(nx - 1):
            a, b, c, d = idx(0, i, j), idx(0, i + 1, j), idx(1, i + 1, j), idx(1, i, j)
            faces += [(a, b, c), (a, c, d)] if j else [(a, c, b), (a, d, c)]
    return verts, np.array(faces)


def mesh_xml(name, verts, faces):
    return (f'<mesh name="{name}" inertia="convex" vertex="{f(*verts.ravel())}" '
            f'face="{" ".join(str(int(i)) for i in faces.ravel())}"/>')


# ---------------------------------------------------------------------------
# Hand bodies
# ---------------------------------------------------------------------------
class Builder:
    def __init__(self):
        self.sites_tendon_route = {}   # actuator name -> list of site names (for visual cables)

    # One phalanx: shell capsule + silicone pad + chrome pulley discs at the joint.
    def phalanx(self, prefix, length, radius, pulley_r, coll, pad_len_frac=0.8, tip=False):
        r = radius
        rho = P.DENSITY_SHELL * P.SHELL_FILL
        g = []
        # white shell (back side)
        g.append(f'<geom name="{prefix}_shell" class="shell" type="capsule" '
                 f'fromto="{f(0.002, 0, 0, length - (0.0 if tip else 0.002), 0, 0)}" size="{r:.5f}" '
                 f'density="{rho:.1f}" {coll}/>')
        # dark grey silicone pad on the palmar side
        pl = length * pad_len_frac
        g.append(f'<geom name="{prefix}_pad" class="pad" type="box" '
                 f'pos="{f(length * 0.5, 0, -r * 0.55)}" size="{f(pl / 2, r * 0.70, r * 0.42)}" '
                 f'density="1100" {coll}/>')
        # joint pulley + side caps (visual)
        g.append(f'<geom class="pulley" type="cylinder" pos="0 0 0" zaxis="0 1 0" '
                 f'size="{f(pulley_r + 0.0015, r * 1.02)}"/>')
        for s in (1, -1):
            g.append(f'<geom class="jointcap" type="cylinder" pos="{f(0, s * r * 1.02, 0)}" '
                     f'zaxis="0 1 0" size="{f(r * 0.78, 0.0012)}"/>')
            g.append(f'<geom class="chrome" type="cylinder" pos="{f(0, s * r * 1.06, 0)}" '
                     f'zaxis="0 1 0" size="{f(r * 0.38, 0.0008)}"/>')
        # dark under-armour plate between joints, like the reference
        g.append(f'<geom class="armour" type="box" pos="{f(length * 0.5, 0, r * 0.15)}" '
                 f'size="{f(length * 0.30, r * 1.01, r * 0.55)}"/>')
        if tip:
            g.append(f'<geom name="{prefix}_tip" class="pad" type="sphere" pos="{f(length - 0.002, 0, -r * 0.25)}" '
                     f'size="{r * 0.85:.5f}" density="1100" {coll}/>')
            g.append(f'<geom class="armour" type="ellipsoid" pos="{f(length - 0.001, 0, r * 0.35)}" '
                     f'size="{f(r * 0.9, r * 0.9, r * 0.55)}"/>')
        return "\n".join(g)

    def finger(self, fs):
        L1, L2, L3 = fs.lengths
        r = fs.radius = fs.link_radius
        n = fs.name
        x = []
        x.append(f'<body name="{n}_base" pos="{f(*fs.mcp_pos)}">')
        if fs.has_abduction:
            x.append(f'<inertial pos="0 0 0" mass="0.006" diaginertia="4e-7 4e-7 4e-7"/>')
            x.append(f'<joint name="{n}_abd" axis="0 0 1" range="{f(*fs.abd_range)}" class="finger" '
                     f'stiffness="{P.K_SINGLE}"/>')
        x.append(f'<site name="{n}_route0" pos="{f(-0.012, 0, -0.010)}" size="0.001"/>')
        x.append(f'<body name="{n}_prox">')
        x.append(f'<joint name="{n}_mcp" axis="0 1 0" range="{f(*fs.mcp_range)}" class="finger" stiffness="{P.K_SINGLE}"/>')
        x.append(self.phalanx(f"{n}_prox", L1, r, fs.r_mcp, HAND))
        x.append(f'<site name="{n}_route1" pos="{f(L1 * 0.5, 0, -r * 0.95)}" size="0.001"/>')
        x.append(f'<body name="{n}_mid" pos="{f(L1, 0, 0)}">')
        x.append(f'<joint name="{n}_pip" axis="0 1 0" range="{f(*fs.pip_range)}" class="finger" stiffness="{P.K_PIP}"/>')
        x.append(self.phalanx(f"{n}_mid", L2, r * 0.94, fs.r_pip, HAND))
        x.append(f'<site name="{n}_route2" pos="{f(L2 * 0.5, 0, -r * 0.9)}" size="0.001"/>')
        x.append(f'<body name="{n}_dist" pos="{f(L2, 0, 0)}">')
        x.append(f'<joint name="{n}_dip" axis="0 1 0" range="{f(*fs.dip_range)}" class="finger" stiffness="{P.K_DIP:.5f}"/>')
        x.append(self.phalanx(f"{n}_dist", L3, r * 0.88, fs.r_dip, HAND, tip=True))
        x.append(f'<site name="{n}_route3" pos="{f(L3 * 0.6, 0, -r * 0.85)}" size="0.001"/>')
        x.append(f'<site name="{n}_tactile" type="ellipsoid" pos="{f(L3 * 0.75, 0, -r * 0.55)}" '
                 f'size="{f(r * 0.9, r * 0.9, r * 0.75)}" rgba="1 0.3 0.1 0.0"/>')
        x.append("</body></body></body></body>")
        return "\n".join(x)

    def thumb(self):
        t = P.THUMB
        d = unit(t.direction)
        pad = unit(t.pad_dir)
        z = -(pad - np.dot(pad, d) * d)
        z = unit(z)
        y = np.cross(z, d)
        q = quat_from_axes(d, y, z)
        L0, L1, L2 = t.lengths
        r = t.link_radius
        x = []
        # Opposition joint: rotates about an axis along the palm (like Shadow TH5 / Allegro J12),
        # swinging the thumb from beside the palm to under it and turning the pad toward the fingers.
        x.append(f'<body name="thumb_base" pos="{f(*t.base_pos)}">')
        x.append(f'<inertial pos="0 0 0" mass="0.012" diaginertia="1e-6 1e-6 1e-6"/>')
        x.append(f'<joint name="thumb_rot" axis="{f(*unit(t.rot_axis))}" range="{f(*t.rot_range)}" class="finger" stiffness="{P.K_SINGLE}"/>')
        x.append(f'<geom class="pulley" type="cylinder" zaxis="{f(*unit(t.rot_axis))}" size="{f(t.r_rot + 0.002, 0.007)}"/>')
        x.append(f'<site name="thumb_route0" pos="{f(-0.012, -0.004, 0.0)}" size="0.001"/>')
        x.append(f'<body name="thumb_cmc" quat="{f(*q)}">')
        x.append(f'<geom class="jointcap" type="sphere" size="{r * 1.25:.5f}"/>')
        x.append(f'<body name="thumb_meta">')
        x.append(f'<joint name="thumb_flex" axis="0 1 0" range="{f(*t.cmc_flex_range)}" class="finger" stiffness="{P.K_SINGLE}"/>')
        x.append(self.phalanx("thumb_meta", L0, r * 1.05, t.r_cmc_flex, THUMB, pad_len_frac=0.6))
        x.append(f'<site name="thumb_route1" pos="{f(L0 * 0.5, 0, -r)}" size="0.001"/>')
        x.append(f'<body name="thumb_prox" pos="{f(L0, 0, 0)}">')
        x.append(f'<joint name="thumb_mcp" axis="0 1 0" range="{f(*t.mcp_range)}" class="finger" stiffness="{P.K_SINGLE}"/>')
        x.append(self.phalanx("thumb_prox", L1, r, t.r_mcp, THUMB))
        x.append(f'<site name="thumb_route2" pos="{f(L1 * 0.5, 0, -r * 0.95)}" size="0.001"/>')
        x.append(f'<body name="thumb_dist" pos="{f(L1, 0, 0)}">')
        x.append(f'<joint name="thumb_ip" axis="0 1 0" range="{f(*t.ip_range)}" class="finger" stiffness="{P.K_SINGLE}"/>')
        x.append(self.phalanx("thumb_dist", L2, r * 0.92, t.r_ip, THUMB, tip=True))
        x.append(f'<site name="thumb_route3" pos="{f(L2 * 0.6, 0, -r * 0.85)}" size="0.001"/>')
        x.append(f'<site name="thumb_tactile" type="ellipsoid" pos="{f(L2 * 0.75, 0, -r * 0.5)}" '
                 f'size="{f(r * 0.9, r * 0.9, r * 0.75)}" rgba="1 0.3 0.1 0.0"/>')
        x.append("</body></body></body></body></body>")
        return "\n".join(x)

    def palm(self):
        hx = (P.PALM_LENGTH - 0.016) / 2
        cx = 0.012 + hx
        x = []
        rho = P.DENSITY_SHELL * 0.45
        x.append(f'<geom name="palm_shell" class="shell" type="box" pos="{f(cx, 0, 0.002)}" '
                 f'size="{f(hx, P.PALM_HALF_WIDTH - 0.010, P.PALM_HALF_THICK - 0.002)}" density="{rho:.1f}" {HAND}/>')
        # rounded edges
        re = P.PALM_HALF_THICK - 0.002
        for s in (1, -1):
            ye = s * (P.PALM_HALF_WIDTH - re)
            x.append(f'<geom class="shell" type="capsule" fromto="{f(0.014, ye, 0.002, cx + hx - 0.004, ye, 0.002)}" '
                     f'size="{re:.4f}" density="{rho:.1f}" {HAND}/>')
        # palm pad
        x.append(f'<geom name="palm_pad" class="pad" type="box" pos="{f(cx + 0.006, -0.006, -P.PALM_HALF_THICK + 0.001)}" '
                 f'size="{f(hx - 0.010, P.PALM_HALF_WIDTH - 0.010, 0.004)}" density="1100" {HAND}/>')
        # knuckle bar and back plates (visual)
        x.append(f'<geom class="armour" type="capsule" fromto="{f(P.PALM_LENGTH - 0.010, -0.040, 0.004, P.PALM_LENGTH - 0.010, 0.038, 0.004)}" size="0.010"/>')
        x.append(f'<geom class="panel" type="box" pos="{f(cx - 0.006, 0.0, P.PALM_HALF_THICK + 0.0005)}" size="{f(hx - 0.014, P.PALM_HALF_WIDTH - 0.010, 0.0010)}"/>')
        for i, yy in enumerate((-0.024, 0.0, 0.024)):
            x.append(f'<geom class="chrome" type="cylinder" pos="{f(cx - 0.030, yy, P.PALM_HALF_THICK + 0.0016)}" size="0.0022 0.0006"/>')
        # IMU on the palm sensor board
        x.append(f'<site name="imu" pos="{f(cx, 0, 0.004)}" size="0.003"/>')
        x.append(f'<geom class="pcb" type="box" pos="{f(cx, 0, 0.004)}" size="0.016 0.012 0.0008"/>')
        x.append(f'<geom class="chip" type="box" pos="{f(cx, 0, 0.0055)}" size="0.0015 0.0015 0.0005"/>')
        x.append(f'<site name="palm_route" pos="{f(0.020, 0, -0.006)}" size="0.001"/>')
        return "\n".join(x)

    # -----------------------------------------------------------------------
    # Forearm: shell, motor banks, wrist actuators, electronics bay
    # -----------------------------------------------------------------------
    def motor_assembly(self, name, x_front, y, z, m):
        """Motor + gearhead + encoder pointing +X, front face at x_front. Returns geoms, capstan site."""
        r = m.diameter / 2
        L = m.length
        gear_len = L * 0.42
        motor_len = L * 0.46
        enc_len = L - gear_len - motor_len
        g = []
        x0 = x_front
        g.append(f'<geom class="gearhead" type="cylinder" fromto="{f(x0 - gear_len, y, z, x0, y, z)}" size="{r * 0.97:.5f}"/>')
        g.append(f'<geom class="motorcan" type="cylinder" fromto="{f(x0 - gear_len - motor_len, y, z, x0 - gear_len, y, z)}" size="{r:.5f}"/>')
        g.append(f'<geom class="label" type="cylinder" fromto="{f(x0 - gear_len - motor_len * 0.75, y, z, x0 - gear_len - motor_len * 0.35, y, z)}" size="{r * 1.004:.5f}"/>')
        g.append(f'<geom class="encoder" type="cylinder" fromto="{f(x0 - L, y, z, x0 - L + enc_len, y, z)}" size="{r * 0.92:.5f}"/>')
        # capstan drum on the output shaft
        g.append(f'<geom class="chrome" type="cylinder" fromto="{f(x0, y, z, x0 + 0.007, y, z)}" size="0.0055"/>')
        # two motor leads
        for s in (1, -1):
            g.append(f'<geom class="wire_red" type="capsule" fromto="{f(x0 - L, y + s * 0.002, z + 0.003, x0 - L - 0.006, y + s * 0.002, z + 0.003)}" size="0.0006"/>' if s > 0 else
                     f'<geom class="wire_black" type="capsule" fromto="{f(x0 - L, y + s * 0.002, z + 0.003, x0 - L - 0.006, y + s * 0.002, z + 0.003)}" size="0.0006"/>')
        site = f"{name}_capstan"
        g.append(f'<site name="{site}" pos="{f(x0 + 0.0035, y, z + 0.0055)}" size="0.001"/>')
        return "\n".join(g), site

    def forearm(self, finger_actuators):
        x = []
        x.append('<geom class="shell_vis" type="mesh" mesh="forearm_cutaway"/>')
        # end caps
        x.append(f'<geom class="armour" type="ellipsoid" pos="{f(FOREARM_X0, 0, 0)}" size="{f(0.010, FOREARM_A0, FOREARM_B0)}"/>')
        x.append(f'<geom class="armour" type="cylinder" pos="{f(FOREARM_X1 + 0.004, 0, 0)}" zaxis="1 0 0" size="{f(FOREARM_B1 * 0.95, 0.006)}"/>')
        # internal chassis rails
        for s in (1, -1):
            x.append(f'<geom class="alu" type="box" pos="{f(-0.215, s * 0.036, -0.022)}" size="0.175 0.002 0.006"/>')
        x.append(f'<geom class="alu" type="box" pos="-0.215 0 -0.0285" size="0.175 0.030 0.0015"/>')

        # --- finger motor banks: 13 motors in two banks ---
        bank_a = [(-0.010, y) for y in (-0.027, -0.009, 0.009, 0.027)] + [(0.010, y) for y in (-0.018, 0.0, 0.018)]
        bank_b = [(-0.010, y) for y in (-0.027, -0.009, 0.009, 0.027)] + [(0.010, y) for y in (-0.012, 0.012)]
        slots = [(-0.068, z, y) for z, y in bank_a] + [(-0.138, z, y) for z, y in bank_b]
        assert len(finger_actuators) <= len(slots)
        capstans = {}
        for a, (xf, z, y) in zip(finger_actuators, slots):
            gx, site = self.motor_assembly(a.name, xf, y, z, P.CORELESS_16)
            x.append(gx)
            capstans[a.name] = site
            # bracket ring
            x.append(f'<geom class="alu" type="cylinder" fromto="{f(xf - 0.004, y, z, xf - 0.001, y, z)}" size="0.0092"/>')
        # wrist ball-screw actuators: motors at the back, screws running forward along the top
        for s in (1, -1):
            nm = "wrist_flex" if s > 0 else "wrist_dev"
            gx, site = self.motor_assembly(nm, -0.212, s * 0.020, -0.010, P.CORELESS_22)
            x.append(gx)
            x.append(f'<geom class="screw" type="cylinder" fromto="{f(-0.205, s * 0.020, -0.010, -0.200, s * 0.020, 0.022)}" size="0.004"/>')
            x.append(f'<geom class="screw" type="cylinder" fromto="{f(-0.200, s * 0.020, 0.024, -0.045, s * 0.020, 0.024)}" size="0.003"/>')
            x.append(f'<geom class="alu" type="box" pos="{f(-0.110, s * 0.020, 0.024)}" size="0.008 0.006 0.006"/>')  # nut
        # tendon guide block at the wrist end
        x.append(f'<geom class="alu" type="box" pos="{f(-0.042, 0, -0.004)}" size="0.008 0.030 0.020"/>')
        for i in range(6):
            yy = -0.025 + i * 0.010
            x.append(f'<geom class="chrome" type="cylinder" pos="{f(-0.042, yy, -0.012)}" zaxis="0 1 0" size="0.0045 0.0025"/>')
        x.append('<site name="guide_block" pos="-0.034 0 -0.012" size="0.001"/>')

        # --- electronics bay (behind the wrist actuators) ---
        # three motor-driver cards (6 + 6 + 3 channels) standing in a card cage
        for k, xc in enumerate((-0.292, -0.304, -0.316)):
            x.append(f'<geom class="pcb" type="box" pos="{f(xc, 0, -0.002)}" size="{f(0.0008, 0.028, 0.022)}"/>')
            for j in range(3 if k < 2 else 2):
                for sgn in (1, -1):
                    yy = -0.016 + j * 0.016
                    x.append(f'<geom class="chip" type="box" pos="{f(xc + 0.0018, yy, sgn * 0.009)}" size="0.0010 0.0035 0.0035"/>')
            x.append(f'<geom class="connector" type="box" pos="{f(xc + 0.0020, 0, 0.019)}" size="0.0016 0.020 0.0020"/>')
            x.append(f'<geom class="cap_elec" type="cylinder" pos="{f(xc + 0.004, 0.022, -0.012)}" zaxis="1 0 0" size="0.003 0.002"/>')
        # main controller (MCU + CAN + sensor hub) lying on the floor of the bay
        x.append(f'<geom class="pcb" type="box" pos="-0.313 0 -0.026" size="0.026 0.028 0.0008"/>')
        x.append(f'<geom class="chip" type="box" pos="-0.313 0 -0.0245" size="0.007 0.007 0.0008"/>')
        x.append(f'<geom class="chip" type="box" pos="-0.300 0.016 -0.0245" size="0.003 0.002 0.0006"/>')
        x.append(f'<geom class="crystal" type="box" pos="-0.326 -0.012 -0.0245" size="0.0025 0.0012 0.0008"/>')
        # power board: bulk capacitors, TVS, input connector at the elbow
        x.append(f'<geom class="pcb" type="box" pos="-0.330 0 -0.010" size="0.0008 0.030 0.022"/>')
        for s in (1, -1):
            x.append(f'<geom class="cap_elec" type="cylinder" pos="{f(-0.325, s * 0.014, -0.006)}" zaxis="1 0 0" size="0.005 0.007"/>')
        x.append(f'<geom class="connector" type="box" pos="-0.344 0 -0.012" size="0.004 0.010 0.006"/>')
        # wire harness: flat ribbons from driver cards forward to the motor banks
        for k, yy in enumerate((-0.030, 0.030)):
            x.append(f'<geom class="ribbon" type="box" pos="{f(-0.220, yy, 0.014)}" size="0.075 0.0035 0.0004" euler="1.2 0 0"/>')
        x.append(f'<geom class="wire_black" type="capsule" fromto="-0.342 0.004 -0.012 -0.332 0.004 -0.012" size="0.0015"/>')
        x.append(f'<geom class="wire_red" type="capsule" fromto="-0.342 -0.004 -0.012 -0.332 -0.004 -0.012" size="0.0015"/>')
        return "\n".join(x), capstans


def defaults_xml():
    return f"""
  <default>
    <joint damping="{P.JOINT_DAMPING}" frictionloss="{P.JOINT_FRICTION}" armature="{P.JOINT_ARMATURE}"/>
    <geom solref="0.004 1" solimp="0.95 0.99 0.0005"/>
    <default class="finger"><joint limited="true"/></default>
    <default class="shell"><geom material="white" friction="{f(*P.SHELL_FRICTION)}" condim="3"/></default>
    <default class="pad"><geom material="silicone" friction="{f(*P.PAD_FRICTION)}" condim="6" solref="0.008 1" solimp="0.9 0.98 0.002"/></default>
    <default class="shell_vis"><geom material="white" {VIS}/></default>
    <default class="pulley"><geom material="chrome" {VIS}/></default>
    <default class="chrome"><geom material="chrome" {VIS}/></default>
    <default class="jointcap"><geom material="graphite" {VIS}/></default>
    <default class="armour"><geom material="graphite" {VIS}/></default>
    <default class="panel"><geom material="panel" {VIS}/></default>
    <default class="alu"><geom material="alu" {ELEC}/></default>
    <default class="gearhead"><geom material="alu" {ELEC}/></default>
    <default class="motorcan"><geom material="steel" {ELEC}/></default>
    <default class="label"><geom material="label" {ELEC}/></default>
    <default class="encoder"><geom material="graphite" {ELEC}/></default>
    <default class="screw"><geom material="chrome" {ELEC}/></default>
    <default class="pcb"><geom material="pcb" {ELEC}/></default>
    <default class="chip"><geom material="chip" {ELEC}/></default>
    <default class="crystal"><geom material="chrome" {ELEC}/></default>
    <default class="connector"><geom material="connector" {ELEC}/></default>
    <default class="cap_elec"><geom material="capacitor" {ELEC}/></default>
    <default class="ribbon"><geom material="ribbon" {ELEC}/></default>
    <default class="wire_red"><geom material="wire_red" {ELEC}/></default>
    <default class="wire_black"><geom material="graphite" {ELEC}/></default>
    <default class="obj"><geom {WORLD} condim="4"/></default>
  </default>"""


MATERIALS = """
    <texture name="grid" type="2d" builtin="checker" rgb1=".18 .19 .21" rgb2=".14 .15 .17" width="512" height="512" mark="edge" markrgb=".25 .26 .28"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".22 .24 .28" rgb2=".05 .05 .07" width="512" height="3072"/>
    <material name="floor" texture="grid" texrepeat="8 8" reflectance=".15"/>
    <material name="white" rgba=".93 .93 .92 1" specular=".6" shininess=".7"/>
    <material name="panel" rgba=".86 .87 .87 1" specular=".5" shininess=".6"/>
    <material name="graphite" rgba=".12 .13 .14 1" specular=".4" shininess=".5"/>
    <material name="silicone" rgba=".20 .21 .22 1" specular=".1" shininess=".2"/>
    <material name="chrome" rgba=".80 .82 .85 1" specular="1" shininess="1" reflectance=".4"/>
    <material name="alu" rgba=".62 .64 .67 1" specular=".7" shininess=".6"/>
    <material name="steel" rgba=".45 .47 .50 1" specular=".8" shininess=".8"/>
    <material name="label" rgba=".85 .55 .10 1" specular=".3"/>
    <material name="pcb" rgba=".05 .22 .12 1" specular=".3" shininess=".4"/>
    <material name="chip" rgba=".05 .05 .06 1" specular=".2"/>
    <material name="connector" rgba=".92 .90 .82 1" specular=".2"/>
    <material name="capacitor" rgba=".10 .20 .55 1" specular=".5"/>
    <material name="ribbon" rgba=".55 .55 .60 1" specular=".2"/>
    <material name="wire_red" rgba=".75 .08 .06 1" specular=".3"/>
    <material name="tendon" rgba=".95 .85 .30 1"/>
    <material name="table" rgba=".30 .30 .32 1" specular=".2"/>
    <material name="ball" rgba=".80 .90 .15 1" specular=".2"/>
    <material name="can" rgba=".75 .10 .12 1" specular=".8" shininess=".8"/>
    <material name="egg" rgba=".93 .86 .74 1" specular=".3"/>
    <material name="cube" rgba=".15 .45 .85 1" specular=".3"/>
    <material name="tray" rgba=".35 .55 .35 1" specular=".1"/>
    <material name="ghost" rgba=".62 .64 .67 .18" specular=".3"/>
"""

# Height of the forearm axis above the table top
HAND_HEIGHT = 0.20


def scene_objects(scene, obj_pos=None):
    """Objects resting in the PALM-UP hand (forearm_roll = 180 deg at start).

    Positions are world coordinates for the palm-up pose: the palm pad surface is then at
    z = HAND_HEIGHT + PALM_HALF_THICK + 0.004, and the thumb is on the -Y side.
    """
    pad_top = HAND_HEIGHT + P.PALM_HALF_THICK + 0.004
    if scene == "ball":       # tennis ball: 67 mm, 58 g
        r = 0.0335
        pos = (0.078, 0.0, pad_top + r + 0.002)
        body = (f'<geom name="ball" class="obj" type="sphere" size="{r}" mass="0.058" material="ball" '
                f'friction="0.9 0.01 0.001"/>')
    elif scene == "can":      # 330 ml can, full: 66 mm x 115 mm, 0.35 kg, lying across the palm
        r, hl = 0.033, 0.0575
        pos = (0.080, 0.0, pad_top + r + 0.002)
        body = (f'<geom name="can" class="obj" type="cylinder" size="{f(r, hl)}" zaxis="0 1 0" mass="0.35" '
                f'material="can" friction="0.6 0.01 0.001"/>')
    elif scene == "egg":      # hen's egg: 44 x 57 mm, 58 g. Shell cracks at ~25-35 N (quasi-static, side load)
        a, c = 0.022, 0.0285
        pos = (0.095, -0.006, pad_top + a + 0.002)
        body = (f'<geom name="egg" class="obj" type="ellipsoid" size="{f(c, a, a)}" mass="0.058" '
                f'material="egg" friction="0.55 0.01 0.001"/>')
    elif is_gantry_scene(scene) or is_arm_scene(scene):
        return teleop_objects(), ""
    else:
        return "", ""
    if obj_pos is not None:
        pos = obj_pos
    objects = f"""
    <body name="object" pos="{f(*pos)}">
      <freejoint name="object"/>
      {body}
    </body>"""
    return objects, ""


# Gantry that carries the forearm in the teleop scene (stands in for a robot arm):
# travel relative to the home pose (hand palm-down, 0.20 m above the table).
GANTRY_RANGE = {"x": (-0.12, 0.25), "y": (-0.25, 0.25), "z": (-0.19, 0.10)}


# Anthropomorphic arm that carries the forearm in the teleop_arm scene. The webcam teleop copies the
# operator's own shoulder and elbow angles onto it one for one.
#   shoulder_flex  about -Y: + swings the arm forward
#   shoulder_abd   about -X (after flex): + swings it out to the robot's right (abduction of a right arm)
#   shoulder_rot   about the upper-arm axis: + is internal rotation (forearm toward the body)
#   elbow          about -Y: 0 = straight, + flexes; the forearm points along +X at 90 deg
# All zero except the elbow at 90 deg: upper arm hanging down, forearm horizontal, palm down.
ARM_SHOULDER = (-0.300, 0.0, 0.520)           # shoulder centre in the world (table top is z = 0)
ARM_UPPER = 0.320                             # shoulder -> elbow
ARM_FOREARM = 0.385                           # elbow -> wrist (the forearm body's origin)
ARM_POST = (-0.400, 0.230)                    # pedestal where the torso would be (left of a right shoulder)
ARM_JOINTS = ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow")
ARM_AXES = {"shoulder_flex": (0, -1, 0), "shoulder_abd": (-1, 0, 0), "shoulder_rot": (0, 0, 1), "elbow": (0, -1, 0)}
ARM_RANGE = {"shoulder_flex": (math.radians(-30), math.radians(170)),
             "shoulder_abd": (math.radians(-40), math.radians(85)),
             "shoulder_rot": (math.radians(-90), math.radians(100)),
             "elbow": (0.0, math.radians(150))}
ARM_HOME = {"shoulder_flex": 0.0, "shoulder_abd": 0.0, "shoulder_rot": 0.0, "elbow": math.pi / 2}
# position servos (N m / rad, N m s / rad, N m): an idealised arm, not co-simulated like the hand
ARM_SERVO = {"shoulder_flex": (1200, 50, 80), "shoulder_abd": (1200, 50, 80),
             "shoulder_rot": (800, 30, 50), "elbow": (900, 30, 60)}


def is_arm_scene(scene):
    return scene == "teleop_arm"


def arm_xml_open():
    """Pedestal, shoulder, upper arm and elbow; the forearm body goes inside (close with arm_xml_close)."""
    sx, sy, sz = ARM_SHOULDER
    px, py = ARM_POST
    L1 = ARM_UPPER
    j = {}
    for n in ARM_JOINTS:
        lo, hi = ARM_RANGE[n]
        j[n] = f'<joint name="{n}" axis="{f(*ARM_AXES[n])}" range="{f(lo, hi)}" damping="3" armature="0.05" limited="true"/>'
    return f"""
    <!-- pedestal drawn translucent: the teleop view looks over the robot's shoulder, through it -->
    <geom type="cylinder" fromto="{f(px, py, 0, px, py, 0.012)}" size="0.075" material="ghost" {VIS}/>
    <geom type="cylinder" fromto="{f(px, py, 0, px, py, sz + 0.03)}" size="0.034" material="ghost" {VIS}/>
    <geom type="sphere" pos="{f(px, py, sz + 0.03)}" size="0.040" material="ghost" {VIS}/>
    <geom type="cylinder" fromto="{f(px, py, sz + 0.03, sx, sy + 0.05, sz)}" size="0.030" material="ghost" {VIS}/>
    <body name="upper_arm" pos="{f(sx, sy, sz)}" gravcomp="1">
      {j["shoulder_flex"]}
      {j["shoulder_abd"]}
      {j["shoulder_rot"]}
      <inertial pos="0 0 {-0.45 * L1:.4f}" mass="1.6" diaginertia="0.016 0.016 0.002"/>
      <geom type="sphere" size="0.058" material="graphite" {VIS}/>
      <geom type="capsule" fromto="0 0 -0.03 0 0 {-(L1 - 0.05):.4f}" size="0.038" material="white" {VIS}/>
      <geom type="cylinder" fromto="0 0 {-(L1 - 0.09):.4f} 0 0 {-(L1 - 0.06):.4f}" size="0.040" material="graphite" {VIS}/>
      <body name="elbow" pos="0 0 {-L1:.4f}" quat="0.7071068 0 0.7071068 0" gravcomp="1">
        {j["elbow"]}
        <inertial pos="0 0 0" mass="0.25" diaginertia="0.0004 0.0004 0.0004"/>
        <geom type="cylinder" fromto="0 -0.056 0 0 0.056 0" size="0.044" material="graphite" {VIS}/>
        <geom type="cylinder" fromto="0 -0.059 0 0 0.059 0" size="0.020" material="chrome" {VIS}/>
"""


def arm_xml_close():
    return """
      </body>
    </body>"""


def is_gantry_scene(scene):
    """teleop and every pick_* demo share the table-top scene with the forearm on a gantry."""
    return scene == "teleop" or scene.startswith("pick")


def teleop_objects():
    """A small table-top of things to pick up with the camera-driven hand (palm-down)."""
    objs = [
        ("ball", (0.150, 0.110, 0.0335),
         '<geom name="ball" class="obj" type="sphere" size="0.0335" mass="0.058" material="ball" friction="0.9 0.01 0.001"/>'),
        ("can", (0.150, -0.015, 0.0577),
         '<geom name="can" class="obj" type="cylinder" size="0.033 0.0575" mass="0.35" material="can" friction="0.6 0.01 0.001"/>'),
        ("cube", (0.140, -0.175, 0.0251),
         '<geom name="cube" class="obj" type="box" size="0.025 0.025 0.025" mass="0.10" material="cube" friction="0.8 0.01 0.001"/>'),
        ("egg", (0.040, 0.170, 0.0222),
         '<geom name="egg" class="obj" type="ellipsoid" size="0.0285 0.022 0.022" mass="0.058" material="egg" friction="0.55 0.01 0.001"/>'),
        ("peg", (0.000, -0.200, 0.040),
         '<geom name="peg" class="obj" type="capsule" size="0.009 0.030" mass="0.025" material="label" friction="0.8 0.01 0.001"/>'),
    ]
    out = []
    for name, pos, geom in objs:
        out.append(f'<body name="obj_{name}" pos="{f(*pos)}"><freejoint name="obj_{name}"/>{geom}</body>')
    # target tray
    out.append('<geom name="tray" type="box" pos="-0.02 0 0.002" size="0.065 0.065 0.002" material="tray" '
               'contype="5" conaffinity="5"/>')
    # low rim so a ball set down off-centre stays in the tray
    for (x, y, sx, sy) in ((-0.02, 0.063, 0.065, 0.002), (-0.02, -0.063, 0.065, 0.002),
                           (0.043, 0.0, 0.002, 0.065), (-0.083, 0.0, 0.002, 0.065)):
        out.append(f'<geom type="box" pos="{f(x, y, 0.008)}" size="{f(sx, sy, 0.008)}" material="tray" contype="5" conaffinity="5"/>')
    return "\n    ".join(out)


def build(scene="showcase", obj_pos=None):
    b = Builder()
    finger_acts = [a for a in ACTUATORS if a.kind == "tendon"]
    forearm_xml, capstans = b.forearm(finger_acts)
    verts, faces = forearm_cutaway_mesh()

    fingers_xml = "\n".join(b.finger(fs) for fs in P.FINGERS)
    objects_xml, obj_act = scene_objects(scene, obj_pos)

    # actuated fixed tendons (physics) and spatial cables (visual)
    fixed = []
    cables = []
    acts = []
    for a in ACTUATORS:
        coefs = "".join(f'<joint joint="{j}" coef="{c:.6g}"/>' for j, c in a.joints)
        arm = a.motor.J_rotor * a.k ** 2
        fixed.append(f'<fixed name="{a.name}" armature="{arm:.5g}">{coefs}</fixed>')
        acts.append(f'<general name="{a.name}" tendon="{a.name}" gainprm="1" ctrlrange="-2000 2000"/>')
        if a.kind == "tendon":
            route = [capstans[a.name], "guide_block", "wrist_route", "palm_route"] + a.route_sites
            pts = "".join(f'<site site="{s}"/>' for s in route)
            cables.append(f'<spatial name="cable_{a.name}" width="0.0004" material="tendon">{pts}</spatial>')

    sensors = []
    for fs in P.FINGERS:
        sensors.append(f'<touch name="{fs.name}_tactile" site="{fs.name}_tactile"/>')
    sensors.append('<touch name="thumb_tactile" site="thumb_tactile"/>')
    sensors.append('<accelerometer name="imu_acc" site="imu"/><gyro name="imu_gyro" site="imu"/>')

    excludes = [f'<exclude body1="palm" body2="{fs.name}_prox"/>' for fs in P.FINGERS]
    excludes += ['<exclude body1="palm" body2="thumb_meta"/>', '<exclude body1="palm" body2="thumb_cmc"/>',
                 '<exclude body1="index_prox" body2="thumb_meta"/>']

    mount_z = HAND_HEIGHT
    if scene.endswith("_upright"):
        # display mount: forearm vertical, end cap on a roll-bearing column (same as the Blender studio)
        fz = UPRIGHT_MOUNT_Z + (0.002 - FOREARM_X0)
        forearm_frame = f'pos="0 0 {fz:.4f}" quat="0.7071068 0 -0.7071068 0"'
        stand_xml = (f'<geom type="cylinder" fromto="0 0 0 0 0 0.021" size="0.105" material="graphite" {VIS}/>'
                     f'<geom type="cylinder" fromto="0 0 0.021 0 0 {UPRIGHT_MOUNT_Z - 0.002}" size="0.03" material="graphite" {VIS}/>')
    elif is_gantry_scene(scene):
        forearm_frame = f'pos="0 0 {mount_z}" gravcomp="1"'
        stand_xml = ""
    elif is_arm_scene(scene):
        # forearm hangs off the elbow: its origin (the wrist) is ARM_FOREARM along +X from the elbow
        forearm_frame = f'pos="{ARM_FOREARM} 0 0" gravcomp="1"'
        stand_xml = arm_xml_open()
    else:
        forearm_frame = f'pos="0 0 {mount_z}"'
        stand_xml = (f'<geom type="cylinder" fromto="{STAND_X} 0 0 {STAND_X} 0 {mount_z - FOREARM_B0:.3f}" size="0.012" material="alu" {VIS}/>'
                     f'<geom type="cylinder" fromto="{STAND_X} 0 0 {STAND_X} 0 0.008" size="0.06" material="graphite" {VIS}/>'
                     f'<geom type="cylinder" fromto="{STAND_X + 0.020} 0 {mount_z} {FOREARM_X0} 0 {mount_z}" size="0.026" material="graphite" {VIS}/>')
    gantry_joints, gantry_acts = "", ""
    if is_gantry_scene(scene):
        gantry_joints = "\n".join(
            f'      <joint name="gantry_{a}" type="slide" axis="{ax}" range="{f(*GANTRY_RANGE[a])}" damping="40" armature="1.0"/>'
            for a, ax in (("x", "1 0 0"), ("y", "0 1 0"), ("z", "0 0 1")))
        gantry_acts = "\n".join(
            f'    <position name="gantry_{a}" joint="gantry_{a}" kp="5000" kv="250" ctrlrange="{f(*GANTRY_RANGE[a])}" forcerange="-80 80"/>'
            for a in "xyz")
    arm_close, arm_acts = "", ""
    if is_arm_scene(scene):
        arm_close = arm_xml_close()
        arm_acts = "\n".join(
            f'    <position name="arm_{n}" joint="{n}" kp="{ARM_SERVO[n][0]}" kv="{ARM_SERVO[n][1]}" '
            f'ctrlrange="{f(*ARM_RANGE[n])}" forcerange="{f(-ARM_SERVO[n][2], ARM_SERVO[n][2])}"/>' for n in ARM_JOINTS)
    xml = f"""<mujoco model="seventh_axis_hand_{scene}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{P.PHYSICS_DT}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="0">
    <flag multiccd="enable"/>
  </option>
  <size memory="20M"/>
  <visual>
    <global offwidth="1920" offheight="1080" azimuth="135" elevation="-22"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient=".25 .25 .25" diffuse=".5 .5 .5" specular=".1 .1 .1"/>
    <map znear="0.005"/>
    <scale contactwidth="0.004" contactheight="0.002" forcewidth="0.004" framelength="0.03" framewidth="0.002"/>
  </visual>
{defaults_xml()}
  <asset>
{MATERIALS}
    {mesh_xml("forearm_cutaway", verts, faces)}
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 0.9" dir="-0.3 0.4 -0.9" diffuse=".8 .8 .8" castshadow="true"/>
    <light pos="-0.4 0.4 0.7" dir="0.4 -0.4 -0.7" diffuse=".35 .35 .4" castshadow="false"/>
    <geom name="floor" type="plane" size="1 1 0.05" material="floor" {WORLD}/>
    {cam("hero", (0.42, -0.30, 0.36), (0.06, 0.0, 0.17), 38)}
    {cam("close", (0.28, -0.16, 0.26), (0.10, 0.01, 0.18), 40)}
    {cam("below", (0.30, -0.05, 0.03), (0.09, 0.01, 0.18), 45)}
    {cam("front", (0.42, 0.0, 0.20), (0.0, 0.0, 0.19), 40)}
    {cam("side", (0.02, -0.55, 0.20), (0.02, 0.0, 0.19), 45)}
    {cam("top", (-0.05, -0.001, 0.75), (-0.05, 0.0, 0.18), 50)}
{stand_xml}
    <body name="forearm" {forearm_frame}>
      <!-- roll bearing on the stand (stands in for the last joint of a robot arm) -->
{gantry_joints}
      <joint name="forearm_roll" axis="1 0 0" range="{f(-0.2, math.pi + 0.2)}" damping="2.0" armature="0.01"/>
      <!-- 13 x 45 g + 2 x 110 g motors, 3 driver cards, MCU + power boards, PA12 shell, Al chassis -->
      <inertial pos="-0.200 0 -0.004" mass="1.35" diaginertia="0.0012 0.0165 0.0165"/>
{forearm_xml}
      <body name="carpal" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.040" diaginertia="1e-5 1e-5 1e-5"/>
        <joint name="wrist_dev" axis="0 0 1" range="{f(*P.WRIST_DEV_RANGE)}" class="finger" stiffness="0.05"/>
        <geom class="jointcap" type="sphere" size="0.024"/>
        <geom class="pulley" type="cylinder" zaxis="0 0 1" size="0.019 0.020"/>
        <site name="wrist_route" pos="0 0 -0.012" size="0.001"/>
        <body name="palm" pos="0 0 0">
          <joint name="wrist_flex" axis="0 1 0" range="{f(*P.WRIST_FLEX_RANGE)}" class="finger" stiffness="0.05"/>
          <geom class="pulley" type="cylinder" zaxis="0 1 0" size="0.016 0.026"/>
{b.palm()}
{fingers_xml}
{b.thumb()}
        </body>
      </body>
    </body>{arm_close}
{objects_xml}
  </worldbody>
  <contact>
    {"".join(excludes)}
  </contact>
  <tendon>
    {chr(10).join("    " + t for t in fixed)}
    {chr(10).join("    " + t for t in cables)}
  </tendon>
  <actuator>
    {chr(10).join("    " + a for a in acts)}
    {obj_act}
{gantry_acts}
{arm_acts}
    <position name="roll" joint="forearm_roll" kp="60" kv="6" ctrlrange="{f(-0.2, math.pi + 0.2)}"/>
  </actuator>
  <sensor>
    {chr(10).join("    " + s for s in sensors)}
  </sensor>
</mujoco>
"""
    return xml


def write_all():
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = []
    for scene in ("showcase", "showcase_upright", "ball", "can", "egg", "teleop", "teleop_arm"):
        p = os.path.join(OUT_DIR, f"hand_{scene}.xml")
        with open(p, "w") as fh:
            fh.write(build(scene))
        paths.append(p)
    return paths


if __name__ == "__main__":
    for p in write_all():
        print("wrote", p)
