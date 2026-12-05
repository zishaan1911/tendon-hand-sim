"""Forearm electronics for the Seventh Axis Hand (Blender 2.93+), called from build_hand.py.

Everything here corresponds to the simulated circuit (hand/params.py, electronics/models.py):
  13 x 16 mm coreless DC motor + 84:1 planetary + 512 CPR encoder, 5 mm capstan with Dyneema cable
   2 x 22 mm coreless DC motor + 4.4:1 planetary -> timing belt -> 4 mm-lead ball screw -> push rod
   3 x motor-driver card (H-bridge IC per channel, 2512 current shunt, MLCC + polymer bulk caps,
       JST-PH motor and JST-GH encoder connectors; card 3 has discrete DPAK MOSFET bridges for the wrist)
   1 x MCU board (LQFP-64 MCU, 8 MHz crystal, SOIC-8 CAN transceiver, buck regulator, SWD header)
   1 x power board (2 x 470 uF bulk caps, SMB TVS diode, reverse-polarity MOSFET), XT30 inlet
Wiring is deliberately lived-in: twisted pairs with slack, rainbow encoder leads, a grey ribbon,
a braided sensor bundle to the wrist, zip ties with cut tails, Kapton tape, heat-shrink labels,
hot-glue strain relief.

Component dimensions follow the standard packages (JEDEC / manufacturer drawings).
"""
import bpy, bmesh, math, random
from mathutils import Vector, Matrix

G = {}
rng = random.Random(11)
MOTOR_SLOTS_A = [(-0.010, y) for y in (-0.027, -0.009, 0.009, 0.027)] + [(0.010, y) for y in (-0.018, 0.0, 0.018)]
MOTOR_SLOTS_B = [(-0.010, y) for y in (-0.027, -0.009, 0.009, 0.027)] + [(0.010, y) for y in (-0.012, 0.012)]
BANK_A_FRONT, BANK_B_FRONT = -0.068, -0.138
L16, R16 = 0.058, 0.008
L22, R22 = 0.070, 0.011
WRIST_MOTORS = [(-0.212, 0.020, -0.010), (-0.212, -0.020, -0.010)]
CHANNEL = (0.0, 0.0230)                        # (y, z) of the harness channel along the top
CARD_X = (-0.292, -0.304, -0.316)


# ------------------------------------------------------------------ materials
def M(key):
    mats = G["_mats"]
    if key in mats:
        return mats[key]
    MAT = G["MAT"]
    m = bpy.data.materials.new(key)
    spec = {
        "pcb": lambda: MAT.build(m, (0.015, 0.09, 0.05), (0.25, 0.4), asset="Plastic006", scale=150, normal=0.15, coat=0.5),
        "pcb_black": lambda: MAT.build(m, (0.012, 0.012, 0.014), (0.3, 0.45), asset="Plastic006", scale=150, normal=0.15, coat=0.5),
        "ic": lambda: MAT.build(m, (0.018, 0.018, 0.02), (0.45, 0.6), asset="Plastic006", scale=300, normal=0.3),
        "tin": lambda: MAT.build(m, (0.78, 0.78, 0.76), (0.25, 0.4), metal=1.0, asset="Metal009", scale=300, normal=0.1),
        "gold": lambda: MAT.build(m, (0.95, 0.72, 0.36), (0.15, 0.25), metal=1.0),
        "copper": lambda: MAT.build(m, (0.85, 0.42, 0.22), (0.2, 0.35), metal=1.0, asset="Metal051A", scale=200, normal=0.4),
        "mlcc": lambda: MAT.build(m, (0.45, 0.33, 0.20), (0.5, 0.6)),
        "res_top": lambda: MAT.build(m, (0.02, 0.02, 0.02), (0.5, 0.6)),
        "beige": lambda: MAT.build(m, (0.86, 0.80, 0.66), (0.4, 0.55), asset="Plastic006", scale=200, normal=0.2),
        "white_nylon": lambda: MAT.build(m, (0.9, 0.9, 0.88), (0.45, 0.6), asset="Plastic006", scale=200, normal=0.2),
        "can_alu": lambda: MAT.build(m, (0.78, 0.79, 0.8), (0.25, 0.35), metal=1.0, asset="Metal051A", scale=300, normal=0.3, aniso=0.5),
        "cap_sleeve": lambda: MAT.build(m, (0.02, 0.03, 0.12), (0.3, 0.4), coat=0.6),
        "motor_can": lambda: MAT.build(m, (0.55, 0.56, 0.58), (0.18, 0.3), metal=1.0, asset="Metal009", scale=150, normal=0.2, aniso=0.6),
        "gearhead": lambda: MAT.build(m, (0.75, 0.76, 0.78), (0.22, 0.36), metal=1.0, asset="Metal051A", scale=180, normal=0.3, aniso=0.4),
        "label": lambda: MAT.build(m, (0.92, 0.92, 0.9), (0.35, 0.45), coat=0.3),
        "label_dark": lambda: MAT.build(m, (0.03, 0.035, 0.05), (0.3, 0.4), coat=0.5),
        "label_orange": lambda: MAT.build(m, (0.9, 0.38, 0.06), (0.35, 0.45), coat=0.3),
        "enc_black": lambda: MAT.build(m, (0.02, 0.02, 0.022), (0.4, 0.55), asset="Plastic006", scale=200, normal=0.2),
        "dyneema": lambda: MAT.build(m, (0.95, 0.78, 0.30), (0.45, 0.6), asset="Fabric004", scale=900, normal=0.6, sheen=0.4),
        "belt": lambda: MAT.build(m, (0.02, 0.02, 0.022), (0.7, 0.85), asset="Rubber004", scale=400, normal=0.4),
        "braid": lambda: MAT.build(m, (0.035, 0.035, 0.04), (0.35, 0.55), asset="Fabric004", scale=500, normal=1.0, sheen=0.3),
        "zip": lambda: MAT.build(m, (0.02, 0.02, 0.022), (0.35, 0.5), asset="Plastic010", scale=200, normal=0.2),
        "glue": lambda: MAT.build(m, (0.9, 0.88, 0.8), (0.08, 0.15), subsurface=0.3),
        "ribbon": lambda: MAT.build(m, (0.52, 0.53, 0.56), (0.45, 0.6), asset="Plastic006", scale=200, normal=0.15),
        "alu_bracket": lambda: MAT.build(m, (0.62, 0.63, 0.66), (0.3, 0.45), metal=1.0, asset="Metal009", scale=120, normal=0.3, aniso=0.5),
        "fr4_edge": lambda: MAT.build(m, (0.55, 0.5, 0.3), (0.5, 0.6)),
        "led": lambda: MAT.build(m, (0.95, 0.95, 0.9), (0.1, 0.2), subsurface=0.5),
    }
    if key in spec:
        spec[key]()
    elif key.startswith("wire_"):
        col = {"wire_red": (0.55, 0.02, 0.015), "wire_black": (0.012, 0.012, 0.013), "wire_yellow": (0.75, 0.55, 0.02),
               "wire_green": (0.02, 0.3, 0.06), "wire_blue": (0.02, 0.08, 0.45), "wire_white": (0.8, 0.8, 0.78),
               "wire_orange": (0.85, 0.25, 0.02), "wire_grey": (0.3, 0.3, 0.32), "wire_brown": (0.18, 0.07, 0.03),
               "wire_purple": (0.2, 0.04, 0.35)}[key]
        MAT.build(m, col, (0.38, 0.5), asset="Plastic006", scale=250, normal=0.15, sheen=0.2, coat=0.2)
    elif key == "kapton":
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.85, 0.45, 0.05, 1)
        b.inputs["Roughness"].default_value = 0.15
        b.inputs["Transmission"].default_value = 0.6
        b.inputs["Clearcoat"].default_value = 0.6
    else:
        bpy.data.materials.remove(m)
        return G["mat"](key)
    mats[key] = m
    return m


# ------------------------------------------------------------------ mesh helpers
def box_bm(sx, sy, sz, c=(0, 0, 0), bev=0.0):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
    if bev > 0:
        try:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bev, segments=2, profile=0.5, affect="EDGES")
        except TypeError:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bev, segments=2, profile=0.5, vertex_only=False)
    bmesh.ops.translate(bm, verts=bm.verts, vec=Vector(c))
    return bm


def combine(name, parts, smooth=True):
    """Merge (bmesh, material key) parts into one mesh datablock with per-part materials."""
    me = bpy.data.meshes.new(name)
    allb = bmesh.new()
    keys = []
    for bm, key in parts:
        tmp = bpy.data.meshes.new("_tmp")
        bm.to_mesh(tmp)
        bm.free()
        if key not in keys:
            keys.append(key)
        n0 = len(allb.faces)
        allb.from_mesh(tmp)
        allb.faces.ensure_lookup_table()
        for f in allb.faces[n0:]:
            f.material_index = keys.index(key)
        bpy.data.meshes.remove(tmp)
    allb.to_mesh(me)
    allb.free()
    for p in me.polygons:
        p.use_smooth = smooth
    me.use_auto_smooth = True
    me.auto_smooth_angle = math.radians(35)
    for k in keys:
        me.materials.append(M(k))
    return me


def place(name, me, parent, loc, rot=None):
    o = bpy.data.objects.new(name, me)
    G["C_ELEC"].objects.link(o)
    o.parent = parent
    o.location = loc
    if rot is not None:
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = rot
    return o


def lathe_x(profile, seg=48, x0=0.0):
    """Revolve (radius, x) around the local X axis."""
    return G["lathe"]([(r, x) for r, x in profile], axis=Vector((1, 0, 0)), seg=seg, center=Vector((x0, 0, 0)))


# ------------------------------------------------------------------ parts
_cache = {}


def motor_mesh(kind):
    """Coreless motor + planetary gearhead + encoder, axis +X, output face at x=0, capstan in front."""
    if kind in _cache:
        return _cache[kind]
    L, R = (L16, R16) if kind == "m16" else (L22, R22)
    gl, ml = L * 0.42, L * 0.46
    el = L - gl - ml
    parts = []
    # gearhead: stepped body with a front flange and two thread holes
    parts.append((lathe_x([(0.0, -gl), (R * 0.96, -gl), (R * 0.97, -gl + 0.0006), (R * 0.97, -0.004), (R, -0.0035),
                           (R, -0.0008), (R * 0.95, 0.0), (R * 0.32, 0.0), (R * 0.32, 0.0012), (0.0, 0.0012)], seg=64), "gearhead"))
    # motor can with crimp grooves at both ends
    x0, x1 = -gl - ml, -gl
    parts.append((lathe_x([(0.0, x0), (R * 0.97, x0), (R, x0 + 0.0008), (R, x0 + 0.002), (R * 0.985, x0 + 0.0026),
                           (R, x0 + 0.0032), (R, x1 - 0.0032), (R * 0.985, x1 - 0.0026), (R, x1 - 0.002), (R, x1 - 0.0005),
                           (R * 0.97, x1), (0.0, x1)], seg=64), "motor_can"))
    # narrow printed label band (dark, with an orange stripe) - the brushed steel can stays visible
    lm = x0 + ml * 0.38
    parts.append((lathe_x([(R * 1.003, lm), (R * 1.003, lm + ml * 0.30)], seg=64), "label_dark"))
    parts.append((lathe_x([(R * 1.005, lm + ml * 0.03), (R * 1.005, lm + ml * 0.07)], seg=64), "label_orange"))
    # encoder cap (black) at the back
    parts.append((lathe_x([(0.0, -L), (R * 0.86, -L), (R * 0.92, -L + 0.0008), (R * 0.92, x0), (0.0, x0)], seg=48), "enc_black"))
    # output shaft + capstan drum with flanges
    cr = 0.005 if kind == "m16" else 0.006
    parts.append((lathe_x([(0.0, 0.0), (0.0015, 0.0), (0.0015, 0.0016), (cr + 0.0012, 0.0016), (cr + 0.0012, 0.0024),
                           (cr, 0.0026), (cr, 0.0066), (cr + 0.0012, 0.0068), (cr + 0.0012, 0.0076), (0.0, 0.0076)], seg=48), "chrome"))
    # solder tabs on the back of the motor, encoder flex tail
    for s in (1, -1):
        parts.append((box_bm(0.0018, 0.0012, 0.0003, (x0 - 0.0002, s * R * 0.45, R * 0.55)), "tin"))
    parts.append((box_bm(0.0060, 0.0040, 0.0003, (-L - 0.002, 0.0, -R * 0.55)), "copper"))
    me = combine(kind, parts)
    _cache[kind] = me
    return me


def ic_mesh(name, w, l, h, pins_per_side=0, pitch=0.00065, lead=0.0009, sides=2, ep=False):
    """Moulded IC body with gull-wing leads (SOIC/TSSOP/LQFP) or flat QFN lands."""
    key = ("ic", name)
    if key in _cache:
        return _cache[key]
    parts = [(box_bm(w, l, h, (0, 0, h / 2 + 0.0001), bev=min(w, l) * 0.02), "ic")]
    parts.append((box_bm(0.0007, 0.0007, 0.00005, (-w * 0.32, l * 0.32, h + 0.0001)), "tin"))   # pin-1 dimple (light)
    span = (pins_per_side - 1) * pitch
    for side in range(sides):
        for i in range(pins_per_side):
            t = -span / 2 + i * pitch
            if side in (0, 1):
                s = 1 if side == 0 else -1
                c = Vector((s * (w / 2 + lead / 2), t, 0.00012))
                parts.append((box_bm(lead, pitch * 0.45, 0.00015, c), "tin"))
                parts.append((box_bm(0.00035, pitch * 0.45, h * 0.45, c + Vector((-s * lead * 0.32, 0, h * 0.18))), "tin"))
            else:
                s = 1 if side == 2 else -1
                c = Vector((t, s * (l / 2 + lead / 2), 0.00012))
                parts.append((box_bm(pitch * 0.45, lead, 0.00015, c), "tin"))
                parts.append((box_bm(pitch * 0.45, 0.00035, h * 0.45, c + Vector((0, -s * lead * 0.32, h * 0.18))), "tin"))
    me = combine(name, parts)
    _cache[key] = me
    return me


def chip_passive(kind):
    """0402/0603/0805/1206/2512 chip parts. Capacitors: tan ceramic; resistors: black top."""
    if kind in _cache:
        return _cache[kind]
    dims = {"0402": (0.0010, 0.0005, 0.00035), "0603": (0.0016, 0.0008, 0.00045), "0805": (0.0020, 0.00125, 0.0006),
            "1206": (0.0032, 0.0016, 0.0007), "2512": (0.0064, 0.0032, 0.0006)}
    name, isres = kind[:4], kind.endswith("R")
    l, w, h = dims[name]
    term = l * 0.2
    parts = [(box_bm(l - 2 * term, w, h, (0, 0, h / 2 + 0.00005)), "res_top" if isres else "mlcc")]
    for s in (1, -1):
        parts.append((box_bm(term, w * 1.01, h * 1.01, (s * (l / 2 - term / 2), 0, h / 2 + 0.00005), bev=h * 0.08), "tin"))
    _cache[kind] = combine(kind, parts)
    return _cache[kind]


def elcap_mesh(d=0.0063, h=0.0058, smd=True):
    key = ("elcap", d, h)
    if key in _cache:
        return _cache[key]
    lathe = G["lathe"]
    r = d / 2
    prof = [(0.0, 0.0006), (r, 0.0006), (r, h - 0.0012), (r * 0.94, h - 0.0009), (r, h - 0.0006), (r * 0.96, h), (0.0, h)]
    parts = [(lathe(prof, axis=Vector((0, 0, 1)), seg=48), "can_alu")]
    # dark polarity printing segment approximated by a sleeve band
    parts.append((lathe([(r * 1.004, h * 0.15), (r * 1.004, h * 0.75)], axis=Vector((0, 0, 1)), seg=48), "cap_sleeve"))
    if smd:
        parts.append((box_bm(d * 1.05, d * 1.05, 0.0008, (0, 0, 0.0004), bev=0.0002), "ic"))
        for s in (1, -1):
            parts.append((box_bm(0.0012, 0.0006, 0.0002, (s * (r + 0.0006), 0, 0.0001)), "tin"))
    _cache[key] = combine("elcap", parts)
    return _cache[key]


def jst_mesh(kind, n):
    """JST-PH (2.0 mm) or JST-GH (1.25 mm) shrouded header, vertical, with an inserted plug + crimped wires exit."""
    key = (kind, n)
    if key in _cache:
        return _cache[key]
    pitch = 0.002 if kind == "PH" else 0.00125
    w = pitch * (n + 1)
    hh = 0.006 if kind == "PH" else 0.0042
    d = 0.0045 if kind == "PH" else 0.0035
    parts = [(box_bm(w, d, hh, (0, 0, hh / 2), bev=0.00015), "beige")]
    parts.append((box_bm(w * 0.88, d * 0.7, hh * 0.9, (0, 0, hh * 0.55 + 0.0008)), "white_nylon"))   # mating plug
    for i in range(n):
        x = -pitch * (n - 1) / 2 + i * pitch
        parts.append((box_bm(0.00064, 0.00064, 0.0012, (x, -d / 2 - 0.0005, 0.0003)), "tin"))
    _cache[key] = combine(f"jst_{kind}{n}", parts)
    return _cache[key]


def dpak_mesh():
    if "dpak" in _cache:
        return _cache["dpak"]
    parts = [(box_bm(0.0066, 0.0061, 0.0023, (0, 0, 0.00125), bev=0.0002), "ic"),
             (box_bm(0.0054, 0.0012, 0.0005, (0, 0.0037, 0.00025)), "tin")]
    for s in (1, -1):
        parts.append((box_bm(0.0008, 0.0025, 0.0005, (s * 0.00228, -0.0042, 0.0004)), "tin"))
    _cache["dpak"] = combine("dpak", parts)
    return _cache["dpak"]


def inductor_mesh(s=0.006, h=0.003):
    key = ("ind", s, h)
    if key not in _cache:
        _cache[key] = combine("inductor", [(box_bm(s, s, h, (0, 0, h / 2), bev=0.0004), "graphite"),
                                           (box_bm(s * 0.5, s * 1.02, 0.0004, (0, 0, 0.0002)), "tin")])
    return _cache[key]


# ------------------------------------------------------------------ boards
class Board:
    """A PCB with its own frame: local XY is the board plane, +Z the component side."""

    def __init__(self, name, size, origin, R, color="pcb", holes=True):
        self.name, self.size = name, size
        self.R = R
        self.origin = Vector(origin)
        e = bpy.data.objects.new(name, None)
        G["C_ELEC"].objects.link(e)
        e.parent = G["EMPTIES"]["forearm"]
        e.matrix_parent_inverse = Matrix.Identity(4)
        m = R.to_4x4()
        m.translation = self.origin
        e.matrix_basis = m
        self.e = e
        sx, sy = size
        parts = [(box_bm(sx, sy, 0.0016, (0, 0, -0.0008), bev=0.0002), color),
                 (box_bm(sx * 0.999, sy * 0.999, 0.0013, (0, 0, -0.0008)), "fr4_edge")]
        if holes:
            for hx in (1, -1):
                for hy in (1, -1):
                    parts.append((G["lathe"]([(0.0013, 0.0), (0.0022, 0.0), (0.0022, 0.00004), (0.0013, 0.00004)],
                                             axis=Vector((0, 0, 1)), seg=32, center=Vector((hx * (sx / 2 - 0.003), hy * (sy / 2 - 0.003), 0))), "gold"))
                    parts.append((G["lathe"]([(0.0, -0.0017), (0.0013, -0.0017), (0.0013, 0.00002), (0.0, 0.00002)],
                                             axis=Vector((0, 0, 1)), seg=32, center=Vector((hx * (sx / 2 - 0.003), hy * (sy / 2 - 0.003), 0))), "ic"))
        place(name + "_pcb", combine(name + "_pcb", parts), e, (0, 0, 0))

    def add(self, name, me, u, v, rot_deg=0.0):
        o = place(f"{self.name}_{name}", me, self.e, (u, v, 0.0))
        o.rotation_euler = (0, 0, math.radians(rot_deg))
        return o

    def world(self, u, v, w=0.0):
        """Point on the board in forearm coordinates."""
        return self.origin + self.R @ Vector((u, v, w))

    def scatter(self, region, n, kinds=("0402", "0603", "0603R", "0402R", "0805")):
        (u0, u1), (v0, v1) = region
        for i in range(n):
            k = rng.choice(kinds)
            self.add(f"p{i}", chip_passive(k), rng.uniform(u0, u1), rng.uniform(v0, v1), rng.choice((0, 90, 180, 270)))


# ------------------------------------------------------------------ wires
def catmull(points, per=10):
    P = [Vector(p) for p in points]
    P = [P[0] + (P[0] - P[1]) * 0.1] + P + [P[-1] + (P[-1] - P[-2]) * 0.1]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(per):
            t = k / per
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return out


def sag(points, slack=0.12, jitter=0.0008):
    """Insert sagging midpoints between control points (gravity -Z) and a little hand-routing jitter."""
    out = [Vector(points[0])]
    for a, b in zip(points[:-1], points[1:]):
        a, b = Vector(a), Vector(b)
        d = (b - a).length
        mid = (a + b) / 2 + Vector((0, 0, -slack * d)) + Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 0.3))) * jitter
        out += [mid, b]
    return out


def frames(pts):
    T = [(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(len(pts))]
    up = Vector((0, 0, 1)) if abs(T[0].z) < 0.9 else Vector((0, 1, 0))
    N = [T[0].cross(up).normalized()]
    for i in range(1, len(pts)):
        n = N[-1] - T[i] * N[-1].dot(T[i])
        N.append(n.normalized() if n.length > 1e-9 else N[-1])
    return T, N


def curve(name, pts, radius, matkey, parent=None, res=3):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = res
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = (p.x, p.y, p.z, 1)
    sp.use_smooth = True
    o = bpy.data.objects.new(name, cu)
    G["C_ELEC"].objects.link(o)
    o.parent = parent or G["EMPTIES"]["forearm"]
    cu.materials.append(M(matkey))
    return o


def wire(name, ctrl, radius, matkey, slack=0.1, jitter=0.0008, per=8):
    pts = catmull(sag(ctrl, slack, jitter), per)
    return curve(name, pts, radius, matkey), pts


def twisted_pair(name, ctrl, r_wire, colors=("wire_red", "wire_black"), lay=0.012, slack=0.1):
    c = catmull(sag(ctrl, slack, 0.0006), 10)
    T, N = frames(c)
    s_acc = 0.0
    a_pts, b_pts = [], []
    for i, p in enumerate(c):
        if i:
            s_acc += (c[i] - c[i - 1]).length
        ang = 2 * math.pi * s_acc / lay
        B = T[i].cross(N[i])
        off = (N[i] * math.cos(ang) + B * math.sin(ang)) * r_wire * 1.02
        a_pts.append(p + off)
        b_pts.append(p - off)
    curve(name + "_a", a_pts, r_wire, colors[0])
    curve(name + "_b", b_pts, r_wire, colors[1])
    return c


def flat_cable(name, ctrl, n, r_wire, colors, slack=0.08):
    c = catmull(sag(ctrl, slack, 0.0005), 10)
    T, N = frames(c)
    for k in range(n):
        off = (k - (n - 1) / 2) * 2.02 * r_wire
        curve(f"{name}_{k}", [p + N[i] * off for i, p in enumerate(c)], r_wire, colors[k % len(colors)])
    return c


def zip_tie(name, center, tangent, r_bundle, normal_hint=Vector((0, 0, 1))):
    t = Vector(tangent).normalized()
    n = (normal_hint - t * normal_hint.dot(t)).normalized()
    lathe = G["lathe"]
    w, th = 0.0025, 0.0006
    prof = [(r_bundle, -w / 2), (r_bundle + th, -w / 2), (r_bundle + th, w / 2), (r_bundle, w / 2)]
    parts = [(lathe(prof, axis=t, seg=40, center=Vector(center)), "zip")]
    head_c = Vector(center) + n * (r_bundle + 0.0016)
    hb = box_bm(0.0034, 0.0034, 0.0028, (0, 0, 0), bev=0.0003)
    q = Vector((0, 0, 1)).rotation_difference(n).to_matrix().to_4x4()
    bmesh.ops.transform(hb, matrix=q, verts=hb.verts)
    bmesh.ops.translate(hb, verts=hb.verts, vec=head_c)
    parts.append((hb, "zip"))
    # cut tail, angled
    side = t.cross(n).normalized()
    tb = box_bm(0.0007, 0.0024, rng.uniform(0.002, 0.005), (0, 0, 0))
    q2 = Vector((0, 0, 1)).rotation_difference((n + side * rng.uniform(-0.6, 0.6)).normalized()).to_matrix().to_4x4()
    bmesh.ops.transform(tb, matrix=q2, verts=tb.verts)
    bmesh.ops.translate(tb, verts=tb.verts, vec=head_c + n * 0.0026)
    parts.append((tb, "zip"))
    place(name, combine(name, parts), G["EMPTIES"]["forearm"], (0, 0, 0))


def sleeve(name, center, tangent, r, length, matkey):
    lathe = G["lathe"]
    prof = [(r, -length / 2), (r + 0.00025, -length / 2 + 0.0004), (r + 0.00025, length / 2 - 0.0004), (r, length / 2)]
    place(name, combine(name, [(lathe(prof, axis=Vector(tangent).normalized(), seg=32, center=Vector(center)), matkey)]),
          G["EMPTIES"]["forearm"], (0, 0, 0))


def glue_blob(name, center, size):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, diameter=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2])) * (1 + 0.15 * rng.uniform(-1, 1))
    bmesh.ops.translate(bm, verts=bm.verts, vec=Vector(center))
    place(name, combine(name, [(bm, "glue")]), G["EMPTIES"]["forearm"], (0, 0, 0))


# ------------------------------------------------------------------ build
def build(globs):
    G.update(globs)
    G["C_ELEC"] = globs["coll"]("Electronics", globs["C_HAND"])
    fa = G["EMPTIES"]["forearm"]
    lathe = G["lathe"]

    # ---- chassis: two bulkheads holding the motor banks, floor rails, card cage
    ab = G["forearm_ab"]
    for xb in (BANK_A_FRONT - 0.0045, BANK_B_FRONT - 0.0045, -0.2155):
        a, b = ab(xb)
        st = [(xb - 0.0015, a * 0.92, b * 0.92, 0, G['FN']), (xb + 0.0015, a * 0.92, b * 0.92, 0, G['FN'])]
        o = G["new_obj"](f"bulkhead_{xb:.3f}", G["loft"](st, ring=96), None, fa, c=G["C_ELEC"])
        o.data.materials.append(M("alu_bracket"))
        G["bevel"](o, 0.0003, 2)
    for s in (1, -1):
        place(f"rail_{s}", combine("rail", [(box_bm(0.29, 0.004, 0.003, (0, 0, 0), bev=0.0004), "alu_bracket"),
                                            (box_bm(0.29, 0.0012, 0.008, (0, s * 0.0014, 0.0045)), "alu_bracket")]),
              fa, (-0.19, s * 0.030, -0.027))

    # ---- motors
    finger_acts = ["index_mcp", "index_pd", "middle_mcp", "middle_pd", "ring_mcp", "ring_pd", "little_mcp", "little_pd",
                   "spread", "thumb_rot", "thumb_flex", "thumb_mcp", "thumb_ip"]
    slots = [(BANK_A_FRONT, z, y) for z, y in MOTOR_SLOTS_A] + [(BANK_B_FRONT, z, y) for z, y in MOTOR_SLOTS_B]
    motors = []
    m16 = motor_mesh("m16")
    for name, (xf, z, y) in zip(finger_acts, slots):
        o = place(f"motor_{name}", m16, fa, (xf, y, z))
        o.rotation_euler = (rng.uniform(0, 2 * math.pi), 0, 0)          # labels at random angles, like real assembly
        motors.append((name, Vector((xf, y, z))))
    m22 = motor_mesh("m22")
    for i, (xf, y, z) in enumerate(WRIST_MOTORS):
        o = place(f"motor_wrist_{i}", m22, fa, (xf, y, z))
        o.rotation_euler = (rng.uniform(0, 2 * math.pi), 0, 0)

    # ---- tendon guide block at the wrist end + gold Dyneema cables from each capstan
    place("guide_block", combine("guide", [(box_bm(0.016, 0.056, 0.030, (0, 0, -0.004), bev=0.0008), "alu_bracket")]),
          fa, (-0.042, 0, 0))
    idlers = []
    for i in range(13):
        yy = -0.024 + i * 0.004
        zz = -0.012 if i % 2 == 0 else -0.004
        idlers.append(Vector((-0.050, yy, zz)))
        place(f"idler_{i}", combine("idler", [(lathe([(0.0, -0.0012), (0.0028, -0.0012), (0.0022, 0.0), (0.0028, 0.0012), (0.0, 0.0012)],
                                                     axis=Vector((0, 1, 0)), seg=32, center=Vector((0, 0, 0))), "chrome")]),
              fa, (-0.0505, yy, zz))
    order = sorted(range(13), key=lambda k: motors[k][1].y)
    for rank, k in enumerate(order):
        name, base = motors[k]
        cap = base + Vector((0.0046, 0, 0))
        # a few wraps on the capstan
        hel = [cap + Vector((-0.0018 + 0.0036 * t / 40, 0.0054 * math.cos(2 * math.pi * 3 * t / 40), 0.0054 * math.sin(2 * math.pi * 3 * t / 40)))
               for t in range(41)]
        curve(f"tendon_wrap_{name}", hel, 0.00042, "dyneema")
        start = hel[-1]
        end = idlers[rank]
        if base.x < -0.1:      # bank B: run under bank A
            ctrl = [start, Vector((base.x + 0.02, base.y * 0.8, -0.024)), Vector((-0.085, end.y, -0.025)), end]
        else:
            ctrl = [start, end]
        curve(f"tendon_{name}", catmull(ctrl, 12), 0.0004, "dyneema")

    # ---- wrist drive: belts, ball screws, nuts, push rods
    for i, (xf, y, z) in enumerate(WRIST_MOTORS):
        zt = 0.022
        for zz, rr in ((z, 0.0055), (zt, 0.0075)):
            place(f"wrist_pulley_{i}_{zz:.3f}", combine("tp", [(lathe([(0.0, 0.0), (rr + 0.001, 0.0), (rr + 0.001, 0.0008), (rr, 0.001), (rr, 0.0062),
                                                                       (rr + 0.001, 0.0064), (rr + 0.001, 0.0072), (0.0, 0.0072)], axis=Vector((1, 0, 0)), seg=40), "alu_bracket")]),
                  fa, (xf + 0.0005, y, zz))
        belt = []
        for k in range(48):
            a = 2 * math.pi * k / 48
            c = Vector((0, math.cos(a), math.sin(a)))
            ctr = Vector((xf + 0.004, y, zt if c.z > 0 else z))
            rr = 0.0078 if c.z > 0 else 0.0058
            belt.append(ctr + Vector((0, c.y * rr, c.z * rr)))
        bc = curve(f"belt_{i}", belt + [belt[0]], 0.0006, "belt")
        bc.data.bevel_depth = 0.0
        bc.data.extrude = 0.0028
        bc.data.offset = 0.0
        sp = Vector((xf + 0.008, y, zt))
        place(f"ballscrew_{i}", combine("bs", [(lathe([(0.0, 0.0), (0.002, 0.0), (0.002, 0.118), (0.0, 0.118)], axis=Vector((1, 0, 0)), seg=24), "chrome")]),
              fa, sp)
        nx = -0.12 + 0.01 * i
        place(f"ballnut_{i}", combine("bn", [(lathe([(0.0, -0.009), (0.0042, -0.009), (0.0042, 0.006), (0.0052, 0.006), (0.0052, 0.009), (0.0, 0.009)],
                                                    axis=Vector((1, 0, 0)), seg=40), "steel_black")]), fa, (nx, y, zt))
        a_ = Vector((nx + 0.009, y, zt + 0.001))
        b_ = Vector((-0.036, y * 0.55, 0.012))
        d_ = b_ - a_
        rod = place(f"pushrod_{i}", combine("pr", [(lathe([(0.0, 0.0), (0.0022, 0.0), (0.0022, d_.length), (0.0, d_.length)],
                                                          axis=Vector((1, 0, 0)), seg=24), "graphite")] +
                                              [(lathe([(0.0, -0.003), (0.0034, -0.003), (0.0034, 0.003), (0.0, 0.003)], axis=Vector((0, 1, 0)), seg=24,
                                                      center=Vector((d_.length, 0, 0))), "chrome")]), fa, a_)
        rod.rotation_mode = "QUATERNION"
        rod.rotation_quaternion = Vector((1, 0, 0)).rotation_difference(d_)
        for xx in (xf + 0.012, -0.084):
            place(f"bearing_block_{i}_{xx:.3f}", combine("bb", [(box_bm(0.006, 0.012, 0.012, (0, 0, 0), bev=0.0006), "alu_bracket")]), fa, (xx, y, zt))

    # ---- boards
    Rcard = Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0)))       # board X -> forearm Y, board Y -> Z, component side -> +X
    cards = []
    for ci, xc in enumerate(CARD_X):
        bd = Board(f"driver_card_{ci + 1}", (0.054, 0.042), (xc, 0.0, -0.002), Rcard)
        nch = 6 if ci < 2 else 1
        for k in range(nch):
            u = -0.0225 + k * 0.009
            bd.add(f"drv{k}", ic_mesh("htssop16", 0.0044, 0.005, 0.0011, 8, 0.00065, 0.0009, 2), u, 0.006, 90)
            bd.add(f"shunt{k}", chip_passive("2512R"), u, -0.004, 90)
            bd.add(f"cbulk{k}", elcap_mesh(0.0063, 0.0058), u, -0.013)
            bd.add(f"ph{k}", jst_mesh("PH", 2), u, 0.0175)
            bd.add(f"gh{k}", jst_mesh("GH", 4), u + 0.0002, -0.0185, 180)
        if ci == 2:      # wrist: two discrete H-bridges (4 x DPAK each) + gate drivers
            for j in range(8):
                bd.add(f"fet{j}", dpak_mesh(), -0.012 + (j % 4) * 0.0082, 0.009 - (j // 4) * 0.012)
            for j in range(2):
                bd.add(f"gd{j}", ic_mesh("soic8", 0.0039, 0.0049, 0.0015, 4, 0.00127, 0.001, 2), 0.019, 0.007 - j * 0.012, 90)
                bd.add(f"phw{j}", jst_mesh("PH", 2), 0.006 + j * 0.008, 0.0175)
            bd.add("cw", elcap_mesh(0.008, 0.010), 0.020, -0.014)
        bd.add("pwr_in", jst_mesh("PH", 2), 0.0235, 0.0175)
        bd.scatter(((-0.025, 0.025), (-0.010, 0.012)), 40)
        bd.add("led", chip_passive("0603"), 0.024, -0.010)
        cards.append(bd)
        # card cage guides
    for s in (1, -1):
        place(f"cardcage_{s}", combine("cage", [(box_bm(0.034, 0.004, 0.004, (0, 0, 0), bev=0.0004), "alu_bracket")]),
              fa, (-0.304, 0.0, s * 0.021 - 0.002))

    mcu = Board("mcu_board", (0.044, 0.046), (-0.317, 0.0, -0.0275), Matrix.Identity(3), "pcb_black")
    mcu.add("mcu", ic_mesh("lqfp64", 0.010, 0.010, 0.0014, 16, 0.0005, 0.001, 4), -0.002, 0.002, 45)
    mcu.add("xtal", combine("xtal", [(box_bm(0.0032, 0.0025, 0.0008, (0, 0, 0.0004), bev=0.0002), "can_alu")]), 0.008, 0.010)
    mcu.add("can", ic_mesh("soic8", 0.0039, 0.0049, 0.0015, 4, 0.00127, 0.001, 2), 0.012, -0.010)
    mcu.add("buck", ic_mesh("sot23_6", 0.0016, 0.0029, 0.001, 3, 0.00095, 0.0006, 2), -0.014, -0.012)
    mcu.add("ind", inductor_mesh(0.004, 0.002), -0.009, -0.016)
    mcu.add("swd", combine("swd", [(box_bm(0.0066, 0.0034, 0.0045, (0, 0, 0.00225), bev=0.0002), "ic")] +
                           [(box_bm(0.0004, 0.0004, 0.004, (-0.0025 + 0.00127 * (i % 5), -0.0006 + 0.00127 * (i // 5), 0.0042)), "gold") for i in range(10)]),
            0.016, 0.016)
    for k in range(6):
        mcu.add(f"gh{k}", jst_mesh("GH", 6 if k < 2 else 4), 0.019, -0.017 + k * 0.0065, 90)
    mcu.scatter(((-0.018, 0.012), (-0.018, 0.018)), 46)
    mcu.add("led_r", chip_passive("0603"), -0.018, 0.018)

    pwr = Board("power_board", (0.040, 0.040), (-0.333, 0.0, -0.004), Matrix(((0, 0, -1), (1, 0, 0), (0, -1, 0))))
    for s in (1, -1):
        pwr.add(f"bulk{s}", elcap_mesh(0.010, 0.0105), s * 0.009, -0.004)
    pwr.add("tvs", combine("smb", [(box_bm(0.0043, 0.0036, 0.0022, (0, 0, 0.0011), bev=0.0002), "ic")] +
                           [(box_bm(0.0012, 0.002, 0.0003, (s * 0.0027, 0, 0.00015)), "tin") for s in (1, -1)]), 0.0, 0.012)
    pwr.add("rp_fet", dpak_mesh(), 0.0, -0.016)
    pwr.scatter(((-0.016, 0.016), (0.005, 0.016)), 12)

    # ---- wiring
    # XT30 inlet on the end cap, pigtail to the power board
    xt = combine("xt30", [(box_bm(0.0102, 0.0052, 0.0080, (0, 0, 0), bev=0.0006), "white_nylon")] +
                 [(lathe([(0.0, 0.0), (0.0011, 0.0), (0.0011, 0.004), (0.0, 0.004)], axis=Vector((-1, 0, 0)), seg=16,
                         center=Vector((-0.004, s * 0.0025, 0))), "gold") for s in (1, -1)])
    place("xt30_inlet", xt, fa, (-0.352, 0.0, -0.012))
    for s, col in ((1, "wire_red"), (-1, "wire_black")):
        wire(f"pwr_in_{col}", [Vector((-0.348, s * 0.0025, -0.012)), Vector((-0.343, s * 0.006, -0.020)),
                               Vector((-0.338, s * 0.010, -0.012)), Vector((-0.335, s * 0.008, -0.004))], 0.0009, col, slack=0.25)
    # power distribution: power board -> each card (red/black, loopy)
    for ci, bd in enumerate(cards):
        a = pwr.world(0.016, 0.012, 0.002)
        b = bd.world(0.0235, 0.0175, 0.008)
        twisted_pair(f"pwr_card{ci}", [a, (a + b) / 2 + Vector((0.0, 0.010, 0.020 + 0.004 * ci)), b], 0.00055, lay=0.016, slack=0.2)

    # motor power: card JST-PH -> up into the harness channel -> forward -> down at the motor's back
    tie_x = [-0.285, -0.245, -0.205, -0.165, -0.130, -0.095]
    bundle_r = 0.0036
    ch_y, ch_z = CHANNEL

    def in_bundle(x):
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(0, bundle_r * 0.75)
        return Vector((x, ch_y + r * math.cos(a), ch_z + r * math.sin(a)))

    for k, (name, base) in enumerate(motors):
        ci, ch = (0, k) if k < 6 else ((1, k - 6) if k < 12 else (2, 0))
        bd = cards[ci]
        u = -0.0225 + ch * 0.009
        start = bd.world(u, 0.0175, 0.008)
        back = base + Vector((-L16 - 0.0008, 0, R16 * 0.55))
        ctrl = [start, start + Vector((0.004, 0, 0.012))]
        ctrl += [in_bundle(x) for x in tie_x if x > back.x + 0.012 and x < start.x]
        ctrl += [Vector((back.x - 0.006, base.y * 0.6, ch_z - 0.002)), back + Vector((-0.004, 0, 0.004)), back]
        twisted_pair(f"motor_pwr_{name}", ctrl, 0.00045, lay=0.011, slack=0.08)
        # encoder lead: 4-core rainbow from the encoder tail down and back to the card's GH header
        enc = base + Vector((-L16 - 0.004, 0, -R16 * 0.55))
        gh = bd.world(u, -0.0185, 0.004)
        ec = [enc, enc + Vector((-0.006, 0, -0.006)), Vector(((enc.x + gh.x) / 2, base.y * 0.7 + rng.uniform(-0.004, 0.004), -0.024)), gh + Vector((0.006, 0, -0.004)), gh]
        flat_cable(f"enc_{name}", ec, 4, 0.0003, ["wire_red", "wire_black", "wire_yellow", "wire_green"], slack=0.15)
    for i, (xf, y, z) in enumerate(WRIST_MOTORS):
        bd = cards[2]
        start = bd.world(0.006 + i * 0.008, 0.0175, 0.008)
        back = Vector((xf - L22 - 0.0008, y, z + R22 * 0.55))
        twisted_pair(f"motor_pwr_wrist{i}", [start, start + Vector((0.006, 0, 0.010)), back + Vector((-0.004, 0, 0.008)), back],
                     0.0007, lay=0.016, slack=0.25)

    # MCU <-> cards: grey 10-way ribbon (IDC) from the MCU edge up to each card
    for ci, bd in enumerate(cards):
        a = mcu.world(0.019, -0.017 + ci * 0.0065, 0.003)
        b = bd.world(0.000, -0.0185, 0.006)
        flat_cable(f"ribbon_{ci}", [a, a + Vector((0.004, 0.006 * (ci - 1), 0.004)), b + Vector((0.004, 0, -0.006)), b], 6, 0.00028,
                   ["ribbon"] * 5 + ["wire_red"], slack=0.2)

    # braided sensor bundle: MCU -> harness channel -> wrist (joint encoders, fingertip load cells, IMU)
    a = mcu.world(0.010, 0.020, 0.003)
    bctrl = [a, a + Vector((0.0, 0.004, 0.02)), Vector((-0.290, -0.008, 0.0235))] + \
            [Vector((x, -0.007 + rng.uniform(-0.001, 0.001), 0.0235)) for x in tie_x[1:]] + \
            [Vector((-0.060, -0.006, 0.020)), Vector((-0.040, -0.003, 0.010)), Vector((-0.030, 0.0, 0.004))]
    bp, bpts = wire("sensor_bundle_braid", bctrl, 0.0024, "braid", slack=0.06, jitter=0.0006)
    # heat-shrink at both ends of the braid, white ID marker
    for i, idx in ((0, 3), (1, len(bpts) - 4)):
        t = (bpts[idx + 1] - bpts[idx - 1])
        sleeve(f"braid_shrink_{i}", bpts[idx], t, 0.0026, 0.008, "graphite")
    sleeve("braid_marker", bpts[len(bpts) // 3], bpts[len(bpts) // 3 + 1] - bpts[len(bpts) // 3 - 1], 0.0027, 0.004, "white_nylon")

    # zip ties round the channel bundle (motor pairs + braid) at the tie stations
    for i, x in enumerate(tie_x):
        zip_tie(f"ziptie_{i}", Vector((x, ch_y - 0.0025, ch_z)), Vector((1, 0, 0)), bundle_r + 0.0032,
                normal_hint=Vector((rng.uniform(-0.3, 0.3), 1.0, 0.6)).normalized())
    # Kapton wraps where the harness rubs the bulkhead edges
    for i, x in enumerate((BANK_A_FRONT - 0.0045, BANK_B_FRONT - 0.0045)):
        sleeve(f"kapton_{i}", Vector((x, ch_y - 0.0025, ch_z)), Vector((1, 0, 0)), bundle_r + 0.0034, 0.006, "kapton")
    # hot-glue strain relief on the motor connectors of card 1 and the XT30 tails
    for k in (0, 2, 3):
        glue_blob(f"glue_card1_{k}", cards[0].world(-0.0225 + k * 0.009, 0.0185, 0.007), (0.003, 0.0035, 0.0025))
    glue_blob("glue_xt30", Vector((-0.347, 0.0, -0.012)), (0.003, 0.006, 0.004))
    # heat-shrink ID markers on a few motor leads, like a hand-built prototype
    for k in (1, 4, 9, 11):
        name, base = motors[k]
        p = base + Vector((-L16 - 0.009, 0, R16 * 0.55 + 0.004))
        sleeve(f"marker_{name}", p, Vector((1, 0, 0.3)), 0.0011, 0.0035, "white_nylon")
    print("electronics objects:", len(G["C_ELEC"].objects))
