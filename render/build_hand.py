"""Seventh Axis Hand - hard-surface model + Cycles studio (Blender 2.93 LTS, also 3.x).

    python render/export_rig.py reference
    blender -b --python render/build_hand.py -- [--render CAM OUT.png] [--pct 50] [--samples 96]

Builds every part in the body frames from rig.json (exported from the MuJoCo model), so the same
objects can later be driven by recorded simulation frames: each body is an Empty named like the
MuJoCo body, and its parts are parented to it.

Construction (no primitives left as-is):
  finger link  = two anodised stadium side plates + moulded white dorsal cover (1.4 mm wall,
                 rounded edges) + silicone pad + grooved chrome cable pulley + axle caps with
                 hex-socket screws (boolean-cut)
  palm         = anodised frame, split white dorsal panels, rubber palm pad, knuckle housing
  forearm      = tapered moulded shell in panels with seams, vent slots, screws, brand mark
Materials come from render/materials.py (ambientCG scans, CC0) with a render-time bevel on every edge.
"""
import bpy, bmesh, json, math, os, sys
from mathutils import Vector, Quaternion, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import materials as MAT

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
opt = lambda k, d: type(d)(argv[argv.index(k) + 1]) if k in argv else d
RIG = json.load(open(os.path.join(HERE, "rig.json")))
THEME = opt("--theme", "black")             # black: smoked transparent shells over black hardware; white: lacquered white
SHELL = "shell_smoke" if THEME == "black" else SHELL
OUT_BLEND = os.path.join(HERE, "hand_studio.blend")

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.scale_length = 1.0

# ============================================================== utilities
def coll(name, parent=None):
    c = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if c.name not in (parent or sc.collection).children:
        (parent or sc.collection).children.link(c)
    return c


C_HAND = coll("Hand")
C_STUDIO = coll("Studio")
C_HELP = coll("_helpers")

_mats = {}
RECIPE_COLOR = {"shell_white": (0.87, 0.86, 0.84), "blackAl": (0.03, 0.03, 0.032), "chrome": (0.9, 0.9, 0.9),
                "alu": (0.8, 0.8, 0.82), "rubber": (0.02, 0.02, 0.022), "aluDark": (0.4, 0.4, 0.42),
                "graphite": (0.06, 0.062, 0.068), "steel_black": (0.03, 0.03, 0.03), "print": (0.05, 0.05, 0.055),
                "pad_grey": (0.06, 0.062, 0.066), "accent": (0.9, 0.35, 0.06)}


def mat(key):
    if key in _mats:
        return _mats[key]
    m = bpy.data.materials.new(key)
    c = RECIPE_COLOR.get(key, (0.5, 0.5, 0.5))
    if THEME == "black" and key in ("blackAl", "graphite"):
        # satin black anodise: dark oxide layer, mostly dielectric, fine brushed texture
        MAT.build(m, (0.012, 0.012, 0.014) if key == "blackAl" else (0.02, 0.02, 0.022), (0.32, 0.45), metal=0.35,
                  asset="Metal009", scale=90, normal=0.25)
    elif key in MAT.RECIPES:
        MAT.RECIPES[key](m, c)
    elif key == "steel_black":      # black-oxide alloy steel screws
        MAT.build(m, c, (0.3, 0.45), metal=1.0, asset="Metal009", scale=200, normal=0.2)
    elif key == "pad_grey":         # silicone fingertip pads: soft sheen, fine texture
        MAT.build(m, c, (0.55, 0.75), asset="Rubber004", scale=400, normal=0.35, sheen=0.3, subsurface=0.02)
    elif key == "shell_smoke":
        # smoked clear polycarbonate: clear surfaces, the smoke tint absorbed inside the wall
        # (Beer-Lambert), so thin walls show the internals and oblique edges go dark like real tinted PC
        MAT.build(m, (0.95, 0.95, 0.96), (0.03, 0.06), coat=1.0, coat_rough=0.02)
        nt = m.node_tree
        b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        b.inputs["Transmission"].default_value = 1.0
        b.inputs["IOR"].default_value = 1.58
        b.inputs["Specular"].default_value = 0.4
        b.inputs["Clearcoat"].default_value = 0.35
        va = nt.nodes.new("ShaderNodeVolumeAbsorption")
        va.inputs["Color"].default_value = (0.05, 0.05, 0.056, 1)
        va.inputs["Density"].default_value = 250.0
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        nt.links.new(va.outputs[0], out.inputs["Volume"])
    elif key == "kapton_flex":      # polyimide flex circuit
        MAT.build(m, (0.75, 0.38, 0.05), (0.15, 0.25), coat=0.6)
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        b.inputs["Transmission"].default_value = 0.5
    elif key == "copper":
        MAT.build(m, (0.85, 0.45, 0.25), (0.2, 0.3), metal=1.0)
    elif key == "chip":
        MAT.build(m, (0.02, 0.02, 0.022), (0.45, 0.6))
    elif key == "mlcc_tan":
        MAT.build(m, (0.45, 0.33, 0.20), (0.5, 0.6))
    elif key == "dyneema":
        MAT.build(m, (0.95, 0.78, 0.30), (0.45, 0.6), asset="Fabric004", scale=900, normal=0.6, sheen=0.4)
    elif key == "print":            # pad-printed mark (white on smoke, dark on white)
        MAT.build(m, (0.85, 0.85, 0.85) if THEME == "black" else c, (0.4, 0.5))
    elif key == "pcb_green":
        MAT.build(m, (0.015, 0.09, 0.05), (0.25, 0.4), coat=0.5)
    elif key == "beige_conn":
        MAT.build(m, (0.86, 0.80, 0.66), (0.4, 0.55))
    elif key == "accent":
        MAT.build(m, c, (0.3, 0.4), coat=0.8)
    else:
        MAT.build(m, c, (0.4, 0.5))
    _mats[key] = m
    return m


def new_obj(name, bm, material, parent=None, smooth=True, auto=35, c=None):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
        me.use_auto_smooth = True
        me.auto_smooth_angle = math.radians(auto)
    o = bpy.data.objects.new(name, me)
    (c or C_HAND).objects.link(o)
    if isinstance(material, (list, tuple)):
        for m_ in material:
            me.materials.append(mat(m_))
    elif material:
        me.materials.append(mat(material))
    if parent is not None:
        o.parent = parent
    return o


def bevel(o, w=0.0004, seg=3, angle=40):
    b = o.modifiers.new("bevel", "BEVEL")
    b.width = w; b.segments = seg; b.limit_method = "ANGLE"; b.angle_limit = math.radians(angle)
    b.harden_normals = True
    return b


def solidify(o, t=0.0014, offset=-1.0):
    s = o.modifiers.new("wall", "SOLIDIFY")
    s.thickness = t; s.offset = offset; s.use_even_offset = True; s.use_quality_normals = True
    return s


def bake(o):
    """Apply the modifier stack (used for parts that are instanced many times)."""
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    o.modifiers.clear()
    old = o.data
    o.data = me
    bpy.data.meshes.remove(old)
    return o


def se(t, n):
    c, s = math.cos(t), math.sin(t)
    return math.copysign(abs(c) ** (2.0 / n), c), math.copysign(abs(s) ** (2.0 / n), s)


def loft(stations, ring=72, arc=None, cap=True, axis="x"):
    """Superellipse loft along local X. stations: (x, half_w, half_h, z_centre, exponent[, y_centre]).
    arc=(a0, a1) radians gives an open sheet (for shells); otherwise closed tubes with flat-fan caps."""
    bm = bmesh.new()
    closed = arc is None
    angs = ([2 * math.pi * i / ring for i in range(ring)] if closed
            else [arc[0] + (arc[1] - arc[0]) * i / (ring - 1) for i in range(ring)])
    rings = []
    for st in stations:
        x, w, h, zc, n = st[:5]
        yc = st[5] if len(st) > 5 else 0.0
        r = []
        for a in angs:
            cy, sz = se(a, n)
            r.append(bm.verts.new((x, yc + w * cy, zc + h * sz)))
        rings.append(r)
    m = len(angs)
    for i in range(len(rings) - 1):
        for j in range(m if closed else m - 1):
            j2 = (j + 1) % m
            bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][j2], rings[i][j2]))
    if closed and cap:
        for r, rev in ((rings[0], True), (rings[-1], False)):
            c = bm.verts.new(sum((v.co for v in r), Vector()) / len(r))
            for j in range(m):
                a, b = r[j], r[(j + 1) % m]
                bm.faces.new((c, b, a) if rev else (c, a, b))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def dome(x0, x1, w, h, zc, n, k=8, grow=True, yc=0.0):
    """Stations for a rounded end going from full size at x0 to a point at x1."""
    out = []
    for i in range(k + 1):
        t = i / k
        f = math.sqrt(max(1 - t * t, 0.0)) if grow else math.sqrt(max(1 - (1 - t) ** 2, 0))
        x = x0 + (x1 - x0) * (math.sin(t * math.pi / 2) if grow else t)
        out.append((x, max(w * f, 1e-5), max(h * f, 1e-5), zc, n, yc))
    return out


def lathe(profile, axis=Vector((0, 1, 0)), seg=64, center=Vector()):
    """Revolve (radius, along-axis) points around axis; returns bmesh."""
    bm = bmesh.new()
    ax = axis.normalized()
    ref = Vector((1, 0, 0)) if abs(ax.x) < 0.9 else Vector((0, 0, 1))
    u = ax.cross(ref).normalized(); v = ax.cross(u)
    rings = []
    for r, h in profile:
        ring = []
        for i in range(seg):
            a = 2 * math.pi * i / seg
            ring.append(bm.verts.new(center + ax * h + (u * math.cos(a) + v * math.sin(a)) * max(r, 1e-6)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        for j in range(seg):
            j2 = (j + 1) % seg
            bm.faces.new((rings[i][j], rings[i][j2], rings[i + 1][j2], rings[i + 1][j]))
    for r, rev in ((rings[0], False), (rings[-1], True)):
        c = bm.verts.new(sum((v_.co for v_ in r), Vector()) / seg)
        for j in range(seg):
            a_, b_ = r[j], r[(j + 1) % seg]
            bm.faces.new((c, b_, a_) if rev else (c, a_, b_))
    bmesh.remove_doubles(bm, verts=bm.verts, dist=1e-7) if hasattr(bmesh, "remove_doubles") else \
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def stadium_plate(L, R0, R1, thick, y, seg=24):
    """Link side plate in the XZ plane: circles of radius R0 at x=0 and R1 at x=L joined by tangents."""
    pts = []
    for i in range(seg + 1):                         # distal arc, top -> bottom through +x
        a = math.pi / 2 - math.pi * i / seg
        pts.append((L + R1 * math.cos(a), R1 * math.sin(a)))
    for i in range(seg + 1):                         # proximal arc, bottom -> top through -x
        a = -math.pi / 2 - math.pi * i / seg
        pts.append((R0 * math.cos(a), R0 * math.sin(a)))
    bm = bmesh.new()
    vs0 = [bm.verts.new((px, y - thick / 2, pz)) for px, pz in pts]
    vs1 = [bm.verts.new((px, y + thick / 2, pz)) for px, pz in pts]
    bm.faces.new(vs0)
    bm.faces.new(list(reversed(vs1)))
    n = len(pts)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((vs0[i], vs1[i], vs1[j], vs0[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


# ---- shared screw: M2 socket head cap screw (ISO 4762: head d 3.8, k 2.0, hex s 1.5)
_screw_mesh = {}


def screw_mesh(d_head=0.0038, k=0.002, s_hex=0.0015):
    key = (round(d_head, 5), round(k, 5))
    if key in _screw_mesh:
        return _screw_mesh[key]
    rh = d_head / 2
    prof = [(0, 0), (rh * 0.98, 0), (rh, k * 0.1), (rh, k * 0.82), (rh * 0.93, k), (0, k)]
    bm = lathe(prof, axis=Vector((0, 0, 1)), seg=48)
    head = new_obj("_screw_head", bm, "steel_black", c=C_HELP)
    # hexagon socket cut with an exact boolean
    hb = bmesh.new()
    bmesh.ops.create_cone(hb, cap_ends=True, segments=6, diameter1=s_hex / math.sqrt(3) * 2 / 2 * 2 / 2 * 2,
                          diameter2=s_hex / math.sqrt(3) * 2 / 2 * 2 / 2 * 2, depth=k * 1.4)
    bmesh.ops.translate(hb, verts=hb.verts, vec=(0, 0, k))
    hexo = new_obj("_hex", hb, None, smooth=False, c=C_HELP)
    bo = head.modifiers.new("socket", "BOOLEAN"); bo.operation = "DIFFERENCE"; bo.object = hexo
    if hasattr(bo, "solver"):
        bo.solver = "EXACT"
    bevel(head, 0.00012, 2, 50)
    bake(head)
    bpy.data.objects.remove(hexo)
    _screw_mesh[key] = head.data
    bpy.data.objects.remove(head)
    return _screw_mesh[key]


def screw(name, parent, loc, normal, size=0.0038):
    o = bpy.data.objects.new(name, screw_mesh(size, size * 0.52, size * 0.4))
    C_HAND.objects.link(o)
    o.parent = parent
    o.location = loc
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(normal))
    return o


# ============================================================== body empties
EMPTIES = {}


def body_empty(name):
    b = RIG["bodies"][name]
    e = bpy.data.objects.new(name, None)
    e.empty_display_size = 0.01
    e.rotation_mode = "QUATERNION"
    e.location = b["pos"]
    e.rotation_quaternion = Quaternion(b["quat"])
    C_HAND.objects.link(e)
    EMPTIES[name] = e
    return e


for nm in RIG["bodies"]:
    if nm not in ("object", "pedestal"):
        body_empty(nm)


# ============================================================== finger links
def pulley(name, parent, R, width, x=0.0):
    """Cable pulley with two V-grooves (flexor + extensor runs), axis local Y."""
    g = 0.0007
    w2 = width / 2
    prof = [(0.0012, -w2), (R - 0.0004, -w2), (R, -w2 + 0.0004), (R, -w2 * 0.55 - g), (R - 0.0009, -w2 * 0.55),
            (R, -w2 * 0.55 + g), (R, -g * 0.6), (R - 0.0005, 0), (R, g * 0.6), (R, w2 * 0.55 - g),
            (R - 0.0009, w2 * 0.55), (R, w2 * 0.55 + g), (R, w2 - 0.0004), (R - 0.0004, w2), (0.0012, w2)]
    o = new_obj(name, lathe(prof, seg=72, center=Vector((x, 0, 0))), "chrome", parent)
    return o


def axle_cap(name, parent, r, y_side, x=0.0):
    """Anodised axle cap on the outside of a side plate, chamfered, with an M2 screw in it."""
    s = 1 if y_side > 0 else -1
    t = 0.0012
    prof = [(0.0, 0), (r * 0.96, 0), (r, t * 0.25), (r, t * 0.6), (r * 0.9, t), (0.0, t)]
    bm = lathe(prof, axis=Vector((0, s, 0)), seg=64, center=Vector((x, y_side, 0)))
    o = new_obj(name, bm, "blackAl", parent)
    bevel(o, 0.00015, 2)
    # counterbored screw: head sits flush with the cap face, nothing proud of the finger envelope
    sz_ = min(0.0030, r * 0.75)
    screw(name + "_screw", parent, Vector((x, y_side + s * (t - sz_ * 0.52 + 0.0002), 0)), (0, s, 0), size=sz_)
    # thin chrome ring like the reference's polished joint rims
    rp = [(r * 0.62, 0), (r * 0.72, 0), (r * 0.72, 0.0005), (r * 0.62, 0.0005)]
    ring = new_obj(name + "_ring", lathe(rp, axis=Vector((0, s, 0)), seg=64, center=Vector((x, y_side + s * t, 0))),
                   "chrome", parent)
    return o


def finger_link(body, spec, thumb=False):
    p = EMPTIES[body]
    L, r, pr, tip = spec["length"], spec["radius"], spec["pulley"], spec["tip"]
    n = 3.2
    plate_y = r * 0.62                  # caps + plates stay inside the collision radius
    # --- side plates (anodised aluminium), clevis around the joint at x=0 and the next at x=L
    for s in (1, -1):
        R0, R1 = r * 0.66, (r * 0.58 if not tip else r * 0.55)
        bm = stadium_plate(L if not tip else L * 0.55, R0, R1, 0.0014, s * plate_y)
        o = new_obj(f"{body}_plate{'L' if s > 0 else 'R'}", bm, "blackAl", p)
        bevel(o, 0.00025, 2)
        axle_cap(f"{body}_cap{'L' if s > 0 else 'R'}", p, r * 0.52, s * (plate_y + 0.0007))
    # --- cable pulley at the proximal joint, between the plates
    pulley(f"{body}_pulley", p, pr + 0.0018, plate_y * 2 - 0.0016)
    # --- inner spine (dark, mostly hidden), gives depth between plates
    sp = [(L * 0.15, r * 0.62, r * 0.42, -r * 0.18, 3.5), (L * 0.85 if not tip else L * 0.6, r * 0.58, r * 0.40, -r * 0.2, 3.5)]
    o = new_obj(f"{body}_spine", loft(sp, ring=48), "graphite", p)
    bevel(o, 0.0003, 2)
    # --- moulded dorsal cover (white), open underneath, 1.4 mm wall
    x0, x1 = L * 0.20, (L * 0.84 if not tip else L * 0.70)
    st = []
    k = 10
    for i in range(k + 1):
        t = i / k
        x = x0 + (x1 - x0) * t
        bulge = 1.0 + 0.035 * math.sin(math.pi * t)
        taper = 1.0 - 0.10 * t
        st.append((x, r * 0.965 * bulge * taper, r * 0.96 * bulge * taper, 0.0, n))
    o = new_obj(f"{body}_cover", loft(st, ring=96, arc=(math.radians(-28), math.radians(208))), SHELL, p)
    solidify(o, 0.0014)
    bevel(o, 0.00045, 3, 30)
    # end lips of the cover (rolled edge) are handled by the bevel; a thin dark gasket under it:
    g = [(x0 + 0.0008, r * 0.86, r * 0.80, -0.0004, n), (x1 - 0.0008, r * 0.80, r * 0.74, -0.0004, n)]
    gk = new_obj(f"{body}_gasket", loft(g, ring=64, arc=(math.radians(-24), math.radians(204))), "graphite", p)
    solidify(gk, 0.0006)
    # --- palmar pad (silicone)
    pad = [(L * 0.22, r * 0.55, r * 0.30, -r * 0.72, 2.6), (L * 0.50, r * 0.62, r * 0.36, -r * 0.76, 2.6),
           (L * 0.78 if not tip else L * 0.55, r * 0.55, r * 0.30, -r * 0.72, 2.6)]
    po = new_obj(f"{body}_pad", loft(pad, ring=48), "pad_grey", p)
    bevel(po, 0.0006, 3, 25)
    if tip:
        # fingertip: white nail cap + silicone tip pad, domed
        st = [(L * 0.62, r * 0.98, r * 0.92, r * 0.02, n), (L * 0.80, r * 0.94, r * 0.88, r * 0.0, n)]
        st += dome(L * 0.80, L + r * 0.35, r * 0.94, r * 0.88, 0.0, n, k=10)[1:]
        o = new_obj(f"{body}_nail", loft(st, ring=96, arc=(math.radians(-15), math.radians(195))), SHELL, p)
        solidify(o, 0.0014)
        bevel(o, 0.0004, 3, 30)
        tp = [(L * 0.50, r * 0.70, r * 0.55, -r * 0.35, 2.4), (L * 0.80, r * 0.78, r * 0.62, -r * 0.33, 2.4)]
        tp += dome(L * 0.80, L + r * 0.28, r * 0.78, r * 0.62, -r * 0.33, 2.4, k=10)[1:]
        o = new_obj(f"{body}_tip", loft(tp, ring=64), "pad_grey", p)
        # a tiny screw on the nail, like the reference
        screw(f"{body}_nail_screw", p, Vector((L * 0.66, 0, r * 0.98)), (0, 0, 1), size=0.0024)
    else:
        # two cover screws on top
        for xx in (x0 + 0.003, x1 - 0.003):
            screw(f"{body}_cover_screw_{xx:.3f}", p, Vector((xx, 0, r * 1.0 + 0.0002)), (0, 0, 1), size=0.0022)


def _box(sx, sy, sz, c):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * sx + c[0], v.co.y * sy + c[1], v.co.z * sz + c[2]))
    return bm


def _cable(name, parent, pts, r, key):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = r; cu.bevel_resolution = 2
    sp = cu.splines.new("POLY"); sp.points.add(len(pts) - 1)
    for i, q in enumerate(pts):
        sp.points[i].co = (q[0], q[1], q[2], 1)
    sp.use_smooth = True
    o = bpy.data.objects.new(name, cu); C_HAND.objects.link(o); o.parent = parent
    cu.materials.append(mat(key))
    return o


def link_internals(body, spec):
    """What you see through a smoked cover: flexor + extensor Dyneema runs, a Kapton flex circuit
    carrying the joint-encoder and fingertip-sensor lines, and the joint's magnetic encoder IC."""
    p = EMPTIES[body]
    L, r, tip = spec["length"], spec["radius"], spec["tip"]
    xe = L if not tip else L * 0.72
    for s in (1, -1):                                   # extensor (top) and flexor (bottom) runs
        z = s * r * 0.46
        _cable(f"{body}_tendon_{'ext' if s > 0 else 'flx'}", p, [(0.0, 0.0012 * s, z), (xe * 0.5, 0.0012 * s, z * 1.03), (xe, 0.0012 * s, z)],
               0.00038, "dyneema")
    # flex circuit just under the cover: amber polyimide with copper traces
    fx0, fx1 = L * 0.16, (L * 0.86 if not tip else L * 0.66)
    zf = r * 0.70
    o = new_obj(f"{body}_flex", _box(fx1 - fx0, r * 0.95, 0.00012, ((fx0 + fx1) / 2, 0, zf)), "kapton_flex", p, smooth=False)
    for k in range(4):
        yy = (k - 1.5) * r * 0.2
        new_obj(f"{body}_trace{k}", _box(fx1 - fx0 - 0.002, r * 0.06, 0.00004, ((fx0 + fx1) / 2, yy, zf + 0.0001)), "copper", p, smooth=False)
    # magnetic angle-encoder IC at the proximal joint + its decoupling cap
    new_obj(f"{body}_enc_ic", _box(0.003, 0.003, 0.0008, (fx0 + 0.0022, 0, zf + 0.0005)), "chip", p, smooth=False)
    new_obj(f"{body}_enc_cap", _box(0.001, 0.0005, 0.0005, (fx0 + 0.0048, r * 0.25, zf + 0.0003)), "mlcc_tan", p, smooth=False)
    if tip:   # fingertip load cell under the nail
        new_obj(f"{body}_loadcell", _box(0.006, r * 0.9, 0.0012, (L * 0.80, 0, -r * 0.05)), "alu", p, smooth=False)
        new_obj(f"{body}_gauge", _box(0.003, r * 0.5, 0.00008, (L * 0.80, 0, r * 0.01)), "kapton_flex", p, smooth=False)


for body, spec in RIG["links"].items():
    finger_link(body, spec, thumb=body.startswith("thumb"))
    link_internals(body, spec)


# knuckle yokes for the abduction joints (index/ring/little base bodies) and middle MCP housing
for fname, fs in RIG["fingers"].items():
    b = f"{fname}_base"
    par = EMPTIES.get(b) or EMPTIES["palm"]
    loc = Vector((0, 0, 0)) if b in EMPTIES else Vector(fs["mcp_pos"])
    r = fs["radius"]
    prof = [(0.0, -r * 0.95), (r * 0.70, -r * 0.95), (r * 0.78, -r * 0.8), (r * 0.78, r * 0.8), (r * 0.70, r * 0.95), (0.0, r * 0.95)]
    o = new_obj(f"{fname}_knuckle", lathe(prof, axis=Vector((0, 1, 0)), seg=64, center=loc), "graphite", par)
    bevel(o, 0.0003, 2)


# ============================================================== palm
def palm():
    """Domed dorsal shell with metacarpal ridges toward the knuckles and a thenar bulge on the thumb
    side, split into two moulded panels; a dark palmar plate closes the underside."""
    p = EMPTIES["palm"]
    L = RIG["palm"]["length"]; W = RIG["palm"]["half_width"]; H = RIG["palm"]["half_thick"]
    ridges = [fs["mcp_pos"][1] for fs in RIG["fingers"].values()]

    def ring_pts(x, w, h, zc, a0, a1, m, n=2.05):
        pts = []
        kx = min(max((x - 0.055) / (L - 0.055), 0.0), 1.0)          # ridges grow toward the knuckles
        th = min(max((0.060 - x) / 0.050, 0.0), 1.0)                # thenar bulge near the wrist, thumb side
        for i in range(m):
            a = a0 + (a1 - a0) * i / (m - 1)
            cy, sz = se(a, n)
            y = w * cy
            if cy > 0:
                y *= 1.0 + 0.16 * th * max(cy, 0) ** 2
            z = zc + h * sz
            if sz > 0:
                bump = sum(math.exp(-((y - ry) / 0.0068) ** 2) for ry in ridges)
                z += sz * (0.0034 * kx * bump - 0.0008 * kx)
                z += sz * 0.0035 * th * max(cy, 0)
            pts.append((x, y, z))
        return pts

    def sheet(name, xs, wfn, hfn, a0, a1, material, zc=0.0005, t=0.0016, m=160):
        bm = bmesh.new()
        rows = [[bm.verts.new(v) for v in ring_pts(x, wfn(x), hfn(x), zc, a0, a1, m)] for x in xs]
        for i in range(len(rows) - 1):
            for j in range(m - 1):
                bm.faces.new((rows[i][j], rows[i + 1][j], rows[i + 1][j + 1], rows[i][j + 1]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        o = new_obj(name, bm, material, p)
        solidify(o, t)
        bevel(o, 0.0005, 3, 30)
        return o

    wfn = lambda x: W * (0.80 + 0.22 * min(x / 0.05, 1.0)) * (1 - 0.04 * max((x - 0.08) / 0.03, 0))
    # dorsal arch: rises from the wrist, peaks over the metacarpals, drops toward the knuckles
    hfn = lambda x: H * (1.05 + 0.42 * math.sin(math.pi * min(max(x / L, 0.0), 1.0)) ** 1.3)
    lin = lambda a, b, k: [a + (b - a) * i / k for i in range(k + 1)]
    # anodised frame (structural core), visible only at the seams
    st = [(0.006, W * 0.62, H * 0.70, -0.001, 4), (0.030, W * 0.86, H * 0.78, -0.001, 4),
          (L - 0.012, W * 0.92, H * 0.78, -0.001, 4), (L - 0.004, W * 0.88, H * 0.70, -0.001, 4)]
    o = new_obj("palm_frame", loft(st, ring=96), "blackAl", p)
    bevel(o, 0.0006, 3)
    sheet("palm_shell_rear", lin(0.004, 0.050, 18), wfn, hfn, math.radians(-14), math.radians(194), SHELL)
    sheet("palm_shell_front", lin(0.0508, L - 0.005, 22), wfn, hfn, math.radians(-14), math.radians(194), SHELL)
    # palmar plate closes the underside (dark, moulded)
    sheet("palm_plate", lin(0.006, L - 0.006, 24), lambda x: wfn(x) * 0.985, lambda x: H * 1.0,
          math.radians(196), math.radians(344), "graphite", zc=0.0, t=0.0018)
    for x in (0.014, 0.042):
        for s in (1, -1):
            zz = hfn(x) + 0.0012 + (0.0035 * max((0.06 - x) / 0.05, 0) if s > 0 else 0)
            screw(f"palm_screw_{x}_{s}", p, Vector((x, s * W * 0.5, zz)), (0, 0.0, 1), 0.0026)
    win = [(0.020, 0.010, 0.0008, hfn(0.027) + 0.0014, 3, -0.004), (0.034, 0.010, 0.0008, hfn(0.027) + 0.0014, 3, -0.004)]
    new_obj("palm_window", loft(win, ring=48), "glassBlk", p)
    # silicone palm pad on the palmar plate
    pp = [(0.018, W * 0.70, H * 0.30, -H * 0.98, 3.0), (0.060, W * 0.84, H * 0.36, -H * 1.04, 3.0),
          (L - 0.012, W * 0.80, H * 0.32, -H * 0.98, 3.0)]
    o = new_obj("palm_pad", loft(pp, ring=96), "pad_grey", p)
    bevel(o, 0.0008, 3, 25)
    # knuckle housing across the MCP line
    xk = L - 0.004
    prof = [(0.0, -W * 0.98), (0.0105, -W * 0.98), (0.0118, -W * 0.94), (0.0118, W * 0.94), (0.0105, W * 0.98), (0.0, W * 0.98)]
    o = new_obj("palm_knuckle_bar", lathe(prof, axis=Vector((0, 1, 0)), seg=64, center=Vector((xk - 0.006, 0, 0.002))), "graphite", p)
    bevel(o, 0.0004, 2)
    pulley("palm_wrist_pulley", p, 0.016, 0.050)
    # palm internals seen through the smoked shell
    new_obj("palm_sensor_pcb", _box(0.046, 0.034, 0.0012, (0.060, 0.0, H * 0.98)), "pcb_green", p, smooth=False)
    for i, (cx, cy, sx, sy) in enumerate(((0.052, 0.004, 0.004, 0.004), (0.068, -0.008, 0.005, 0.005), (0.070, 0.010, 0.003, 0.002),
                                          (0.046, -0.010, 0.0025, 0.0018), (0.076, 0.000, 0.002, 0.0035))):
        new_obj(f"palm_ic_{i}", _box(sx, sy, 0.0009, (cx, cy, H * 0.98 + 0.001)), "chip", p, smooth=False)
    new_obj("palm_gh", _box(0.008, 0.0035, 0.004, (0.040, 0.012, H * 0.98 + 0.0026)), "beige_conn", p, smooth=False)
    for k, fs in enumerate(RIG["fingers"].values()):
        y = fs["mcp_pos"][1]
        for s_, z in ((1, 0.0045), (-1, -0.0045)):
            _cable(f"palm_tendon_{k}_{s_}", p, [(0.0, y * 0.25 + 0.001 * s_, z * 0.6), (L * 0.45, y * 0.7, z), (L - 0.008, y, z * 0.9), (L, y, z * 0.8)],
                   0.0004, "dyneema")
    for k in range(4):
        tb = Vector(RIG["thumb"]["base_pos"])
        _cable(f"palm_tendon_thumb_{k}", p, [(0.0, 0.002 * k, -0.004), (tb.x * 0.5, tb.y * 0.5 + 0.002 * k, -0.006), (tb.x - 0.006, tb.y - 0.004 + 0.002 * k, tb.z)],
               0.0004, "dyneema")
    # thenar cover over the thumb's opposition joint (white, moulded), with a polished ring
    tb = Vector(RIG["thumb"]["base_pos"])
    ax = Vector((-1.0, 0.0, -0.15)).normalized()
    prof = [(0.0, -0.016), (0.0150, -0.016), (0.0172, -0.012), (0.0180, -0.004), (0.0178, 0.006), (0.0165, 0.013), (0.0, 0.013)]
    o = new_obj("palm_thenar_cover", lathe(prof, axis=ax, seg=96, center=tb + ax * 0.004), SHELL, p)
    bevel(o, 0.0005, 3)
    rp = [(0.0158, 0.0), (0.0170, 0.0), (0.0170, 0.0012), (0.0158, 0.0012)]
    new_obj("palm_thenar_ring", lathe(rp, axis=ax, seg=96, center=tb + ax * -0.0125), "chrome", p)


palm()


# ============================================================== thumb base + wrist
def thumb_base():
    p = EMPTIES["thumb_base"]
    ax = Vector((-1.0, 0.0, -0.15)).normalized()
    r = RIG["thumb"]["radius"]
    prof = [(0.0, -0.011), (0.0125, -0.011), (0.0135, -0.009), (0.0135, 0.009), (0.0125, 0.011), (0.0, 0.011)]
    o = new_obj("thumb_rot_housing", lathe(prof, axis=ax, seg=72), "graphite", p)
    bevel(o, 0.0004, 2)
    pr = [(0.0, -0.004), (0.0145, -0.004), (0.0145, 0.004), (0.0, 0.004)]
    new_obj("thumb_rot_bearing", lathe(pr, axis=ax, seg=72, center=ax * -0.012), "chrome", p)
    pc = EMPTIES["thumb_cmc"]
    prof = [(0.0, -r * 1.05), (r * 1.0, -r * 1.05), (r * 1.12, -r * 0.85), (r * 1.12, r * 0.85), (r * 1.0, r * 1.05), (0.0, r * 1.05)]
    o = new_obj("thumb_cmc_yoke", lathe(prof, axis=Vector((0, 1, 0)), seg=64), "blackAl", pc)
    bevel(o, 0.0003, 2)


thumb_base()


def wrist():
    p = EMPTIES["carpal"]
    prof = [(0.0, -0.022), (0.019, -0.022), (0.021, -0.019), (0.021, 0.019), (0.019, 0.022), (0.0, 0.022)]
    o = new_obj("wrist_gimbal", lathe(prof, axis=Vector((0, 0, 1)), seg=96), "graphite", p)
    bevel(o, 0.0005, 3)
    for s in (1, -1):
        rp = [(0.0, 0), (0.0125, 0), (0.0125, 0.003), (0.0, 0.003)]
        new_obj(f"wrist_bearing_{s}", lathe(rp, axis=Vector((0, 0, s)), seg=72, center=Vector((0, 0, s * 0.022))), "chrome", p)
        screw(f"wrist_bearing_screw_{s}", p, Vector((0, 0, s * 0.025)), (0, 0, s), 0.0045)


wrist()


# ============================================================== forearm
WX0, WX1 = -0.262, -0.058                        # service window on the thumb side (+Y)
WA0, WA1 = math.radians(-42), math.radians(68)
FN = 2.3                                          # near-elliptical, not boxy


def forearm_ab(x):
    """Anatomical forearm: a muscle belly in the elbow third that is taller than it is wide, tapering
    smoothly to a flatter wrist. Semi-axes (half-width y, half-height z) at station x."""
    F = RIG["forearm"]
    s = min(max((x - F["x0"]) / (F["x1"] - F["x0"]), 0.0), 1.0)      # 0 elbow .. 1 wrist
    belly = math.exp(-((s - 0.28) / 0.22) ** 2)
    a = 0.049 + (0.043 - 0.049) * s ** 1.1 + 0.004 * belly
    b = 0.043 + (0.032 - 0.043) * s ** 1.2 + 0.005 * belly
    # wrist neck: over the last 45 mm the arm narrows to ~62 x 50 mm, well below palm width
    t = min(max((x - (F["x1"] - 0.045)) / 0.045, 0.0), 1.0)
    k = t * t * (3 - 2 * t)
    return a - (a - 0.031) * k, b - (b - 0.025) * k


def forearm():
    """Moulded forearm: elbow ring, main shell with a service window on the thumb side that shows
    the electronics, rubber edge trim round the window, wrist collar and end plates."""
    p = EMPTIES["forearm"]
    F = RIG["forearm"]
    x0, x1 = F["x0"], F["x1"]
    n = FN
    ab = forearm_ab

    def section(name, xa, xb, arc=None, material=SHELL, k=14, t=0.0022, ring=160):
        st = []
        for i in range(k + 1):
            x = xa + (xb - xa) * i / k
            a, b = ab(x)
            st.append((x, a, b, 0.0, n))
        o = new_obj(name, loft(st, ring=ring, arc=arc, cap=False), material, p)
        solidify(o, t)
        bevel(o, 0.0006, 3, 30)
        return o

    gap = 0.0009
    section("forearm_elbow", x0 + 0.004, WX0 - gap)
    shell = section("forearm_shell", WX0, WX1, arc=(WA1, WA0 + 2 * math.pi))
    section("forearm_front", WX1 + gap, x1 - 0.045 - gap)
    section("forearm_collar", x1 - 0.045, x1 - 0.002, material="graphite")
    # rubber edge trim round the window, following the shell surface
    pts = []
    for i in range(41):
        pts.append((WX0 + (WX1 - WX0) * i / 40, WA1))
    for i in range(1, 21):
        pts.append((WX1, WA1 + (WA0 - WA1) * i / 20))
    for i in range(1, 41):
        pts.append((WX1 + (WX0 - WX1) * i / 40, WA0))
    for i in range(1, 20):
        pts.append((WX0, WA0 + (WA1 - WA0) * i / 20))
    cu = bpy.data.curves.new("trim", "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 0.0014; cu.bevel_resolution = 4
    sp = cu.splines.new("POLY"); sp.points.add(len(pts) - 1); sp.use_cyclic_u = True
    for i, (x, a_) in enumerate(pts):
        a, b = ab(x)
        cy, sz = se(a_, n)
        sp.points[i].co = (x, a * cy * 0.995, b * sz * 0.995, 1)
    tr = bpy.data.objects.new("forearm_window_trim", cu); C_HAND.objects.link(tr); tr.parent = p
    cu.materials.append(mat("rubber"))
    # dark seam strips under the panel gaps
    for xx in (WX0, WX1, x1 - 0.045):
        a, b = ab(xx)
        sp_ = [(xx - 0.002, a * 0.965, b * 0.965, 0, n), (xx + 0.002, a * 0.965, b * 0.965, 0, n)]
        new_obj(f"forearm_seam_{xx:.3f}", loft(sp_, ring=160), "graphite", p)
    # elbow end cap
    a, b = ab(x0)
    st = [(x0 + 0.006, a * 0.99, b * 0.99, 0, n)] + [(x0 + 0.006 - 0.012 * (1 - math.cos(t * math.pi / 2)), a * math.cos(t * math.pi / 2.4) * 0.99,
                                                       b * math.cos(t * math.pi / 2.4) * 0.99, 0, n) for t in [i / 8 for i in range(1, 9)]]
    o = new_obj("forearm_endcap", loft(st, ring=144), "blackAl", p)
    bevel(o, 0.0006, 3)
    # wrist end plate + bearing ring + screws
    a, b = ab(x1)
    st = [(x1 - 0.004, a * 0.995, b * 0.995, 0, n)] + [(x1 - 0.004 + 0.010 * math.sin(t * math.pi / 2), a * (1 - 0.55 * t), b * (1 - 0.45 * t), 0, n)
                                                    for t in [i / 8 for i in range(1, 9)]]
    o = new_obj("forearm_wrist_plate", loft(st, ring=144), "blackAl", p)
    bevel(o, 0.0006, 3)
    rp = [(0.0, 0), (0.0185, 0), (0.0200, 0.0015), (0.0200, 0.0065), (0.0185, 0.008), (0.0, 0.008)]
    new_obj("forearm_wrist_bearing", lathe(rp, axis=Vector((1, 0, 0)), seg=96, center=Vector((x1 + 0.004, 0, 0))), "chrome", p)
    for k in range(6):
        ang = 2 * math.pi * k / 6 + 0.3
        loc = Vector((x1 + 0.0062, a * 0.80 * math.cos(ang), b * 0.80 * math.sin(ang)))
        screw(f"forearm_wrist_screw_{k}", p, loc, (1, 0, 0), 0.0026)
    # vent slots on the far side (exact boolean with an arrayed, rounded slot cutter)
    shell.modifiers.remove(shell.modifiers["bevel"])
    sb = bmesh.new(); bmesh.ops.create_cube(sb, size=1.0)
    for v in sb.verts:
        v.co = Vector((v.co.x * 0.0030, v.co.y * 0.03, v.co.z * 0.016))
    cut = new_obj("_ventcut", sb, None, smooth=False, c=C_HELP)
    a, b = ab(-0.12)
    cut.location = (-0.150, -a, -b * 0.15)
    arr = cut.modifiers.new("arr", "ARRAY"); arr.count = 9; arr.relative_offset_displace = (2.6, 0, 0)
    bv = cut.modifiers.new("round", "BEVEL"); bv.width = 0.0013; bv.segments = 4; bv.limit_method = "NONE"
    bo = shell.modifiers.new("vents", "BOOLEAN"); bo.operation = "DIFFERENCE"; bo.object = cut
    if hasattr(bo, "solver"):
        bo.solver = "EXACT"
    bevel(shell, 0.0006, 3, 30)
    # screws along the window's long edges
    for xx in [WX0 + 0.012 + i * 0.046 for i in range(6)]:
        a, b = ab(xx)
        for ang in (WA1 + 0.16, WA0 - 0.16):
            cy, sz = se(ang, n)
            loc = Vector((xx, a * cy, b * sz))
            nrm = Vector((0, cy / a, sz / b)).normalized()
            screw(f"forearm_screw_{xx:.3f}_{ang:.2f}", p, loc + nrm * 0.0013, nrm, 0.0030)
    # brand mark: pad-printed on the elbow section, on the side the hero camera sees, following the curve
    elbow = next(o for o in C_HAND.objects if o.name == "forearm_elbow")
    ang = math.radians(34)
    cy, sz = se(ang, n)
    for txt, size, dz in (("SEVENTH AXIS", 0.0085, 0.0), ("SA-H1 R  |  15 DOF  |  TENDON DRIVE", 0.0027, -0.0105)):
        cu = bpy.data.curves.new("mark", "FONT")
        cu.body = txt; cu.size = size; cu.extrude = 0.00003; cu.align_x = "CENTER"; cu.align_y = "CENTER"
        cu.space_character = 1.18; cu.resolution_u = 6
        t = bpy.data.objects.new("forearm_logo" if dz == 0 else "forearm_logo_sub", cu); C_HAND.objects.link(t); t.parent = p
        xc = (x0 + 0.004 + WX0) / 2
        a, b = ab(xc)
        nrm = Vector((0, cy / a, sz / b)).normalized()
        X = Vector((1, 0, 0))                  # arm stands upright: wordmark reads bottom-to-top
        Y = nrm.cross(X)
        t.matrix_basis = Matrix((X, Y, nrm)).transposed().to_4x4()
        t.location = Vector((xc, a * cy, b * sz)) + Y * dz + nrm * 0.004
        t.data.materials.append(mat("print"))
        sw = t.modifiers.new("onto_shell", "SHRINKWRAP"); sw.target = elbow
        sw.wrap_method = "NEAREST_SURFACEPOINT"; sw.offset = 0.00025

forearm()

import electronics
electronics.build(dict(globals(), _mats=_mats, MAT=MAT))


# ============================================================== stand + studio
def studio():
    H = RIG["hand_height"]
    SX = RIG["stand_x"]
    # stand: post behind the elbow, coaxial roll-bearing housing bolted to the forearm's end cap
    X0 = RIG["forearm"]["x0"]
    post_mat = "blackAl" if THEME == "black" else "alu"
    pr = [(0.0, 0.0), (0.090, 0.0), (0.093, 0.004), (0.093, 0.013), (0.089, 0.017), (0.0, 0.017)]
    o = new_obj("stand_base", lathe(pr, axis=Vector((0, 0, 1)), seg=128, center=Vector((SX, 0, 0))), "blackAl", c=C_STUDIO)
    bevel(o, 0.0008, 3)
    pr = [(0.0, 0.017), (0.016, 0.017), (0.016, H - 0.030), (0.0, H - 0.030)]
    new_obj("stand_post", lathe(pr, axis=Vector((0, 0, 1)), seg=96, center=Vector((SX, 0, 0))), post_mat, c=C_STUDIO)
    # clamp block on top of the post
    cb = bmesh.new(); bmesh.ops.create_cube(cb, size=1.0)
    for v in cb.verts:
        v.co = Vector((v.co.x * 0.040, v.co.y * 0.044, v.co.z * 0.050)) + Vector((SX, 0, H - 0.008))
    o = new_obj("stand_clamp", cb, "blackAl", c=C_STUDIO, smooth=False)
    bevel(o, 0.002, 3, 60)
    for s_ in (1, -1):
        screw(f"stand_clamp_screw_{s_}", None, Vector((SX + s_ * 0.010, 0.022, H - 0.020)), (0, 1, 0), 0.0055)
        bpy.data.objects[f"stand_clamp_screw_{s_}"].users_collection[0].objects.unlink(bpy.data.objects[f"stand_clamp_screw_{s_}"])
        C_STUDIO.objects.link(bpy.data.objects[f"stand_clamp_screw_{s_}"])
    # roll-bearing housing: from the clamp to the end cap, coaxial with the forearm (roll axis)
    L_h = (X0 - 0.002) - (SX + 0.020)
    pr = [(0.0, 0.0), (0.024, 0.0), (0.026, 0.002), (0.026, L_h * 0.55), (0.030, L_h * 0.55 + 0.003), (0.030, L_h - 0.004),
          (0.034, L_h - 0.003), (0.034, L_h), (0.0, L_h)]
    o = new_obj("stand_roll_housing", lathe(pr, axis=Vector((1, 0, 0)), seg=128, center=Vector((SX + 0.020, 0, H))), "graphite", c=C_STUDIO)
    bevel(o, 0.0006, 3)
    rp = [(0.0, 0.0), (0.0345, 0.0), (0.0345, 0.0025), (0.0, 0.0025)]
    new_obj("stand_roll_ring", lathe(rp, axis=Vector((1, 0, 0)), seg=128, center=Vector((X0 - 0.0045, 0, H))), "chrome", c=C_STUDIO)
    for k in range(8):
        a_ = 2 * math.pi * k / 8 + 0.2
        sc_ = screw(f"stand_flange_screw_{k}", None, Vector((X0 - 0.001, 0.0305 * math.cos(a_), H + 0.0305 * math.sin(a_))), (1, 0, 0), 0.0030)
        sc_.users_collection[0].objects.unlink(sc_); C_STUDIO.objects.link(sc_)

    world = bpy.data.worlds.new("studio"); sc.world = world; world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0022, 0.0023, 0.0027, 1)
    # seamless sweep (cyclorama) so the floor fades into the background
    bm = bmesh.new()
    prof = []
    for i in range(25):
        a = math.pi / 2 * i / 24
        prof.append((-1.2 + 0.0, 0.8 - 0.8 * math.cos(a) * 0 + 0.0, 0))
    verts = []
    for i in range(40):
        t = i / 39
        if t < 0.6:
            y, z = 2.0 - 3.0 * (t / 0.6), 0.0
        else:
            a = (t - 0.6) / 0.4 * math.pi / 2
            y, z = -1.0 - 0.8 * math.sin(a), 0.8 * (1 - math.cos(a))
        verts.append((y, z))
    ring = []
    for xs in (-2.0, 2.0):
        ring.append([bm.verts.new((xs, y, z)) for y, z in verts])
    for j in range(len(verts) - 1):
        bm.faces.new((ring[0][j], ring[1][j], ring[1][j + 1], ring[0][j + 1]))
    sweep = new_obj("sweep", bm, None, c=C_STUDIO, auto=80)
    sweep.rotation_euler = (0, 0, math.radians(180))
    if THEME == "black":     # glossy black studio floor: reflections instead of a bright grey bounce
        sweep.data.materials.append(MAT.build(bpy.data.materials.new("sweep_black"), (0.0025, 0.0025, 0.003), (0.18, 0.3), asset="Plastic006", scale=20, normal=0.05))
    else:
        sweep.data.materials.append(MAT.build(bpy.data.materials.new("sweep_grey"), (0.012, 0.0125, 0.014), (0.45, 0.6), asset="Plastic006", scale=20, normal=0.1))

    def light(name, kind, loc, target, energy, color, **kw):
        d = bpy.data.lights.new(name, kind); d.energy = energy; d.color = color
        for k_, v_ in kw.items():
            setattr(d, k_, v_)
        o = bpy.data.objects.new(name, d); o.location = loc; C_STUDIO.objects.link(o)
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        if hasattr(o, "visible_camera"):
            o.visible_camera = False
        else:
            o.cycles_visibility.camera = False
        if THEME == "black" and name != "Key_softbox":
            # light the form without mirroring in the glossy smoked shells (one controlled highlight only)
            if hasattr(o, "visible_glossy"):
                o.visible_glossy = False
            else:
                o.cycles_visibility.glossy = False
        return o

    tgt = (0.0, 0.0, 0.38)
    light("Key_softbox", "AREA", (-0.60, 0.70, 0.95), tgt, 60 if THEME != "black" else 34, (1.0, 0.96, 0.92), shape="RECTANGLE", size=0.5, size_y=1.0)
    light("Top_strip", "AREA", (0.0, 0.0, 1.25), tgt, 40, (1.0, 1.0, 1.0), shape="RECTANGLE", size=0.9, size_y=0.12)
    light("Rim_cool", "AREA", (-0.60, -0.45, 0.65), tgt, 70, (0.75, 0.85, 1.0), shape="RECTANGLE", size=0.25, size_y=1.4)
    light("Rim_warm", "AREA", (0.65, -0.50, 0.45), tgt, 40, (1.0, 0.70, 0.45), shape="RECTANGLE", size=0.25, size_y=1.1)
    light("Fill_low", "AREA", (-0.35, 0.60, 0.12), tgt, 8, (1.0, 0.97, 0.94), shape="DISK", size=0.8)
    if THEME == "black":
        light("Back_edge", "AREA", (-0.20, -0.75, 0.90), tgt, 110, (0.85, 0.9, 1.0), shape="RECTANGLE", size=0.15, size_y=1.4)
        light("Front_strip", "AREA", (0.50, 0.70, 0.55), tgt, 35, (1.0, 0.95, 0.9), shape="RECTANGLE", size=0.12, size_y=1.0)

studio()


# ============================================================== vertical display mount
# The arm stands upright on its base: the forearm's end cap sits on a vertical roll-bearing housing.
# Every body empty is parented to one Mount empty, so all parts keep their exact rig-relative poses
# (the same body names the simulation recorder writes).
MOUNT_Z = 0.125                      # height of the end-cap face above the floor
X0 = RIG["forearm"]["x0"]
mount = bpy.data.objects.new("Mount", None)
C_HAND.objects.link(mount)
for nm, e in EMPTIES.items():
    if e.parent is None:
        e.parent = mount
        e.matrix_parent_inverse = Matrix.Identity(4)
mount.matrix_world = (Matrix.Translation((0, 0, MOUNT_Z)) @ Matrix.Rotation(math.radians(-90), 4, "Y")
                      @ Matrix.Translation((-(X0 - 0.002), 0, -RIG["hand_height"])))


def vertical_stand():
    post_mat = "blackAl"
    # weighted base: chamfered disc with a rubber foot ring
    pr = [(0.0, 0.0), (0.105, 0.0), (0.108, 0.004), (0.108, 0.016), (0.103, 0.021), (0.0, 0.021)]
    o = new_obj("stand_base", lathe(pr, axis=Vector((0, 0, 1)), seg=160), "blackAl", c=C_STUDIO)
    bevel(o, 0.0008, 3)
    pr = [(0.096, -0.002), (0.104, -0.002), (0.104, 0.0005), (0.096, 0.0005)]
    new_obj("stand_foot", lathe(pr, axis=Vector((0, 0, 1)), seg=160), "rubber", c=C_STUDIO)
    # column + vertical roll-bearing housing up to the end cap, with a polished ring and flange screws
    pr = [(0.0, 0.021), (0.030, 0.021), (0.030, MOUNT_Z - 0.040), (0.026, MOUNT_Z - 0.036), (0.026, MOUNT_Z - 0.012),
          (0.034, MOUNT_Z - 0.009), (0.034, MOUNT_Z - 0.002), (0.0, MOUNT_Z - 0.002)]
    o = new_obj("stand_roll_housing", lathe(pr, axis=Vector((0, 0, 1)), seg=160), "graphite", c=C_STUDIO)
    bevel(o, 0.0006, 3)
    rp = [(0.0, MOUNT_Z - 0.0055), (0.0345, MOUNT_Z - 0.0055), (0.0345, MOUNT_Z - 0.003), (0.0, MOUNT_Z - 0.003)]
    new_obj("stand_roll_ring", lathe(rp, axis=Vector((0, 0, 1)), seg=160), "chrome", c=C_STUDIO)
    for k in range(8):
        a_ = 2 * math.pi * k / 8 + 0.2
        sc_ = screw(f"stand_flange_screw_{k}", None, Vector((0.0305 * math.cos(a_), 0.0305 * math.sin(a_), MOUNT_Z - 0.0090)),
                    (0, 0, -1), 0.0030)
        sc_.users_collection[0].objects.unlink(sc_); C_STUDIO.objects.link(sc_)
    for k in range(4):
        a_ = 2 * math.pi * k / 4 + math.pi / 4
        sc_ = screw(f"stand_base_screw_{k}", None, Vector((0.022 * math.cos(a_), 0.022 * math.sin(a_), 0.021)), (0, 0, 1), 0.0045)
        sc_.users_collection[0].objects.unlink(sc_); C_STUDIO.objects.link(sc_)
    # small engraved plate on the base, facing the camera
    cu = bpy.data.curves.new("base_mark", "FONT")
    cu.body = "SEVENTH AXIS  /  SA-H1"; cu.size = 0.0055; cu.extrude = 0.00003; cu.align_x = "CENTER"; cu.space_character = 1.2
    t = bpy.data.objects.new("base_mark", cu); C_STUDIO.objects.link(t)
    t.location = (0.0, 0.066, 0.0212)
    t.rotation_euler = (0, 0, math.radians(180))
    t.data.materials.append(mat("print"))


for o in list(C_STUDIO.objects):
    if o.name.startswith("stand_"):
        bpy.data.objects.remove(o)
vertical_stand()



# ============================================================== cameras + render
def camera(name, loc, target, lens, fstop):
    d = bpy.data.cameras.new(name); d.lens = lens; d.sensor_width = 36
    d.dof.use_dof = True; d.dof.aperture_fstop = fstop
    t = bpy.data.objects.new(name + "_target", None); t.location = target; C_STUDIO.objects.link(t)
    d.dof.focus_object = t
    o = bpy.data.objects.new(name, d); o.location = loc; C_STUDIO.objects.link(o)
    c = o.constraints.new("TRACK_TO"); c.target = t; c.track_axis = "TRACK_NEGATIVE_Z"; c.up_axis = "UP_Y"
    return o


H = RIG["hand_height"]
camera("Cam_hero", (-0.66, 0.98, 0.50), (0.0, 0.0, 0.375), 54, 8.0)          # thumb side, portrait
camera("Cam_window", (-0.08, 0.32, 0.33), (0.0, 0.0, 0.31), 55, 5.0)            # into the service window
camera("Cam_logo", (-0.10, 0.26, 0.19), (-0.012, 0.03, 0.165), 70, 5.6)
camera("Cam_hand", (-0.26, 0.36, 0.62), (0.0, 0.0, 0.54), 60, 4.5)
camera("Cam_low", (0.45, 0.55, 0.12), (0.0, 0.0, 0.42), 45, 6.3)
sc.camera = bpy.data.objects["Cam_hero"]

sc.render.engine = "CYCLES"
cy = sc.cycles
cy.device = "CPU"; cy.samples = 128; cy.use_adaptive_sampling = True; cy.adaptive_threshold = 0.02
cy.use_denoising = True
try:
    cy.denoiser = "OPENIMAGEDENOISE"
except Exception:
    pass
cy.max_bounces = 16; cy.volume_bounces = 1; cy.diffuse_bounces = 3; cy.glossy_bounces = 6; cy.transmission_bounces = 12; cy.caustics_reflective = False; cy.caustics_refractive = False
cy.blur_glossy = 1.0
sc.render.resolution_x, sc.render.resolution_y = 1350, 1800     # portrait: the arm stands upright
sc.view_settings.view_transform = "Filmic"
for look in ("Medium High Contrast", "Filmic - Medium High Contrast"):
    try:
        sc.view_settings.look = look
        break
    except TypeError:
        pass

for o in C_HELP.objects:
    o.hide_render = True
    o.hide_viewport = True

nobj = len([o for o in C_HAND.objects if o.type in ("MESH", "FONT")])
print("hand parts:", nobj)
bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND, compress=True)
print("saved", OUT_BLEND)

if "--render" in argv:
    import time
    cam, out = argv[argv.index("--render") + 1], argv[argv.index("--render") + 2]
    sc.camera = bpy.data.objects[cam]
    sc.render.resolution_percentage = opt("--pct", 50)
    cy.samples = opt("--samples", 96)
    sc.render.filepath = out
    t0 = time.time(); bpy.ops.render.render(write_still=True); print("render s", round(time.time() - t0, 1))
