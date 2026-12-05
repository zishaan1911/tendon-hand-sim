"""Animate the studio model from a recorded co-simulation and render it with EEVEE (viewport look).

    blender -b render/hand_studio.blend --python render/animate.py -- <demo> [--pct 100] [--frames A-B] [--still F OUT.png]

Reads output/<demo>/blender.json (body poses at 60 Hz from sim/record.py) and overlay.json
(render/make_overlay.py). Every body Empty is keyed in world space at the overlay fps, so the parts
built by build_hand.py move exactly as the simulated hand did. The camera orbits slowly around the
stand, and a small HUD in the corner shows the demo step and live electronics readings.
Writes output/<demo>/<demo>.mp4 (H.264).
"""
import bpy, json, math, os, sys
from mathutils import Vector, Quaternion, Matrix

a = sys.argv[sys.argv.index("--") + 1:]
demo = a[0]
opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output", demo)
rec = json.load(open(os.path.join(OUT, "blender.json")))
ovl = json.load(open(os.path.join(OUT, "overlay.json")))
fps = ovl["fps"]
sc = bpy.context.scene

# ------------------------------------------------------------------ keyframes
names = rec["static"]["bodies"]
frames = rec["frames"]
src_fps = rec["fps"]
nF = len(ovl["rows"])
empties = {}
for i, nm in enumerate(names):
    o = bpy.data.objects.get(nm)
    if o is not None and o.type == "EMPTY":
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
        o.rotation_mode = "QUATERNION"
        empties[i] = o
for f in range(nF):
    k = min(int(round(f * src_fps / fps)), len(frames) - 1)
    fr = frames[k]
    for i, o in empties.items():
        o.location = fr["pos"][i]
        o.rotation_quaternion = Quaternion(fr["quat"][i])
        o.keyframe_insert("location", frame=f + 1)
        o.keyframe_insert("rotation_quaternion", frame=f + 1)
for o in empties.values():
    if o.animation_data and o.animation_data.action:
        for fc in o.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
sc.frame_start, sc.frame_end = 1, nF
sc.render.fps = fps
print("keyed", len(empties), "bodies x", nF, "frames")

# ------------------------------------------------------------------ EEVEE (viewport look)
sc.render.engine = "BLENDER_EEVEE"
ee = sc.eevee
ee.taa_render_samples = opt('--taa', 8)
ee.use_gtao = True; ee.gtao_distance = 0.05
ee.use_ssr = True; ee.use_ssr_refraction = True; ee.ssr_thickness = 0.002
ee.use_soft_shadows = True; ee.shadow_cube_size = "1024"; ee.shadow_cascade_size = "2048"
ee.use_bloom = False
for m in bpy.data.materials:
    if not m.use_nodes:
        continue
    nt = m.node_tree
    vol = [n for n in nt.nodes if n.type == "VOLUME_ABSORPTION"]
    if vol:      # EEVEE fills a volume's whole bounding box: use a tinted refraction instead
        for n in vol:
            nt.nodes.remove(n)
        b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        b.inputs["Base Color"].default_value = (0.30, 0.30, 0.32, 1)
        m.use_screen_refraction = True
        m.refraction_depth = 0.002
        m.blend_method = "OPAQUE"
    for n in nt.nodes:
        if n.type == "BSDF_PRINCIPLED" and n.inputs["Transmission"].default_value > 0 and not vol:
            m.use_screen_refraction = True
for l in bpy.data.objects:
    if l.type == "LIGHT" and l.data.type == "AREA":
        # EEVEE has no per-light glossy visibility: keep the key soft (it pools on the glossy floor), lift the rims
        l.data.energy *= 0.25 if l.name == "Key_softbox" else 1.5
sw = bpy.data.materials.get("sweep_black")
if sw:
    for n in sw.node_tree.nodes:
        if n.type == "MAP_RANGE":
            n.inputs["To Min"].default_value, n.inputs["To Max"].default_value = 0.55, 0.7
w = sc.world.node_tree.nodes["Background"]
w.inputs["Color"].default_value = (0.006, 0.0065, 0.008, 1)

FAST = "--pretty" not in a
if FAST:
    # Fast look: pitch-black void (no floor, backdrop or stand), see-through shells drawn as alpha blend
    # instead of screen-space refraction, hard shadows, small shadow maps. Same lights, same motion.
    w.inputs["Color"].default_value = (0, 0, 0, 1)
    for o in list(bpy.data.objects):
        if o.type in ("MESH", "FONT", "CURVE") and (o.name.startswith("stand_") or o.name in ("sweep", "base_mark")):
            o.hide_render = True
    # integrated GPU: shadow maps dominate (every shadow-casting light re-draws the whole hand 6x per
    # frame), so only the key light casts shadows; the rest just light.
    for l in bpy.data.objects:
        if l.type == "LIGHT":
            l.data.use_shadow = (l.name == "Key_softbox")
    # per-pixel shading dominates on this GPU: drop the box-projected scan textures (three image
    # lookups x three projections per material) and keep the plain colour/metal/roughness values
    for m in bpy.data.materials:
        if not (m.use_nodes and m.node_tree):
            continue
        nt = m.node_tree
        for n in [n for n in nt.nodes if n.type in ("TEX_IMAGE", "MAPPING", "TEX_COORD", "MAP_RANGE", "NORMAL_MAP", "BEVEL", "MIX_RGB")]:
            nt.nodes.remove(n)
    ee.use_gtao = False
    ee.use_ssr = False; ee.use_ssr_refraction = False
    ee.use_soft_shadows = False; ee.shadow_cube_size = "512"; ee.shadow_cascade_size = "1024"
    for m in bpy.data.materials:
        if m.name.startswith("shell_smoke"):
            nt = m.node_tree
            b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
            b.inputs["Transmission"].default_value = 0.0
            b.inputs["Base Color"].default_value = (0.012, 0.012, 0.014, 1)
            b.inputs["Alpha"].default_value = 0.42
            m.blend_method = "BLEND"; m.shadow_method = "NONE"
            m.use_screen_refraction = False; m.show_transparent_back = False
        elif m.use_screen_refraction:
            m.use_screen_refraction = False

if FAST:
    # Draw-call bound on integrated GPUs: merge every visible part into one mesh per moving body
    # (~1000 objects -> ~30). Parts of a body are rigid with it, so the motion is unchanged.
    body_names = set(names)

    def body_of(o):
        p = o.parent
        while p is not None and p.name not in body_names:
            p = p.parent
        return p

    groups = {}
    for o in list(bpy.data.objects):
        if o.type in ("MESH", "CURVE", "FONT") and not o.hide_render and o.visible_get():
            b = body_of(o)
            if b is not None:
                groups.setdefault(b.name, []).append(o)
    n_before = sum(len(v) for v in groups.values())
    for bname, objs in groups.items():
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.convert(target="MESH")
        if len(objs) > 1:
            bpy.ops.object.join()
        bpy.context.view_layer.objects.active.name = f"{bname}_merged"
    print("merged", n_before, "parts into", len(groups), "meshes")


if "--workbench" in a:
    # Workbench (the solid viewport): material colour + studio light + specular + cavity + shadows.
    # Orders of magnitude cheaper than EEVEE on old integrated GPUs.
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.light = "STUDIO"; sh.studio_light = "Default"
    sh.color_type = "MATERIAL"
    sh.show_specular_highlight = True
    sh.show_cavity = True; sh.cavity_type = "BOTH"
    sh.cavity_ridge_factor = 1.0; sh.cavity_valley_factor = 1.0
    sh.curvature_ridge_factor = 0.8; sh.curvature_valley_factor = 0.8
    sh.show_shadows = True; sh.shadow_intensity = 0.45
    sh.show_object_outline = False
    sh.background_type = "VIEWPORT" if hasattr(sh, "background_type") else sh.background_type
    sc.display.render_aa = opt("--aa", "8")
    sc.display.shadow_focus = 0.4
    sc.display.light_direction = (-0.45, 0.55, 0.70)
    try:
        sc.world.color = (0, 0, 0)
    except Exception:
        pass
    for m in bpy.data.materials:
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m.use_nodes and m.node_tree else None
        if b is None:
            continue
        c = list(b.inputs["Base Color"].default_value)
        alpha = 1.0
        if m.name.startswith("shell_smoke"):
            c = [0.02, 0.02, 0.024, 1]; alpha = 0.40
        elif b.inputs["Transmission"].default_value > 0.3:
            alpha = 0.6
        lift = 0.045 if not m.name.startswith("shell_smoke") else 0.0      # keep blacks readable in solid shading
        m.diffuse_color = (max(c[0], lift), max(c[1], lift), max(c[2], lift * 1.1), alpha)
        m.metallic = b.inputs["Metallic"].default_value
        m.roughness = max(0.08, b.inputs["Roughness"].default_value)
        if alpha < 1:
            m.blend_method = "BLEND"
    for l in bpy.data.objects:
        if l.type == "LIGHT":
            l.hide_render = True
    sc.view_settings.exposure = 0.9


# ------------------------------------------------------------------ camera: choreographed moves + HUD
# Shot list in demo time (s): azimuth around the stand (deg, 0 = thumb side +Y, positive toward the palm +X),
# distance from the axis (m), camera height (m), look-at height (m), lens (mm). Bezier-eased between shots.
SHOTS = {
    "showcase_upright": [
        (0.0, -40, 1.25, 0.55, 0.38, 50),    # wide establishing
        (2.2, -25, 0.55, 0.66, 0.56, 50),    # push in: finger roll
        (4.6, -5, 0.42, 0.62, 0.57, 50),     # fist, close
        (6.6, 32, 0.40, 0.63, 0.58, 50),     # swing to the palm side: pinch
        (7.7, 48, 0.46, 0.62, 0.56, 50),
        (9.8, 10, 0.85, 0.50, 0.46, 50),     # pull back: wrist flex / deviation
        (10.6, -28, 0.40, 0.17, 0.20, 40),   # drop low: logo as the forearm starts to turn
        (12.6, -62, 0.42, 0.30, 0.30, 40),   # track along the service window
        (14.2, -45, 0.90, 0.48, 0.40, 50),
        (16.0, -34, 1.25, 0.52, 0.38, 50),   # back to the hero
    ],
}
cam = bpy.data.objects["Cam_hero"]
cam.data.dof.use_dof = False          # viewport look, and keeps the HUD sharp
tgt = cam.constraints[0].target
for t, az, dist, h, tz, lens in SHOTS.get(demo, SHOTS["showcase_upright"]):
    f = 1 + t * fps
    r = math.radians(az)
    cam.location = (dist * math.sin(r), dist * math.cos(r), h)
    cam.keyframe_insert("location", frame=f)
    tgt.location = (0.0, 0.0, tz)
    tgt.keyframe_insert("location", frame=f)
    cam.data.lens = lens
    cam.data.keyframe_insert("lens", frame=f)
for ob in (cam, tgt, cam.data):
    for fc in ob.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"
            kp.handle_left_type = kp.handle_right_type = "AUTO_CLAMPED"
sc.camera = cam


if '--hud3d' in a:
    def hud_text(name, size, loc, emission):
        cu = bpy.data.curves.new(name, "FONT"); cu.size = size; cu.align_x = "LEFT"
        t = bpy.data.objects.new(name, cu); sc.collection.objects.link(t)
        t.parent = cam; t.location = loc
        m = bpy.data.materials.new(name + "_m"); m.use_nodes = True
        nt = m.node_tree; nt.nodes.clear()
        e = nt.nodes.new("ShaderNodeEmission"); e.inputs["Color"].default_value = (*emission, 1); e.inputs["Strength"].default_value = 1.0
        o = nt.nodes.new("ShaderNodeOutputMaterial"); nt.links.new(e.outputs[0], o.inputs[0])
        cu.materials.append(m)
        return t


    d = 0.10
    lens = 50.0
    half_h = d * 18.0 / lens
    half_w = half_h * sc.render.resolution_x / sc.render.resolution_y
    title = hud_text("hud_title", half_h * 0.045, (-half_w * 0.90, half_h * 0.86, -d), (0.95, 0.95, 0.95))
    step = hud_text("hud_step", half_h * 0.034, (-half_w * 0.90, half_h * 0.78, -d), (0.95, 0.55, 0.15))
    read = hud_text("hud_read", half_h * 0.019, (-half_w * 0.90, -half_h * 0.84, -d), (0.78, 0.80, 0.84))


    def hud_panel(name, cx, cy, w, h):
        """Translucent dark plate behind HUD text so it stays legible over bright highlights."""
        me = bpy.data.meshes.new(name)
        me.from_pydata([(-w / 2, -h / 2, 0), (w / 2, -h / 2, 0), (w / 2, h / 2, 0), (-w / 2, h / 2, 0)], [], [(0, 1, 2, 3)])
        o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
        o.parent = cam; o.location = (cx, cy, -d - 0.0005)
        m = bpy.data.materials.new(name + "_m"); m.use_nodes = True; m.blend_method = "BLEND"; m.shadow_method = "NONE"
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0, 0, 0, 1); b.inputs["Alpha"].default_value = 0.55
        b.inputs["Specular"].default_value = 0.0; b.inputs["Roughness"].default_value = 1.0
        me.materials.append(m)


    hud_panel("hud_panel_top", -half_w * 0.52, half_h * 0.83, half_w * 0.86, half_h * 0.17)
    hud_panel("hud_panel_bot", -half_w * 0.30, -half_h * 0.85, half_w * 1.36, half_h * 0.13)
    title.data.body = "SEVENTH AXIS  SA-H1"


    def on_frame(scene, *args):
        i = max(0, min(scene.frame_current - 1, len(ovl["rows"]) - 1))
        r = ovl["rows"][i]
        step.data.body = r["label"].upper() if r["label"] else ""
        read.data.body = (f"t {r['t']:5.2f} s     12 V bus {r['bus_v']:5.2f} V   {r['bus_w']:5.1f} W\n"
                          f"hottest winding {r['hot_c']:4.1f} C     fingertip {r['tip_n']:4.1f} N\n"
                          f"physics 2 kHz  |  firmware 1 kHz  |  current loop 20 kHz  (simulated)")


    bpy.app.handlers.frame_change_pre.append(on_frame)
else:
    def on_frame(scene, *args):
        pass


# ------------------------------------------------------------------ output
sc.render.resolution_percentage = opt("--pct", 100)
if "--frames" in a:
    f0, f1 = map(int, a[a.index("--frames") + 1].split("-"))
    sc.frame_start, sc.frame_end = f0, f1
if "--still" in a:      # --still F[,F...] OUTPREFIX
    fs = [int(x) for x in a[a.index("--still") + 1].split(",")]
    pre = os.path.abspath(a[a.index("--still") + 2])
    import time
    for f in fs:
        sc.frame_set(f); on_frame(sc)
        sc.render.filepath = f"{pre}_{f:04d}.png"
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        print("still", f, "render s", round(time.time() - t0, 1))
else:
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
    sc.render.filepath = os.path.join(OUT, "frames", "f_")
    sc.render.use_overwrite = False          # resumable: frames already on disk are skipped
    sc.render.use_placeholder = True
    bpy.ops.render.render(animation=True)
    print("wrote", sc.render.filepath)
