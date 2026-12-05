"""Quick look at an imported mesh from several angles (Blender 2.93, EEVEE).

    blender -b --python render/preview_mesh.py -- <mesh.glb> <out_prefix>
"""
import bpy, sys, math
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.data.objects if o.type == 'MESH']
lo = Vector((1e9,) * 3); hi = Vector((-1e9,) * 3)
for o in meshes:
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c)
        lo = Vector(map(min, lo, w)); hi = Vector(map(max, hi, w))
ctr, size = (lo + hi) / 2, (hi - lo).length

mat = bpy.data.materials.new("clay"); mat.use_nodes = True
b = mat.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.82, 0.82, 0.8, 1); b.inputs["Roughness"].default_value = 0.35
for o in meshes:
    o.data.materials.clear(); o.data.materials.append(mat)
    for p in o.data.polygons: p.use_smooth = True

sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE'
sc.eevee.use_gtao = True; sc.eevee.use_soft_shadows = True
sc.render.resolution_x, sc.render.resolution_y = 900, 600
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.055, 0.06, 1)
for loc, e in (((1, -1, 1.5), 4.0), ((-1.5, 1, 0.5), 1.5), ((0, 0, -2), 0.6)):
    ld = bpy.data.lights.new("l", 'SUN'); ld.energy = e; ld.angle = 0.2
    lo_ = bpy.data.objects.new("l", ld); sc.collection.objects.link(lo_)
    lo_.rotation_euler = (Vector(loc)).to_track_quat('Z', 'Y').to_euler()
cam_d = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", cam_d); sc.collection.objects.link(cam); sc.camera = cam
cam_d.lens = 50
for name, (az, el) in {"front": (0, 10), "side": (90, 10), "top": (0, 85), "3q": (40, 25)}.items():
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e))) * size * 1.25
    cam.location = ctr + d
    cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f"{out}_{name}.png"
    bpy.ops.render.render(write_still=True)
print("bbox", tuple(round(x, 3) for x in (hi - lo)))
