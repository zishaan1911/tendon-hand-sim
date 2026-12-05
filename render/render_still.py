"""Render stills from the saved studio without changing it.

    blender -b render/hand_studio.blend --python render/render_still.py -- OUTDIR CAM[,CAM...] [--pct 50] [--samples 96]
"""
import bpy, sys, os, time
a = sys.argv[sys.argv.index("--") + 1:]
out, cams = os.path.abspath(a[0]), a[1].split(",")
opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
sc = bpy.context.scene
sc.render.resolution_percentage = opt("--pct", 50)
sc.cycles.samples = opt("--samples", 96)
for cam in cams:
    sc.camera = bpy.data.objects[cam]
    sc.render.filepath = os.path.join(out, cam + ".png")
    t = time.time(); bpy.ops.render.render(write_still=True); print(cam, "render s", round(time.time() - t, 1))
