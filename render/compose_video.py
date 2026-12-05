"""Composite the HUD onto the rendered frames and encode the MP4.

    python render/compose_video.py showcase_upright

Reads output/<demo>/frames/f_####.png (render/animate.py) and output/<demo>/overlay.json
(render/make_overlay.py); writes output/<demo>/<demo>.mp4 (with HUD) and <demo>_clean.mp4 (no HUD), H.264 yuv420p CRF 17.
The HUD shows the demo step and live readings from the electronics co-simulation, plus a
scrolling trace of 12 V bus power.
"""
import json
import os
import subprocess
import sys

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

demo = sys.argv[1]
OUT = os.path.join("output", demo)
ovl = json.load(open(os.path.join(OUT, "overlay.json")))
rows, fps = ovl["rows"], ovl["fps"]
frames = []
for f in sorted(f for f in os.listdir(os.path.join(OUT, "frames")) if f.endswith(".png")):
    if os.path.getsize(os.path.join(OUT, "frames", f)) == 0:     # placeholder of a frame still rendering
        break
    frames.append(f)
W, H = Image.open(os.path.join(OUT, "frames", frames[0])).size
W2, H2 = W - W % 2, H - H % 2


def font(names, size):
    for n in names:
        p = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", n)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


s = H / 1000
F_TITLE = font(["bahnschrift.ttf", "segoeuib.ttf", "arialbd.ttf"], int(30 * s))
F_STEP = font(["bahnschrift.ttf", "segoeuisb.ttf", "arial.ttf"], int(21 * s))
F_READ = font(["consola.ttf", "cour.ttf"], int(15 * s))
F_SMALL = font(["consola.ttf", "cour.ttf"], int(12 * s))
ORANGE, WHITE, GREY = (242, 140, 40), (240, 240, 240), (170, 176, 184)

ff = imageio_ffmpeg.get_ffmpeg_exe()


def encoder(path):
    return subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W2}x{H2}",
                             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


mp4 = os.path.join(OUT, f"{demo}.mp4")                 # with HUD
mp4_clean = os.path.join(OUT, f"{demo}_clean.mp4")     # no HUD
proc, proc_clean = encoder(mp4), encoder(mp4_clean)
pmax = max(r["bus_w"] for r in rows) * 1.1
for k, fn in enumerate(frames):
    im = Image.open(os.path.join(OUT, "frames", fn)).convert("RGB").crop((0, 0, W2, H2))
    proc_clean.stdin.write(im.tobytes())
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    r = rows[min(k, len(rows) - 1)]
    m = int(28 * s)
    # title block
    d.rectangle((m - 10 * s, m - 8 * s, m + 330 * s, m + 78 * s), fill=(0, 0, 0, 120))
    d.text((m, m), "SEVENTH AXIS  SA-H1", font=F_TITLE, fill=WHITE)
    if r["label"]:
        d.text((m, m + 42 * s), r["label"].upper(), font=F_STEP, fill=ORANGE)
    # readout block + bus power trace
    y0 = H2 - m - 112 * s
    d.rectangle((m - 10 * s, y0 - 10 * s, W2 - m + 10 * s, H2 - m + 8 * s), fill=(0, 0, 0, 135))
    d.text((m, y0), f"t {r['t']:5.2f} s", font=F_READ, fill=GREY)
    d.text((m, y0 + 22 * s), f"12 V bus   {r['bus_v']:5.2f} V   {r['bus_w']:5.1f} W", font=F_READ, fill=WHITE)
    d.text((m, y0 + 44 * s), f"hottest motor winding  {r['hot_c']:4.1f} C", font=F_READ, fill=WHITE)
    d.text((m, y0 + 66 * s), f"fingertip load  {r['tip_n']:4.1f} N", font=F_READ, fill=WHITE)
    d.text((m, y0 + 90 * s), "simulated: physics 2 kHz | firmware 1 kHz | current loop 20 kHz | 15 motors",
           font=F_SMALL, fill=GREY)
    gx0, gx1 = W2 * 0.60, W2 - m
    gy0, gy1 = y0 + 2 * s, y0 + 76 * s
    d.line((gx0, gy1, gx1, gy1), fill=(90, 95, 100, 255), width=1)
    d.text((gx0, gy0 - 2 * s), "bus power", font=F_SMALL, fill=GREY)
    span = 3 * fps
    pts = []
    for j in range(max(0, k - span), k + 1):
        x = gx1 - (k - j) / span * (gx1 - gx0)
        y = gy1 - min(rows[min(j, len(rows) - 1)]["bus_w"] / pmax, 1.0) * (gy1 - gy0 - 14 * s)
        pts.append((x, y))
    if len(pts) > 1:
        d.line(pts, fill=ORANGE + (255,), width=max(2, int(2 * s)))
    im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
    proc.stdin.write(im.tobytes())
for p_ in (proc, proc_clean):
    p_.stdin.close()
    p_.wait()
print("wrote", mp4, "and", mp4_clean, f"| {len(frames)} frames, {len(frames) / fps:.1f} s, {W2}x{H2}")
