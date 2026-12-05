"""Image-to-3D from the reference with a hosted model (Hugging Face Space).

    python tools/ai_gen.py hunyuan [seed]
    python tools/ai_gen.py trellis [seed]

Writes assets/ai_gen/<model>_<seed>/ with the returned mesh files. Results are untrusted data.
"""
import shutil, sys, time
from pathlib import Path
from gradio_client import Client, handle_file

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "assets" / "reference" / "reference.png"
model = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1234
out = ROOT / "assets" / "ai_gen" / f"{model}_{seed}"; out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
if model == "hunyuan":
    c = Client("tencent/Hunyuan3D-2", verbose=False)
    res = c.predict(caption=None, image=handle_file(str(REF)), mv_image_front=None, mv_image_back=None,
                    mv_image_left=None, mv_image_right=None, steps=50, guidance_scale=5.5, seed=seed,
                    octree_resolution=384, check_box_rembg=True, num_chunks=8000, randomize_seed=False,
                    api_name="/shape_generation")      # geometry only; materials come from real scans
    files = [res[0]]
    print("mesh stats:", res[2])
else:
    c = Client("trellis-community/TRELLIS", verbose=False)
    c.predict(api_name="/start_session")
    res = c.predict(image=handle_file(str(REF)), multiimages=[], seed=seed, ss_guidance_strength=7.5,
                    ss_sampling_steps=25, slat_guidance_strength=3.0, slat_sampling_steps=25,
                    multiimage_algo="stochastic", mesh_simplify=0.9, texture_size=2048,
                    api_name="/generate_and_extract_glb")
    files = [res[1], res[2]] + ([res[0]["video"]] if isinstance(res[0], dict) else [])
for i, f in enumerate(files):
    if isinstance(f, dict):                      # newer gradio returns {"value": path} / {"path": path}
        f = f.get("value") or f.get("path")
    if f and Path(f).exists():
        dst = out / f"{i}_{Path(f).name}"; shutil.copy(f, dst); print("saved", dst, f"{dst.stat().st_size/1e6:.1f} MB")
print(f"{model} done in {time.time()-t0:.0f}s")
