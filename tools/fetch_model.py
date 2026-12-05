"""Download a Sketchfab model (glb preferred) into assets/<name>/.

    python tools/fetch_model.py <uid> <name>

Needs SKETCHFAB_API_TOKEN, either as an environment variable or in this project's .env
(git-ignored; never printed). Downloads are untrusted data: they land in their own folder and
only mesh/texture files are used. The CC credit line is appended to assets/CREDITS.md.
"""
import io
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def token():
    tok = os.environ.get("SKETCHFAB_API_TOKEN")
    env = ROOT / ".env"
    if not tok and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("SKETCHFAB_API_TOKEN="):
                tok = line.split("=", 1)[1].strip().strip('"')
    if not tok:
        sys.exit("SKETCHFAB_API_TOKEN not set (environment or ./.env)")
    return tok


def main(uid, name):
    out = ROOT / "assets" / name
    out.mkdir(parents=True, exist_ok=True)
    ua = {"User-Agent": "model-fetch/1.0"}
    info = json.load(urllib.request.urlopen(
        urllib.request.Request(f"https://api.sketchfab.com/v3/models/{uid}", headers=ua), timeout=30))
    dl = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://api.sketchfab.com/v3/models/{uid}/download", headers={**ua, "Authorization": f"Token {token()}"}), timeout=30))
    fmt = "glb" if "glb" in dl else "gltf"
    data = urllib.request.urlopen(dl[fmt]["url"], timeout=300).read()
    if fmt == "glb":
        (out / f"{name}.glb").write_bytes(data)
    else:
        zipfile.ZipFile(io.BytesIO(data)).extractall(out)
    cred = ROOT / "assets" / "CREDITS.md"
    if not cred.exists():
        cred.write_text("# Third-party models\n\n| Used as | Model | Author | License |\n|---|---|---|---|\n", encoding="utf-8")
    if f"| {name} |" not in cred.read_text(encoding="utf-8"):
        with open(cred, "a", encoding="utf-8") as fh:
            fh.write(f"| {name} | [{info['name']}]({info['viewerUrl']}) | "
                     f"[{info['user']['displayName']}]({info['user']['profileUrl']}) | {info['license']['label']} |\n")
    print(f"{fmt}: {len(data) / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
