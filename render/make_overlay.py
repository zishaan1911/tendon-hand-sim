"""Per-frame overlay data for the animation: demo step label, bus power, hottest winding, fingertip force.

    python render/make_overlay.py showcase_upright [fps]
Reads output/<demo>/telemetry.npz and the demo keyframes; writes output/<demo>/overlay.json.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.demos import DEMOS

demo = sys.argv[1]; fps = int(sys.argv[2]) if len(sys.argv) > 2 else 30
out = os.path.join("output", demo)
T = np.load(os.path.join(out, "telemetry.npz"))
t = T["t"]; p = T["v_bus"] * T["i_supply"]; hot = T["T_w"].max(1); tip = T["tactile"].max(1)
keys = DEMOS[demo]; t0 = np.cumsum([0] + [k["T"] for k in keys[:-1]])
rows = []
for f in range(int(t[-1] * fps)):
    tf = f / fps
    i = int(np.searchsorted(t, tf).clip(0, len(t) - 1))
    w = slice(max(i - 30, 0), i + 1)                      # 30 ms window: what a 33 Hz readout would show
    lab = ""
    for k, kt in zip(keys, t0):
        if tf >= kt and k["label"]:
            lab = k["label"]
    rows.append({"t": round(tf, 3), "label": lab, "bus_w": round(float(p[w].mean()), 1),
                 "bus_v": round(float(T["v_bus"][w].mean()), 2), "hot_c": round(float(hot[i]), 1),
                 "tip_n": round(float(tip[w].max()), 1)})
json.dump({"fps": fps, "rows": rows}, open(os.path.join(out, "overlay.json"), "w"))
print("frames", len(rows), "peak bus W", max(r["bus_w"] for r in rows))
