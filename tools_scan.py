"""Dev helper: is the object still held after the palm-down roll?  python tools_scan.py demo x y z"""
import sys, tempfile, numpy as np
from hand import build_mjcf
demo, x, y, z = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
build_mjcf.OUT_DIR = tempfile.mkdtemp()
from sim.cosim import CoSim
from sim.demos import Player
s = CoSim(demo, current_loop_hz=10000, obj_pos=(x, y, z)); p = Player(s, demo)
t_check = p.t0[4] + 0.8                     # well into the palm-down hold
while s.time < t_check: p.update(s.time); s.step()
T = s.tel.arrays(); zz = s.d.xpos[s.obj_body][2]
print(f"{demo} x={x:.3f} y={y:+.3f}: z={zz*1000:5.1f} mm {'HELD' if zz > 0.08 else 'dropped'} | tip force max {np.round(T['tactile'].max(0),1)}")
