"""
Human-like motion for the hand: turns a demo's keyframes into smooth, continuous, slightly
desynchronised actuator trajectories, the way a person moves rather than a machine.

What makes hand motion read as human (and what the plain keyframe player lacked):
  * no dead stops between moves: the trajectory passes THROUGH intermediate keyframes
    (shape-preserving cubic, so it never overshoots a hold or a joint limit)
  * a proximal-to-distal and radial-to-ulnar cascade: the MCP leads the PIP/DIP cable by ~45 ms,
    the index leads and each further finger trails by ~30 ms; the thumb anticipates by ~50 ms
  * bell-shaped speed between holds (smooth start and settle, continuous velocity everywhere)
  * a faint idle drift: a living hand is never perfectly still (sub-degree, 0.15-0.6 Hz)
  * gestures run with a moderate grip-force limit, so fingers that meet each other or the palm
    stop softly on contact instead of being driven into it

Same interface as demos.Player (update(t), duration, keys, t0, label_at), so run.py can use either.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

from hand.actuation import ACT_INDEX
from sim.demos import DEMOS, D

# timing offsets (s): negative = leads
FINGER_LAG = {"thumb": -0.05, "index": 0.0, "middle": 0.03, "ring": 0.06, "little": 0.09}
PD_LAG = 0.045                     # outer joints follow the knuckle
WRIST_LAG = -0.02                  # the wrist sets up slightly before the fingers
GESTURE_FORCE = {"fingers": 25.0, "thumb": 30.0}   # N of contact force (above the spring load) for free-space gestures


def actuator_lag(name):
    if name.startswith("wrist"):
        return WRIST_LAG
    if name == "spread":
        return 0.02
    finger = name.split("_")[0]
    lag = FINGER_LAG.get(finger, 0.0)
    if name.endswith("_pd") or name in ("thumb_mcp", "thumb_ip"):
        lag += PD_LAG
    return lag


class HumanPlayer:
    def __init__(self, sim, demo, seed=3, idle_amp=1.0):
        self.sim = sim
        self.keys = DEMOS[demo] if isinstance(demo, str) else demo
        acts = sim.acts
        n = len(acts)
        groups = {"fingers": [i for i, a in enumerate(acts) if a.kind == "tendon" and not a.name.startswith("thumb")],
                  "thumb": [i for i, a in enumerate(acts) if a.name.startswith("thumb")],
                  "all": list(range(n))}
        hw = sim.fw.f_limit_hw
        t, times, X, FL, R = 0.0, [0.0], [sim.x0.copy()], [], []
        roll = float(np.degrees(sim.d.ctrl[sim.roll_id]))
        R.append(roll)
        import mujoco
        self.gantry_ids = [mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"gantry_{a}") for a in "xyz"]
        g = np.zeros(3)
        G = [g.copy()]
        for k in self.keys:
            t += k["T"]
            times.append(t)
            X.append(sim.joint_targets_to_x({j: v * D for j, v in k["pose"].items()}))
            fl = hw.copy()
            flim = dict(GESTURE_FORCE) if not k["flim"] else k["flim"]
            for name, val in flim.items():
                idx = groups[name] if name in groups else [ACT_INDEX[name]]
                fl[idx] = val
            FL.append(fl)
            roll = roll if k["roll"] is None else k["roll"]
            R.append(roll)
            if k.get("gantry") is not None:
                g = np.asarray(k["gantry"], float)
            G.append(g.copy())
        self.t0 = list(np.array(times[:-1]))
        self.duration = times[-1]
        self.FL = FL
        times = np.array(times)
        X = np.array(X)
        lags = np.array([actuator_lag(a.name) for a in acts])
        self.lags = lags
        # Each actuator: shape-preserving cubic through (time + lag, value). Repeated values make holds;
        # monotone runs pass through intermediate keys without stopping.
        self.splines = [PchipInterpolator(times + lags[i], X[:, i], extrapolate=True) for i in range(n)]
        self.tmin = times[0] + lags
        self.tmax = times[-1] + lags
        self.x_first, self.x_last = X[0], X[-1]
        self.roll_spline = PchipInterpolator(times, np.array(R), extrapolate=True)
        self.gantry_spline = PchipInterpolator(times, np.array(G), axis=0, extrapolate=True)
        self.has_gantry = all(i >= 0 for i in self.gantry_ids) and np.any(np.array(G) != 0)
        # idle drift: three slow sinusoids per actuator, ~0.4 deg at a finger joint
        rng = np.random.default_rng(seed)
        self.drift_f = rng.uniform(0.15, 0.6, (n, 3))
        self.drift_p = rng.uniform(0, 2 * np.pi, (n, 3))
        r_mean = np.array([np.mean([abs(c) for _, c in a.joints]) for a in acts])
        amp = 0.4 * D * r_mean * idle_amp
        amp[[i for i, a in enumerate(acts) if a.name.startswith("wrist")]] *= 0.5
        self.drift_a = amp

    def label_at(self, t):
        lab = ""
        for k, t0 in zip(self.keys, self.t0):
            if t >= t0 and k["label"]:
                lab = k["label"]
        return lab

    def _tables(self):
        """Sample every actuator spline once on a 0.5 ms grid; update() then just looks it up.
        (Evaluating 15 scipy splines per physics step used to cost more than the physics.)"""
        dt = 0.0005
        tg = np.arange(0.0, self.duration + 2 * dt, dt)
        n = len(self.splines)
        X = np.empty((len(tg), n)); V = np.empty((len(tg), n))
        for i, sp in enumerate(self.splines):
            tt = np.clip(tg, self.tmin[i], self.tmax[i])
            X[:, i] = sp(tt)
            V[:, i] = np.where((tg > self.tmin[i]) & (tg < self.tmax[i]), sp(tt, 1), 0.0)
        self._tg_dt, self._X, self._V = dt, X, V

    def _x(self, t):
        if not hasattr(self, "_X"):
            self._tables()
        f = min(max(t, 0.0), self.duration) / self._tg_dt
        k = int(f); w = f - k
        x = self._X[k] * (1 - w) + self._X[k + 1] * w
        v = self._V[k] * (1 - w) + self._V[k + 1] * w
        ph = 2 * np.pi * self.drift_f * t + self.drift_p
        x += self.drift_a * np.sin(ph).sum(1) / 3
        v += self.drift_a * (2 * np.pi * self.drift_f * np.cos(ph)).sum(1) / 3
        return x, v

    def update(self, t):
        i = int(np.searchsorted(self.t0, t, side="right") - 1)
        i = max(0, min(i, len(self.keys) - 1))
        fw = self.sim.fw
        fw.x_ref, fw.v_ref = self._x(t)
        fw.set_force_limit(self.FL[i])
        tc = min(max(t, 0.0), self.duration)
        self.sim.set_roll(float(self.roll_spline(tc)))
        if self.has_gantry:
            self.sim.d.ctrl[self.gantry_ids] = self.gantry_spline(tc)
        return i
