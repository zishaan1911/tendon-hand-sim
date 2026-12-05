"""
Motor-control firmware, as it would run on the hand's MCU (one instance controls all 15 channels).

It only sees what real firmware sees: quantised encoder counts, ADC current samples, the bus
voltage ADC and fingertip load cells. It uses the NOMINAL datasheet parameters, not the true
(temperature-dependent, unit-to-unit varied) ones in the plant model.

Loops per channel:
  1 kHz  position loop   x_ref (tendon/rod position, m) -> force command, clamped by the grip
                          force limit -> current reference (with thermal derating)
  20 kHz current loop    PI + back-EMF feed-forward -> PWM duty
"""
import os
import numpy as np

from hand import params as P
from electronics import fastpath


class Firmware:
    def __init__(self, acts, current_loop_hz=20000):
        n = self.n = len(acts)
        g = lambda fn: np.array([fn(a) for a in acts], dtype=float)
        self.k = g(lambda a: a.k)
        self.eta = g(lambda a: a.eta)
        self.Kt = g(lambda a: a.motor.Kt)            # nominal
        self.R = g(lambda a: a.motor.R20 + a.driver.rds_on)
        self.L = g(lambda a: a.motor.L)
        self.i_cont_datasheet = g(lambda a: a.motor.i_cont)
        # The datasheet continuous rating assumes the maker's heat-sinking. Mounted in the forearm
        # (rth_ha) the 16 mm motor would settle ~150 C at its 0.85 A rating, over the 125 C limit.
        # The derating floor is therefore the current whose steady state stays 15 C under t_max,
        # from the same two-node thermal model the firmware runs.
        T_lim = g(lambda a: a.motor.t_max - 15.0)
        R_hot = g(lambda a: a.motor.R20) * (1 + P.COPPER_ALPHA * (T_lim - 20.0))
        rth = g(lambda a: a.motor.rth_wh + a.motor.rth_ha)
        self.i_safe = np.sqrt((T_lim - P.AMBIENT_C) / (R_hot * rth))
        self.i_cont = np.minimum(self.i_cont_datasheet, self.i_safe)
        self.i_peak = g(lambda a: a.motor.i_peak)
        self.t_max = g(lambda a: a.motor.t_max)
        self.rth_wh = g(lambda a: a.motor.rth_wh)
        self.rth_ha = g(lambda a: a.motor.rth_ha)
        self.C_w = g(lambda a: a.motor.tau_w / a.motor.rth_wh)
        self.C_h = g(lambda a: a.motor.tau_h / a.motor.rth_ha)
        m_ref = g(lambda a: a.motor.J_rotor * a.k ** 2)  # reflected mass at the output (kg)

        # Position loop: ~14 Hz bandwidth, damping 0.9 on the reflected mass
        wn = 2 * np.pi * 14.0
        self.kp = m_ref * wn ** 2
        self.kd = 2 * 0.9 * m_ref * wn
        self.ki_pos = self.kp * 2.0                      # slow integral to beat friction
        # Current loop: 1.5 kHz bandwidth at 20 kHz; at lower loop rates the bandwidth must drop
        # to ~1/14 of the sample rate or the discrete PI loop goes unstable.
        self.current_loop_hz = current_loop_hz
        wc = 2 * np.pi * min(1500.0, current_loop_hz / 14.0)
        self.kp_i = self.L * wc
        self.ki_i = self.R * wc

        cpr = P.MOTOR_ENCODER_CPR
        self.m_per_count = 2 * np.pi / cpr / self.k     # output metres per encoder count

        self.x_ref = np.zeros(n)
        self.v_ref = np.zeros(n)
        self.f_limit = np.array([a.max_force(a.motor.i_peak) for a in acts])
        self.f_limit_hw = self.f_limit.copy()
        self.x_offset = np.zeros(n)
        self.x_prev = None
        self.v_est = np.zeros(n)
        self.pos_int = np.zeros(n)
        self.i_ref = np.zeros(n)
        self.i_int = np.zeros(n)
        self.omega_est = np.zeros(n)
        self.F_cmd = np.zeros(n)
        self.T_w_est = np.full(n, P.AMBIENT_C)
        self.T_h_est = np.full(n, P.AMBIENT_C)
        self.derate = np.ones(n)
        self.enabled = True
        self.REFLEX_BOOST = 1.5
        self.reflex_gain = 1.0
        self.reflex_level = 0.0
        self.reflex_count = 0
        # measured in sim/bench.py mc: no change in grasp success, +4 N peak egg load -> off by default
        self.reflex_enabled = os.environ.get("HAND_REFLEX") is not None
        self._reflex_refractory = 0.0
        self._tac_slow = np.zeros(5)
        self.v_bus_meas = P.PSU_VOLTAGE
        self.i_bus_budget = 0.85 * P.PSU_CURRENT_LIMIT - P.LOGIC_CURRENT   # A available to the motors
        self.bus_scale = 1.0
        self.f_fric = g(lambda a: a.k * a.motor.tau_coulomb)   # N at the cable, from the datasheet
        self.spring_est = np.zeros(n)        # cable load the return springs need (N), from joint encoders
        self.use_jit = True

    # -- startup: encoders are incremental, so the firmware zeros them at the rest pose
    def home(self, x_true):
        self.x_offset = np.array(x_true, float)
        self.x_ref = np.array(x_true, float)
        self.x_prev = np.array(x_true, float)

    def force_window(self):
        """Allowed cable-force range. The grip limit is a CONTACT force: the firmware adds its
        estimate of the return-spring load (from the joint encoders) so a gentle limit still
        curls the finger, and the contact force stays near the limit whatever the posture.
        It also adds the datasheet brush + gearhead Coulomb friction (referred to the cable),
        without which a gentle limit could never break the transmission free."""
        hi = np.minimum(self.f_limit * self.reflex_gain + np.maximum(self.spring_est, 0.0) + self.f_fric,
                        self.f_limit_hw)
        lo = -self.f_limit
        return np.ascontiguousarray(hi, float), np.ascontiguousarray(lo, float)

    def slip_reflex(self, tactile, dt):
        """Fingertip slip reflex (1 kHz, on the load-cell readings the MCU already has).

        A loaded fingertip whose force collapses fast (> 35 % within ~40 ms) is the signature of
        an object starting to slide out. Like the human grip reflex (~70 ms), the firmware then
        raises every grip limit by REFLEX_BOOST and lets it decay over ~1.5 s. Only acts while a
        grip limit is in force (below the hardware peak), never during free motion."""
        a = dt / 0.040
        self._tac_slow += a * (tactile - self._tac_slow)
        loaded = self._tac_slow > 3.0
        drop = loaded & (tactile < 0.65 * self._tac_slow)
        # a grip is in force and the hand is not being opened on purpose (release, gesture)
        gripping = np.any(self.f_limit < 0.9 * self.f_limit_hw) and float(np.min(self.v_ref[:13])) > -0.002
        if gripping and np.any(drop) and self._reflex_refractory <= 0:
            self.reflex_level = 1.0
            self.reflex_count += 1
            self._reflex_refractory = 0.3
        self._reflex_refractory -= dt
        self.reflex_level *= np.exp(-dt / 1.5)
        self.reflex_gain = 1.0 + (self.REFLEX_BOOST - 1.0) * self.reflex_level

    def set_force_limit(self, f):
        self.f_limit = np.minimum(np.asarray(f, float), self.f_limit_hw)

    def position_from_counts(self, counts):
        return self.x_offset + counts * self.m_per_count

    def position_tick(self, counts, dt):
        if fastpath.AVAILABLE and self.use_jit:
            # arrays the player may have replaced with new objects must be float64 contiguous
            self.x_ref = np.ascontiguousarray(self.x_ref, float)
            self.v_ref = np.ascontiguousarray(self.v_ref, float)
            f_hi, f_lo = self.force_window()
            fastpath.position_tick(counts, dt, self.x_offset, self.m_per_count, self.x_prev, self.v_est,
                                   self.k, self.x_ref, self.v_ref, self.kp, self.kd, self.ki_pos, self.pos_int,
                                   f_hi, f_lo, self.F_cmd, self.R, self.i_ref, self.T_w_est, self.T_h_est,
                                   self.rth_wh, self.rth_ha, self.C_w, self.C_h, self.t_max, self.i_peak,
                                   self.i_cont, self.derate, self.eta, self.Kt, self.omega_est, self.enabled,
                                   P.COPPER_ALPHA, P.AMBIENT_C)
            self.bus_budget()
            return
        x = self.position_from_counts(counts)
        v_raw = (x - self.x_prev) / dt
        self.x_prev = x
        a = dt / (dt + 1 / (2 * np.pi * 150.0))          # 150 Hz velocity filter
        self.v_est += a * (v_raw - self.v_est)
        self.omega_est = self.k * self.v_est

        e = self.x_ref - x
        F = self.kp * e + self.kd * (self.v_ref - self.v_est) + self.pos_int
        hi, lo = self.force_window()
        sat = (F >= hi) | (F <= lo)
        # integrate only while not saturated (anti-windup), and bleed it when holding a grip
        self.pos_int = np.where(sat, self.pos_int * 0.995, self.pos_int + self.ki_pos * e * dt)
        pl = 0.3 * np.maximum(hi, -lo)
        self.pos_int = np.clip(self.pos_int, -pl, pl)
        F = np.clip(F, lo, hi)
        self.F_cmd = F

        # I^2 t thermal estimate (same two-node model, nominal parameters)
        R_hot = (self.R) * (1 + P.COPPER_ALPHA * (self.T_w_est - 20))
        p = self.i_ref ** 2 * R_hot
        q_wh = (self.T_w_est - self.T_h_est) / self.rth_wh
        q_ha = (self.T_h_est - P.AMBIENT_C) / self.rth_ha
        self.T_w_est += dt * (p - q_wh) / self.C_w
        self.T_h_est += dt * (q_wh - q_ha) / self.C_h
        # derate linearly from peak current at 90 C to continuous current at t_max - 10 C
        frac = np.clip((self.T_w_est - 90.0) / (self.t_max - 10.0 - 90.0), 0, 1)
        i_lim = self.i_peak - frac * (self.i_peak - self.i_cont)
        self.derate = i_lim / self.i_peak

        i = F / (self.eta * self.k * self.Kt)
        self.i_ref = np.clip(i, -i_lim, i_lim) if self.enabled else np.zeros(self.n)
        self.bus_budget()

    def bus_budget(self):
        """Keep the predicted supply current under budget.

        Each channel's bus current is about duty * i = i * (R i + Ke w) / V_bus. When the sum
        would exceed the budget, the channels that are DRAWING power (motoring) are scaled back
        together; channels holding a stalled grip draw little and are barely touched, and
        regenerating channels are left alone."""
        v = max(self.v_bus_meas, 6.0)
        p = self.i_ref * (self.R * self.i_ref + self.Kt * self.omega_est)
        motoring = p > 0
        i_bus = p[motoring].sum() / v
        self.bus_scale = 1.0
        if i_bus > self.i_bus_budget:
            # power scales ~ s^2 for the resistive part and ~ s for back-EMF: solve conservatively
            s = self.i_bus_budget / i_bus
            self.bus_scale = s
            self.i_ref = np.where(motoring, self.i_ref * s, self.i_ref)

    def current_tick(self, i_meas, v_bus_meas, dt):
        e = self.i_ref - i_meas
        v_ff = self.Kt * self.omega_est
        v = self.kp_i * e + self.i_int + v_ff
        v_max = 0.98 * v_bus_meas                         # bootstrap needs ~2 % off-time
        sat = np.abs(v) >= v_max
        self.i_int = np.where(sat & (np.sign(e) == np.sign(v)), self.i_int, self.i_int + self.ki_i * e * dt)
        v = np.clip(v, -v_max, v_max)
        return v / max(v_bus_meas, 1.0)
