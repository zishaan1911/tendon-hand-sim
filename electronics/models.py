"""
Electrical, thermal and sensor models for the hand's 15 motor channels, vectorised with numpy.

Signal chain per channel (what a real board does):

  12 V bench PSU -> 1 m cable -> bulk caps (V_bus) -> H-bridge (PWM duty d) -> motor winding
                                                         |
                                 shunt + amplifier + 12-bit ADC -> current loop (20 kHz)

Motor winding (brushed DC, averaged over one PWM period):
    L di/dt = d*V_bus - (R(T) + R_ds,on) i - Ke(T) * omega
    tau     = Kt(T) * i  -  tau_coulomb * tanh(omega/omega_s)  -  b * omega
The electrical time constant (~50 us) is close to the 50 us sub-step, so i is advanced with the
exact solution of the linear ODE over each sub-step (unconditionally stable).

Thermal model, two nodes per motor:
    C_w dT_w/dt = i^2 R(T_w) - (T_w - T_h)/R_wh
    C_h dT_h/dt = (T_w - T_h)/R_wh - (T_h - T_amb)/R_ha
"""
import numpy as np

from hand import params as P


def _arr(acts, getter):
    return np.array([getter(a) for a in acts], dtype=float)


class MotorBank:
    def __init__(self, acts, rng):
        self.n = len(acts)
        m = lambda g: _arr(acts, lambda a: g(a.motor))
        dr = lambda g: _arr(acts, lambda a: g(a.driver))
        self.R20 = m(lambda x: x.R20)
        self.L = m(lambda x: x.L)
        self.Kt20 = m(lambda x: x.Kt)
        self.tau_c = m(lambda x: x.tau_coulomb)
        self.b = m(lambda x: x.b_visc)
        self.i_cont = m(lambda x: x.i_cont)
        self.i_peak = m(lambda x: x.i_peak)
        self.t_max = m(lambda x: x.t_max)
        self.rth_wh = m(lambda x: x.rth_wh)
        self.rth_ha = m(lambda x: x.rth_ha)
        self.C_w = m(lambda x: x.tau_w / x.rth_wh)
        self.C_h = m(lambda x: x.tau_h / x.rth_ha)
        self.rds = dr(lambda x: x.rds_on)
        self.pwm_steps = dr(lambda x: x.pwm_steps)
        self.i_fs = dr(lambda x: x.i_sense_range)
        self.adc_lsb = 2 * self.i_fs / (2 ** dr(lambda x: x.adc_bits))
        self.i_noise = dr(lambda x: x.i_noise)
        self.quiescent = dr(lambda x: x.quiescent)
        # unit-to-unit spread like a real batch: +/-3 % resistance, +/-2 % torque constant
        self.R20 = self.R20 * (1 + 0.03 * rng.uniform(-1, 1, self.n))
        self.Kt20 = self.Kt20 * (1 + 0.02 * rng.uniform(-1, 1, self.n))
        self.rng = rng

        self.i = np.zeros(self.n)
        self.T_w = np.full(self.n, P.AMBIENT_C)
        self.T_h = np.full(self.n, P.AMBIENT_C)
        self.duty = np.zeros(self.n)
        # accumulators over one physics step
        self._i_sum = np.zeros(self.n)
        self._i2_sum = np.zeros(self.n)
        self._pin_sum = np.zeros(self.n)
        self._k = 0

    def R(self):
        return self.R20 * (1 + P.COPPER_ALPHA * (self.T_w - 20.0))

    def Kt(self):
        return self.Kt20 * (1 + P.MAGNET_ALPHA * (self.T_h - 20.0))

    def set_duty(self, duty):
        q = np.round(np.clip(duty, -1, 1) * self.pwm_steps) / self.pwm_steps   # timer resolution
        self.duty = q

    def substep(self, v_bus, omega, dt):
        """Advance winding currents by dt with the H-bridge applying duty*v_bus. Returns bus current."""
        R_tot = self.R() + self.rds
        Ke = self.Kt()
        v = self.duty * v_bus
        i_ss = (v - Ke * omega) / R_tot
        a = np.exp(-dt * R_tot / self.L)
        i_new = i_ss + (self.i - i_ss) * a
        i_avg = i_ss + (self.i - i_ss) * (1 - a) * self.L / (R_tot * dt)
        self.i = i_new
        self._i_sum += i_avg
        self._i2_sum += i_avg * i_avg
        self._pin_sum += v * i_avg
        self._k += 1
        # Synchronous-rectified H-bridge: bus sees duty * winding current (can go negative = regen)
        return float(np.sum(self.duty * i_avg) + np.sum(self.quiescent))

    def sense_current(self):
        """Shunt amplifier + 12-bit ADC sample of the winding current."""
        x = self.i + self.rng.normal(0, 1, self.n) * self.i_noise
        x = np.clip(x, -self.i_fs, self.i_fs)
        return np.round(x / self.adc_lsb) * self.adc_lsb

    def end_physics_step(self, omega, dt):
        """Close a physics step: mean torque for MuJoCo, thermal update, bookkeeping."""
        k = max(self._k, 1)
        i_mean = self._i_sum / k
        i2_mean = self._i2_sum / k
        p_in = self._pin_sum / k
        self._i_sum[:] = 0; self._i2_sum[:] = 0; self._pin_sum[:] = 0; self._k = 0

        tau = self.Kt() * i_mean - self.tau_c * np.tanh(omega / 5.0) - self.b * omega
        p_cu = i2_mean * self.R()
        # thermal (explicit Euler is fine: time constants are seconds, dt is 0.5 ms)
        q_wh = (self.T_w - self.T_h) / self.rth_wh
        q_ha = (self.T_h - P.AMBIENT_C) / self.rth_ha
        self.T_w += dt * (p_cu - q_wh) / self.C_w
        self.T_h += dt * (q_wh - q_ha) / self.C_h
        return tau, i_mean, p_in, p_cu


class PowerBus:
    """Bench PSU (CV/CC) -> cable -> bulk capacitors. Logic rail draws a constant current."""

    def __init__(self):
        self.v = P.PSU_VOLTAGE
        self.rs = P.PSU_R_OUT + P.CABLE_R
        self.C = P.BUS_CAPACITANCE
        self.i_supply = 0.0
        self.e_supplied = 0.0      # J

    def substep(self, i_load, dt):
        i_load = i_load + P.LOGIC_CURRENT
        # implicit step of C dV/dt = (Vpsu - V)/Rs - I_load
        g = dt / (self.C * self.rs)
        v_new = (self.v + g * P.PSU_VOLTAGE - dt * i_load / self.C) / (1 + g)
        i_sup = (P.PSU_VOLTAGE - v_new) / self.rs
        if i_sup > P.PSU_CURRENT_LIMIT:          # constant-current mode
            i_sup = P.PSU_CURRENT_LIMIT
            v_new = self.v + dt * (i_sup - i_load) / self.C
        elif i_sup < 0:                          # PSU cannot sink: regen charges the caps
            i_sup = 0.0
            v_new = self.v + dt * (0 - i_load) / self.C
        # TVS diode clamps regenerative over-voltage at 15 V
        v_new = min(v_new, 15.0)
        self.v = v_new
        self.i_supply = i_sup
        self.e_supplied += P.PSU_VOLTAGE * i_sup * dt
        return v_new


class Sensors:
    """Quantisation and noise of the sensors the firmware actually reads."""

    def __init__(self, rng, n_joints, n_tactile):
        self.rng = rng
        self.joint_lsb = 2 * np.pi / 2 ** P.JOINT_ENCODER_BITS
        self.tactile_lsb = P.TACTILE_RANGE / 2 ** P.TACTILE_BITS
        self.tactile_state = np.zeros(n_tactile)
        self.n_joints = n_joints

    def joint_angles(self, q):
        q = q + self.rng.normal(0, P.JOINT_ENCODER_NOISE, q.shape)
        return np.round(q / self.joint_lsb) * self.joint_lsb

    def motor_counts(self, theta_motor):
        return np.floor(theta_motor * P.MOTOR_ENCODER_CPR / (2 * np.pi))

    def tactile(self, f_true, dt):
        a = dt / (P.TACTILE_TAU + dt)
        self.tactile_state += a * (f_true - self.tactile_state)
        x = self.tactile_state + self.rng.normal(0, P.TACTILE_NOISE, f_true.shape)
        x = np.clip(x, 0, P.TACTILE_RANGE)
        return np.round(x / self.tactile_lsb) * self.tactile_lsb
