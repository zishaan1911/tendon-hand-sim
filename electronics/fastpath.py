"""
Numba-compiled inner loop of the co-simulation's electrical model.

Same equations as CoSim._electrical_numpy (current loop PI + H-bridge + winding + bus), written
as scalar loops so numba can compile them. This is what makes the full 20 kHz co-simulation run
faster than real time, which the live webcam teleop needs.

Set HAND_NO_JIT=1 to fall back to the numpy version (slower, bit-for-bit the original code).
"""
import os
import math
import numpy as np

AVAILABLE = False
if not os.environ.get("HAND_NO_JIT"):
    try:
        from numba import njit
        AVAILABLE = True
    except Exception:                      # numba missing or incompatible: numpy fallback
        AVAILABLE = False

if AVAILABLE:
    @njit(cache=True)
    def seed(s):
        np.random.seed(s)

    @njit(cache=True, fastmath=False)
    def electrical(S, sdt, R_tot, L, bemf, i_noise, lsb, steps, i_ref, kp_i, ki_i, v_ff,
                   q_sum, C, rs, Vp, Ilim, i, i_int, vb, i_sum, i2_sum, duty):
        """Advance S current-loop sub-steps. Mutates i, i_int, i_sum, i2_sum, duty in place.

        Returns (v_bus, i_supply, energy_supplied)."""
        n = i.shape[0]
        a = np.empty(n)
        c_avg = np.empty(n)
        inv_R = np.empty(n)
        for k in range(n):
            a[k] = math.exp(-sdt * R_tot[k] / L[k])
            c_avg[k] = (1.0 - a[k]) * L[k] / (R_tot[k] * sdt)
            inv_R[k] = 1.0 / R_tot[k]
        vlsb = 16.5 / 4096.0
        g = sdt / (C * rs)
        e_sup = 0.0
        i_sup = 0.0
        for s in range(S):
            vbm = round(vb / vlsb) * vlsb
            vmax = 0.98 * vbm
            inv_vbm = steps[0] / max(vbm, 1.0)
            i_load = q_sum
            for k in range(n):
                i_meas = round((i[k] + np.random.standard_normal() * i_noise[k]) / lsb[k]) * lsb[k]
                e = i_ref[k] - i_meas
                ii = i_int[k] + ki_i[k] * sdt * e
                if ii > vmax:
                    ii = vmax
                elif ii < -vmax:
                    ii = -vmax
                i_int[k] = ii
                v = kp_i[k] * e + ii + v_ff[k]
                if v > vmax:
                    v = vmax
                elif v < -vmax:
                    v = -vmax
                du = round(v * (steps[k] / max(vbm, 1.0))) / steps[k]
                duty[k] = du
                i_ss = (du * vb - bemf[k]) * inv_R[k]
                d_i = i[k] - i_ss
                i_avg = i_ss + d_i * c_avg[k]
                i[k] = i_ss + d_i * a[k]
                i_sum[k] += i_avg
                i2_sum[k] += i_avg * i_avg
                i_load += du * i_avg
            vn = (vb + g * Vp - sdt * i_load / C) / (1.0 + g)
            i_sup = (Vp - vn) / rs
            if i_sup > Ilim:
                i_sup = Ilim
                vn = vb + sdt * (Ilim - i_load) / C
            elif i_sup < 0.0:
                i_sup = 0.0
                vn = vb - sdt * i_load / C
            vb = min(vn, 15.0)
            e_sup += Vp * i_sup * sdt
        return vb, i_sup, e_sup


if AVAILABLE:
    @njit(cache=True)
    def physics_tail(i_sum, i2_sum, S, R20, Kt20, T_w, T_h, tau_c, b, omega, rth_wh, rth_ha,
                     C_w, C_h, dt, k, eta, copper_alpha, magnet_alpha, ambient, F, i_mean, p_cu,
                     stiction, fric):
        """MotorBank.end_physics_step + gearbox friction model of CoSim.step, fused.

        Mutates T_w, T_h, F, i_mean, p_cu in place."""
        n = T_w.shape[0]
        for j in range(n):
            im = i_sum[j] / S
            i2 = i2_sum[j] / S
            R = R20[j] * (1.0 + copper_alpha * (T_w[j] - 20.0))
            Kt = Kt20[j] * (1.0 + magnet_alpha * (T_h[j] - 20.0))
            if stiction:
                tau = Kt * im - b[j] * omega[j]
            else:
                tau = Kt * im - tau_c[j] * math.tanh(omega[j] / 5.0) - b[j] * omega[j]
            pc = i2 * R
            q_wh = (T_w[j] - T_h[j]) / rth_wh[j]
            q_ha = (T_h[j] - ambient) / rth_ha[j]
            T_w[j] += dt * (pc - q_wh) / C_w[j]
            T_h[j] += dt * (q_wh - q_ha) / C_h[j]
            if stiction:
                # drive force; gearbox + brush losses become Coulomb friction on the cable,
                # sized by the transmitted load and solved by MuJoCo as a constraint (true stiction)
                F[j] = k[j] * tau
                fric[j] = (1.0 - eta[j]) * abs(k[j] * tau) + k[j] * tau_c[j]
            else:
                sg = 1.0 if tau > 0 else (-1.0 if tau < 0 else 0.0)
                s = math.tanh(omega[j] / 10.0) * sg
                F[j] = k[j] * tau * (1.0 - (1.0 - eta[j]) * s)
            i_mean[j] = im
            p_cu[j] = pc


if AVAILABLE:
    @njit(cache=True)
    def position_tick(counts, dt, x_offset, m_per_count, x_prev, v_est, k, x_ref, v_ref, kp, kd, ki_pos,
                      pos_int, f_hi, f_lo, F_cmd, R, i_ref, T_w_est, T_h_est, rth_wh, rth_ha, C_w, C_h,
                      t_max, i_peak, i_cont, derate, eta, Kt, omega_est, enabled, copper_alpha, ambient):
        """Firmware.position_tick, compiled. Mutates the firmware state arrays in place."""
        n = counts.shape[0]
        a = dt / (dt + 1.0 / (2.0 * math.pi * 150.0))
        for j in range(n):
            x = x_offset[j] + counts[j] * m_per_count[j]
            v_raw = (x - x_prev[j]) / dt
            x_prev[j] = x
            v_est[j] += a * (v_raw - v_est[j])
            omega_est[j] = k[j] * v_est[j]
            e = x_ref[j] - x
            F = kp[j] * e + kd[j] * (v_ref[j] - v_est[j]) + pos_int[j]
            hi = f_hi[j]
            lo = f_lo[j]
            if F >= hi or F <= lo:
                pi = pos_int[j] * 0.995
            else:
                pi = pos_int[j] + ki_pos[j] * e * dt
            pl = 0.3 * max(hi, -lo)
            pos_int[j] = min(max(pi, -pl), pl)
            F = min(max(F, lo), hi)
            F_cmd[j] = F
            R_hot = R[j] * (1.0 + copper_alpha * (T_w_est[j] - 20.0))
            p = i_ref[j] * i_ref[j] * R_hot
            q_wh = (T_w_est[j] - T_h_est[j]) / rth_wh[j]
            q_ha = (T_h_est[j] - ambient) / rth_ha[j]
            T_w_est[j] += dt * (p - q_wh) / C_w[j]
            T_h_est[j] += dt * (q_wh - q_ha) / C_h[j]
            frac = (T_w_est[j] - 90.0) / (t_max[j] - 10.0 - 90.0)
            frac = min(max(frac, 0.0), 1.0)
            i_lim = i_peak[j] - frac * (i_peak[j] - i_cont[j])
            derate[j] = i_lim / i_peak[j]
            if enabled:
                i = F / (eta[j] * k[j] * Kt[j])
                i_ref[j] = min(max(i, -i_lim), i_lim)
            else:
                i_ref[j] = 0.0
