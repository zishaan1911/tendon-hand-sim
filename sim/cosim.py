"""
Co-simulation: MuJoCo rigid-body/contact physics  <->  motor electronics  <->  firmware.

Per physics step (0.5 ms):
  1. motor speeds from tendon velocities (rigid transmission: omega = k * v)
  2. 10 sub-steps at 50 us: current loop (firmware) -> PWM duty -> winding current -> bus voltage
  3. mean motor torque -> output force through gearbox efficiency -> MuJoCo tendon actuator
  4. mj_step
Every 1 ms the firmware position loop runs on quantised encoder counts.
"""
import os
import numpy as np
import mujoco

from hand import params as P
from hand.actuation import ACTUATORS, ACT_INDEX
from hand import build_mjcf
from electronics.models import MotorBank, PowerBus, Sensors
from electronics.firmware import Firmware
from electronics import fastpath

TACTILE_NAMES = ["thumb", "index", "middle", "ring", "little"]


class Telemetry:
    def __init__(self):
        self.rows = {}

    def add(self, **kw):
        for k, v in kw.items():
            self.rows.setdefault(k, []).append(np.array(v, dtype=float).copy())

    def arrays(self):
        return {k: np.array(v) for k, v in self.rows.items()}


class CoSim:
    def __init__(self, scene="showcase", seed=0, rebuild=True, current_loop_hz=20000, obj_pos=None, roll_deg=None):
        path = os.path.join(build_mjcf.OUT_DIR, f"hand_{scene}.xml")
        if rebuild or not os.path.exists(path):
            os.makedirs(build_mjcf.OUT_DIR, exist_ok=True)
            # write-then-rename: parallel benchmark processes may rebuild the same scene at once
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as fh:
                fh.write(build_mjcf.build(scene, obj_pos))
            os.replace(tmp, path)
        self.scene = scene
        self.m = mujoco.MjModel.from_xml_path(path)
        self.d = mujoco.MjData(self.m)
        self.rng = np.random.default_rng(seed)
        self.acts = ACTUATORS
        self.n = len(self.acts)

        self.ten_id = np.array([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_TENDON, a.name) for a in self.acts])
        self.act_id = np.array([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, a.name) for a in self.acts])
        self.k = np.array([a.k for a in self.acts])
        self.eta = np.array([a.eta for a in self.acts])
        self.lift_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, "lift")
        self.obj_body = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "object")

        self.hinge_names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j)
                            for j in range(self.m.njnt) if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.hinge_qadr = np.array([self.m.jnt_qposadr[self.m.joint(nm).id] for nm in self.hinge_names])
        self.tactile_adr = np.array([self.m.sensor_adr[self.m.sensor(f"{nm}_tactile").id] for nm in TACTILE_NAMES])

        # firmware's model of the return springs: static cable tension that holds each actuator's
        # joints at the measured angles, T = sum(k q r) / sum(r^2)  (least squares over its joints)
        self.spring_map = np.zeros((self.n, len(self.hinge_names)))
        for i, a in enumerate(self.acts):
            r2 = sum(r * r for _, r in a.joints)
            for j, r in a.joints:
                h = self.hinge_names.index(j)
                self.spring_map[i, h] = self.m.jnt_stiffness[self.m.joint(j).id] * r / r2
        self.motors = MotorBank(self.acts, self.rng)
        self.bus = PowerBus()
        self.sensors = Sensors(self.rng, len(self.hinge_names), len(TACTILE_NAMES))
        self.fw = Firmware(self.acts, current_loop_hz)

        self.roll_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, "roll")
        if roll_deg is None:
            roll_deg = 180.0 if self.obj_body >= 0 else 0.0     # objects start in the palm-up hand
        self.d.qpos[self.m.jnt_qposadr[self.m.joint("forearm_roll").id]] = np.radians(roll_deg)
        self.set_roll(roll_deg)
        # arm scenes start in the arm's home pose (elbow at 90 deg, forearm level), not at qpos = 0
        self.arm_qadr, self.arm_act = {}, {}
        for n in build_mjcf.ARM_JOINTS:
            if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0:
                self.arm_qadr[n] = self.m.jnt_qposadr[self.m.joint(n).id]
                self.arm_act[n] = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"arm_{n}")
                self.d.qpos[self.arm_qadr[n]] = build_mjcf.ARM_HOME[n]
                self.d.ctrl[self.arm_act[n]] = build_mjcf.ARM_HOME[n]
        mujoco.mj_forward(self.m, self.d)
        self.x0 = self.d.ten_length[self.ten_id].copy()
        self.fw.home(self.x0)
        self.F = np.zeros(self.n)
        self.tactile = np.zeros(len(TACTILE_NAMES))
        self.q_meas = np.zeros(len(self.hinge_names))
        self.p_cu = np.zeros(self.n)
        self.i_mean = np.zeros(self.n)
        self.log_every = 1          # telemetry rows every N control ticks
        self.tel = Telemetry()
        self._step_count = 0
        self._ctrl_every = int(round(P.CONTROL_DT / P.PHYSICS_DT))
        self.substeps = max(1, int(round(current_loop_hz * P.PHYSICS_DT)))
        self.sub_dt = P.PHYSICS_DT / self.substeps
        self.p_in = np.zeros(self.n)
        self.use_jit = True
        # Gearbox/brush friction: "stiction" = load-dependent Coulomb friction solved by MuJoCo's
        # constraint solver (holds a stalled grip without chatter); False = the older regularised
        # efficiency switch, kept for comparison.
        self.stiction = True
        self.fric = np.zeros(self.n)
        self._fric_rows = None
        if fastpath.AVAILABLE:
            fastpath.seed(seed)
        self.motors.duty = np.zeros(self.n)

    # ------------------------------------------------------------------ targets
    def joint_targets_to_x(self, pose):
        """pose: {joint_name: angle}. Joints not given stay at 0. Returns tendon targets (m)."""
        x = np.zeros(self.n)
        for i, a in enumerate(self.acts):
            x[i] = self.x0[i] + sum(c * pose.get(j, 0.0) for j, c in a.joints)
        return x

    def set_lift(self, z):
        if self.lift_id >= 0:
            self.d.ctrl[self.lift_id] = z

    def set_roll(self, deg):
        self.d.ctrl[self.roll_id] = np.radians(deg)

    # ------------------------------------------------------------------ stepping
    def step(self):
        m, d, mb, fw = self.m, self.d, self.motors, self.fw
        dt = P.PHYSICS_DT
        if self._step_count % self._ctrl_every == 0:
            x_true = d.ten_length[self.ten_id]
            theta_m = self.k * (x_true - self.x0)
            counts = self.sensors.motor_counts(theta_m)
            self.q_meas = self.sensors.joint_angles(d.qpos[self.hinge_qadr])
            fw.spring_est = self.spring_map @ self.q_meas
            fw.v_bus_meas = round(self.bus.v / (16.5 / 4096)) * (16.5 / 4096)
            fw.position_tick(counts, P.CONTROL_DT)
            f_true = d.sensordata[self.tactile_adr]
            self.tactile = self.sensors.tactile(f_true, P.CONTROL_DT)
            if fw.reflex_enabled:
                fw.slip_reflex(self.tactile, P.CONTROL_DT)
            if (self._step_count // self._ctrl_every) % self.log_every == 0:
                self._log()

        omega = self.k * d.ten_velocity[self.ten_id]
        if fastpath.AVAILABLE and self.use_jit:
            self._electrical(omega)
            i_sum, i2_sum = mb._i_sum, mb._i2_sum
            S = mb._k
            fastpath.physics_tail(i_sum, i2_sum, S, mb.R20, mb.Kt20, mb.T_w, mb.T_h, mb.tau_c, mb.b, omega,
                                  mb.rth_wh, mb.rth_ha, mb.C_w, mb.C_h, dt, self.k, self.eta,
                                  P.COPPER_ALPHA, P.MAGNET_ALPHA, P.AMBIENT_C, self.F, self.i_mean, self.p_cu,
                                  self.stiction, self.fric)
            if self.stiction:
                m.tendon_frictionloss[self.ten_id] = self.fric
            i_sum[:] = 0; i2_sum[:] = 0; mb._pin_sum[:] = 0; mb._k = 0
            d.ctrl[self.act_id] = self.F
            mujoco.mj_step(m, d)
            self._step_count += 1
            return
        self._electrical(omega)
        tau, self.i_mean, self.p_in, self.p_cu = mb.end_physics_step(omega, dt)
        # Gearbox + cable losses as load-dependent Coulomb friction (regularised at ~10 rad/s):
        #   driving at speed:      F = eta * k * tau
        #   back-driven at speed:  F = (2 - eta) * k * tau   (~1/eta for eta near 1)
        #   stalled:               F = k * tau, friction holds whatever the contact needs
        # A hard switch between the first two makes stalled grips chatter.
        if self.stiction:
            tau = tau + mb.tau_c * np.tanh(omega / 5.0)          # brush/gear Coulomb goes to the constraint
            self.F = self.k * tau
            self.fric = (1.0 - self.eta) * np.abs(self.F) + self.k * mb.tau_c
            m.tendon_frictionloss[self.ten_id] = self.fric
        else:
            s = np.tanh(omega / 10.0) * np.sign(tau)
            self.F = self.k * tau * (1.0 - (1.0 - self.eta) * s)
        d.ctrl[self.act_id] = self.F
        mujoco.mj_step(m, d)
        self._step_count += 1

    def _electrical(self, omega):
        if fastpath.AVAILABLE and self.use_jit:
            mb, fw, bus = self.motors, self.fw, self.bus
            R_tot = mb.R() + mb.rds
            i_sum = np.zeros(self.n); i2_sum = np.zeros(self.n)
            vb, i_sup, e_sup = fastpath.electrical(
                self.substeps, self.sub_dt, R_tot, mb.L, mb.Kt() * omega, mb.i_noise, mb.adc_lsb,
                mb.pwm_steps, fw.i_ref.astype(float), fw.kp_i, fw.ki_i, fw.Kt * fw.omega_est,
                float(mb.quiescent.sum()) + P.LOGIC_CURRENT, bus.C, bus.rs, P.PSU_VOLTAGE,
                P.PSU_CURRENT_LIMIT, mb.i, fw.i_int, bus.v, i_sum, i2_sum, mb.duty)
            bus.v, bus.i_supply = vb, i_sup
            bus.e_supplied += e_sup
            mb._i_sum += i_sum; mb._i2_sum += i2_sum; mb._k += self.substeps
            return
        self._electrical_numpy(omega)

    def _electrical_numpy(self, omega):
        """Current loop (firmware) + H-bridge + winding + bus, fused for speed.

        Same equations as MotorBank.substep / Firmware.current_tick / PowerBus.substep, with
        everything that is constant over one 0.5 ms physics step hoisted out of the loop.
        """
        mb, fw, bus = self.motors, self.fw, self.bus
        S, sdt = self.substeps, self.sub_dt
        R_tot = mb.R() + mb.rds
        inv_R = 1.0 / R_tot
        a = np.exp(-sdt * R_tot / mb.L)
        c_avg = (1 - a) * mb.L / (R_tot * sdt)
        bemf = mb.Kt() * omega
        noise = self.rng.standard_normal((S, self.n)) * mb.i_noise
        inv_lsb, lsb = 1.0 / mb.adc_lsb, mb.adc_lsb
        steps = mb.pwm_steps
        i_ref, kp_i, ki_dt = fw.i_ref, fw.kp_i, fw.ki_i * sdt
        v_ff = fw.Kt * fw.omega_est
        q_sum = float(mb.quiescent.sum()) + P.LOGIC_CURRENT
        vlsb = 16.5 / 4096                                   # bus divider + 12-bit ADC
        C, rs, Vp, Ilim = bus.C, bus.rs, P.PSU_VOLTAGE, P.PSU_CURRENT_LIMIT
        g = sdt / (C * rs)
        i, i_int, vb = mb.i, fw.i_int, bus.v
        i_sum = np.zeros(self.n); i2_sum = np.zeros(self.n)
        e_sup = 0.0
        for s in range(S):
            i_meas = np.round((i + noise[s]) * inv_lsb) * lsb           # shunt amp + ADC
            vbm = round(vb / vlsb) * vlsb
            vmax = 0.98 * vbm
            e = i_ref - i_meas
            i_int = np.minimum(np.maximum(i_int + ki_dt * e, -vmax), vmax)   # clamped PI integrator
            v = np.minimum(np.maximum(kp_i * e + i_int + v_ff, -vmax), vmax)
            duty = np.round(v * (steps / max(vbm, 1.0))) / steps            # PWM timer resolution
            i_ss = (duty * vb - bemf) * inv_R
            d_i = i - i_ss
            i_avg = i_ss + d_i * c_avg
            i = i_ss + d_i * a
            i_sum += i_avg
            i2_sum += i_avg * i_avg
            i_load = float(duty @ i_avg) + q_sum
            # bus: implicit step of C dV/dt = (Vpsu - V)/Rs - I_load, PSU in CV or CC mode
            vn = (vb + g * Vp - sdt * i_load / C) / (1 + g)
            i_sup = (Vp - vn) / rs
            if i_sup > Ilim:
                i_sup = Ilim; vn = vb + sdt * (Ilim - i_load) / C
            elif i_sup < 0:
                i_sup = 0.0; vn = vb - sdt * i_load / C
            vb = min(vn, 15.0)                                   # TVS clamp on regen
            e_sup += Vp * i_sup * sdt
        mb.i, fw.i_int, mb.duty = i, i_int, duty
        bus.v, bus.i_supply = vb, i_sup
        bus.e_supplied += e_sup
        mb._i_sum += i_sum; mb._i2_sum += i2_sum; mb._k += S

    def output_force(self):
        """Net cable force delivered to the joints: drive force plus the gearbox friction the
        constraint solver applied this step (equals self.F when stiction is off)."""
        if not self.stiction:
            return self.F
        d = self.d
        out = self.F.copy()
        rows = np.nonzero(d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON)[0]
        if len(rows):
            pos = {t: i for i, t in enumerate(self.ten_id)}
            for r in rows:
                i = pos.get(int(d.efc_id[r]))
                if i is not None:
                    out[i] += d.efc_force[r]
        return out

    def object_load(self):
        """Total normal force the hand applies to the object (N), from the contact solver."""
        if self.obj_body < 0:
            return 0.0
        m, d = self.m, self.d
        f6 = np.zeros(6)
        total = 0.0
        for c in range(d.ncon):
            con = d.contact[c]
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            if (b1 == self.obj_body) != (b2 == self.obj_body):
                other = b2 if b1 == self.obj_body else b1
                if other != 0:                                # ignore the floor
                    mujoco.mj_contactForce(m, d, c, f6)
                    total += f6[0]
        return total

    def _log(self):
        d = self.d
        obj = d.xpos[self.obj_body].copy() if self.obj_body >= 0 else np.zeros(3)
        self.tel.add(
            t=d.time, x=d.ten_length[self.ten_id], x_ref=self.fw.x_ref, F=self.output_force(), F_cmd=self.fw.F_cmd,
            i=self.i_mean, i_ref=self.fw.i_ref, duty=self.motors.duty, omega=self.k * d.ten_velocity[self.ten_id],
            T_w=self.motors.T_w, T_w_est=self.fw.T_w_est, p_cu=self.p_cu,
            v_bus=self.bus.v, i_supply=self.bus.i_supply,
            tactile=self.tactile, tactile_true=d.sensordata[self.tactile_adr], q=d.qpos[self.hinge_qadr],
            obj=obj, obj_load=self.object_load(),
        )

    @property
    def time(self):
        return self.d.time
