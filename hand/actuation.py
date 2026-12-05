"""
Actuator map: 15 motors in the forearm.

13 finger motors (16 mm coreless + 84:1 gearhead + 5 mm capstan) drive closed-loop Dyneema
cables. Each cable is a MuJoCo fixed tendon: its length is sum(coef_i * q_i), where coef_i is
the pulley radius at joint i (the moment arm). A positive tendon force flexes.

The PIP and DIP of each finger share one cable (under-actuated, like a human flexor
digitorum profundus); the torsion springs in params.py set how they share it in free air,
and on contact the finger wraps around the object.

Cables cross the wrist and MCP joints through the joint axes (zero moment arm), so wrist
motion does not pull on the finger cables. Real hands do this with idler pulleys on the axis.

2 wrist motors (22 mm coreless + 4.4:1 + 4 mm-lead ball screw) push rods on 20 mm levers.
"""
from dataclasses import dataclass, field
from typing import List, Tuple

from . import params as P


@dataclass
class Actuator:
    name: str
    kind: str                         # "tendon" or "screw"
    joints: List[Tuple[str, float]]   # (joint name, moment arm in m)
    motor: P.MotorSpec
    driver: P.DriverSpec
    k: float                          # motor torque -> output force (1/m)
    eta: float                        # forward efficiency
    route_sites: List[str] = field(default_factory=list)

    @property
    def gear_ratio(self):
        return P.FINGER_GEAR if self.kind == "tendon" else P.WRIST_GEAR

    def max_force(self, current):
        return self.eta * self.k * self.motor.Kt * current


def _tendon(name, joints, route):
    return Actuator(name, "tendon", joints, P.CORELESS_16, P.DRIVER_SMALL,
                    P.FINGER_K, P.FINGER_ETA, route)


def _build():
    acts = []
    for fs in P.FINGERS:
        n = fs.name
        acts.append(_tendon(f"{n}_mcp", [(f"{n}_mcp", fs.r_mcp)], [f"{n}_route0", f"{n}_route1"]))
        acts.append(_tendon(f"{n}_pd", [(f"{n}_pip", fs.r_pip), (f"{n}_dip", fs.r_dip)],
                            [f"{n}_route0", f"{n}_route1", f"{n}_route2", f"{n}_route3"]))
    # one motor spreads the fingers: index toward the thumb, ring and little away from it
    acts.append(_tendon("spread", [("index_abd", 0.0060), ("ring_abd", -0.0040), ("little_abd", -0.0070)],
                        ["index_route0"]))
    t = P.THUMB
    acts.append(_tendon("thumb_rot", [("thumb_rot", t.r_rot)], ["thumb_route0"]))
    acts.append(_tendon("thumb_flex", [("thumb_flex", t.r_cmc_flex)], ["thumb_route0", "thumb_route1"]))
    acts.append(_tendon("thumb_mcp", [("thumb_mcp", t.r_mcp)], ["thumb_route0", "thumb_route1", "thumb_route2"]))
    acts.append(_tendon("thumb_ip", [("thumb_ip", t.r_ip)],
                        ["thumb_route0", "thumb_route1", "thumb_route2", "thumb_route3"]))
    for nm, j in (("wrist_flex", "wrist_flex"), ("wrist_dev", "wrist_dev")):
        acts.append(Actuator(nm, "screw", [(j, P.WRIST_LEVER)], P.CORELESS_22, P.DRIVER_LARGE,
                             P.WRIST_K, P.WRIST_ETA))
    return acts


ACTUATORS = _build()
ACT_INDEX = {a.name: i for i, a in enumerate(ACTUATORS)}

if __name__ == "__main__":
    for a in ACTUATORS:
        fc = a.max_force(a.motor.i_cont)
        fp = a.max_force(a.motor.i_peak)
        arm = a.motor.J_rotor * a.k ** 2
        v0 = (a.motor.v_nom / a.motor.Kt) / a.k
        print(f"{a.name:11s} cont {fc:7.1f} N  peak {fp:7.1f} N  no-load {v0 * 1000:6.1f} mm/s  "
              f"reflected mass {arm:6.1f} kg  joints {[j for j, _ in a.joints]}")
