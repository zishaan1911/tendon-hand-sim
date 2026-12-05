"""Telemetry dashboard: what the electronics did during a run."""
import numpy as np
from matplotlib import pyplot as plt

from hand import params as P

TACTILE = ["thumb", "index", "middle", "ring", "little"]


def dashboard(T, acts, out_png, title="", labels=None):
    t = T["t"]
    names = [a.name for a in acts]
    fig, ax = plt.subplots(3, 2, figsize=(16, 12), sharex=True)
    fig.suptitle(title, fontsize=14)

    a = ax[0, 0]
    for i, n in enumerate(names):
        a.plot(t, T["i"][:, i], lw=0.9, label=n)
    a.set_ylabel("winding current (A)")
    a.set_title("Motor currents (20 kHz current loop, 1 ms average)")
    a.legend(ncol=3, fontsize=7)

    a = ax[0, 1]
    a.plot(t, T["v_bus"], color="tab:blue", label="bus voltage")
    a.set_ylabel("V", color="tab:blue")
    a.axhline(P.PSU_VOLTAGE, color="tab:blue", ls=":", lw=0.8)
    b = a.twinx()
    b.plot(t, T["i_supply"], color="tab:red", lw=0.9, label="supply current")
    b.axhline(P.PSU_CURRENT_LIMIT, color="tab:red", ls=":", lw=0.8)
    b.set_ylabel("A", color="tab:red")
    p = T["v_bus"] * T["i_supply"]
    a.set_title(f"12 V bus: min {T['v_bus'].min():.2f} V, peak {T['i_supply'].max():.1f} A, "
                f"mean power {p.mean():.1f} W, peak {p.max():.0f} W")

    a = ax[1, 0]
    for i, n in enumerate(names):
        a.plot(t, T["F"][:, i], lw=0.9, label=n)
    a.set_ylabel("tendon / rod force (N)")
    a.set_title("Output forces after gearbox + cable losses")

    a = ax[1, 1]
    for i, n in enumerate(TACTILE):
        a.plot(t, T["tactile"][:, i], lw=1.0, label=f"{n} (sensor)")
    a.set_ylabel("force (N)")
    a.set_title("Fingertip load cells (12-bit, 2 ms lag) + total grip load on the object")
    if "obj_load" in T and np.any(T["obj_load"]):
        a.plot(t, T["obj_load"], "k", lw=1.4, label="total contact load on object (true)")
        if "egg" in title:
            a.axhline(25, color="r", ls="--", lw=1, label="eggshell crack ~25 N")
    a.legend(fontsize=8)

    a = ax[2, 0]
    for i, n in enumerate(names):
        a.plot(t, T["T_w"][:, i], lw=0.9)
    a.plot(t, T["T_w_est"].max(1), "k--", lw=1, label="firmware estimate (hottest)")
    a.set_ylabel("winding temperature (C)")
    a.set_title(f"Motor thermals: hottest winding {T['T_w'].max():.1f} C (limit {P.CORELESS_16.t_max:.0f} C)")
    a.legend(fontsize=8)
    a.set_xlabel("time (s)")

    a = ax[2, 1]
    err = (T["x_ref"] - T["x"]) * 1000
    for i, n in enumerate(names):
        a.plot(t, err[:, i], lw=0.8)
    a.set_ylabel("tracking error (mm of cable)")
    a.set_title("Position-loop error (large while a grip force limit holds an object)")
    a.set_xlabel("time (s)")
    if "obj" in T and np.any(T["obj"]):
        b = a.twinx()
        b.plot(t, T["obj"][:, 2] * 1000, color="k", lw=1.5, label="object height")
        b.set_ylabel("object height (mm)")
        b.legend(loc="upper right", fontsize=8)

    if labels:
        for t0, lab in labels:
            for a in ax.ravel():
                a.axvline(t0, color="0.8", lw=0.6, zorder=0)
            ax[0, 0].text(t0, ax[0, 0].get_ylim()[1], " " + lab, rotation=90, va="top", fontsize=7, color="0.4")
    for a in ax.ravel():
        a.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png, dpi=90)
    plt.close(fig)
