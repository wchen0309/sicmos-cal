#!/usr/bin/env python3
"""Pulsim Foster thermal transient for Infineon 1200 V / 34 mΩ CoolSiC G2."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pulsim as p

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(parents=True, exist_ok=True)

TC_C = 25.0
I_DM_A = 195.0
I_MAX_A = 200.0
RTH_K_PER_W = [0.026, 0.065, 0.234, 0.286]
TAU_S = [9.048e-6, 1.430e-4, 1.742e-3, 9.815e-3]
SWEEP_DURATIONS_S = [20e-6, 80e-6, 200e-6, 1e-3]
DT_S = 0.1e-6
COOL_S = 100e-3

stages = [
    p.FosterStage(R_th_K_per_W=r, tau_s=tau)
    for r, tau in zip(RTH_K_PER_W, TAU_S)
]

# Read the corrected, 25 C, VGS=18 V output characteristic.
curve = np.genfromtxt(ROOT / "iv_curve_25c_vgs18.csv", delimiter=",", names=True)
vds_pts = np.asarray(curve["VDS_V"], dtype=float)
ids_pts = np.asarray(curve["IDS_A"], dtype=float)
order = np.argsort(ids_pts)
ids_pts, vds_pts = ids_pts[order], vds_pts[order]
if np.any(np.diff(ids_pts) <= 0) or np.any(np.diff(vds_pts) <= 0):
    raise RuntimeError("IV points must be strictly monotonic after sorting.")

# Datasheet graph clips the 18 V curve at about 192 A. Extrapolate only the
# final 8 A from the last four digitized points and flag that region.
tail_slope, tail_intercept = np.polyfit(ids_pts[-4:], vds_pts[-4:], 1)
current_grid = np.arange(0.0, I_MAX_A + 1.0, 1.0)
vds_grid = np.interp(current_grid, ids_pts, vds_pts)
extrap_mask = current_grid > ids_pts[-1]
vds_grid[extrap_mask] = tail_slope * current_grid[extrap_mask] + tail_intercept
power_grid = current_grid * vds_grid

# Export the 0-200 A electrical power curve.
with (OUT / "iv_power_curve_0_200A.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Ids_A", "Vds_V", "Pcond_W", "extrapolated_from_datasheet_clip", "above_datasheet_IDM_195A"])
    for i, v, power, extrap in zip(current_grid, vds_grid, power_grid, extrap_mask):
        w.writerow([f"{i:.1f}", f"{v:.6f}", f"{power:.6f}", bool(extrap), bool(i > I_DM_A)])

# Verify the Foster model against the published steady-state Rth.
zth_1s = float(p.predict_zth_curve(np.array([1.0]), stages)[0])
rth_sum = float(sum(RTH_K_PER_W))
if abs(zth_1s - rth_sum) > 1e-3:
    raise RuntimeError(f"Foster model check failed: Zth(1 s)={zth_1s}, sum(R)={rth_sum}")

def cooling_offsets(dt: float) -> np.ndarray:
    # Resolve the fastest 9.048 us pole near the pulse, then use coarser
    # points as the remaining thermal poles decay.
    c1 = np.arange(dt, 100e-6 + 0.5 * dt, dt)
    c2 = np.arange(101e-6, 10e-3 + 0.5e-6, 1e-6)
    c3 = np.arange(10.01e-3, COOL_S + 5e-6, 10e-6)
    return np.unique(np.concatenate([c1, c2, c3]))

summaries = []
all_traces = {}

for duration in SWEEP_DURATIONS_S:
    n_ramp = int(round(duration / DT_S))
    t_ramp = np.linspace(0.0, duration, n_ramp + 1)
    ids_ramp = I_MAX_A * t_ramp / duration
    vds_ramp = np.interp(ids_ramp, current_grid, vds_grid)
    p_ramp = ids_ramp * vds_ramp

    t_cool = duration + cooling_offsets(DT_S)
    t = np.concatenate([t_ramp, t_cool])
    p_loss = np.concatenate([p_ramp, np.zeros_like(t_cool)])

    # Pulsim's exact piecewise-linear Foster convolution supports the
    # nonuniform time grid used for the cooling tail.
    tj = p.compute_temperature(
        t, p_loss, stages, T_amb_C=TC_C, piecewise_linear=True
    )

    peak_idx = int(np.argmax(tj))
    t_195 = duration * I_DM_A / I_MAX_A
    tj_at_195 = float(np.interp(t_195, t, tj))
    energy_j = float(np.trapezoid(p_ramp, t_ramp))
    label = f"{duration * 1e6:g} us"
    all_traces[label] = (t, tj, p_loss, ids_ramp, t_ramp)

    summaries.append({
        "sweep_duration_us": duration * 1e6,
        "case_temperature_C": TC_C,
        "current_end_A": I_MAX_A,
        "datasheet_peak_current_IDM_A": I_DM_A,
        "current_endpoint_exceeds_IDM": I_MAX_A > I_DM_A,
        "peak_conduction_power_W": float(np.max(p_ramp)),
        "conduction_energy_during_ramp_J": energy_j,
        "Tj_at_195A_C": tj_at_195,
        "Tj_at_ramp_end_C": float(tj[n_ramp]),
        "Tj_peak_C": float(tj[peak_idx]),
        "Tj_peak_time_us_from_start": float(t[peak_idx] * 1e6),
        "normal_limit_175C_exceeded": float(tj[peak_idx]) > 175.0,
        "overload_limit_200C_exceeded": float(tj[peak_idx]) > 200.0,
    })

    with (OUT / f"thermal_trace_{int(duration * 1e6)}us.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "time_us", "Ids_A", "Vds_V", "Pcond_W", "Tj_C"])
        ids_full = np.concatenate([ids_ramp, np.zeros_like(t_cool)])
        vds_full = np.concatenate([vds_ramp, np.zeros_like(t_cool)])
        for ti, ii, vv, pp, tt in zip(t, ids_full, vds_full, p_loss, tj):
            w.writerow([f"{ti:.12g}", f"{ti * 1e6:.6f}", f"{ii:.6f}", f"{vv:.6f}", f"{pp:.6f}", f"{tt:.6f}"])

with (OUT / "thermal_summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
    w.writeheader()
    w.writerows(summaries)

# Plot conduction power vs current.
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.plot(current_grid, power_grid, linewidth=2.2)
ax.axvline(I_DM_A, linestyle="--", linewidth=1.4, label="Datasheet IDM = 195 A")
ax.axvspan(I_DM_A, I_MAX_A, alpha=0.16, label="Above IDM rating")
ax.set(xlabel="Drain current Ids (A)", ylabel="Conduction power P = Ids × Vds (W)",
       title="IMZA120R034M2H | 25 C, VGS = 18 V output curve")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "power_vs_current.png", dpi=180)
plt.close(fig)

# Plot the first 1.5 ms so the pulse/ramp behaviour remains visible.
fig, ax = plt.subplots(figsize=(10, 5.6))
for label, (t, tj, _p, _i, _tr) in all_traces.items():
    mask = t <= 1.5e-3
    ax.plot(t[mask] * 1e3, tj[mask], label=label, linewidth=1.8)
ax.axhline(175.0, color="orange", linestyle="--", label="175 C normal limit")
ax.axhline(200.0, color="red", linestyle=":", label="200 C overload ceiling")
ax.set(xlabel="Time from start (ms)", ylabel="Junction temperature Tj (C)",
       title="Pulsim Foster thermal response | Tc = 25 C")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "thermal_response.png", dpi=180)
plt.close(fig)

# Log-time Zth curve for a model sanity check.
t_z = np.logspace(-7, 0, 500)
z_z = p.predict_zth_curve(t_z, stages)
fig, ax = plt.subplots(figsize=(8.5, 5.0))
ax.semilogx(t_z, z_z, linewidth=2.0)
ax.axhline(rth_sum, linestyle="--", linewidth=1.2, label=f"sum(Rth) = {rth_sum:.3f} K/W")
ax.set(xlabel="Time (s)", ylabel="ZthJC (K/W)", title="Infineon 34 mOhm G2 Foster ZthJC")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "zth_jc_check.png", dpi=180)
plt.close(fig)

result = {
    "device": "Infineon IMZA120R034M2H / 1200 V / 34 mOhm / CoolSiC G2",
    "simulation_engine": "Pulsim",
    "pulsim_version": getattr(p, "__version__", "3.0.1 (package metadata)"),
    "method": "Pulsim compute_temperature with 4-stage Foster ZthJC",
    "case_temperature_C": TC_C,
    "thermal_Rth_stages_K_per_W": RTH_K_PER_W,
    "thermal_tau_stages_s": TAU_S,
    "thermal_C_stages_J_per_K": [s.C_th_J_per_K for s in stages],
    "Rth_sum_K_per_W": rth_sum,
    "Zth_at_1s_K_per_W": zth_1s,
    "IV_source": "IMZC120R034M2H 34 mOhm G2 datasheet output curve, 25 C, VGS=18 V, tp=20 us; digitized points corrected by 200/500 because source extraction metadata used the wrong y-axis maximum; 20 A anchor checked against 34 mOhm typical RDS(on).",
    "IV_limit_note": "Datasheet graph clips the 18 V curve at about 192 A; the 192.1-200 A segment is a small linear extrapolation. The 200 A endpoint exceeds datasheet IDM=195 A.",
    "model_limit_note": "One-way thermal calculation: VDS(I) is frozen to the 25 C output curve; Tc is held at 25 C. No temperature-dependent conduction feedback, case-to-heatsink or ambient thermal path is included.",
    "scenarios": summaries,
}
with (OUT / "simulation_summary.json").open("w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
