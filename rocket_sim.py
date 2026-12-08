#!/usr/bin/env python3
"""
Two-Stage Orbital Launch Vehicle Trajectory & Max-Q Simulator
-------------------------------------------------------------
Numerically integrates 2D spherical-Earth gravity-turn equations of motion
via 4th-order Runge-Kutta (RK4), coupled with the 1976 US Standard Atmosphere,
Mach-dependent transonic drag rise Cd(M), altitude-compensated rocket thrust,
and 2-stage separation.

Outputs telemetry metrics (Max-Q, MECO, SECO, burnout Mach, apogee) to
trajectory_summary.json and renders a 4-panel engineering figure.

Usage:
    python rocket_sim.py
"""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Physical Constants
G0 = 9.80665            # Standard gravity (m/s^2)
R_EARTH = 6_371_000.0   # Mean Earth radius (m)
MU_EARTH = 3.986004418e14  # Earth gravitational parameter (m^3/s^2)
R_AIR = 287.05287       # Specific gas constant for dry air (J/(kg*K))
GAMMA_AIR = 1.4         # Ratio of specific heats
P0 = 101_325.0          # Sea-level standard pressure (Pa)

# 1976 US Standard Atmosphere Layers: (base_alt_m, base_temp_K, lapse_K_per_m)
ATMO_LAYERS = [
    (0.0,      288.15, -0.0065),
    (11_000.0, 216.65,  0.0000),
    (20_000.0, 216.65,  0.0010),
    (32_000.0, 228.65,  0.0028),
    (47_000.0, 270.65,  0.0000),
    (51_000.0, 270.65, -0.0028),
    (71_000.0, 214.65, -0.0020),
    (86_000.0, 184.65,  0.0000),
]

# Precompute base pressures at each atmospheric layer
LAYER_PRESSURES = [P0]
for idx in range(len(ATMO_LAYERS) - 1):
    h0, t0, lapse = ATMO_LAYERS[idx]
    h1 = ATMO_LAYERS[idx + 1][0]
    p_base = LAYER_PRESSURES[-1]
    if abs(lapse) < 1e-12:
        p_next = p_base * math.exp(-G0 * (h1 - h0) / (R_AIR * t0))
    else:
        t1 = t0 + lapse * (h1 - h0)
        p_next = p_base * (t1 / t0) ** (-G0 / (R_AIR * lapse))
    LAYER_PRESSURES.append(p_next)

# Realistic transonic/supersonic drag curve Cd(Mach)
MACH_GRID = np.array([0.0, 0.7, 0.9, 1.05, 1.2, 1.8, 3.0, 6.0, 25.0])
CD_GRID   = np.array([0.25, 0.26, 0.36, 0.54, 0.48, 0.34, 0.26, 0.22, 0.20])


def us_standard_atmosphere(alt_m: float) -> tuple[float, float, float]:
    """Return (density_kg_m3, pressure_Pa, speed_of_sound_m_s) at altitude alt_m."""
    h = max(0.0, alt_m)
    if h >= 86_000.0:
        p86 = LAYER_PRESSURES[-1]
        t86 = ATMO_LAYERS[-1][1]
        rho86 = p86 / (R_AIR * t86)
        scale_h = 7_500.0
        rho = rho86 * math.exp(-(h - 86_000.0) / scale_h)
        p = p86 * math.exp(-(h - 86_000.0) / scale_h)
        a = math.sqrt(GAMMA_AIR * R_AIR * t86)
        return rho, p, a

    layer_idx = 0
    for i in range(len(ATMO_LAYERS) - 1):
        if h >= ATMO_LAYERS[i][0]:
            layer_idx = i
    h0, t0, lapse = ATMO_LAYERS[layer_idx]
    p0 = LAYER_PRESSURES[layer_idx]
    if abs(lapse) < 1e-12:
        temp = t0
        p = p0 * math.exp(-G0 * (h - h0) / (R_AIR * t0))
    else:
        temp = t0 + lapse * (h - h0)
        p = p0 * (temp / t0) ** (-G0 / (R_AIR * lapse))
    rho = p / (R_AIR * temp)
    a = math.sqrt(GAMMA_AIR * R_AIR * temp)
    return rho, p, a


def drag_coefficient(mach: float) -> float:
    return float(np.interp(mach, MACH_GRID, CD_GRID))


def simulate_launch() -> tuple[dict, dict]:
    """Simulate a 2-stage small-sat launch vehicle from liftoff through SECO."""
    # Vehicle Configuration (Small-Sat 2-Stage Launcher)
    ref_area = math.pi * (0.60**2)  # 1.2 m fairing diameter

    m_dry_1, m_prop_1 = 1_200.0, 10_800.0
    m_dry_2, m_prop_2 = 350.0, 2_150.0
    m_payload = 200.0

    t_sl_1, t_vac_1, isp_vac_1 = 210_000.0, 235_000.0, 325.0
    mdot_1 = t_vac_1 / (G0 * isp_vac_1)
    t_burn_1 = m_prop_1 / mdot_1

    t_coast_sep = 4.0
    t_vac_2, isp_vac_2 = 28_000.0, 345.0
    mdot_2 = t_vac_2 / (G0 * isp_vac_2)
    t_burn_2 = m_prop_2 / mdot_2

    t_seig = t_burn_1 + t_coast_sep
    t_seco = t_seig + t_burn_2
    t_end = t_seco + 40.0

    # State: [h (m), x_downrange (m), v (m/s), gamma (rad), mass (kg)]
    m0 = m_dry_1 + m_prop_1 + m_dry_2 + m_prop_2 + m_payload
    state = np.array([0.0, 0.0, 0.1, math.radians(90.0), m0], dtype=float)

    dt = 0.25
    t = 0.0
    pitched = False
    staged = False

    def thrust_and_mdot(time_s: float, pressure_pa: float) -> tuple[float, float]:
        if time_s <= t_burn_1:
            thrust = t_vac_1 - (t_vac_1 - t_sl_1) * (pressure_pa / P0)
            return thrust, mdot_1
        if t_seig <= time_s <= t_seco:
            return t_vac_2, mdot_2
        return 0.0, 0.0

    def derivatives(time_s: float, s: np.ndarray) -> np.ndarray:
        h, _, v, gamma, m = s
        v_safe = max(v, 0.1)
        rho, p, a = us_standard_atmosphere(h)
        mach = v_safe / a
        cd = drag_coefficient(mach)
        q_dyn = 0.5 * rho * v_safe**2
        drag = q_dyn * cd * ref_area
        thrust, mdot = thrust_and_mdot(time_s, p)
        g = MU_EARTH / (R_EARTH + max(h, 0.0)) ** 2

        dh = v_safe * math.sin(gamma)
        dx = (R_EARTH / (R_EARTH + max(h, 0.0))) * v_safe * math.cos(gamma)
        dv = (thrust - drag) / m - g * math.sin(gamma)

        # Hold vertical climb until pitchover, then follow natural gravity turn
        if time_s < 12.0:
            dgamma = 0.0
        else:
            dgamma = -((g / v_safe) - (v_safe / (R_EARTH + max(h, 0.0)))) * math.cos(gamma)

        dm = -mdot
        return np.array([dh, dx, dv, dgamma, dm], dtype=float)

    hist = {k: [] for k in ("t", "h_km", "x_km", "v_km_s", "mach", "q_kpa", "g_load", "mass_kg")}

    while t <= t_end:
        # Apply clean 2.2-degree gravity-turn pitchover kick at t = 12 s
        if not pitched and t >= 12.0:
            state[3] -= math.radians(2.2)
            pitched = True

        # Drop Stage 1 dry mass at MECO + 2 s
        if not staged and t >= t_burn_1 + 2.0:
            state[4] -= m_dry_1
            staged = True

        h, x, v, gamma, m = state
        rho, p, a = us_standard_atmosphere(h)
        mach = v / a
        q_dyn = 0.5 * rho * v**2
        cd = drag_coefficient(mach)
        drag = q_dyn * cd * ref_area
        thrust, _ = thrust_and_mdot(t, p)
        g_load = (thrust - drag) / (m * G0)

        hist["t"].append(t)
        hist["h_km"].append(h / 1000.0)
        hist["x_km"].append(x / 1000.0)
        hist["v_km_s"].append(v / 1000.0)
        hist["mach"].append(mach)
        hist["q_kpa"].append(q_dyn / 1000.0)
        hist["g_load"].append(g_load)
        hist["mass_kg"].append(m)

        # RK4 Step
        k1 = derivatives(t, state)
        k2 = derivatives(t + 0.5 * dt, state + 0.5 * dt * k1)
        k3 = derivatives(t + 0.5 * dt, state + 0.5 * dt * k2)
        k4 = derivatives(t + dt, state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += dt

    for k in hist:
        hist[k] = np.array(hist[k])

    idx_maxq = int(np.argmax(hist["q_kpa"]))
    idx_meco = int(np.argmin(np.abs(hist["t"] - t_burn_1)))
    idx_seco = int(np.argmin(np.abs(hist["t"] - t_seco)))

    summary = {
        "liftoff_mass_kg": round(m0, 1),
        "liftoff_twr": round(t_sl_1 / (m0 * G0), 2),
        "max_q_kPa": round(float(hist["q_kpa"][idx_maxq]), 2),
        "max_q_time_s": round(float(hist["t"][idx_maxq]), 1),
        "max_q_altitude_km": round(float(hist["h_km"][idx_maxq]), 2),
        "max_q_mach": round(float(hist["mach"][idx_maxq]), 2),
        "meco_time_s": round(float(hist["t"][idx_meco]), 1),
        "meco_altitude_km": round(float(hist["h_km"][idx_meco]), 2),
        "meco_velocity_km_s": round(float(hist["v_km_s"][idx_meco]), 2),
        "seco_time_s": round(float(hist["t"][idx_seco]), 1),
        "seco_altitude_km": round(float(hist["h_km"][idx_seco]), 2),
        "seco_velocity_km_s": round(float(hist["v_km_s"][idx_seco]), 2),
        "peak_mach": round(float(np.max(hist["mach"])), 2),
        "peak_axial_g": round(float(np.max(hist["g_load"])), 2),
    }
    return hist, summary


def plot_telemetry(hist: dict, summary: dict) -> None:
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.5), dpi=180)
    fig.patch.set_facecolor("#FFFFFF")

    idx_maxq = int(np.argmax(hist["q_kpa"]))
    idx_meco = int(np.argmin(np.abs(hist["t"] - summary["meco_time_s"])))
    idx_seco = int(np.argmin(np.abs(hist["t"] - summary["seco_time_s"])))

    # Panel 1: Altitude vs Downrange
    ax = axes[0, 0]
    ax.set_facecolor("#F8FAFC")
    ax.plot(hist["x_km"], hist["h_km"], color="#0F766E", lw=2.3)
    ax.scatter(hist["x_km"][idx_maxq], hist["h_km"][idx_maxq], color="#DC2626", s=45, zorder=5, label=f"Max-Q ({summary['max_q_altitude_km']} km)")
    ax.scatter(hist["x_km"][idx_meco], hist["h_km"][idx_meco], color="#2563EB", s=45, zorder=5, label=f"MECO ({summary['meco_altitude_km']} km)")
    ax.scatter(hist["x_km"][idx_seco], hist["h_km"][idx_seco], color="#7C3AED", s=45, zorder=5, label=f"SECO ({summary['seco_altitude_km']} km)")
    ax.set_title("1. Gravity-Turn Flight Path", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Downrange Distance (km)", fontsize=9)
    ax.set_ylabel("Altitude (km)", fontsize=9)
    ax.grid(True, ls="--", alpha=0.45)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.95)

    # Panel 2: Velocity & Mach vs Time
    ax = axes[0, 1]
    ax.set_facecolor("#F8FAFC")
    l1 = ax.plot(hist["t"], hist["v_km_s"], color="#0F766E", lw=2.2, label="Velocity (km/s)")
    ax.set_xlabel("Mission Elapsed Time (s)", fontsize=9)
    ax.set_ylabel("Velocity (km/s)", fontsize=9, color="#0F766E")
    ax.tick_params(axis="y", labelcolor="#0F766E")
    ax.grid(True, ls="--", alpha=0.45)
    ax2 = ax.twinx()
    l2 = ax2.plot(hist["t"], hist["mach"], color="#EA580C", lw=1.8, ls="--", label="Mach Number")
    ax2.set_ylabel("Mach Number", fontsize=9, color="#EA580C")
    ax2.tick_params(axis="y", labelcolor="#EA580C")
    ax.set_title("2. Ascent Velocity & Mach Profile", fontsize=10.5, fontweight="bold", color="#0F172A")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left", framealpha=0.95)

    # Panel 3: Dynamic Pressure (Max-Q)
    ax = axes[1, 0]
    ax.set_facecolor("#F8FAFC")
    mask = hist["t"] <= summary["meco_time_s"] + 20.0
    ax.fill_between(hist["t"][mask], hist["q_kpa"][mask], color="#DC2626", alpha=0.14)
    ax.plot(hist["t"][mask], hist["q_kpa"][mask], color="#DC2626", lw=2.2)
    ax.scatter(summary["max_q_time_s"], summary["max_q_kPa"], color="#991B1B", s=50, zorder=5)
    ax.annotate(
        f"Max-Q: {summary['max_q_kPa']} kPa\n(t={summary['max_q_time_s']}s, M={summary['max_q_mach']})",
        xy=(summary["max_q_time_s"], summary["max_q_kPa"]),
        xytext=(summary["max_q_time_s"] + 22, summary["max_q_kPa"] * 0.82),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.2),
        fontsize=8,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FCA5A5"),
    )
    ax.set_title("3. Aerodynamic Dynamic Pressure (Max-Q)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Mission Elapsed Time (s)", fontsize=9)
    ax.set_ylabel("Dynamic Pressure q (kPa)", fontsize=9)
    ax.grid(True, ls="--", alpha=0.45)

    # Panel 4: Axial G-Load & Staging
    ax = axes[1, 1]
    ax.set_facecolor("#F8FAFC")
    ax.plot(hist["t"], hist["g_load"], color="#2563EB", lw=2.1, label="Axial Acceleration (g)")
    ax.axvline(summary["meco_time_s"], color="#64748B", ls=":", lw=1.3, label=f"Stage Sep ({summary['meco_time_s']}s)")
    ax.axvline(summary["seco_time_s"], color="#7C3AED", ls=":", lw=1.3, label=f"SECO ({summary['seco_time_s']}s)")
    ax.set_title("4. Axial G-Load & Two-Stage Burn Profile", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("Mission Elapsed Time (s)", fontsize=9)
    ax.set_ylabel("Axial Acceleration (g)", fontsize=9)
    ax.grid(True, ls="--", alpha=0.45)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.95)

    fig.suptitle(
        "Two-Stage Rocket Trajectory & Max-Q Simulation (RK4 + US Standard Atmosphere)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.97,
    )
    fig.text(
        0.5,
        0.015,
        f"Python + NumPy RK4 Solver | Liftoff TWR: {summary['liftoff_twr']} | Max-Q: {summary['max_q_kPa']} kPa | SECO: {summary['seco_altitude_km']} km @ {summary['seco_velocity_km_s']} km/s (Mach {summary['peak_mach']})",
        ha="center",
        fontsize=8.3,
        color="#475569",
    )
    plt.tight_layout(rect=[0.01, 0.035, 0.99, 0.94])
    plt.savefig("rocket_trajectory.png", dpi=180)
    print("Saved rocket_trajectory.png")


if __name__ == "__main__":
    history, metrics = simulate_launch()
    Path("trajectory_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    plot_telemetry(history, metrics)