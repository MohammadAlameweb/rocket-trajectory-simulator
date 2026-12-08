# Two-Stage Rocket Trajectory & Max-Q Simulator

A pure Python (`NumPy` + `Matplotlib`) 2D spherical-Earth launch vehicle trajectory simulator using a custom **4th-order Runge-Kutta (RK4)** integrator coupled with the **1976 US Standard Atmosphere**, **Mach-dependent transonic drag rise $C_D(M)$**, and **altitude-compensated thrust**.

## Physics Modeled
- **Atmosphere:** Full 7-layer 1976 US Standard Atmosphere up to 86 km + exponential upper-atmosphere decay
- **Aerodynamics:** Compressible transonic drag rise across subsonic, transonic ($M \approx 1.05$), and supersonic regimes
- **Propulsion & Staging:** Altitude-dependent nozzle thrust, mass-flow depletion, MECO, interstage coast, stage jettison, and Stage 2 burn to SECO
- **Flight Mechanics:** Curved-Earth gravity turn with inverse-square gravity $g(h) = \mu / (R_E + h)^2$

## Telemetry Output

<img src="rocket_trajectory.png" alt="Two-Stage Rocket Trajectory and Max-Q Telemetry" width="780">

## Quick Start

```bash
python rocket_sim.py
```
