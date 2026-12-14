# `roomba-jepa` — Sim-First Hybrid SLAM + Visual JEPA Vacuum Controller

A floor-level vectorized MLX Metal 3D raytraced apartment simulator reproducing the exact physical failure modes of LiDAR-only robot vacuums (**loose fringed rugs**, **floor clutter/cables**, and **low furniture overhangs that wedge the LiDAR turret**) paired with a **Hybrid Dijkstra SLAM + Visual JEPA Local Hazard MPC** controller.

## Architecture & Verified Results

- **Floor-Level 3D Raytracer ([sim.py](roomba/sim.py)):** `42,114 FPS` at `32×32` (`3,452 FPS` at `128×128`), camera at `z = 7.8 cm` (`-11°` pitch, `88°` FOV), `36`-ray 2D LiDAR at `z = 8.2 cm` (blind to `z = 1.2 cm` loose rug, `z = 1.8 cm` floor cables/socks, and `z = 9.2 cm` low sofa overhang that wedges the `10.5 cm` turret with `bumper = OFF`).
- **Visual JEPA World Model ([model.py](roomba/model.py)):** `501,881` parameters (`CoordConv` visual encoder on `32×32` RGB → `s ∈ ℝ²⁴`, differential-drive residual predictor `P(s_t, (v, ω))`, 1-step + 5-step inverse dynamics, VICReg, and self-supervised proprioceptive hazard head trained strictly from onboard wheel-slip / brush-current / drive-current / IMU-pitch logs — zero world coordinates, zero hazard map). Trains in **`67.7s`** on M4 Pro and caches to `~/.cache/roomba-jepa/`.
- **Emergent Geometry & Hazard Prediction (zero coordinate supervision):**
  - Frozen linear pose probe on `s₀`: **`R²_xy = 0.9205`**, **`R²_yaw = 0.8820`**.
  - Direct calibrated hazard detection from pixels: `0.98–0.99` on traps (`wedge = 0.98`, `rug_slip = 0.99`, `cable_tangle = 0.99`), `0.00–0.04` on open corridors.
  - 5-step open-loop lookahead hazard prediction (zero future frames): `76.9%` any-hazard accuracy (`Rug Slip F1 = 0.743`, `Cable Tangle F1 = 0.681`, `Wedge F1 = 0.545`).
- **180-Step Head-to-Head Apartment Cleaning Benchmark (same apartment & start):**
  - **Q10-Style 2D LiDAR Baseline:** `43.8%` safe floor coverage · **`106` traps** (`88` wedges, `18` tangles, `0` slips, `5` bumps).
  - **Hybrid SLAM + Visual JEPA Local MPC:** **`54.2%` safe floor coverage** · **`14` traps** (`13` wedges, **`0` tangles**, `1` slip, `1` bump — **`7.6×` fewer traps**).

## Quickstart

```bash
cd roomba-jepa
uv run roomba-jepa             # opens http://127.0.0.1:8769
uv run roomba-jepa --retrain   # retrain from scratch (~68s)
```
