# `roomba-jepa` — Sim-First Hybrid SLAM + Visual JEPA Vacuum Controller

A floor-level vectorized MLX Metal 3D raytraced apartment simulator reproducing **four LiDAR-blind physical failure modes** of consumer robot vacuums (**loose fringed rugs**, **floor clutter/cables**, **low furniture overhangs**, and **long thin `2.2 cm` flush sled-leg floor rails that high-center the chassis**) paired with a **Hybrid Dijkstra SLAM + `64×64` Visual JEPA Local Hazard MPC** controller.

## Architecture & Verified Results

- **Floor-Level 3D Raytracer ([sim.py](roomba/sim.py)):** Vectorized MLX Metal GPU raytracer (`24,426 FPS` @ `32×32`, `8,855 FPS` @ `64×64`, `3,270 FPS` @ `128×128`), camera at `z = 7.8 cm` (`-11°` pitch, `88°` FOV), `36`-ray 2D LiDAR at `z = 8.2 cm` (blind to `1.2 cm` rug, `1.8 cm` floor cables/socks, `2.2 cm` flush metal sled rail, and `9.2 cm` sofa overhang).
- **Visual JEPA World Model ([model.py](roomba/model.py)):** `512,378` parameters (`64×64` `CoordConv` visual encoder → `s ∈ ℝ²⁴`, differential-drive residual predictor `P(s_t, (v, ω))`, 1-step + 5-step inverse dynamics, VICReg, self-supervised failure replay (`33%` trap windows) + automatic `sqrt(N_neg/N_pos)` BCE weighting on logged onboard proprioception `[slip, I_brush, I_wheel/pitch, bump, wheel_drop]` — zero coordinates, zero hazard map). Cached to `~/.cache/roomba-jepa/`.

### Controlled `32×32` vs. `64×64` Resolution Ablation (All 4 LiDAR-Blind Traps Active)

| Controller | Direct Rail-Crossing High-Centers | 180-Step Total Traps | Rail High-Centers | Sofa Wedges | Cable Tangles | Rug Slips | Safe Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Q10-Style 2D LiDAR Baseline** | `14` | **`108`** | `6` | `—` | `—` | `—` | `50.0%` |
| **Hybrid SLAM + JEPA (`32×32`, `502K`)** | `12` | **`27`** | `23` | `4` | `0` | `0` | `44.6%` |
| **Hybrid SLAM + JEPA (`64×64`, `512K`)** | **`0`** | **`12`** (`9.0×` fewer) | **`1`** (`23×` fewer vs `32px`) | **`0`** | **`0`** | `11` | `41.3%` |

- **Frozen linear pose probe (`64×64`, zero coordinate labels):** `R²_xy = 0.8613`, `R²_yaw = 0.9187` (`70.6%` 5-step open-loop any-hazard accuracy).

## Quickstart

```bash
cd roomba-jepa
uv run roomba-jepa                # opens http://127.0.0.1:8769 (64x64 cached)
uv run roomba-jepa --img-size 32  # compare 32x32 cached model
uv run roomba-jepa --retrain      # retrain from scratch
```
