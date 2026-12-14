# `flat-jepa` — Multi-Room Procedural Flat + Recurrent Spatial JEPA (`8×8×24`, `1.13M` params)

A vectorized MLX Metal 4-room procedural apartment simulator with **closed/ajar/open hinged doors**, **2 animated roaming pets**, **pushable clutter**, and **all 4 LiDAR-blind physical traps** (loose fringed rug, floor cables/socks, low furniture overhang, and thin `2.2 cm` flush sled-leg floor rail), paired with a **`1.13M`-param Recurrent Spatial JEPA (`8×8×24` patch latents)** and a **`32×32` continuous Bayesian log-odds SLAM + boustrophedon coverage planner** trained across `1,800` procedurally randomized flats for **zero-shot generalization**.

## Architecture (`1,131,307` params, `6,500` steps across `1,800` random flats, cached to `~/.cache/flat-jepa/`)
- **Procedural 4-Room Metal Raytracer ([sim.py](flat/sim.py)):** Single compiled MLX Metal kernel rendering arbitrary `4m × 4m` 4-room flats (6 interior partition walls, 4 exact rotated hinged 3D door panels at `0°–90°`, 2 roaming 3D pets, pushable toys, tangling cables, loose fringed rug, `z = 9.2 cm` sofa overhang, `z = 2.2 cm` horizontal/vertical flush steel rail, and randomized wall palettes).
- **Recurrent Spatial JEPA ([model.py](flat/model.py)):**
  - `FlatSpatialEncoder`: `64×64` `CoordConv` residual CNN → **`s_enc ∈ ℝ^{8×8×24}`** spatial patch grid.
  - `SpatialBeliefCell`: gated 2-layer residual `3×3` conv recurrent update `s_t = Fuse(P(s_{t-1}, a_{t-1}), s_enc)` using prediction residual `s_enc − s_pred` for moving-pet dynamics and blind-spot memory.
  - `FlatSpatialPredictor` (3-layer residual `3×3` conv dynamics, `112` channels) + `SpatialHazardHead` (`64`-channel spatial `max + mean` pool over 6 self-supervised onboard failure channels) + spatial channel VICReg + inverse dynamics + self-supervised failure replay.
- **Camera-First Hybrid `32×32` Bayesian SLAM + Boustrophedon Planner:** Persistent static log-odds (`rugs/cables/overhangs/rails`) + exponentially decaying dynamic log-odds (`moving pets`), room-first serpentine frontier sweeping, line-of-sight lookahead, and camera-first forward CEM (`v ∈ [-0.10, 1.0]`, reserving full reverse for the 3-step proprioceptive escape reflex).

## Verified Zero-Shot Results on UNSEEN Randomized 4-Room Flats
- **4-Step Open-Loop Hazard Lookahead on `160` UNSEEN randomized flats (zero future frames):** **`85.6%`** any-hazard accuracy (`Overhang F1 = 0.727`, `Rug F1 = 0.455`).
- **250-Step Zero-Shot Multi-Room Clean (avg over 3 held-out flats `#9901–#9903`):**

| Controller | Safe Cov | Total Traps | Flush Rail HC | Cable Tangles | Overhang Wedges | Rug Slips | Pet Hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Q10-Style 2D LiDAR Baseline** | `16.1%` | **`52.0`** | `35.3` | `15.0` | `0.0` | `0.0` | `1.7` |
| **Hybrid JEPA v1 (`305K`, `8×8×16`)** | `18.1%` | `10.0` | `2.3` | `1.3` | `0.0` | `2.7` | `3.7` |
| **Hybrid JEPA v2 (`1.13M`, `8×8×24`, camera-first)** | **`19.1%`** | **`7.0`** (`7.4×` fewer) | **`1.7`** (`20.8×` fewer) | **`1.3`** (`11.5×` fewer) | `0.0` | `2.3` | **`1.7`** |

## Quickstart

```bash
cd flat-jepa
uv run flat-jepa             # opens http://127.0.0.1:8770 (cached 1.13M weights)
uv run flat-jepa --retrain   # retrain across 1,800 randomized flats (~15 min)
```
