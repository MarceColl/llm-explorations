# `flat-jepa` — Multi-Room Procedural Flat + Recurrent Spatial JEPA (`8×8×16`)

A vectorized MLX Metal 4-room procedural apartment simulator with **closed/ajar/open hinged doors**, **2 animated roaming pets**, **pushable clutter**, and **all 4 LiDAR-blind physical traps** (loose fringed rug, floor cables/socks, low furniture overhang, and thin `2.2 cm` flush sled-leg floor rail), paired with a **Recurrent Spatial JEPA (`8×8×16` patch latents)** and a **`32×32` continuous Bayesian log-odds SLAM + boustrophedon coverage planner** trained across `900` procedurally randomized flats for **zero-shot generalization**.

## Architecture (`304,891` params, `~2.6 min` train on M4 Pro, cached to `~/.cache/flat-jepa/`)
- **Procedural 4-Room Metal Raytracer ([sim.py](flat/sim.py)):** Single compiled MLX Metal kernel rendering arbitrary `4m × 4m` 4-room flats (6 interior partition walls, 4 exact rotated hinged 3D door panels at `0°–90°`, 2 roaming 3D pets, pushable toys, tangling cables, loose fringed rug, `z = 9.2 cm` sofa overhang, `z = 2.2 cm` horizontal/vertical flush steel rail, and randomized wall palettes).
- **Recurrent Spatial JEPA ([model.py](flat/model.py)):**
  - `FlatSpatialEncoder`: `64×64` `CoordConv` RGB → **`s_enc ∈ ℝ^{8×8×16}`** spatial patch grid (preserves thin floor rails, ajar door edges, and small cables without global pooling collapse).
  - `SpatialBeliefCell`: gated `3×3` conv recurrent update `s_t = Fuse(P(s_{t-1}, a_{t-1}), s_enc)` using prediction residual `s_enc − s_pred` for moving-pet dynamics and blind-spot memory.
  - `FlatSpatialPredictor` (`3×3` residual conv dynamics) + `SpatialHazardHead` (spatial max+mean pool over 6 self-supervised onboard failure channels) + spatial channel VICReg + inverse dynamics + self-supervised failure replay.
- **Hybrid `32×32` Continuous Bayesian SLAM + Boustrophedon Planner:** Maintains persistent static log-odds (`rugs/cables/overhangs/rails`) + exponentially decaying dynamic log-odds (`moving pets`), room-first serpentine frontier sweeping, and line-of-sight pure-pursuit lookahead.

## Verified Zero-Shot Results on UNSEEN Randomized 4-Room Flats
- **4-Step Open-Loop Hazard Lookahead on `120` UNSEEN randomized flats (zero future frames):**
  - **`84.2%`** any-hazard accuracy · **`0.667` Flush-Rail F1** (`4.0×` higher than flat-latent `roomba-jepa` despite zero-shot generalization to moved/rotated rails!) · `0.500` Cable F1 · `0.462` Rug F1 · `0.400` Overhang F1.
- **250-Step Zero-Shot Multi-Room Clean (avg over 3 held-out flats `#9901–#9903`):**

| Controller | Safe Coverage | Total Traps | Flush Rail HC | Cable Tangles | Overhang Wedges | Rug Slips | Pet Hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Q10-Style 2D LiDAR Baseline** | `16.1%` | **`52.0`** | `35.3` | `15.0` | `0.0` | `0.0` | `1.7` |
| **Hybrid Bayesian SLAM + Recurrent JEPA** | **`18.1%`** | **`10.0`** (`5.2×` fewer) | **`2.3`** (`15.3×` fewer) | **`1.3`** (`11.5×` fewer) | `0.0` | `2.7` | `3.7` |

## Quickstart

```bash
cd flat-jepa
uv run flat-jepa             # opens http://127.0.0.1:8770 (cached weights)
uv run flat-jepa --retrain   # retrain across 900 randomized flats (~2.6 min)
```
