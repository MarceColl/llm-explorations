# `nav3d-jepa` — First-Person 3D Camera Simulator + Pixel-Only Visual JEPA

A real-time vectorized 3D raytraced room simulator (`(x, y, z, yaw)` 3D camera with textured walls, central 3D monolith, 4 shaded 3D landmark spheres, and perspective floor/ceiling) paired with a **pixel-only 24D Visual JEPA world model** in Apple Silicon MLX.

## Key Properties

- **Zero 3D coordinates during training:** JEPA (`490K` params, `CoordConv` CNN encoder + residual latent dynamics predictor + self-supervised 1-step & 5-step inverse dynamics heads + VICReg) observes **only** raw `32×32` first-person RGB camera frames and egocentric 3D motor commands `(fwd, turn_yaw, climb_z)` — no pose labels, no depth map, no pixel decoder.
- **Verified Emergent 3D Geometry (frozen read-only probes, zero gradient into JEPA):**
  - Frozen MLP probe on $s_0 = \text{Encoder}(\text{RGB})$: **`R²_xyz = 0.914`** (`x = 0.912`, `y = 0.899`, `z = 0.976`, `0.077` MAE), **`R²_yaw = 0.971`** (`6.2°` MAE).
  - Frozen linear probe on $s_0$: **`R²_xyz = 0.803`** (`z = 0.978`), **`R²_yaw = 0.943`** (`9.2°` MAE).
  - **8-step open-loop latent rollout** (encode frame 0 once, roll `Predictor` 8 times with zero camera frames): **`R²_xyz = 0.899`** (`0.102` MAE), **`8.0°`** yaw MAE.
- **Pure Pixel-Space Visual MPC (`CEM` in $\mathbb{R}^{24}$):** Given only `current_rgb` and `goal_rgb`, plans 14-step 3D action sequences in latent space — turning 180°, climbing over (`z > 0.68`) or detouring around the solid central monolith (`Cross-Monolith + 180° Turn + Climb` solved in **18 steps**, `0.119` 3D error, `12.6°` yaw error).
- **Vectorized MLX Metal Raytracer:** **`55,587 FPS`** at `32×32` (`11,036 FPS` at `96×96`); trains from scratch in **`~83s`** on Apple Silicon M4 Pro and caches weights to `~/.cache/nav3d-jepa/` for instant restarts.

## Quickstart

```bash
cd nav3d-jepa
uv run nav3d-jepa              # opens http://127.0.0.1:8768
uv run nav3d-jepa --retrain    # retrain from scratch (~83s)
```
