# `toy-jepa` — Bouncing-Ball World Model in MLX

A minimal, self-contained **Joint-Embedding Predictive Architecture (JEPA)** trained purely from raw `32×32` pixel frames on Apple Silicon (MLX) in ~15 seconds — **zero coordinates given during training, zero pixel reconstruction decoder**.

## What it demonstrates live
- **Pure latent-space training (`R^32`):** CNN encoder + EMA target encoder + VICReg anti-collapse regularizer + 6-step unrolled residual predictor $P(s_t, a_t) \to \hat{s}_{t+1}$.
- **Emergent physics (`R²` linear probe):** After freezing the encoder, a single linear probe recovers `(x, y)` and `(vx, vy)` purely from the learned 32-D latent state.
- **Open-loop wall-bounce rollouts:** Compare real 2D physics against pure latent-space rollouts (including elastic wall bounces with zero future pixels).
- **Click-to-plan Energy MPC:** Click anywhere in the arena to encode a pixel goal $s_{\text{goal}}$ and watch CEM optimize action trajectories purely by minimizing $\| \hat{s}_H - s_{\text{goal}} \|_2^2$ in $\mathbb{R}^{32}$.
- **Live Energy Landscape & 32-D Manifold PCA:** Inspect the spatial energy valley around the ball's momentum path and the unfolded 2D coordinate grid discovered inside $\mathbb{R}^{32}$.

## Quickstart

```bash
cd toy-jepa
uv run toy-jepa
```

Trains from scratch in ~15 seconds on Apple Silicon and opens **`http://127.0.0.1:8766`**.
