# `go-jepa` — Playable 5×5 & 9×9 Go Driven by Spatial JEPA + Latent-Space MCTS + Self-Play

A **Spatial JEPA World Model** + **Latent-Space MCTS harness** + **MuZero-style batched self-play loop** on Apple Silicon (MLX), supporting both **`5×5`** (`407K` params, `s ∈ ℝ^{5×5×24}`) and **`9×9`** (`1.57M` params, `s ∈ ℝ^{9×9×32}` with KataGo-style global-pooled ResBlocks).

- **No Go rules inside the search tree:** Once `GoEncoder` maps the real board to $s_0$, MCTS runs PUCT simulations calling **only** `GoPredictor(s_parent, move, color) → ŝ_child` and `GoValuePolicyHead(ŝ_child)` (policy, winrate, continuous score margin, per-cell territory ownership, and learned legality mask for depth `≥ 2`).
- **Resumable Batched Self-Play (`go-jepa-train`):**
  - Compiled `float16` shadow inference (`FastInferRunner`) fusing `GoPredictor`, `GoValuePolicyHead`, learned legality mask, GPU-side `argpartition` top-`K`, and `softmax` with power-of-two batch bucketing.
  - **Virtual-Loss multi-leaf MCTS batching** (`vl_batch = 4`), `128` parallel games per batch, O(1) non-suicide `legal_actions`, and `8×` dihedral symmetry.
  - **True AMP training** (`fp32` master weights + `bf16` compute inside `mx.compile` + native `optim.cosine_decay` + `mx.async_eval` pipelining) with a persisted sliding replay buffer (`_buffer.npz`).
  - **Anti-regression safeguards:** `75%` mirror + `25%` historical league opponents, plus **Champion Gating** (promote `≥ 55%`, auto-rollback `< 37.5%`).
- **Verified results (M4 Pro):**
  - **`5×5` Gen 16 (`4,096` games):** **40/40 (100%)** vs Gen 0 · **20/20 (100%)** vs greedy tactical bot · per-step value MSE `0.570 → 0.128` · frozen probe **100.0% (`s₀`) / 99.8% (`ŝ₁`)**.
  - **`9×9` (`1.57M` params, `5.5` komi):** **`3.8` full Latent-MCTS games/sec** (`~69s/gen`, **`2.1×`** faster than baseline) · Champion Gen 10 beats Gen 0 **19/24 (79.2%, 12/12 Black)** · frozen probe **100.0% (`s₀`) / 99.6% (`ŝ₁`)**.
- **Playable Web UI (`http://127.0.0.1:8767`):** Play Black vs. White, toggle **Visits / Policy / Ownership** overlays, view live **Score Est** and 4-ply latent principal variation (`s_0 → s_4`), and watch self-play generations hot-reload live.

## Quickstart

```bash
cd go-jepa
# Launch 9x9 web UI (loads checkpoint & auto-reloads new generations live)
uv run go-jepa --board-size 9

# Run / resume long 9x9 self-play training in parallel (saves atomically every gen)
uv run go-jepa-train --board-size 9 --gens 50

# Or play the 5x5 Gen 16 model:
uv run go-jepa --board-size 5
```
