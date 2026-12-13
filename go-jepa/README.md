# `go-jepa` — Playable 5×5 Go Driven by Spatial JEPA + Latent-Space MCTS + Self-Play

A compact **Spatial JEPA World Model** (`s ∈ ℝ^{5×5×24}`, `406,996` parameters) + **Latent-Space MCTS harness** + **MuZero-style batched self-play loop** on Apple Silicon (MLX).

- **No Go rules inside the search tree:** Once `GoEncoder` maps the real board to `s_0 ∈ ℝ^{5×5×24}`, MCTS runs PUCT simulations calling **only** `GoPredictor(s_parent, move, color) → ŝ_child` and `GoValuePolicyHead(ŝ_child)` (policy, winrate, continuous score margin, 25-cell territory ownership, and learned legality mask for depth `≥ 2`).
- **Batched Latent Self-Play (`16.1 games/s` on M4 Pro):** Runs `64` simultaneous Latent-MCTS games per Metal batch, applies `8×` dihedral board symmetry (`4,096` self-play games = `32,768` equivalent games across 16 generations), and distills MCTS visit distributions ($\pi_{\text{MCTS}}$), score margins, and final Chinese ownership maps.
- **Verified strength & latent fidelity (Gen 16):**
  - **40/40 (100%)** vs Gen 0 (`20/20` Black, `20/20` White) at `80` latent sims.
  - **20/20 (100%)** vs zero-noise greedy rules-based `tactical_policy` at `100` latent sims.
  - Per-step value MSE dropped from `0.570` (Gen 1) → **`0.128`** (Gen 16).
  - Frozen `3×3` read-only probe reaches **100.0%** on encoded `s_0` and **99.8%** on 1-step imagined `ŝ_1`.
- **Playable Web UI (`http://127.0.0.1:8767`):** Play Black vs. White (Gen 16 JEPA + Latent MCTS), run live `+1 Self-Play Generation` iterations, toggle **Visits / Policy / Ownership** overlays, view live **Score Est**, and inspect the 4-ply principal variation decoded from `s_0 → s_1 → s_2 → s_3 → s_4`.

## Quickstart

```bash
cd go-jepa
uv run go-jepa
# Or train fresh with 16 self-play generations:
uv run go-jepa --retrain --selfplay-gens 16
```
