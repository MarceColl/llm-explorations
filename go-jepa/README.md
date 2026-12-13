# `go-jepa` — Playable 5×5 Go Driven by Spatial JEPA + Latent-Space MCTS + Self-Play

A compact **Spatial JEPA World Model** (`s ∈ ℝ^{5×5×16}`, `227,159` parameters) + **Latent-Space MCTS harness** + **MuZero-style batched self-play loop** on Apple Silicon (MLX).

- **No Go rules inside the search tree:** Once `GoEncoder` maps the real board to `s_0 ∈ ℝ^{5×5×16}`, MCTS runs PUCT simulations calling **only** `GoPredictor(s_parent, move, color) → ŝ_child` and `(Policy, Value) = GoValuePolicyHead(ŝ_child)`.
- **Batched Latent Self-Play (`12.2 games/s` on M4 Pro):** Runs `32` simultaneous Latent-MCTS games per Metal batch, applies `8×` dihedral board symmetry, and distills MCTS visit distributions ($\pi_{\text{MCTS}}$) + exact game outcomes into the world model.
- **Verified strength & latent fidelity (Gen 5 after 800 self-play games):**
  - Beats Gen 0 head-to-head **37/40 (92.5%)** (`20/20` as Black, `17/20` as White, `~+436 Elo`).
  - Frozen `3×3` read-only probe reaches **100.0%** on encoded `s_0` and **99.3%** on 1-step imagined `ŝ_1`.
- **Playable Web UI (`http://127.0.0.1:8767`):** Play Black vs. White (Gen 5 JEPA + Latent MCTS), run live `+1 Self-Play Generation` iterations from the browser, toggle MCTS Visit / Policy Prior overlays, and inspect the 4-ply principal variation decoded from `s_0 → s_1 → s_2 → s_3 → s_4`.

## Quickstart

```bash
cd go-jepa
uv run go-jepa
# Or train fresh with 5 self-play generations:
uv run go-jepa --retrain --selfplay-gens 5
```
