# `go-jepa` — Playable 5×5 Go Driven by Spatial JEPA + Latent-Space MCTS

A compact **Spatial JEPA World Model** (`s ∈ ℝ^{5×5×16}`, `221,875` parameters) + **Latent-Space MCTS harness** trained from scratch on Apple Silicon (MLX) in ~24 seconds.

- **No Go rules inside the search tree:** Once `GoEncoder` maps the real board to `s_0 ∈ ℝ^{5×5×16}`, MCTS runs `120` PUCT simulations calling **only** `GoPredictor(s_parent, move) → ŝ_child` and `(Policy, Value) = GoValuePolicyHead(ŝ_child)`.
- **Verified strength:** Beats a random player **10/10** and a zero-noise rules-based tactical bot **9/10** at `~79 ms/move` on M4 Pro.
- **Playable Web UI (`http://127.0.0.1:8767`):** Play Black vs. White (JEPA + Latent MCTS), run JEPA vs. JEPA, toggle MCTS Visit / Policy Prior overlays, load tactical presets, and inspect the 4-ply principal variation decoded from `s_0 → s_1 → s_2 → s_3 → s_4` via a frozen read-only linear probe.

## Quickstart

```bash
cd go-jepa
uv run go-jepa
```
