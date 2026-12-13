# `transformer-xray` — Interactive Logit Lens, Neurons, Heads & Live Ablation

A lightweight local web app that runs **`Qwen2.5-1.5B-Instruct-4bit`** live on Apple Silicon (MLX) and opens the lid on **every single layer (`L0..L27`)** in ~25–150ms.

## What you can inspect live
- **Residual Stream & Logit Lens (`E → L27`):** Watch `x_in → +Δ_attn → x_mid → +Δ_mlp → x_out` evolve layer by layer with Top-5 predictions, probabilities, and signed `1,536`-D tensor fingerprints.
- **Per-Head Attention Writes (`H0..H11`):** Exact decomposition `Δ_attn = Δ_H0 + … + Δ_H11` showing which token each head stared at, `‖Δ_Hi‖`, and which exact words each head pushed `+` / `-`.
- **Top Firing SwiGLU MLP Neurons (inside `8,960` neurons):** Live sparsity breakdown + the top 8 firing neurons and the exact vocabulary directions their `W_down` columns write onto the residual bus.
- **Full `T × T` Causal Attention Matrix:** Sentence-wide attention heatmap (toggle `Mean` or any individual head `H0..H11`).
- **Live "Pull the Plug" Ablation:** Mute any layer's Attention, MLP, whole layer, or single head `L.H` and see exact **Baseline vs Ablated** probability diffs in ~25ms.

## Quickstart

```bash
cd transformer-xray
uv run xray
```

Opens **`http://127.0.0.1:8765`** automatically (pass `--port 8765` or `--no-browser` if preferred).
