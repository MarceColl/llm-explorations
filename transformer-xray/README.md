# `transformer-xray` — Interactive Logit Lens & Residual Stream Inspector

A lightweight local web UI that runs **`Qwen2.5-1.5B-Instruct-4bit`** live on Apple Silicon (MLX) and lets you inspect **every single layer's input, Attention delta, post-attention mid state, MLP delta, and output** in ~100ms.

## What you can see live
- **Logit Lens (Layers `E → L27`):** Project every layer's residual vector through `RMSNorm + lm_head` to watch raw tokens turn into meaning and next-token predictions.
- **Direct Logit Attribution (`Δ_attn` vs `Δ_mlp`):** See which layers — and whether **Attention** or **MLP** — pushed the winning token up (`+`) or suppressed alternatives (`-`).
- **Attention Head Inspector (`Mean` + `H0..H11`):** See which earlier tokens each attention head is actually reading from.
- **Raw `1,536`-D Tensor Fingerprints:** Signed 48-slice heatmaps + `‖v‖`, `rms`, `min/max`, and cosine similarity for `x_in`, `Δ_attn`, `Δ_mlp`, and `x_out`.
- **Click any token** in the prompt strip (~10ms cached switch) or click **+ Step Token** to watch generation one token at a time.

## Quickstart

```bash
cd transformer-xray
uv run xray
```

Opens **`http://127.0.0.1:8765`** automatically (pass `--port 8765` or `--no-browser` if preferred).
