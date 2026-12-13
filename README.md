# LLM Explorations

Hands-on experiments in language model architectures, grounding, and local inference on Apple Silicon.

## Projects

| Project | Summary | Highlights |
|---|---|---|
| [**`graft-pointer/`**](graft-pointer/) | Local **~1.1 GB** Apple Silicon pointer-cited external-memory LLM (`Qwen2.5-1.5B-Instruct-4bit` + [`124 MB` `v6` adapter](https://huggingface.co/mcoll/graft-pointer-v6-qwen2.5-1.5b)) for grounded Q&A, cross-document conflict detection, and batched typed JSON extraction. | **100% (45/45)** messy HTML extraction at **945 ms/page** · **9/10** adversarial cross-doc conflicts · **11/11** on 30K offline English Wikipedia (`tantivy` + `Qwen3-Reranker-0.6B`) |
| [**`transformer-xray/`**](transformer-xray/) | Interactive local web app for inspecting `Qwen2.5-1.5B-Instruct-4bit` layer-by-layer (`x_in → +Δ_attn → x_mid → +Δ_mlp → x_out`), Logit Lens, Direct Logit Attribution, per-head writes, SwiGLU neurons, live ablation, and 2D layer geometry. | ~25ms full 28-layer trace · exact Gram-Schmidt 2D plane + hyperplanes · zero-build stdlib + MLX |
| [**`toy-jepa/`**](toy-jepa/) | Minimal bouncing-ball **JEPA world model** in MLX trained purely from raw `32×32` pixels (zero coordinates, zero pixel decoder) with interactive latent-space MPC planning, wall-bounce rollouts, energy landscape heatmap, and unfolded latent manifold PCA. | Trains in **~9s** on M4 Pro · frozen linear probe **`R² = 0.96`** on `(x, y)` · **3.5ms** latent MPC planning |
| [**`go-jepa/`**](go-jepa/) | Playable `5×5` (`407K` params) & `9×9` (`1.57M` params, global-pooled ResBlocks) Go driven by a **Spatial JEPA World Model**, **Latent-Space MCTS** (zero Go rules inside search; learned legality, score-margin, and ownership heads), and a **resumable MuZero-style self-play trainer** (`go-jepa-train`) with live UI hot-reload. | `5×5` Gen 16: **40/40 vs Gen 0 & 20/20 vs tactical bot**, probe **100.0% / 99.8%** · `9×9`: `s ∈ ℝ^{9×9×32}`, **100.0% / 98.6%** probe at Gen 1, live 50-gen background training |

---

Each subdirectory is a self-contained project with its own `README.md`, `pyproject.toml`, and runnable examples.
