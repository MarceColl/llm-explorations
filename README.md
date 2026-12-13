# LLM Explorations

Hands-on experiments in language model architectures, grounding, and local inference on Apple Silicon.

## Projects

| Project | Summary | Highlights |
|---|---|---|
| [**`graft-pointer/`**](graft-pointer/) | Local **~1.1 GB** Apple Silicon pointer-cited external-memory LLM (`Qwen2.5-1.5B-Instruct-4bit` + [`124 MB` `v6` adapter](https://huggingface.co/mcoll/graft-pointer-v6-qwen2.5-1.5b)) for grounded Q&A, cross-document conflict detection, and batched typed JSON extraction. | **100% (45/45)** messy HTML extraction at **945 ms/page** · **9/10** adversarial cross-doc conflicts · **11/11** on 30K offline English Wikipedia (`tantivy` + `Qwen3-Reranker-0.6B`) |
| [**`transformer-xray/`**](transformer-xray/) | Interactive local web app for inspecting `Qwen2.5-1.5B-Instruct-4bit` layer-by-layer (`x_in → +Δ_attn → x_mid → +Δ_mlp → x_out`), Logit Lens, Direct Logit Attribution, per-head writes, SwiGLU neurons, live ablation, and 2D layer geometry. | ~25ms full 28-layer trace · exact Gram-Schmidt 2D plane + hyperplanes · zero-build stdlib + MLX |
| [**`toy-jepa/`**](toy-jepa/) | Minimal bouncing-ball **JEPA world model** in MLX trained purely from raw `32×32` pixels (zero coordinates, zero pixel decoder) with interactive latent-space MPC planning, wall-bounce rollouts, energy landscape heatmap, and unfolded latent manifold PCA. | Trains in **~9s** on M4 Pro · frozen linear probe **`R² = 0.96`** on `(x, y)` · **3.5ms** latent MPC planning |
| [**`go-jepa/`**](go-jepa/) | Playable `5×5` Go driven by a **Spatial JEPA World Model** (`s ∈ ℝ^{5×5×16}`, `222K` params) and a **Latent-Space MCTS harness** that encodes the board once and searches purely via `Predictor(s, move)` with zero Go rules inside the tree. | Trains in **~24s** on M4 Pro · **10/10** vs random, **9/10** vs greedy tactical bot (`~79 ms/move`) · live 4-ply latent thought viewer |

---

Each subdirectory is a self-contained project with its own `README.md`, `pyproject.toml`, and runnable examples.
