# LLM Explorations

Hands-on experiments in language model architectures, grounding, and local inference on Apple Silicon.

## Projects

| Project | Summary | Highlights |
|---|---|---|
| [**`graft-pointer/`**](graft-pointer/) | Local **~1.1 GB** Apple Silicon pointer-cited external-memory LLM (`Qwen2.5-1.5B-Instruct-4bit` + [`124 MB` `v6` adapter](https://huggingface.co/mcoll/graft-pointer-v6-qwen2.5-1.5b)) for grounded Q&A, cross-document conflict detection, and batched typed JSON extraction. | **100% (45/45)** messy HTML extraction at **945 ms/page** · **9/10** adversarial cross-doc conflicts · **11/11** on 30K offline English Wikipedia (`tantivy` + `Qwen3-Reranker-0.6B`) |
| [**`transformer-xray/`**](transformer-xray/) | Interactive local web app for inspecting `Qwen2.5-1.5B-Instruct-4bit` layer-by-layer (`x_in → +Δ_attn → x_mid → +Δ_mlp → x_out`), Logit Lens, Direct Logit Attribution, and per-head attention weights. | ~100ms full 28-layer trace · ~10ms cached token switching · zero-build stdlib + MLX server |

---

Each subdirectory is a self-contained project with its own `README.md`, `pyproject.toml`, and runnable examples.
