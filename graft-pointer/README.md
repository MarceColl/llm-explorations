# `graft` — Local Pointer-Cited Grounded Search & Extraction

Point a **~1.1 GB** Apple Silicon model (`Qwen2.5-1.5B-Instruct-4bit` + a `125 MB` pointer adapter) at any folder, HTML file, codebase, or offline English Wikipedia mirror and get:

- **Exact `[file:line]` citations** with deterministic sentence & span highlighting
- **Hard abstention (`NOT FOUND`)** instead of hallucinations when the corpus doesn't contain the answer
- **Cross-document conflict detection** (flags real contradictions like `30 days` vs `60 days` while ignoring non-conflicts like `15 min` vs `900s`)
- **Batched typed JSON extraction** (`str`, `int`, `float`, `bool`, `list[str]`) with provenance

No vector database, no cloud upload, no re-indexing pipeline — **pull, not push**.

---

## Architecture

```
  Folder / HTML / Code / Tantivy Index
                 │  BM25 (+ optional Qwen3-Reranker-0.6B: top-16 → top-8)
                 ▼
       [Top-K Chunks (K=8)]
                 │
   ┌─────────────┴───────────────────────────┐
   │  Stage 1: Pointer Locate (1 forward)    │
   │  Frozen Qwen layers 0..S-1 encode slots │
   │  6 Gated Cross-Attn layers + Cite Head  │
   │  → P(abstain) + exact slot pointer prob │
   └─────────────┬───────────────────────────┘
                 │  top-k candidate slots
   ┌─────────────▼───────────────────────────┐
   │  Stage 2: Base Exact Read + Judge (MLX) │
   │  Unmodified frozen 4-bit Qwen w/ shared │
   │  KV caches → verbatim answer + conf     │
   │  1-pass Contextual Conflict Judge (Y/N) │
   └─────────────────────────────────────────┘
```

- **Stage 1 (`QwenPointerLM`)**: Grafts 6 gated cross-attention layers, a bilinear slot pointer head (`cite_q · slot_keys`), and post-encoder LoRA onto frozen Qwen. A single forward pass scores all candidate slots and `P(abstain)`.
- **Stage 2 (`MLXPointerEngine`)**: Disables LoRA/cross-attention and runs unmodified frozen `Qwen2.5-1.5B-Instruct-4bit` with deduplicated KV caches to read exact spans verbatim and judge cross-file contradictions in 1 forward pass.

---

## Quickstart (Apple Silicon / MLX)

No manual model downloads needed — on first run `graft` automatically downloads the **`v6`** adapter (`124 MB`) from Hugging Face Hub ([`mcoll/graft-pointer-v6-qwen2.5-1.5b`](https://huggingface.co/mcoll/graft-pointer-v6-qwen2.5-1.5b)) alongside `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (`880 MB`). *(Or place a local `.safetensors` in `./adapters/` / `~/Downloads/`, or pass `--adapter <path>`.)*

### 1. Live cross-document conflict demo
```bash
uv run --extra mlx graft ask examples/conflict_demo
```
Try asking:
- `What is the Stripe API rate limit?` → flags `CONFLICT` (`[README.md]` `120 requests per second` vs `[stripe_utils.py]` `80`)
- `How long is the free trial?` → flags `CONFLICT` (`[README.md]` `14-day` vs `[plans_constants.py]` `30`)
- `What is the liability cap for data breaches?` → flags `CONFLICT` (`[MSA_2024.md]` `12 months` vs `[SOW_2025.md]` `unlimited`)
- `What is the governing law?` → `ok` (`Delaware` across both contracts, no false conflict)

### 2. Query any local folder or codebase
```bash
# Fast lexical mode (~300ms/query)
uv run --extra mlx graft ask /path/to/repo

# With Qwen3-Reranker-0.6B (~1.1s/query, strongest recall & abstention)
uv run --extra mlx graft ask /path/to/repo --rerank
```

### 3. Batched typed JSON extraction
```bash
uv run --extra mlx graft extract /path/to/page.html --schema schema.json
```

### 4. Offline 30K English Wikipedia oracle (425 MB / 440K chunks, Rust Tantivy mmap)
```bash
# Build index once (~5s after parquet download)
uv run --extra all graft wiki --index-dir ./wiki_30k_index --build

# Interactive Q&A (opens mmap index in ~4ms)
uv run --extra all graft wiki --index-dir ./wiki_30k_index --rerank --compact
```

---

## Verified Benchmarks (M4 Pro, 48 GB)

| Benchmark | Model / Mode | Score | Latency | Peak RAM |
|---|---|---|---|---|
| **5 Messy HTML Listings (45 typed fields)** | **`v6 1.5B` (`span_layers=10`) MLX 4-bit** | **100.0% (45/45)** | **945 ms / page** | ~1.1 GB |
| **5 Messy HTML Listings (45 typed fields)** | `v5 1.5B` (`span_layers=2`) MLX 4-bit | 95.6% (43/45) | 1,078 ms / page | ~1.1 GB |
| **5 Messy HTML Listings (45 typed fields)** | `v5 1.5B` (`span_layers=2`) PyTorch MPS | 97.8% (44/45) | 2,890 ms / page | ~3.2 GB |
| **Adversarial Cross-Doc Conflicts (10 cases)** | **`v6 1.5B` (`span_layers=10`) MLX 4-bit** | **9/10** | **370 ms / case** | ~1.1 GB |
| **Adversarial Cross-Doc Conflicts (10 cases)** | `v5 1.5B` (`span_layers=2`) MLX 4-bit | 8/10 | 376 ms / case | ~1.1 GB |
| **30K English Wikipedia Stress Suite (11 queries)** | `1.5B` + `Qwen3-Reranker-0.6B` | **11/11 (100%)** | ~1.0–1.2 s / q | ~1.8 GB |
| **Stage-1 Pointer Locate only (1 query, 8 slots)** | `v5` (`span_layers=2`) / `v6` (`span_layers=10`) | — | **48.8 ms** / **112.4 ms** | ~1.1 GB |

*(Training details for Colab L4 / A100 live in [COLAB.md](COLAB.md).)*

---

## Project Layout

- [graft/model.py](graft/model.py) — `QwenPointerLM` architecture (PyTorch training & MPS inference)
- [graft/mlx_extract.py](graft/mlx_extract.py) — Native Apple Silicon MLX 4-bit batched engine + shared KV caches
- [graft/mlx_rerank.py](graft/mlx_rerank.py) — `Qwen3-Reranker-0.6B` neural reranker (`top-16 → top-8`)
- [graft/chunker.py](graft/chunker.py) — Line-preserving HTML/Markdown/code chunker + structural breadcrumbs + BM25
- [graft/tantivy_index.py](graft/tantivy_index.py) — Disk-persisted Rust `tantivy` mmap index
- [graft/extract.py](graft/extract.py) — Typed parsers, provenance schema, deterministic sentence highlighter
- [graft/cli.py](graft/cli.py) — Unified `graft` CLI (`ask`, `extract`, `wiki`, `train`)
- [graft/train.py](graft/train.py) & [graft/data.py](graft/data.py) — 6-dataset training mix & Colab trainer
- [examples/conflict_demo/](examples/conflict_demo/) — Runnable 5-file cross-document contradiction demo
- [examples/legal_case/](examples/legal_case/) — Realistic 8-document litigation case folder (MSA, SOW, Complaint, Answer, Emails, Deposition, Related Cases Memo, Damages) + [examples/legal_case_schema.json](examples/legal_case_schema.json)
- [toy_pointer/](toy_pointer/) — Early from-scratch pointer-network prototype (`demo.py`, `model.py`, `train.py`, `world.py`)
