from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from graft.chunker import build_chunk_index, load_directory_chunks, retrieve_chunks
from graft.model import GraftConfig, QwenPointerLM, config_from_adapter, generate_graft


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query any local folder with QwenPointerLM")
    parser.add_argument("--dir", type=Path, required=True, help="Folder of markdown/code/text files")
    parser.add_argument("--adapter", type=Path, default=Path("qwen_pointer_adapter.safetensors"))
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--lines-per-chunk", type=int, default=8)
    parser.add_argument("--stride", type=int, default=6)
    args = parser.parse_args()

    device = _pick_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"Loading {args.model_id} + {args.adapter} on {device}...")

    cfg = config_from_adapter(args.adapter, GraftConfig(model_id=args.model_id))
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    model = QwenPointerLM(cfg).to(device=device, dtype=dtype)
    model.load_adapter(args.adapter)
    model.eval()

    t0 = time.perf_counter()
    chunks, n_files, total_bytes = load_directory_chunks(
        args.dir, lines_per_chunk=args.lines_per_chunk, stride=args.stride
    )
    index = build_chunk_index(chunks)
    t_index_ms = (time.perf_counter() - t0) * 1000
    print(
        f"Indexed {n_files} files | {len(index.chunks)} chunks | "
        f"{total_bytes:,} bytes in {t_index_ms:.1f} ms\n"
    )
    print("Type a question (empty line or Ctrl-D to quit).\n")

    while True:
        try:
            q = input("Q> ").strip()
        except EOFError:
            break
        if not q:
            break

        t0 = time.perf_counter()
        slots = retrieve_chunks(index, q, k=cfg.k_slots)
        t_ret_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        ans, _ = generate_graft(model, tokenizer, index, q, slots_override=slots)
        t_gen_ms = (time.perf_counter() - t0) * 1000

        ctx_toks = ans.prompt_tokens + ans.generated_tokens
        print(f"A> {ans.text}")
        print(
            f"   (read={t_ret_ms:.2f}ms, gen={t_gen_ms:.0f}ms, "
            f"ctx={ctx_toks} toks vs {total_bytes:,}B corpus)\n"
        )


if __name__ == "__main__":
    main()
