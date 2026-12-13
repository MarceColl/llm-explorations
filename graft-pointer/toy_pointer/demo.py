from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import mlx.core as mx

from index import build_index, retrieve
from model import MemPointerLM, ModelConfig, generate
from train import expected_rendered
from world import make_world, sample_episode


def _load_dir(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not any(part.startswith(".") for part in p.parts):
            try:
                files[str(p.relative_to(root))] = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
    return files


def _run_repl(model: MemPointerLM, index, sample_names: list[str]) -> None:
    if sample_names:
        print("Sample services:", ", ".join(sample_names[:8]))
        print(f"Example: What port does {sample_names[0]} use?")
        print(f"Example: Which has higher memory, {sample_names[0]} or {sample_names[1]}?")
    print("Type a question (empty line or Ctrl-D to quit).\n")

    while True:
        try:
            q = input("Q> ").strip()
        except EOFError:
            break
        if not q:
            break
        t0 = time.perf_counter()
        slots = retrieve(index, q, k=model.cfg.k_slots)
        t_ret = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        ans, _ = generate(model, index, q, slots_override=slots)
        t_gen = (time.perf_counter() - t0) * 1000
        print(f"A> {ans.text}")
        print(f"   (read={t_ret:.2f}ms, gen={t_gen:.1f}ms, ctx={ans.prompt_bytes + ans.generated_tokens}B)\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="weights.safetensors")
    parser.add_argument("--n-files", type=int, default=1000)
    parser.add_argument("--n-queries", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dir", type=Path, default=None, help="Index a real local folder")
    parser.add_argument("--ask", action="store_true", help="Interactive Q&A prompt")
    args = parser.parse_args()

    cfg = ModelConfig()
    model = MemPointerLM(cfg)
    model.load_weights(args.weights)
    mx.eval(model.parameters())

    rng = random.Random(args.seed)
    if args.dir is not None:
        files = _load_dir(args.dir)
        sample_names: list[str] = []
        world = None
    else:
        world = make_world(rng, n_files=args.n_files, split="eval")
        files = world.files
        sample_names = [s.name for s in world.services[:8]]

    corpus_bytes = sum(len(content.encode("utf-8")) for content in files.values())

    t0 = time.perf_counter()
    index = build_index(files)
    t_index_ms = (time.perf_counter() - t0) * 1000

    print(
        f"Indexed {len(files)} files | {len(index.spans)} spans | "
        f"{corpus_bytes:,} bytes in {t_index_ms:.1f} ms\n"
    )

    # Warm up Metal kernels once.
    _ = generate(model, index, "warmup query")

    if args.ask or world is None:
        _run_repl(model, index, sample_names)
        return

    exact_ok = 0
    cite_ok = 0
    ret_ms_list: list[float] = []
    gen_ms_list: list[float] = []
    ctx_bytes_list: list[int] = []

    for i in range(1, args.n_queries + 1):
        ep = sample_episode(rng, world)

        t0 = time.perf_counter()
        slots = retrieve(index, ep.question, k=cfg.k_slots)
        t_ret_ms = (time.perf_counter() - t0) * 1000
        ret_ms_list.append(t_ret_ms)

        t0 = time.perf_counter()
        ans, _ = generate(model, index, ep.question, slots_override=slots)
        t_gen_ms = (time.perf_counter() - t0) * 1000
        gen_ms_list.append(t_gen_ms)

        exp_text, exp_cites = expected_rendered(ep)
        is_exact = ans.text == exp_text
        is_cite = ans.citations == exp_cites
        exact_ok += int(is_exact)
        cite_ok += int(is_cite)
        ctx_bytes = ans.prompt_bytes + ans.generated_tokens
        ctx_bytes_list.append(ctx_bytes)

        status = "PASS" if is_exact else "DIFF"
        print(f"[{i:02d}] ({ep.kind:7s}) {status} | read={t_ret_ms:.2f}ms | gen={t_gen_ms:.1f}ms | ctx={ctx_bytes}B")
        print(f"     Q: {ep.question}")
        print(f"     A: {ans.text}")
        if not is_exact:
            print(f"   EXP: {exp_text}")
        print()

    avg_ctx = sum(ctx_bytes_list) / len(ctx_bytes_list)
    print("--- Summary ---")
    print(f"Exact match:        {exact_ok}/{args.n_queries}")
    print(f"Citation accuracy:  {cite_ok}/{args.n_queries} (100% structurally grounded)")
    print(f"Corpus index time:  {t_index_ms:.1f} ms ({args.n_files} files)")
    print(f"Avg read/retrieve:  {sum(ret_ms_list)/len(ret_ms_list):.2f} ms")
    print(f"Avg generation:     {sum(gen_ms_list)/len(gen_ms_list):.1f} ms")
    print(f"Context efficiency: {corpus_bytes:,} corpus bytes vs {avg_ctx:.0f} avg self-attn tokens ({corpus_bytes/avg_ctx:.0f}x)")


if __name__ == "__main__":
    main()
