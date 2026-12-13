from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from graft.chunker import build_chunk_index, load_directory_chunks
from graft.extract import FieldSpec, format_repl_answer, load_schema

_ADAPTER_GLOB = "qwen_pointer*adapter*.safetensors"
DEFAULT_HF_REPO = "mcoll/graft-pointer-v6-qwen2.5-1.5b"
DEFAULT_HF_FILENAME = "qwen_pointer_v6_1_5b_s10_adapter.safetensors"


def discover_adapter(
    explicit: Path | None = None,
    search_dirs: Sequence[Path] | None = None,
    *,
    auto_download: bool = True,
) -> Path:
    """Resolve an explicit adapter path, GRAFT_ADAPTER env var, newest local file, or HF Hub default."""
    if explicit is not None:
        p = explicit.expanduser()
        if not p.exists():
            raise FileNotFoundError(f"Adapter not found: {p}")
        return p

    env_val = os.environ.get("GRAFT_ADAPTER")
    if env_val:
        p = Path(env_val).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"GRAFT_ADAPTER not found: {p}")
        return p

    dirs = search_dirs if search_dirs is not None else (Path("adapters"), Path("."), Path.home() / "Downloads")
    candidates: list[Path] = []
    for d in dirs:
        if d.is_dir():
            candidates.extend(p for p in d.glob(_ADAPTER_GLOB) if p.is_file())
    if candidates:
        return max(candidates, key=lambda p: p.stat().st_mtime)

    if auto_download and search_dirs is None:
        from huggingface_hub import hf_hub_download

        print(
            f"Downloading default v6 adapter from https://huggingface.co/{DEFAULT_HF_REPO} ...",
            file=sys.stderr,
        )
        return Path(hf_hub_download(repo_id=DEFAULT_HF_REPO, filename=DEFAULT_HF_FILENAME))

    raise FileNotFoundError(
        "No pointer adapter found in ./adapters, ., or ~/Downloads. Pass --adapter <file.safetensors>."
    )


def _load_mlx_stack(
    path: Path,
    adapter: Path,
    *,
    mlx_model_id: str | None = None,
    lines_per_chunk: int = 8,
    stride: int = 6,
    rerank: bool = False,
    min_relevance: float = 0.50,
) -> tuple[Any, Any, int, int]:
    from graft.mlx_extract import MLXPointerEngine

    t0 = time.perf_counter()
    engine = MLXPointerEngine(adapter, mlx_model_id=mlx_model_id)
    print(
        f"Loaded MLX 4-bit {engine.mlx_model_id} + {adapter.name} (span_layers={engine.span_layers}) "
        f"in {(time.perf_counter() - t0) * 1000:.0f}ms",
        file=sys.stderr,
    )

    t0 = time.perf_counter()
    chunks, n_files, total_bytes = load_directory_chunks(path, lines_per_chunk=lines_per_chunk, stride=stride)
    index = build_chunk_index(chunks)
    print(
        f"Indexed {n_files} files | {len(index.chunks)} chunks | {total_bytes:,}B "
        f"in {(time.perf_counter() - t0) * 1000:.1f}ms",
        file=sys.stderr,
    )

    active_index: Any = index
    if rerank:
        from graft.mlx_rerank import MLXReranker, RerankedIndex

        t0 = time.perf_counter()
        reranker = MLXReranker()
        active_index = RerankedIndex(index, reranker, fetch_k=16, min_relevance=min_relevance)
        print(
            f"Loaded {reranker.model_id} in {(time.perf_counter() - t0) * 1000:.0f}ms "
            f"(top-16 -> top-8, min_rel={min_relevance})",
            file=sys.stderr,
        )
    return engine, active_index, n_files, total_bytes


def _cmd_ask(args: argparse.Namespace) -> None:
    from graft.mlx_extract import extract_mlx

    adapter = discover_adapter(args.adapter)
    engine, active_index, n_files, total_bytes = _load_mlx_stack(
        args.path,
        adapter,
        mlx_model_id=args.mlx_model_id,
        lines_per_chunk=args.lines_per_chunk,
        stride=args.stride,
        rerank=args.rerank,
        min_relevance=args.min_relevance,
    )
    use_ansi = sys.stdout.isatty()
    compact = not args.verbose

    def answer_one(q: str) -> None:
        res = extract_mlx(
            engine,
            active_index,
            (FieldSpec("answer", q, "str"),),
            top_k=8 if args.rerank else args.top_k,
            use_rerank_scores=args.rerank,
            check_conflicts=not args.no_check_conflicts,
            conflict_threshold=args.conflict_threshold,
            max_new_tokens=args.max_new_tokens,
            min_coverage=0.0 if args.rerank else args.min_coverage,
            corpus_files=n_files,
            corpus_bytes=total_bytes,
        )
        print(format_repl_answer(res.fields[0], compact=compact, ansi=use_ansi))

    if args.question:
        answer_one(" ".join(args.question))
        return

    print("\nType a question (empty line or Ctrl-D to quit).\n")
    while True:
        try:
            q = input("Q> ").strip()
        except EOFError:
            break
        if not q:
            break
        answer_one(q)
        print()


def _cmd_extract(args: argparse.Namespace) -> None:
    from graft.mlx_extract import extract_mlx

    adapter = discover_adapter(args.adapter)
    engine, active_index, n_files, total_bytes = _load_mlx_stack(
        args.path,
        adapter,
        mlx_model_id=args.mlx_model_id,
        lines_per_chunk=args.lines_per_chunk,
        stride=args.stride,
        rerank=args.rerank,
        min_relevance=args.min_relevance,
    )
    schema = load_schema(args.schema)
    result = extract_mlx(
        engine,
        active_index,
        schema,
        top_k=8 if args.rerank else args.top_k,
        use_rerank_scores=args.rerank,
        check_conflicts=not args.no_check_conflicts,
        conflict_threshold=args.conflict_threshold,
        max_new_tokens=args.max_new_tokens,
        min_score=args.min_score,
        min_coverage=0.0 if args.rerank else args.min_coverage,
        corpus_files=n_files,
        corpus_bytes=total_bytes,
    )
    print(result.to_json(include_provenance=not args.data_only))

    if args.strict:
        failures = result.failures(schema)
        if failures:
            for msg in failures:
                print(f"STRICT FAILURE: {msg}", file=sys.stderr)
            sys.exit(1)


def _forward(module_name: str, extra_args: list[str], *, inject_adapter: bool = False) -> None:
    import importlib

    argv = list(extra_args)
    if inject_adapter and "--adapter" not in argv and "--build" not in argv and "-h" not in argv and "--help" not in argv:
        argv = ["--adapter", str(discover_adapter()), *argv]
    old_argv = sys.argv
    sys.argv = [f"graft {module_name.split('.')[-1]}", *argv]
    try:
        mod = importlib.import_module(module_name)
        mod.main()
    finally:
        sys.argv = old_argv


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="graft",
        description="Local Apple Silicon pointer-cited Q&A, conflict detection, and typed JSON extraction.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("path", type=Path, help="Folder or single file to query")
        p.add_argument("--adapter", type=Path, default=None, help="Pointer adapter .safetensors (auto-discovered if omitted)")
        p.add_argument("--mlx-model-id", type=str, default=None, help="Override MLX 4-bit base model repo")
        p.add_argument("--lines-per-chunk", type=int, default=8)
        p.add_argument("--stride", type=int, default=6)
        p.add_argument("--top-k", type=int, default=3)
        p.add_argument("--rerank", action="store_true", help="Enable Qwen3-Reranker-0.6B (top-16 -> top-8)")
        p.add_argument("--min-relevance", type=float, default=0.50)
        p.add_argument("--no-check-conflicts", action="store_true")
        p.add_argument("--conflict-threshold", type=float, default=0.5)
        p.add_argument("--max-new-tokens", type=int, default=64)
        p.add_argument("--min-coverage", type=float, default=0.0)

    p_ask = sub.add_parser("ask", help="Interactive REPL or one-shot grounded Q&A with conflict detection")
    add_common(p_ask)
    p_ask.add_argument("question", nargs="*", help="Optional one-shot question (omit for REPL)")
    p_ask.add_argument("--verbose", action="store_true", help="Show detailed timing and context token breakdown")

    p_ext = sub.add_parser("extract", help="Batched typed JSON extraction against a schema file")
    add_common(p_ext)
    p_ext.add_argument("--schema", type=Path, required=True, help="JSON schema file")
    p_ext.add_argument("--min-score", type=float, default=0.0)
    p_ext.add_argument("--data-only", action="store_true")
    p_ext.add_argument("--strict", action="store_true")

    sub.add_parser("wiki", help="Offline citing English Wikipedia oracle (Rust Tantivy + MLX 4-bit)", add_help=False)
    sub.add_parser("train", help="Train or resume QwenPointerLM adapter weights on GPU", add_help=False)

    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in ("wiki", "train"):
        cmd = raw[0]
        _forward(f"graft.{cmd}", raw[1:], inject_adapter=(cmd == "wiki"))
        return

    args = parser.parse_args(raw)
    if args.command == "ask":
        _cmd_ask(args)
    elif args.command == "extract":
        _cmd_extract(args)


if __name__ == "__main__":
    main()
