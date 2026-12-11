from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

from graft.chunker import Chunk
from graft.extract import FieldSpec, format_highlighted_excerpt
from graft.tantivy_index import TantivyChunkIndex

WIKI_SHARD_URL = "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.en/train/0.parquet"
_SLUG_RE = re.compile(r"[^\w.-]+")


def _article_chunks(title: str, text: str, *, paras_per_chunk: int = 2) -> list[Chunk]:
    """Split a Wikipedia article into clean paragraph chunks with title scope breadcrumb."""
    slug = _SLUG_RE.sub("_", title.strip()).strip("_")[:64] or "article"
    fname = f"{slug}.wiki"
    paras = [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 30]
    if not paras:
        return []
    out: list[Chunk] = []
    for i in range(0, len(paras), paras_per_chunk):
        batch = paras[i : i + paras_per_chunk]
        body = "\n\n".join(batch)
        if len(body) > 900:
            body = body[:900].rsplit(" ", 1)[0]
        out.append(
            Chunk(
                file=fname,
                line_start=i + 1,
                line_end=i + len(batch),
                text=body,
                context=title.strip(),
            )
        )
    return out


def build_wiki_index(
    index_dir: Path,
    *,
    n_articles: int = 30_000,
    cache_dir: Path = Path("/tmp/wiki_parquet_cache"),
) -> dict[str, object]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / "en_train_0.parquet"

    if not parquet_path.exists():
        print(f"Downloading English Wikipedia shard 0 -> {parquet_path} ...", file=sys.stderr)
        t0 = time.perf_counter()
        req = urllib.request.Request(WIKI_SHARD_URL, headers={"User-Agent": "graft-wiki/1.0"})
        with urllib.request.urlopen(req) as resp, open(parquet_path, "wb") as out:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
        print(
            f"Downloaded {parquet_path.stat().st_size / 1e6:.1f} MB in {time.perf_counter() - t0:.1f}s",
            file=sys.stderr,
        )

    t0 = time.perf_counter()
    table = pq.read_table(parquet_path, columns=["title", "text"])
    titles = table["title"].to_pylist()
    texts = table["text"].to_pylist()
    print(f"Read {len(titles):,} articles from Parquet in {time.perf_counter() - t0:.2f}s", file=sys.stderr)

    # Pick the top-N richest articles by character length (skipping stubs & disambiguation pages)
    ranked = sorted(
        (
            (len(txt), idx)
            for idx, (ttl, txt) in enumerate(zip(titles, texts))
            if txt and ttl and "(disambiguation)" not in ttl.lower()
        ),
        reverse=True,
    )[:n_articles]

    total_bytes = 0
    sample_titles: list[str] = []

    def gen_chunks() -> Iterator[Chunk]:
        nonlocal total_bytes
        for rank_i, (_, idx) in enumerate(ranked):
            ttl = titles[idx]
            txt = texts[idx]
            total_bytes += len(txt.encode("utf-8"))
            if rank_i < 20:
                sample_titles.append(ttl)
            yield from _article_chunks(ttl, txt)

    t0 = time.perf_counter()
    idx, n_chunks = TantivyChunkIndex.build_from_chunks(index_dir, gen_chunks(), overwrite=True)
    build_s = time.perf_counter() - t0
    meta = {
        "articles": len(ranked),
        "chunks": n_chunks,
        "raw_bytes": total_bytes,
        "build_seconds": round(build_s, 2),
        "sample_titles": sample_titles,
    }
    (index_dir / "wiki_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"Indexed {len(ranked):,} Wikipedia articles | {n_chunks:,} chunks | "
        f"{total_bytes / 1e6:.1f} MB raw text into Rust Tantivy in {build_s:.2f}s -> {index_dir}",
        file=sys.stderr,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline citing English Wikipedia oracle (Rust Tantivy + MLX 4-bit)")
    parser.add_argument("--index-dir", type=Path, required=True, help="Directory for disk-persisted Tantivy index")
    parser.add_argument("--build", action="store_true", help="Download & build top-N English Wikipedia Tantivy index")
    parser.add_argument("--articles", type=int, default=30_000, help="Number of richest English Wikipedia articles to index")
    parser.add_argument("--adapter", type=Path, default=None, help="Pointer adapter .safetensors for interactive Q&A")
    parser.add_argument("--rerank", action="store_true", help="Enable Qwen3-Reranker-0.6B (top-16 -> top-8)")
    parser.add_argument("--min-relevance", type=float, default=0.50, help="Reranker relevance floor (0.0-1.0)")
    parser.add_argument("--check-conflicts", action="store_true", help="Enable cross-article conflict checking")
    args = parser.parse_args()

    if args.build:
        build_wiki_index(args.index_dir, n_articles=args.articles)
        if args.adapter is None:
            return

    if args.adapter is None:
        parser.error("--adapter is required when not only building the index")

    from graft.mlx_extract import MLXPointerEngine, extract_mlx

    t0 = time.perf_counter()
    index = TantivyChunkIndex.open(args.index_dir)
    open_ms = (time.perf_counter() - t0) * 1000
    meta_path = args.index_dir / "wiki_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    print(
        f"Opened Tantivy mmap index ({index.num_docs:,} chunks, "
        f"{meta.get('articles', '?')} articles, {meta.get('raw_bytes', 0) / 1e6:.1f} MB) in {open_ms:.1f}ms",
        file=sys.stderr,
    )

    t0 = time.perf_counter()
    engine = MLXPointerEngine(args.adapter)
    print(f"Loaded MLX 4-bit {engine.mlx_model_id} in {(time.perf_counter() - t0) * 1000:.0f}ms", file=sys.stderr)

    active_index: object = index
    if args.rerank:
        from graft.mlx_rerank import MLXReranker, RerankedIndex

        t0 = time.perf_counter()
        reranker = MLXReranker()
        active_index = RerankedIndex(index, reranker, fetch_k=16, min_relevance=args.min_relevance)
        print(f"Loaded {reranker.model_id} in {(time.perf_counter() - t0) * 1000:.0f}ms (top-16 -> top-8, min_rel={args.min_relevance})", file=sys.stderr)

    print("\nType a Wikipedia question (empty line or Ctrl-D to quit).\n")

    while True:
        try:
            q = input("WIKI> ").strip()
        except EOFError:
            break
        if not q:
            break
        res = extract_mlx(
            engine,
            active_index,
            (FieldSpec("answer", q, "str"),),
            top_k=8 if args.rerank else 3,
            use_rerank_scores=args.rerank,
            check_conflicts=args.check_conflicts,
            min_coverage=0.0 if args.rerank else 0.4,
        )
        f = res.fields[0]
        print(f"A> {f.raw_text}")
        print(
            f"   (status={f.status}, conf={f.confidence:.2f}, rel={f.bm25_score:.2f}, "
            f"search+rerank={f.read_ms:.1f}ms, mlx={f.gen_ms:.0f}ms, ctx={f.ctx_tokens} toks)"
        )
        use_ansi = sys.stdout.isatty()
        for opt in f.options:
            if opt.excerpt:
                rendered = format_highlighted_excerpt(opt.excerpt, opt.raw_text, ansi=use_ansi)
                print(f"   --- {opt.citation} ---")
                for line in rendered.splitlines():
                    print(f"   | {line}")
        print()


if __name__ == "__main__":
    main()
