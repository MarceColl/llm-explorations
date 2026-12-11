from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class Chunk:
    file: str
    line_start: int
    line_end: int
    text: str

    def format_ref(self) -> str:
        if self.line_start == self.line_end:
            return f"[{self.file}:{self.line_start}]"
        return f"[{self.file}:{self.line_start}-{self.line_end}]"


@dataclass(frozen=True, slots=True)
class ChunkIndex:
    chunks: tuple[Chunk, ...]
    postings: dict[str, tuple[tuple[int, int], ...]]
    doc_lens: tuple[int, ...]
    avg_len: float


def _terms(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def chunk_file(
    file: str,
    content: str,
    *,
    lines_per_chunk: int = 6,
    stride: int = 4,
) -> list[Chunk]:
    raw_lines = content.splitlines()
    if not raw_lines:
        return []
    chunks: list[Chunk] = []
    n = len(raw_lines)
    i = 0
    while i < n:
        end = min(i + lines_per_chunk, n)
        body = "\n".join(raw_lines[i:end]).strip()
        if body:
            chunks.append(Chunk(file=file, line_start=i + 1, line_end=end, text=body))
        if end == n:
            break
        i += stride
    return chunks


def chunk_sentences(file: str, text: str) -> list[Chunk]:
    sents = [s.strip() for s in _SENT_RE.split(text.strip()) if s.strip()]
    return [
        Chunk(file=file, line_start=i + 1, line_end=i + 1, text=s)
        for i, s in enumerate(sents)
    ]


def load_directory_chunks(
    root: Path,
    *,
    lines_per_chunk: int = 6,
    stride: int = 4,
    max_file_bytes: int = 512_000,
) -> tuple[list[Chunk], int, int]:
    """Read a real folder into chunks. Returns (chunks, n_files, total_bytes)."""
    chunks: list[Chunk] = []
    n_files = 0
    total_bytes = 0
    skip_dirs = {".git", ".jj", ".venv", "node_modules", "__pycache__", ".next", "dist", "build"}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in skip_dirs or part.startswith(".") for part in path.relative_to(root).parts):
            continue
        try:
            size = path.stat().st_size
            if size == 0 or size > max_file_bytes:
                continue
            content = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        rel = str(path.relative_to(root))
        chunks.extend(chunk_file(rel, content, lines_per_chunk=lines_per_chunk, stride=stride))
        n_files += 1
        total_bytes += size

    return chunks, n_files, total_bytes


def build_chunk_index(chunks: Sequence[Chunk]) -> ChunkIndex:
    doc_lens: list[int] = []
    raw_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for idx, chunk in enumerate(chunks):
        tokens = _terms(f"{chunk.file} {chunk.text}")
        doc_lens.append(len(tokens))
        for term, tf in Counter(tokens).items():
            raw_postings[term].append((idx, tf))

    postings = {term: tuple(entries) for term, entries in raw_postings.items()}
    avg_len = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
    return ChunkIndex(
        chunks=tuple(chunks),
        postings=postings,
        doc_lens=tuple(doc_lens),
        avg_len=avg_len,
    )


def retrieve_scored_chunks(
    index: ChunkIndex,
    query: str,
    k: int = 8,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[tuple[Chunk, float], ...]:
    n_docs = len(index.chunks)
    if n_docs == 0 or k <= 0:
        return ()

    scores: dict[int, float] = defaultdict(float)
    avg_len = index.avg_len
    doc_lens = index.doc_lens

    for term in set(_terms(query)):
        entries = index.postings.get(term)
        if not entries:
            continue
        df = len(entries)
        idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        for doc_id, tf in entries:
            denom = tf + k1 * (1.0 - b + b * (doc_lens[doc_id] / avg_len))
            scores[doc_id] += idf * (tf * (k1 + 1.0)) / denom

    top_ids = heapq.nlargest(k, scores, key=scores.__getitem__)
    return tuple((index.chunks[i], scores[i]) for i in top_ids)


def retrieve_chunks(
    index: ChunkIndex,
    query: str,
    k: int = 8,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[Chunk, ...]:
    return tuple(chunk for chunk, _ in retrieve_scored_chunks(index, query, k=k, k1=k1, b=b))
