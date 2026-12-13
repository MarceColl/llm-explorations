from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_HTML_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
_HTML_BLOCK_TAGS = frozenset(
    {
        "address", "article", "aside", "blockquote", "br", "caption", "div", "dl",
        "figcaption", "figure", "footer", "h1", "h2", "h3", "h4", "h5", "h6",
        "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section",
        "table", "title", "tr", "ul",
    }
)
_HTML_PAIR_SEP_TAGS = frozenset({"dt", "th"})
_HTML_END_ONLY_BLOCK_TAGS = frozenset({"dd"})


class _LineHTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._cur_parts: list[str] = []
        self._cur_line: int | None = None
        self._in_title = False
        self._in_h1 = False
        self._title_parts: list[str] = []
        self._h1_parts: list[str] = []
        self.lines: list[tuple[int, str]] = []

    def _flush(self) -> None:
        text = " ".join(" ".join(self._cur_parts).split()).strip()
        if text and self._cur_line is not None:
            self.lines.append((self._cur_line, text))
        self._cur_parts.clear()
        self._cur_line = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _HTML_SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth == 0:
            if t == "title":
                self._in_title = True
            elif t == "h1" and not self._h1_parts:
                self._in_h1 = True
            if t in _HTML_BLOCK_TAGS:
                self._flush()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _HTML_SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = False
        elif t == "h1":
            self._in_h1 = False
        if t in _HTML_PAIR_SEP_TAGS and self._cur_parts:
            self._cur_parts.append(":")
        elif t in _HTML_BLOCK_TAGS or t in _HTML_END_ONLY_BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if self._in_title:
            self._title_parts.append(cleaned)
        if self._in_h1:
            self._h1_parts.append(cleaned)
        if self._cur_line is None:
            self._cur_line = self.getpos()[0]
        self._cur_parts.append(cleaned)

    def doc_context(self) -> str:
        h1 = " ".join(" ".join(self._h1_parts).split()).strip()
        if h1:
            return h1
        return " ".join(" ".join(self._title_parts).split()).strip()

    def finish(self) -> list[tuple[int, str]]:
        self._flush()
        return self.lines


def chunk_html(
    file: str,
    content: str,
    *,
    lines_per_chunk: int = 6,
    stride: int = 4,
) -> list[Chunk]:
    """Strip HTML tags/scripts/styles into clean text chunks with exact original HTML line numbers."""
    parser = _LineHTMLTextExtractor()
    parser.feed(content)
    parser.close()
    extracted = parser.finish()
    if not extracted:
        return []
    doc_ctx = parser.doc_context()
    chunks: list[Chunk] = []
    n = len(extracted)
    i = 0
    while i < n:
        end = min(i + lines_per_chunk, n)
        window = extracted[i:end]
        body = "\n".join(text for _, text in window).strip()
        if body:
            chunks.append(
                Chunk(
                    file=file,
                    line_start=window[0][0],
                    line_end=window[-1][0],
                    text=body,
                    context=doc_ctx,
                )
            )
        if end == n:
            break
        i += stride
    return chunks


@dataclass(frozen=True, slots=True)
class Chunk:
    file: str
    line_start: int
    line_end: int
    text: str
    context: str = ""

    def format_ref(self) -> str:
        if self.line_start == self.line_end:
            return f"[{self.file}:{self.line_start}]"
        return f"[{self.file}:{self.line_start}-{self.line_end}]"

    def format_scoped_text(self) -> str:
        if self.context:
            return f"{self.context}\n{self.text}"
        return self.text


@dataclass(frozen=True, slots=True)
class ChunkIndex:
    chunks: tuple[Chunk, ...]
    postings: dict[str, tuple[tuple[int, int], ...]]
    doc_lens: tuple[int, ...]
    avg_len: float


def _terms(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_PY_SCOPE_RE = re.compile(r"^((?:async\s+)?def\s+\w+|class\s+\w+)[^\n]*")


def _line_scopes(file: str, raw_lines: list[str]) -> list[str]:
    """Track nearest structural heading/scope per line for Markdown and Python files."""
    lower = file.lower()
    if lower.endswith((".md", ".mdx")):
        stack: dict[int, str] = {}
        out: list[str] = []
        for line in raw_lines:
            m = _MD_HEADING_RE.match(line.strip())
            if m:
                lvl = len(m.group(1))
                stack[lvl] = m.group(2)
                for k in list(stack):
                    if k > lvl:
                        del stack[k]
            out.append(" > ".join(stack[k] for k in sorted(stack)))
        return out
    if lower.endswith(".py"):
        cur = ""
        out = []
        for line in raw_lines:
            if line and not line[0].isspace():
                m = _PY_SCOPE_RE.match(line.strip())
                if m:
                    cur = m.group(0).rstrip(":")
            out.append(cur)
        return out
    return [""] * len(raw_lines)


def chunk_file(
    file: str,
    content: str,
    *,
    lines_per_chunk: int = 6,
    stride: int = 4,
) -> list[Chunk]:
    if file.lower().endswith((".html", ".htm")):
        return chunk_html(file, content, lines_per_chunk=lines_per_chunk, stride=stride)
    raw_lines = content.splitlines()
    if not raw_lines:
        return []
    scopes = _line_scopes(file, raw_lines)
    chunks: list[Chunk] = []
    n = len(raw_lines)
    i = 0
    while i < n:
        end = min(i + lines_per_chunk, n)
        body = "\n".join(raw_lines[i:end]).strip()
        if body:
            chunks.append(
                Chunk(
                    file=file,
                    line_start=i + 1,
                    line_end=end,
                    text=body,
                    context=scopes[i],
                )
            )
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
    """Read a real folder (or single file) into chunks. Returns (chunks, n_files, total_bytes)."""
    if root.is_file():
        content = root.read_text(encoding="utf-8")
        return (
            chunk_file(root.name, content, lines_per_chunk=lines_per_chunk, stride=stride),
            1,
            root.stat().st_size,
        )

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
        tokens = _terms(f"{chunk.file} {chunk.context} {chunk.text}")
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
