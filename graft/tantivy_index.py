from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Iterable, Sequence

import tantivy

from graft.chunker import Chunk

_QUERY_CLEAN_RE = re.compile(r"[^\w\s-]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
        "from", "has", "have", "how", "in", "is", "it", "of", "on", "or", "per",
        "that", "the", "this", "to", "was", "were", "what", "when", "where",
        "which", "who", "why", "with",
    }
)


def _build_schema() -> tantivy.Schema:
    sb = tantivy.SchemaBuilder()
    sb.add_text_field("file", stored=True, tokenizer_name="default")
    sb.add_text_field("context", stored=True, tokenizer_name="en_stem")
    sb.add_text_field("text", stored=True, tokenizer_name="en_stem")
    sb.add_unsigned_field("line_start", stored=True)
    sb.add_unsigned_field("line_end", stored=True)
    return sb.build()


class TantivyChunkIndex:
    """Disk-persisted, mmap-backed Rust Tantivy BM25 index for millisecond reads over huge corpora."""

    def __init__(self, index: tantivy.Index, path: Path) -> None:
        self._index = index
        self.path = path
        self._searcher = index.searcher()

    @classmethod
    def open(cls, path: str | Path) -> TantivyChunkIndex:
        p = Path(path)
        return cls(tantivy.Index.open(str(p)), p)

    @classmethod
    def build_from_chunks(
        cls,
        path: str | Path,
        chunks: Iterable[Chunk],
        *,
        overwrite: bool = True,
        heap_size: int = 256_000_000,
    ) -> tuple[TantivyChunkIndex, int]:
        p = Path(path)
        if overwrite and p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)
        index = tantivy.Index(_build_schema(), path=str(p))
        writer = index.writer(heap_size=heap_size)
        count = 0
        for c in chunks:
            writer.add_document(
                tantivy.Document(
                    file=c.file,
                    context=c.context,
                    text=c.text,
                    line_start=c.line_start,
                    line_end=c.line_end,
                )
            )
            count += 1
        writer.commit()
        writer.wait_merging_threads()
        index.reload()
        return cls(index, p), count

    @property
    def num_docs(self) -> int:
        return int(self._searcher.num_docs)

    def retrieve_scored_chunks(
        self,
        query: str,
        k: int = 8,
        *,
        context_boost: float = 2.5,
    ) -> tuple[tuple[Chunk, float], ...]:
        cleaned = " ".join(_QUERY_CLEAN_RE.sub(" ", query).split())
        if not cleaned or k <= 0:
            return ()
        terms = [t for t in cleaned.split() if t.lower() not in _STOPWORDS]
        search_str = " ".join(terms) if terms else cleaned
        boosts = {"context": context_boost, "text": 1.0}

        # Prefer chunks matching ALL content terms (AND), then backfill with OR if fewer than k hits.
        hits: list[tuple[float, tantivy.DocAddress]] = []
        seen: set[tuple[int, int]] = set()
        if len(terms) >= 2:
            and_q, _ = self._index.parse_query_lenient(
                search_str, ["context", "text"], boosts, conjunction_by_default=True
            )
            for score, addr in self._searcher.search(and_q, limit=k).hits:
                key = (addr.segment_ord, addr.doc)
                if key not in seen:
                    seen.add(key)
                    hits.append((float(score), addr))

        if len(hits) < k:
            or_q, _ = self._index.parse_query_lenient(
                search_str, ["context", "text"], boosts, conjunction_by_default=False
            )
            for score, addr in self._searcher.search(or_q, limit=k).hits:
                key = (addr.segment_ord, addr.doc)
                if key not in seen:
                    seen.add(key)
                    hits.append((float(score), addr))
                    if len(hits) >= k:
                        break

        out: list[tuple[Chunk, float]] = []
        for score, addr in hits:
            doc = self._searcher.doc(addr)
            out.append(
                (
                    Chunk(
                        file=doc["file"][0],
                        line_start=int(doc["line_start"][0]),
                        line_end=int(doc["line_end"][0]),
                        text=doc["text"][0],
                        context=doc["context"][0] if doc["context"] else "",
                    ),
                    score,
                )
            )
        return tuple(out)

    def retrieve_chunks(self, query: str, k: int = 8) -> tuple[Chunk, ...]:
        return tuple(c for c, _ in self.retrieve_scored_chunks(query, k=k))
