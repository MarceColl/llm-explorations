from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True, slots=True)
class Span:
    file: str
    line: int
    text: str


@dataclass(frozen=True, slots=True)
class Index:
    spans: tuple[Span, ...]
    postings: dict[str, tuple[tuple[int, int], ...]]
    doc_lens: tuple[int, ...]
    avg_len: float


def _terms(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def build_index(files: dict[str, str]) -> Index:
    spans: list[Span] = []
    doc_lens: list[int] = []
    raw_postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for path in sorted(files):
        for lineno, raw_line in enumerate(files[path].splitlines(), start=1):
            text = raw_line.strip()
            if not text or text.startswith("#"):
                continue
            span_id = len(spans)
            spans.append(Span(file=path, line=lineno, text=text))
            tokens = _terms(text)
            doc_lens.append(len(tokens))
            for term, tf in Counter(tokens).items():
                raw_postings[term].append((span_id, tf))

    postings = {term: tuple(entries) for term, entries in raw_postings.items()}
    avg_len = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
    return Index(
        spans=tuple(spans),
        postings=postings,
        doc_lens=tuple(doc_lens),
        avg_len=avg_len,
    )


def retrieve(
    index: Index,
    query: str,
    k: int = 8,
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[Span, ...]:
    n_docs = len(index.spans)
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
    return tuple(index.spans[i] for i in top_ids)
