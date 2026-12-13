from __future__ import annotations

import math
from typing import Any, Sequence

import mlx.core as mx
import mlx_lm

from graft.chunker import Chunk, retrieve_scored_chunks

_DEFAULT_INSTRUCT = (
    "Given a search query, retrieve relevant passages that directly answer the query "
    "about the exact subject requested."
)
_SYS_PREFIX = (
    "<|im_start|>system\n"
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
_ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class MLXReranker:
    """Fast native MLX Qwen3-Reranker scoring (query, Chunk) pairs -> calibrated [0.0, 1.0] relevance."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen3-Reranker-0.6B-mxfp8",
        *,
        max_doc_chars: int = 700,
        instruct: str = _DEFAULT_INSTRUCT,
    ) -> None:
        self.model_id = model_id
        self.max_doc_chars = max_doc_chars
        self.instruct = instruct
        self.model, self.tokenizer = mlx_lm.load(model_id)
        self.yes_id = self.tokenizer.encode("yes", add_special_tokens=False)[0]
        self.no_id = self.tokenizer.encode("no", add_special_tokens=False)[0]
        self.pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        mx.eval(self.model.parameters())

    def _encode_pair(self, query: str, chunk: Chunk) -> list[int]:
        doc = chunk.format_scoped_text()
        if len(doc) > self.max_doc_chars:
            doc = doc[: self.max_doc_chars]
        text = (
            f"{_SYS_PREFIX}"
            f"<Instruct>: {self.instruct}\n"
            f"<Query>: {query.strip()}\n"
            f"<Document>: [{chunk.file}] {doc}"
            f"{_ASSISTANT_SUFFIX}"
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, Chunk]],
        *,
        batch_size: int = 16,
    ) -> list[float]:
        """Score (query, Chunk) pairs in batched single forward passes -> calibrated P(yes) in [0, 1]."""
        if not pairs:
            return []
        all_scores: list[float] = []
        for off in range(0, len(pairs), batch_size):
            batch = pairs[off : off + batch_size]
            seqs = [self._encode_pair(q, c) for q, c in batch]
            lens = [len(s) for s in seqs]
            t_max = max(lens)
            padded = [s + [self.pad_id] * (t_max - len(s)) for s in seqs]

            ids = mx.array(padded, dtype=mx.int32)
            valid = mx.array([[1.0] * l + [0.0] * (t_max - l) for l in lens], dtype=mx.float32)
            causal = mx.triu(mx.full((t_max, t_max), -1e4, dtype=mx.float32), k=1)[None, None, :, :]
            pad_mask = mx.where(valid[:, None, None, :] > 0.5, 0.0, -1e4)

            h = self.model.model.embed_tokens(ids)
            mask = (causal + pad_mask).astype(h.dtype)
            for layer in self.model.model.layers:
                h = layer(h, mask=mask)
            h = self.model.model.norm(h)

            last_h = h[mx.arange(len(batch), dtype=mx.int32), mx.array([l - 1 for l in lens], dtype=mx.int32)]
            if self.model.args.tie_word_embeddings:
                logits = self.model.model.embed_tokens.as_linear(last_h).astype(mx.float32)
            else:
                logits = self.model.lm_head(last_h).astype(mx.float32)

            y_l = logits[:, self.yes_id]
            n_l = logits[:, self.no_id]
            # sigmoid(y_l - n_l) == exact softmax([y_l, n_l])[0]
            probs = mx.sigmoid(y_l - n_l)
            mx.eval(probs)
            all_scores.extend(float(p) for p in probs.tolist())
        return all_scores

    def rerank(
        self,
        query: str,
        chunks: Sequence[Chunk],
        *,
        top_k: int = 8,
        min_relevance: float = 0.0,
        batch_size: int = 16,
    ) -> tuple[tuple[Chunk, float], ...]:
        if not chunks:
            return ()
        scores = self.score_pairs([(query, c) for c in chunks], batch_size=batch_size)
        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        filtered = [(c, s) for c, s in ranked if s >= min_relevance]
        return tuple(filtered[:top_k])


class RerankedIndex:
    """Pull wrapper: fetches wide top-N from any search index, reranks with Qwen3-Reranker -> top-8."""

    def __init__(
        self,
        base_index: Any,
        reranker: MLXReranker,
        *,
        fetch_k: int = 16,
        min_relevance: float = 0.50,
    ) -> None:
        self.base_index = base_index
        self.reranker = reranker
        self.fetch_k = fetch_k
        self.min_relevance = min_relevance

    def retrieve_scored_chunks(self, query: str, k: int = 8) -> tuple[tuple[Chunk, float], ...]:
        if hasattr(self.base_index, "retrieve_scored_chunks"):
            wide = self.base_index.retrieve_scored_chunks(query, k=self.fetch_k)
        else:
            wide = retrieve_scored_chunks(self.base_index, query, k=self.fetch_k)
        if not wide:
            return ()
        chunks = [c for c, _ in wide]
        return self.reranker.rerank(query, chunks, top_k=k, min_relevance=self.min_relevance)

    def retrieve_chunks(self, query: str, k: int = 8) -> tuple[Chunk, ...]:
        return tuple(c for c, _ in self.retrieve_scored_chunks(query, k=k))
