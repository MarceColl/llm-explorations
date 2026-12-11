from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
from mlx_lm.models.cache import make_prompt_cache
from safetensors import safe_open

from graft.chunker import Chunk, ChunkIndex, build_chunk_index, load_directory_chunks, retrieve_scored_chunks
from graft.extract import (
    ExtractionOption,
    ExtractionResult,
    ExtractionStatus,
    FieldExtraction,
    FieldSpec,
    compute_term_coverage,
    format_highlighted_excerpt,
    load_schema,
    parse_value,
)

_MLX_4BIT_MAP: dict[str, str] = {
    "Qwen/Qwen2.5-0.5B-Instruct": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    "Qwen/Qwen2.5-1.5B-Instruct": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    "Qwen/Qwen2.5-3B-Instruct": "mlx-community/Qwen2.5-3B-Instruct-4bit",
}

_PUNCT_NORM_RE = re.compile(r"[^\w\s$%.,/-]+")


def _norm_answer(text: str) -> str:
    return " ".join(_PUNCT_NORM_RE.sub("", text.lower()).split()).strip(" .,:;")


def _rms_norm(x: mx.array, weight: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv).astype(weight.dtype) * weight


class _MLXLoRAWrapper(nn.Module):
    """Wraps an MLX QuantizedLinear/Linear with a toggleable PyTorch-trained LoRA adapter."""

    def __init__(self, base: nn.Module, lora_a: mx.array, lora_b: mx.array, scale: float):
        super().__init__()
        self.base = base
        self.lora_a = lora_a  # [r, in]
        self.lora_b = lora_b  # [out, r]
        self.scale = scale
        self.enabled = True

    def __call__(self, x: mx.array) -> mx.array:
        out = self.base(x)
        if not self.enabled:
            return out
        xa = x.astype(self.lora_a.dtype)
        lora = ((xa @ self.lora_a.T) @ self.lora_b.T) * self.scale
        return out + lora.astype(out.dtype)


class _MLXCrossAttn:
    """Inference-only MLX port of GatedCrossAttention loading PyTorch adapter tensors directly."""

    def __init__(self, prefix: str, weights: dict[str, mx.array], d_model: int, head_dim: int = 64):
        self.n_heads = d_model // head_dim
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        self.q_norm_w = weights[f"{prefix}.q_norm.weight"]
        self.mem_norm_w = weights[f"{prefix}.mem_norm.weight"]
        self.wq = weights[f"{prefix}.wq.weight"]
        self.wk = weights[f"{prefix}.wk.weight"]
        self.wv = weights[f"{prefix}.wv.weight"]
        self.wo = weights[f"{prefix}.wo.weight"]
        self.gate = mx.tanh(weights[f"{prefix}.gate"].astype(mx.float32))

    def __call__(self, x: mx.array, mem: mx.array, mask_4d: mx.array) -> mx.array:
        b, tq, d = x.shape
        tk = mem.shape[1]
        q = (_rms_norm(x, self.q_norm_w) @ self.wq.T).reshape(b, tq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        m = _rms_norm(mem, self.mem_norm_w)
        k = (m @ self.wk.T).reshape(b, tk, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = (m @ self.wv.T).reshape(b, tk, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask_4d.astype(q.dtype))
        out = attn.transpose(0, 2, 1, 3).reshape(b, tq, d) @ self.wo.T
        return (self.gate * out.astype(mx.float32)).astype(x.dtype)


@dataclass(frozen=True, slots=True)
class MLXSlotCandidate:
    slot_idx: int
    chunk: Chunk
    citation: str
    pointer_prob: float


@dataclass(frozen=True, slots=True)
class MLXLocatedSlots:
    candidates: tuple[MLXSlotCandidate, ...]
    p_abstain: float
    prompt_tokens: int


class MLXPointerEngine:
    """Native Apple Silicon MLX 4-bit engine: batched Stage-1 pointer locate + batched Stage-2 KV-cache decode."""

    def __init__(
        self,
        adapter_path: str | Path,
        *,
        mlx_model_id: str | None = None,
        max_span_len: int = 128,
        lora_alpha: float = 16.0,
    ) -> None:
        adapter_path = Path(adapter_path)
        with safe_open(str(adapter_path), framework="numpy") as f:
            meta = f.metadata() or {}
        base_model_id = meta.get("model_id", "Qwen/Qwen2.5-1.5B-Instruct")
        self.mlx_model_id = mlx_model_id or _MLX_4BIT_MAP.get(base_model_id, base_model_id)
        self.max_span_len = max_span_len

        self.model, self.tokenizer = mlx_lm.load(self.mlx_model_id)
        raw_weights: dict[str, mx.array] = mx.load(str(adapter_path))
        # Match 4-bit MLX base compute dtype (float16) to avoid Metal bf16<->fp16 cast overhead.
        weights: dict[str, mx.array] = {
            k: (v.astype(mx.float16) if v.dtype == mx.bfloat16 else v)
            for k, v in raw_weights.items()
        }

        self.k_slots = int(weights["slot_id_emb.weight"].shape[0])
        self.d_model = int(weights["slot_id_emb.weight"].shape[1])
        self.slot_id_emb = weights["slot_id_emb.weight"]
        self.slot_key_proj = weights["slot_key_proj.weight"]
        self.cite_q = weights["cite_q.weight"]

        cross_idxs = sorted({int(k.split(".")[1]) for k in weights if k.startswith("cross_layers.")})
        lora_idxs = sorted({int(k.split(".")[3]) for k in weights if k.startswith("base.model.layers.") and ".lora_a." in k})
        self.span_layers = lora_idxs[0] if lora_idxs else 2
        self.cross_layers: dict[int, _MLXCrossAttn] = {
            i: _MLXCrossAttn(f"cross_layers.{i}", weights, self.d_model) for i in cross_idxs
        }

        self._loras: list[_MLXLoRAWrapper] = []
        for i in lora_idxs:
            attn = self.model.model.layers[i].self_attn
            for proj_name in ("q_proj", "v_proj"):
                ka = f"base.model.layers.{i}.self_attn.{proj_name}.lora_a.weight"
                kb = f"base.model.layers.{i}.self_attn.{proj_name}.lora_b.weight"
                if ka in weights and kb in weights:
                    la, lb = weights[ka], weights[kb]
                    rank = int(la.shape[0])
                    wrapper = _MLXLoRAWrapper(getattr(attn, proj_name), la, lb, lora_alpha / rank)
                    setattr(attn, proj_name, wrapper)
                    self._loras.append(wrapper)

        self.space_id = self.tokenizer.encode(" ", add_special_tokens=False)[0]
        self.not_id = self.tokenizer.encode("Not", add_special_tokens=False)[0]
        self.pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        self.yes_ids = sorted({self.tokenizer.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes", "YES")})
        self.no_ids = sorted({self.tokenizer.encode(w, add_special_tokens=False)[0] for w in ("No", "no", "NO")})
        mx.eval(self.model.parameters())

        # Pre-compute shared Stage-2 system prompt KV cache ONCE so every field skips system prefill.
        self._read_sys_prefix = self.tokenizer.encode(
            "<|im_start|>system\n"
            "Extract the exact answer to the question using ONLY the provided snippet. "
            "Reply with ONLY the exact value (keeping any unit like 'per minute' or 'per second') "
            "or concise phrase verbatim from the snippet — no extra commentary. "
            "If the snippet is about a different subject, entity, property, or environment/scope "
            "than the question asks about, or does not contain the answer, reply exactly: Not found."
            "<|im_end|>\n<|im_start|>user\n",
            add_special_tokens=False,
        )
        self._read_sys_cache = make_prompt_cache(self.model)
        with self.base_only():
            _ = self.model(mx.array([self._read_sys_prefix], dtype=mx.int32), cache=self._read_sys_cache)
            mx.eval([c.state for c in self._read_sys_cache])

    @contextmanager
    def base_only(self) -> Iterator[None]:
        prev = [m.enabled for m in self._loras]
        for m in self._loras:
            m.enabled = False
        try:
            yield
        finally:
            for m, state in zip(self._loras, prev):
                m.enabled = state

    def _encode_unique_chunks(self, unique_chunks: list[Chunk]) -> tuple[mx.array, mx.array, mx.array]:
        """Encode all unique chunks ONCE through frozen Qwen layers 0..span_layers-1 in a single batch."""
        if not unique_chunks:
            return (
                mx.zeros((0, 1, self.d_model), dtype=mx.bfloat16),
                mx.zeros((0, 1), dtype=mx.float32),
                mx.zeros((0, self.d_model), dtype=mx.bfloat16),
            )

        rows: list[list[int]] = []
        lengths: list[int] = []
        for c in unique_chunks:
            toks = self.tokenizer.encode(f"{c.file}: {c.format_scoped_text()}", add_special_tokens=False)[: self.max_span_len]
            if not toks:
                toks = [self.pad_id]
            rows.append(toks)
            lengths.append(len(toks))

        max_l = max(lengths)
        padded = [r + [self.pad_id] * (max_l - len(r)) for r in rows]
        valid_np = [[1.0] * l + [0.0] * (max_l - l) for l in lengths]

        ids = mx.array(padded, dtype=mx.int32)
        valid = mx.array(valid_np, dtype=mx.float32)  # [N, L]
        # Causal + key-padding additive mask [N, 1, L, L]
        causal = mx.triu(mx.full((max_l, max_l), -1e4, dtype=mx.float32), k=1)[None, None, :, :]
        pad_mask = mx.where(valid[:, None, None, :] > 0.5, 0.0, -1e4)
        with self.base_only():
            h = self.model.model.embed_tokens(ids)
            mask = (causal + pad_mask).astype(h.dtype)
            for i in range(self.span_layers):
                h = self.model.model.layers[i](h, mask=mask)

        denom = mx.maximum(mx.sum(valid, axis=-1, keepdims=True), 1.0)
        pooled = mx.sum(h.astype(mx.float32) * valid[:, :, None], axis=1) / denom
        mem_base = h.astype(self.slot_id_emb.dtype)  # [N, L, d]
        key_base = pooled.astype(self.slot_key_proj.dtype) @ self.slot_key_proj.T  # [N, d]
        return mem_base, valid, key_base

    def locate_batch(
        self,
        questions: Sequence[str],
        slots_per_q: Sequence[tuple[Chunk, ...]],
        *,
        top_k: int = 3,
        abstain_threshold: float = 0.98,
    ) -> list[MLXLocatedSlots]:
        """Stage 1: Batched 1-pass pointer locate across all schema fields with SpanEncoder chunk caching."""
        b = len(questions)
        if b == 0:
            return []

        # Deduplicate chunks across all B questions so shared HTML/repo chunks encode only ONCE.
        chunk_to_idx: dict[Chunk, int] = {}
        unique_chunks: list[Chunk] = []
        for slots in slots_per_q:
            for c in slots:
                if c not in chunk_to_idx:
                    chunk_to_idx[c] = len(unique_chunks)
                    unique_chunks.append(c)

        mem_base, valid_base, key_base = self._encode_unique_chunks(unique_chunks)
        n_uniq, l_span, d = mem_base.shape
        zero_mem = mx.zeros((1, l_span, d), dtype=mem_base.dtype)
        zero_val = mx.zeros((1, l_span), dtype=mx.float32)
        zero_key = mx.zeros((1, d), dtype=key_base.dtype)
        mem_table = mx.concatenate([mem_base, zero_mem], axis=0)
        val_table = mx.concatenate([valid_base, zero_val], axis=0)
        key_table = mx.concatenate([key_base, zero_key], axis=0)

        idx_rows: list[list[int]] = []
        for slots in slots_per_q:
            row = [chunk_to_idx[c] for c in slots[: self.k_slots]]
            row.extend([n_uniq] * (self.k_slots - len(row)))
            idx_rows.append(row)
        idx_arr = mx.array(idx_rows, dtype=mx.int32)  # [B, K]

        slot_embs = self.slot_id_emb[None, :, None, :]  # [1, K, 1, d]
        mem = (mem_table[idx_arr] + slot_embs).reshape(b, self.k_slots * l_span, d)
        flat_valid = val_table[idx_arr].reshape(b, self.k_slots * l_span)  # [B, K*L]
        slot_keys = key_table[idx_arr] + self.slot_id_emb[None, :, :]  # [B, K, d]

        # Build right-padded [B, T_max] prompt + " " batch
        prompt_seqs = [
            self.tokenizer.encode(f"Question: {q.strip()}\nAnswer:", add_special_tokens=True) + [self.space_id]
            for q in questions
        ]
        prompt_lens = [len(s) for s in prompt_seqs]
        t_max = max(prompt_lens)
        padded_q = [s + [self.pad_id] * (t_max - len(s)) for s in prompt_seqs]
        q_valid_np = [[1.0] * l + [0.0] * (t_max - l) for l in prompt_lens]

        q_ids = mx.array(padded_q, dtype=mx.int32)
        q_valid = mx.array(q_valid_np, dtype=mx.float32)
        causal = mx.triu(mx.full((t_max, t_max), -1e4, dtype=mx.float32), k=1)[None, None, :, :]
        q_pad_mask = mx.where(q_valid[:, None, None, :] > 0.5, 0.0, -1e4)
        # Run full decoder layers with LoRA + 6 GatedCrossAttention layers enabled
        h = self.model.model.embed_tokens(q_ids)
        self_mask = (causal + q_pad_mask).astype(h.dtype)
        cross_mask = mx.where(flat_valid[:, None, None, :] > 0.5, 0.0, -1e4).astype(mx.float32)
        for i, layer in enumerate(self.model.model.layers):
            h = layer(h, mask=self_mask)
            if i in self.cross_layers:
                h = h + self.cross_layers[i](h, mem, cross_mask)
        h = self.model.model.norm(h)

        # Gather position (L_i - 2) for p_abstain and (L_i - 1) for pointer logits
        batch_idx = mx.arange(b, dtype=mx.int32)
        pos_abstain = mx.array([max(l - 2, 0) for l in prompt_lens], dtype=mx.int32)
        pos_cite = mx.array([l - 1 for l in prompt_lens], dtype=mx.int32)

        h_abs = h[batch_idx, pos_abstain]  # [B, d]
        h_cite = h[batch_idx, pos_cite]  # [B, d]

        if self.model.args.tie_word_embeddings:
            abs_logits = self.model.model.embed_tokens.as_linear(h_abs).astype(mx.float32)
        else:
            abs_logits = self.model.lm_head(h_abs).astype(mx.float32)
        p_abs_all = mx.softmax(abs_logits, axis=-1)[:, self.not_id]

        q_cite = h_cite.astype(self.cite_q.dtype) @ self.cite_q.T  # [B, d]
        cite_logits = (
            mx.sum(q_cite[:, None, :].astype(mx.float32) * slot_keys.astype(mx.float32), axis=-1)
            / math.sqrt(self.d_model)
        )  # [B, K]

        mx.eval(p_abs_all, cite_logits)
        p_abs_list = p_abs_all.tolist()
        cite_logits_list = cite_logits.tolist()

        out: list[MLXLocatedSlots] = []
        for bi, slots in enumerate(slots_per_q):
            p_abs = float(p_abs_list[bi])
            n_slots = len(slots)
            if n_slots == 0 or p_abs >= abstain_threshold:
                out.append(MLXLocatedSlots((), p_abs, prompt_lens[bi] - 1))
                continue
            raw_l = cite_logits_list[bi][:n_slots]
            m_val = max(raw_l)
            exps = [math.exp(v - m_val) for v in raw_l]
            s_exp = sum(exps) or 1.0
            probs = [e / s_exp for e in exps]

            order = sorted(range(n_slots), key=lambda i: probs[i], reverse=True)
            picked = order[: min(top_k, n_slots)]
            if len(picked) >= 2 and len({slots[i].file for i in picked}) == 1:
                main_file = slots[picked[0]].file
                alt = next((i for i in order[len(picked) :] if slots[i].file != main_file), None)
                if alt is not None:
                    picked[-1] = alt

            cands = tuple(
                MLXSlotCandidate(i, slots[i], slots[i].format_ref(), probs[i])
                for i in picked
            )
            out.append(MLXLocatedSlots(cands, p_abs, prompt_lens[bi] - 1))
        return out

    def _chat_prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def batch_read_candidates(
        self,
        items: Sequence[tuple[MLXSlotCandidate, str]],
        *,
        max_tokens: int | list[int] = 48,
    ) -> list[tuple[str | None, float, float, int, int]]:
        """Batch-decode all candidate snippets via 4-bit mlx_lm.batch_generate with shared prefix KV caching."""
        if not items:
            return []

        # Count how many fields in this batch share each chunk; prefill shared chunks ONCE!
        chunk_counts: dict[Chunk, int] = {}
        for cand, _ in items:
            chunk_counts[cand.chunk] = chunk_counts.get(cand.chunk, 0) + 1

        chunk_caches: dict[Chunk, tuple[list[Any], int]] = {}
        with self.base_only():
            for cand, _ in items:
                c = cand.chunk
                if chunk_counts[c] >= 2 and c not in chunk_caches:
                    snip_text = (
                        f"Snippet ({cand.citation}"
                        + (f" | {c.context}" if c.context else "")
                        + f"):\n{c.text}\n\n"
                    )
                    snip_ids = self.tokenizer.encode(snip_text, add_special_tokens=False)
                    cc = copy.deepcopy(self._read_sys_cache)
                    _ = self.model(mx.array([snip_ids], dtype=mx.int32), cache=cc)
                    mx.eval([layer_c.state for layer_c in cc])
                    chunk_caches[c] = (cc, len(self._read_sys_prefix) + len(snip_ids))

        suffix_prompts: list[list[int]] = []
        prompt_caches: list[list[Any]] = []
        total_prompt_lens: list[int] = []

        for cand, q in items:
            c = cand.chunk
            if c in chunk_caches:
                cc, prefix_len = chunk_caches[c]
                suf = self.tokenizer.encode(
                    f"Question: {q.strip()}<|im_end|>\n<|im_start|>assistant\n",
                    add_special_tokens=False,
                )
                suffix_prompts.append(suf)
                prompt_caches.append(copy.deepcopy(cc))
                total_prompt_lens.append(prefix_len + len(suf))
            else:
                suf = self.tokenizer.encode(
                    f"Snippet ({cand.citation}"
                    + (f" | {c.context}" if c.context else "")
                    + f"):\n{c.text}\n\nQuestion: {q.strip()}<|im_end|>\n<|im_start|>assistant\n",
                    add_special_tokens=False,
                )
                suffix_prompts.append(suf)
                prompt_caches.append(copy.deepcopy(self._read_sys_cache))
                total_prompt_lens.append(len(self._read_sys_prefix) + len(suf))

        with self.base_only():
            resp = mlx_lm.batch_generate(
                self.model,
                self.tokenizer,
                suffix_prompts,
                prompt_caches=prompt_caches,
                max_tokens=max_tokens,
                return_logprobs=True,
                return_token_ids=True,
                sampler=lambda logits: mx.argmax(logits, axis=-1),
            )

        out: list[tuple[str | None, float, float, int, int]] = []
        eos = self.tokenizer.eos_token_id
        for plen, txt, tids, lps in zip(total_prompt_lens, resp.texts, resp.token_ids, resp.logprobs):
            valid_lps = [float(lp) for tid, lp in zip(tids, lps) if tid != eos]
            if valid_lps:
                r_prob = math.exp(sum(valid_lps) / len(valid_lps))
                min_p = math.exp(min(valid_lps))
            else:
                r_prob, min_p = 0.0, 0.0
            cleaned = txt.strip()
            if len(cleaned) >= 2 and cleaned[0] == "[" and cleaned[-1] == "]":
                cleaned = cleaned[1:-1].strip()
            if not cleaned or cleaned.lower().startswith("not found"):
                out.append((None, r_prob, min_p, plen, len(tids)))
            else:
                out.append((cleaned, r_prob, min_p, plen, len(tids)))
        return out

    def batch_conflict_judge(
        self,
        items: Sequence[tuple[str, MLXSlotCandidate, str, MLXSlotCandidate, str]],
    ) -> list[tuple[float, int]]:
        """Batched 1-forward-pass calibrated P(Yes) vs P(No) conflict judge on frozen 4-bit base."""
        if not items:
            return []
        prompts = [
            self._chat_prompt_ids(
                [
                    {
                        "role": "system",
                        "content": (
                            "Compare Source A and Source B for the user's question. "
                            "Reply Yes if they genuinely contradict each other with incompatible values or policies for the same scope. "
                            "Reply No if they are compatible (for example: equivalent values in different units like 2/sec vs 120/min, "
                            "or different scopes/environments like production vs staging or global vs a single-task override). "
                            "Reply with ONLY Yes or No."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {q.strip()}\n\n"
                            f"Source A ({c1.citation}"
                            + (f" | {c1.chunk.context}" if c1.chunk.context else "")
                            + f"):\n{c1.chunk.text}\nExtracted A: {a1}\n\n"
                            f"Source B ({c2.citation}"
                            + (f" | {c2.chunk.context}" if c2.chunk.context else "")
                            + f"):\n{c2.chunk.text}\nExtracted B: {a2}\n\n"
                            "Do Source A and Source B directly contradict each other? Reply Yes or No."
                        ),
                    },
                ]
            )
            for q, c1, a1, c2, a2 in items
        ]

        lens = [len(p) for p in prompts]
        t_max = max(lens)
        padded = [p + [self.pad_id] * (t_max - len(p)) for p in prompts]
        valid = mx.array([[1.0] * l + [0.0] * (t_max - l) for l in lens], dtype=mx.float32)
        causal = mx.triu(mx.full((t_max, t_max), -1e4, dtype=mx.float32), k=1)[None, None, :, :]
        with self.base_only():
            h = self.model.model.embed_tokens(mx.array(padded, dtype=mx.int32))
            mask = (causal + mx.where(valid[:, None, None, :] > 0.5, 0.0, -1e4)).astype(h.dtype)
            for layer in self.model.model.layers:
                h = layer(h, mask=mask)
            h = self.model.model.norm(h)
            last_h = h[mx.arange(len(prompts), dtype=mx.int32), mx.array([l - 1 for l in lens], dtype=mx.int32)]
            if self.model.args.tie_word_embeddings:
                logits = self.model.model.embed_tokens.as_linear(last_h).astype(mx.float32)
            else:
                logits = self.model.lm_head(last_h).astype(mx.float32)
            probs = mx.softmax(logits, axis=-1)
            p_yes = mx.sum(probs[:, mx.array(self.yes_ids, dtype=mx.int32)], axis=-1)
            p_no = mx.sum(probs[:, mx.array(self.no_ids, dtype=mx.int32)], axis=-1)
            p_conf = p_yes / mx.maximum(p_yes + p_no, 1e-12)
            mx.eval(p_conf)

        return [(float(p), l) for p, l in zip(p_conf.tolist(), lens)]

    def batch_conflict_reasons(
        self,
        items: Sequence[tuple[str, MLXSlotCandidate, str, MLXSlotCandidate, str]],
    ) -> list[tuple[str, int, int]]:
        if not items:
            return []
        prompts = [
            self._chat_prompt_ids(
                [
                    {
                        "role": "system",
                        "content": "In one short sentence (max 25 words), state the contradiction between Source A and Source B.",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {q.strip()}\n"
                            f"Source A ({c1.citation}): {a1}\n"
                            f"Source B ({c2.citation}): {a2}"
                        ),
                    },
                ]
            )
            for q, c1, a1, c2, a2 in items
        ]
        with self.base_only():
            resp = mlx_lm.batch_generate(
                self.model,
                self.tokenizer,
                prompts,
                max_tokens=40,
                return_token_ids=True,
                sampler=lambda logits: mx.argmax(logits, axis=-1),
            )
        return [(txt.strip(), len(p), len(tids)) for p, txt, tids in zip(prompts, resp.texts, resp.token_ids)]


def extract_mlx(
    engine: MLXPointerEngine,
    index: Any,
    schema: Sequence[FieldSpec],
    *,
    top_k: int = 3,
    use_rerank_scores: bool = False,
    check_conflicts: bool = True,
    conflict_threshold: float = 0.5,
    max_new_tokens: int = 64,
    min_score: float = 0.0,
    min_coverage: float = 0.0,
    corpus_files: int = 0,
    corpus_bytes: int = 0,
) -> ExtractionResult:
    """Fully batched MLX 4-bit typed JSON extraction across all schema fields simultaneously."""
    n = len(schema)
    read_ms_list = [0.0] * n
    bm25_scores = [0.0] * n
    coverages = [0.0] * n
    slots_all: list[tuple[Chunk, ...]] = [() for _ in range(n)]
    scores_all: list[tuple[float, ...]] = [() for _ in range(n)]
    active_idxs: list[int] = []

    # Step 0: Fast CPU BM25 (or RerankedIndex) + lexical coverage gate
    for i, spec in enumerate(schema):
        t0 = time.perf_counter()
        if hasattr(index, "retrieve_scored_chunks"):
            scored = index.retrieve_scored_chunks(spec.query, k=engine.k_slots)
        else:
            scored = retrieve_scored_chunks(index, spec.query, k=engine.k_slots)
        read_ms_list[i] = (time.perf_counter() - t0) * 1000
        slots = tuple(c for c, _ in scored)
        sc_vals = tuple(float(s) for _, s in scored)
        top_score = sc_vals[0] if sc_vals else 0.0
        cov = compute_term_coverage(spec.query, slots)
        bm25_scores[i] = top_score
        coverages[i] = cov
        slots_all[i] = slots
        scores_all[i] = sc_vals
        if scored and top_score >= max(min_score, spec.min_score) and cov >= max(min_coverage, spec.min_coverage):
            active_idxs.append(i)

    # Step 1: Locate candidates (either directly from cross-encoder reranker scores OR batched Stage-1 pointer)
    t_gen0 = time.perf_counter()
    located_map: dict[int, MLXLocatedSlots] = {}
    if active_idxs:
        if use_rerank_scores:
            for i in active_idxs:
                slots = slots_all[i]
                scs = scores_all[i]
                picked = list(range(min(top_k, len(slots))))
                if len(picked) >= 2 and len({slots[j].file for j in picked}) == 1:
                    main_file = slots[picked[0]].file
                    alt = next((j for j in range(len(picked), len(slots)) if slots[j].file != main_file), None)
                    if alt is not None:
                        picked[-1] = alt
                cands = tuple(
                    MLXSlotCandidate(j, slots[j], slots[j].format_ref(), scs[j])
                    for j in picked
                )
                located_map[i] = MLXLocatedSlots(cands, max(0.0, 1.0 - scs[0]), 0)
        else:
            located_list = engine.locate_batch(
                [schema[i].query for i in active_idxs],
                [slots_all[i] for i in active_idxs],
                top_k=top_k,
            )
            for i, loc in zip(active_idxs, located_list):
                located_map[i] = loc

    # Step 2: Batched Stage-2 Exact Read rounds across ALL active fields simultaneously
    # Maintain per-field valid (candidate, raw_text, read_prob, min_tok_prob) pairs
    valid_pairs: dict[int, list[tuple[MLXSlotCandidate, str, float, float]]] = {i: [] for i in active_idxs}
    seen_files: dict[int, set[str]] = {i: set() for i in active_idxs}
    next_cand_pos: dict[int, int] = {i: 0 for i in active_idxs}
    ctx_tokens: dict[int, int] = {i: located_map[i].prompt_tokens + 1 for i in active_idxs}
    multi_file_flag: dict[int, bool] = {
        i: check_conflicts and len({c.chunk.file for c in located_map[i].candidates}) >= 2
        for i in active_idxs
    }

    for _round in range(top_k):
        batch_reqs: list[tuple[int, MLXSlotCandidate, str]] = []
        for i in active_idxs:
            cands = located_map[i].candidates
            need_more = (
                len(valid_pairs[i]) < 2 if multi_file_flag[i] else len(valid_pairs[i]) == 0
            )
            if not need_more:
                continue
            pos = next_cand_pos[i]
            while pos < len(cands) and multi_file_flag[i] and cands[pos].chunk.file in seen_files[i]:
                pos += 1
            if pos >= len(cands):
                next_cand_pos[i] = pos
                continue
            next_cand_pos[i] = pos + 1
            batch_reqs.append((i, cands[pos], schema[i].query))

        if not batch_reqs:
            break

        per_item_max = [
            min(20, max_new_tokens) if schema[i].type in ("int", "float", "bool") else max_new_tokens
            for i, _, _ in batch_reqs
        ]
        batch_outs = engine.batch_read_candidates(
            [(c, q) for _, c, q in batch_reqs],
            max_tokens=per_item_max,
        )
        for (i, cand, _), (txt, r_prob, min_p, plen, glen) in zip(batch_reqs, batch_outs):
            ctx_tokens[i] += plen + glen
            if txt is not None:
                seen_files[i].add(cand.chunk.file)
                valid_pairs[i].append((cand, txt, r_prob, min_p))

    # Step 3: Batched 1-pass Contextual Conflict Judge for all fields with 2 distinct differing answers
    judge_idxs: list[int] = []
    judge_reqs: list[tuple[str, MLXSlotCandidate, str, MLXSlotCandidate, str]] = []
    for i in active_idxs:
        vp = valid_pairs[i]
        if len(vp) >= 2 and _norm_answer(vp[0][1]) != _norm_answer(vp[1][1]):
            judge_idxs.append(i)
            judge_reqs.append((schema[i].query, vp[0][0], vp[0][1], vp[1][0], vp[1][1]))

    conflict_probs: dict[int, float] = {i: 0.0 for i in active_idxs}
    if judge_reqs:
        for i, (p_conf, plen) in zip(judge_idxs, engine.batch_conflict_judge(judge_reqs)):
            conflict_probs[i] = p_conf
            ctx_tokens[i] += plen + 1

    # Step 4: Batched 1-sentence reason generation only for confirmed conflicts
    conflict_idxs = [i for i in judge_idxs if conflict_probs[i] >= conflict_threshold]
    reasons: dict[int, str] = {}
    if conflict_idxs:
        reason_reqs = [
            (schema[i].query, valid_pairs[i][0][0], valid_pairs[i][0][1], valid_pairs[i][1][0], valid_pairs[i][1][1])
            for i in conflict_idxs
        ]
        for i, (reason_txt, plen, glen) in zip(conflict_idxs, engine.batch_conflict_reasons(reason_reqs)):
            reasons[i] = reason_txt
            ctx_tokens[i] += plen + glen

    total_gen_ms = (time.perf_counter() - t_gen0) * 1000
    per_active_ms = total_gen_ms / max(len(active_idxs), 1)

    # Assemble immutable ExtractionResult
    fields: list[FieldExtraction] = []
    for i, spec in enumerate(schema):
        if i not in located_map:
            fields.append(
                FieldExtraction(
                    spec.name, spec.default, "", (), "not_found",
                    bm25_scores[i], coverages[i], read_ms_list[i], 0.0, 0, confidence=1.0,
                )
            )
            continue

        loc = located_map[i]
        vp = valid_pairs[i]
        if not vp:
            fields.append(
                FieldExtraction(
                    spec.name, spec.default, "Not found in the provided files.", (), "not_found",
                    bm25_scores[i], coverages[i], read_ms_list[i], per_active_ms, ctx_tokens[i],
                    confidence=max(loc.p_abstain, 0.5),
                )
            )
            continue

        parsed_opts = tuple(
            ExtractionOption(
                value=pv, raw_text=txt, citation=cand.citation, status=ps,
                pointer_prob=cand.pointer_prob, read_prob=r_prob, min_token_prob=min_p,
                excerpt=cand.chunk.text,
            )
            for cand, txt, r_prob, min_p in vp
            for pv, ps in (parse_value(f"{cand.citation} {txt}", (cand.citation,), spec.type, default=spec.default),)
        )

        p_conf = conflict_probs[i]
        if i in reasons:
            c1, t1 = vp[0][0], vp[0][1]
            c2, t2 = vp[1][0], vp[1][1]
            summary = f"{c1.citation} {t1} vs {c2.citation} {t2} (conflicting sources)"
            fields.append(
                FieldExtraction(
                    spec.name, spec.default, summary, (c1.citation, c2.citation), "conflict",
                    bm25_scores[i], coverages[i], read_ms_list[i], per_active_ms, ctx_tokens[i],
                    confidence=p_conf, conflict_prob=p_conf, options=parsed_opts, reason=reasons[i],
                )
            )
            continue

        best_idx = 0
        if len(vp) >= 2:
            best_idx = max(range(len(vp)), key=lambda j: vp[j][0].pointer_prob * vp[j][2])
        cand, txt, r_prob, _ = vp[best_idx]
        raw_ans = f"{cand.citation} {txt}"
        val, status = parse_value(raw_ans, (cand.citation,), spec.type, default=spec.default)
        fields.append(
            FieldExtraction(
                spec.name, val, raw_ans, (cand.citation,), status,
                bm25_scores[i], coverages[i], read_ms_list[i], per_active_ms, ctx_tokens[i],
                confidence=r_prob, conflict_prob=p_conf, options=parsed_opts,
            )
        )

    return ExtractionResult(fields=tuple(fields), corpus_files=corpus_files, corpus_bytes=corpus_bytes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast batched MLX 4-bit typed JSON extraction")
    parser.add_argument("--dir", type=Path, required=True, help="Folder or single file to index")
    parser.add_argument("--schema", type=Path, default=None, help="JSON schema file (omit for interactive REPL)")
    parser.add_argument("--adapter", type=Path, required=True, help="Trained pointer adapter .safetensors")
    parser.add_argument("--mlx-model-id", type=str, default=None, help="Override MLX 4-bit base model repo")
    parser.add_argument("--lines-per-chunk", type=int, default=8)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--rerank", action="store_true", help="Enable Qwen3-Reranker-0.6B (top-16 -> top-8)")
    parser.add_argument("--min-relevance", type=float, default=0.50, help="Reranker relevance floor (0.0-1.0)")
    parser.add_argument("--no-check-conflicts", action="store_true")
    parser.add_argument("--conflict-threshold", type=float, default=0.5)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("--min-coverage", type=float, default=0.0)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    engine = MLXPointerEngine(args.adapter, mlx_model_id=args.mlx_model_id)
    print(f"Loaded MLX 4-bit {engine.mlx_model_id} + {args.adapter.name} in {(time.perf_counter()-t0)*1000:.0f}ms", file=sys.stderr)

    t0 = time.perf_counter()
    chunks, n_files, total_bytes = load_directory_chunks(
        args.dir, lines_per_chunk=args.lines_per_chunk, stride=args.stride
    )
    index = build_chunk_index(chunks)
    print(f"Indexed {n_files} files | {len(index.chunks)} chunks | {total_bytes:,}B in {(time.perf_counter()-t0)*1000:.1f}ms", file=sys.stderr)

    active_index: Any = index
    if args.rerank:
        from graft.mlx_rerank import MLXReranker, RerankedIndex

        t0 = time.perf_counter()
        reranker = MLXReranker()
        active_index = RerankedIndex(index, reranker, fetch_k=16, min_relevance=args.min_relevance)
        print(f"Loaded {reranker.model_id} in {(time.perf_counter()-t0)*1000:.0f}ms (top-16 -> top-8, min_rel={args.min_relevance})", file=sys.stderr)

    if args.schema is None:
        print("\nType a question (empty line or Ctrl-D to quit).\n")
        use_ansi = sys.stdout.isatty()
        while True:
            try:
                q = input("Q> ").strip()
            except EOFError:
                break
            if not q:
                break
            res = extract_mlx(
                engine,
                active_index,
                (FieldSpec("answer", q, "str"),),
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
            f = res.fields[0]
            print(f"A> {f.raw_text}")
            print(
                f"   (status={f.status}, conf={f.confidence:.2f}, rel={f.bm25_score:.2f}, "
                f"search+rerank={f.read_ms:.1f}ms, mlx={f.gen_ms:.0f}ms, ctx={f.ctx_tokens} toks)"
            )
            if f.reason:
                print(f"   conflict: {f.reason}")
            for opt in f.options:
                if opt.excerpt:
                    rendered = format_highlighted_excerpt(opt.excerpt, opt.raw_text, ansi=use_ansi)
                    print(f"   --- {opt.citation} ---")
                    for line in rendered.splitlines():
                        print(f"   | {line}")
            print()
        return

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


if __name__ == "__main__":
    main()
