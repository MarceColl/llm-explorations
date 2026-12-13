from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from index import Index, Span, retrieve

PAD = 256
BOS = 257
SEP = 258
EOS = 259
VOCAB_SIZE = 260


@dataclass(frozen=True, slots=True)
class ModelConfig:
    d_model: int = 256
    n_heads: int = 8
    n_span_layers: int = 2
    n_dec_layers: int = 4
    k_slots: int = 8
    max_span_len: int = 48
    max_seq_len: int = 160


@dataclass(frozen=True, slots=True)
class RenderedAnswer:
    text: str
    citations: tuple[tuple[str, int], ...]
    prompt_bytes: int
    generated_tokens: int


class Attention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, *, use_rope: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.rope = nn.RoPE(self.head_dim) if use_rope else None
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def __call__(self, q: mx.array, kv: mx.array, mask: mx.array | str | None = None) -> mx.array:
        b, tq, d = q.shape
        tk = kv.shape[1]
        qh = self.wq(q).reshape(b, tq, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        kh = self.wk(kv).reshape(b, tk, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        vh = self.wv(kv).reshape(b, tk, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.rope is not None:
            qh = self.rope(qh)
            kh = self.rope(kh)
        out = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=self.scale, mask=mask)
        return self.wo(out.transpose(0, 2, 1, 3).reshape(b, tq, d))


class MLP(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.fc2 = nn.Linear(d_model * 2, d_model, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class SpanBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, *, use_rope: bool):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = Attention(d_model, n_heads, use_rope=use_rope)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = MLP(d_model)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        h = self.norm1(x)
        x = x + self.attn(h, h, mask=mask)
        return x + self.mlp(self.norm2(x))


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, *, use_rope: bool):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.self_attn = Attention(d_model, n_heads, use_rope=use_rope)
        self.norm2 = nn.RMSNorm(d_model)
        self.cross_attn = Attention(d_model, n_heads, use_rope=False)
        self.norm3 = nn.RMSNorm(d_model)
        self.mlp = MLP(d_model)

    def __call__(self, x: mx.array, mem: mx.array, mem_mask: mx.array) -> mx.array:
        h = self.norm1(x)
        x = x + self.self_attn(h, h, mask="causal")
        x = x + self.cross_attn(self.norm2(x), mem, mask=mem_mask)
        return x + self.mlp(self.norm3(x))


class MemPointerLM(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.emb_scale = math.sqrt(d)

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d)
        self.slot_id_emb = nn.Embedding(cfg.k_slots, d)
        self.cite_in_emb = mx.zeros((1, d))

        # Alternating RoPE / NoPE layers (iRoPE) for position-invariant induction + content match.
        self.span_blocks = [
            SpanBlock(d, cfg.n_heads, use_rope=(i % 2 == 0)) for i in range(cfg.n_span_layers)
        ]
        self.span_norm = nn.RMSNorm(d)
        self.slot_key_proj = nn.Linear(d, d, bias=False)

        self.dec_blocks = [
            DecoderBlock(d, cfg.n_heads, use_rope=(i % 2 == 0)) for i in range(cfg.n_dec_layers)
        ]
        self.dec_norm = nn.RMSNorm(d)
        self.lm_head = nn.Linear(d, VOCAB_SIZE, bias=False)
        self.cite_q = nn.Linear(d, d, bias=False)

    def encode_slots(
        self, slot_tokens: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Encode [B, K, L] byte slots -> (mem, mem_mask, slot_keys, slot_valid)."""
        b, k, l = slot_tokens.shape
        valid_tok = slot_tokens != PAD  # [B, K, L]
        slot_valid = mx.any(valid_tok, axis=-1)  # [B, K]

        x = (self.tok_emb(slot_tokens) * self.emb_scale).reshape(b * k, l, -1)

        key_valid = valid_tok.reshape(b * k, l)
        safe_valid = mx.where(mx.any(key_valid, axis=-1, keepdims=True), key_valid, True)
        span_mask = mx.where(safe_valid[:, None, None, :], 0.0, -1e9)

        for blk in self.span_blocks:
            x = blk(x, span_mask)
        x = self.span_norm(x).reshape(b, k, l, -1)

        slot_tags = self.slot_id_emb.weight[:k] * self.emb_scale  # [K, D]
        weights = valid_tok.astype(x.dtype)[..., None]
        pooled = (x * weights).sum(axis=2) / mx.maximum(weights.sum(axis=2), 1.0)
        slot_keys = self.slot_key_proj(pooled) + slot_tags[None, :, :]  # [B, K, D]

        mem = (x + slot_tags[None, :, None, :]).reshape(b, k * l, -1)
        flat_valid = valid_tok.reshape(b, k * l)
        safe_mem = mx.where(mx.any(flat_valid, axis=-1, keepdims=True), flat_valid, True)
        mem_mask = mx.where(safe_mem[:, None, None, :], 0.0, -1e9)
        return mem, mem_mask, slot_keys, slot_valid

    def decode(
        self,
        tokens: mx.array,
        mem: mx.array,
        mem_mask: mx.array,
        slot_keys: mx.array,
        slot_valid: mx.array,
    ) -> mx.array:
        """Decode [B, T] token+pointer sequence -> unified [B, T, V + K] logits.

        Hard Slot-Lock: once a CITE(k) pointer is emitted, cross-attention locks exclusively
        to slot k until the next CITE pointer is emitted—making citations causally faithful.
        """
        _, t = tokens.shape
        k = slot_keys.shape[1]
        l = mem.shape[1] // k

        is_cite = tokens >= VOCAB_SIZE
        pos = mx.arange(t)[None, :]
        last_cite_pos = mx.cummax(mx.where(is_cite, pos, -1), axis=1)
        has_lock = last_cite_pos >= 0
        locked_slot = mx.take_along_axis(tokens, mx.maximum(last_cite_pos, 0), axis=1) - VOCAB_SIZE

        slot_ids = mx.arange(k)[None, None, :]
        allow_slot = mx.where(has_lock[:, :, None], slot_ids == locked_slot[:, :, None], True)
        allow_tok = mx.repeat(allow_slot, l, axis=-1)[:, None, :, :]
        step_mask = mx.where(allow_tok, mem_mask, -1e9)

        cite_embs = self.cite_in_emb + self.slot_id_emb.weight[:k]
        embed_table = mx.concatenate([self.tok_emb.weight, cite_embs], axis=0) * self.emb_scale
        x = embed_table[tokens]

        for blk in self.dec_blocks:
            x = blk(x, mem, step_mask)
        h = self.dec_norm(x)

        vocab_logits = self.lm_head(h)
        scale = 1.0 / math.sqrt(self.cfg.d_model)
        cite_logits = (self.cite_q(h) @ slot_keys.transpose(0, 2, 1)) * scale
        cite_logits = mx.where(slot_valid[:, None, :], cite_logits, -1e9)
        return mx.concatenate([vocab_logits, cite_logits], axis=-1)

    def __call__(self, tokens: mx.array, slot_tokens: mx.array) -> mx.array:
        mem, mem_mask, slot_keys, slot_valid = self.encode_slots(slot_tokens)
        return self.decode(tokens, mem, mem_mask, slot_keys, slot_valid)


def encode_slots_to_array(slots: tuple[Span, ...], cfg: ModelConfig) -> mx.array:
    rows: list[list[int]] = []
    for i in range(cfg.k_slots):
        if i < len(slots):
            raw = list(slots[i].text.encode("utf-8"))[: cfg.max_span_len]
            rows.append(raw + [PAD] * (cfg.max_span_len - len(raw)))
        else:
            rows.append([PAD] * cfg.max_span_len)
    return mx.array([rows], dtype=mx.int32)


def render(token_ids: list[int], slots: tuple[Span, ...], prompt_bytes: int) -> RenderedAnswer:
    out_bytes = bytearray()
    chunks: list[str] = []
    citations: list[tuple[str, int]] = []

    def flush_bytes() -> None:
        if out_bytes:
            chunks.append(out_bytes.decode("utf-8", errors="replace"))
            out_bytes.clear()

    for tid in token_ids:
        if tid == EOS:
            break
        if tid < 256:
            out_bytes.append(tid)
        elif tid >= VOCAB_SIZE:
            slot_idx = tid - VOCAB_SIZE
            if 0 <= slot_idx < len(slots):
                flush_bytes()
                span = slots[slot_idx]
                citations.append((span.file, span.line))
                chunks.append(f"[{span.file}:{span.line}]")

    flush_bytes()
    return RenderedAnswer(
        text="".join(chunks),
        citations=tuple(citations),
        prompt_bytes=prompt_bytes,
        generated_tokens=len(token_ids),
    )


def generate(
    model: MemPointerLM,
    index: Index,
    question: str,
    *,
    max_new_tokens: int = 120,
    slots_override: tuple[Span, ...] | None = None,
) -> tuple[RenderedAnswer, tuple[Span, ...]]:
    cfg = model.cfg
    slots = slots_override if slots_override is not None else retrieve(index, question, k=cfg.k_slots)
    slot_arr = encode_slots_to_array(slots, cfg)
    mem, mem_mask, slot_keys, slot_valid = model.encode_slots(slot_arr)
    mx.eval(mem, mem_mask, slot_keys, slot_valid)

    prompt = [BOS, *question.encode("utf-8"), SEP]
    seq = list(prompt)
    generated: list[int] = []

    for _ in range(min(max_new_tokens, cfg.max_seq_len - len(prompt))):
        logits = model.decode(mx.array([seq], dtype=mx.int32), mem, mem_mask, slot_keys, slot_valid)
        nxt = int(mx.argmax(logits[0, -1]).item())
        if nxt == EOS:
            break
        seq.append(nxt)
        generated.append(nxt)

    return render(generated, slots, prompt_bytes=len(prompt)), slots
