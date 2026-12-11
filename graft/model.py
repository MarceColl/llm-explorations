from __future__ import annotations

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from graft.chunker import Chunk, ChunkIndex, retrieve_chunks


@dataclass(frozen=True, slots=True)
class GraftConfig:
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    k_slots: int = 8
    max_span_len: int = 128
    span_layers: int = 2
    cross_attn_layers: tuple[int, ...] = (3, 7, 11, 15, 19, 23)
    lora_rank: int = 8
    lora_alpha: float = 16.0


def config_from_adapter(path: str | Path, base_cfg: GraftConfig = GraftConfig()) -> GraftConfig:
    """Infer model_id, cross_attn_layers, span_layers, and lora_rank from a saved adapter file."""
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    loaded = load_file(str(path))
    model_id = meta.get("model_id", base_cfg.model_id)
    cross_idxs = sorted(
        {
            int(k.split(".")[1])
            for k in loaded
            if k.startswith("cross_layers.")
        }
    )
    lora_idxs = sorted(
        {
            int(k.split(".")[3])
            for k in loaded
            if k.startswith("base.model.layers.") and ".lora_a." in k
        }
    )
    lora_rank = next(
        (t.shape[0] for k, t in loaded.items() if k.endswith(".lora_a.weight")),
        0,
    )
    k_slots = int(loaded["slot_id_emb.weight"].shape[0]) if "slot_id_emb.weight" in loaded else base_cfg.k_slots
    span_layers = (
        int(meta["span_layers"])
        if "span_layers" in meta
        else (lora_idxs[0] if lora_idxs else base_cfg.span_layers)
    )
    return GraftConfig(
        model_id=model_id,
        k_slots=k_slots,
        max_span_len=base_cfg.max_span_len,
        span_layers=span_layers,
        cross_attn_layers=tuple(cross_idxs) if cross_idxs else base_cfg.cross_attn_layers,
        lora_rank=lora_rank,
        lora_alpha=base_cfg.lora_alpha,
    )


@dataclass(frozen=True, slots=True)
class GraftAnswer:
    text: str
    citations: tuple[str, ...]
    prompt_tokens: int
    generated_tokens: int


@dataclass(frozen=True, slots=True)
class SlotCandidate:
    slot_idx: int
    chunk: Chunk
    citation: str
    pointer_prob: float


@dataclass(frozen=True, slots=True)
class LocatedSlots:
    candidates: tuple[SlotCandidate, ...]
    p_abstain: float
    prompt_tokens: int
    locate_steps: int


@dataclass(frozen=True, slots=True)
class ExtractedOption:
    citation: str
    raw_answer: str
    pointer_prob: float
    read_prob: float
    min_token_prob: float
    excerpt: str = ""


@dataclass(frozen=True, slots=True)
class JointReadResult:
    answer: GraftAnswer
    status: Literal["ok", "not_found", "conflict"]
    confidence: float
    conflict_prob: float
    p_abstain: float
    options: tuple[ExtractedOption, ...]
    reason: str = ""


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class LoRALinear(nn.Module):
    """Dependency-free LoRA wrapper around a frozen Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / rank
        self.enabled = True
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.normal_(self.lora_a.weight, std=1.0 / math.sqrt(rank))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x.to(self.base.weight.dtype))
        if not self.enabled:
            return out
        lora = self.lora_b(self.lora_a(x.to(self.lora_a.weight.dtype))) * self.scale
        return out + lora.to(out.dtype)


class GatedCrossAttention(nn.Module):
    """Flamingo-style zero-gated cross-attention bolted onto Qwen's residual stream."""

    def __init__(self, d_model: int, head_dim: int = 64):
        super().__init__()
        self.n_heads = d_model // head_dim
        self.head_dim = head_dim
        self.q_norm = RMSNorm(d_model)
        self.mem_norm = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, mem: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, tq, d = x.shape
        tk = mem.shape[1]
        wd = self.wq.weight.dtype
        q = self.wq(self.q_norm(x.to(wd))).view(b, tq, self.n_heads, self.head_dim).transpose(1, 2)
        m = self.mem_norm(mem.to(wd))
        k = self.wk(m).view(b, tk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(m).view(b, tk, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(wd))
        out = self.wo(out.transpose(1, 2).contiguous().view(b, tq, d))
        return x + (torch.tanh(self.gate) * out).to(x.dtype)


def _causal_pad_mask(valid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Build [B, 1, T, T] additive causal + key-padding mask (never all -inf)."""
    _, t = valid.shape
    device = valid.device
    causal = torch.tril(torch.ones((t, t), dtype=torch.bool, device=device))
    allowed = causal[None, :, :] & valid[:, None, :]
    eye = torch.eye(t, dtype=torch.bool, device=device)[None, :, :]
    allowed = allowed | (~allowed.any(dim=-1, keepdim=True) & eye)
    zero = torch.zeros((), dtype=dtype, device=device)
    neg = torch.full((), -1e9, dtype=dtype, device=device)
    return torch.where(allowed[:, None, :, :], zero, neg)


class QwenPointerLM(nn.Module):
    def __init__(self, cfg: GraftConfig = GraftConfig(), *, base_model: nn.Module | None = None):
        super().__init__()
        self.cfg = cfg
        self.base = (
            base_model
            if base_model is not None
            else AutoModelForCausalLM.from_pretrained(cfg.model_id)
        )
        for p in self.base.parameters():
            p.requires_grad = False

        d = self.base.config.hidden_size
        self.vocab_size = self.base.config.vocab_size
        self.cite_offset = self.vocab_size
        self.unlock_id = self.vocab_size + cfg.k_slots

        if cfg.lora_rank > 0:
            for layer in self.base.model.layers[cfg.span_layers :]:
                layer.self_attn.q_proj = LoRALinear(
                    layer.self_attn.q_proj, rank=cfg.lora_rank, alpha=cfg.lora_alpha
                )
                layer.self_attn.v_proj = LoRALinear(
                    layer.self_attn.v_proj, rank=cfg.lora_rank, alpha=cfg.lora_alpha
                )

        self.slot_id_emb = nn.Embedding(cfg.k_slots, d)
        self.cite_in_emb = nn.Parameter(torch.zeros(1, d))
        self.unlock_in_emb = nn.Parameter(torch.zeros(1, d))
        nn.init.normal_(self.slot_id_emb.weight, std=0.02)
        nn.init.normal_(self.cite_in_emb, std=0.02)
        nn.init.normal_(self.unlock_in_emb, std=0.02)

        self.slot_key_proj = nn.Linear(d, d, bias=False)
        self.cite_q = nn.Linear(d, d, bias=False)
        self.unlock_head = nn.Linear(d, 1, bias=True)

        self.cross_layers = nn.ModuleDict(
            {str(i): GatedCrossAttention(d) for i in cfg.cross_attn_layers}
        )

    def _run_qwen_layer(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        position_ids: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        out = layer(
            x,
            attention_mask=attn_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
        )
        return out[0] if isinstance(out, tuple) else out

    def encode_slots(
        self,
        slot_tokens: torch.Tensor,
        slot_attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode [B, K, L] slots with Qwen's frozen first layers -> (mem, flat_valid, slot_keys, slot_valid)."""
        b, k, l = slot_tokens.shape
        valid_tok = slot_attn_mask.bool()
        slot_valid = valid_tok.any(dim=-1)

        flat_ids = slot_tokens.reshape(b * k, l)
        flat_mask = valid_tok.reshape(b * k, l)

        with torch.no_grad():
            x = self.base.model.embed_tokens(flat_ids)
            pos_ids = torch.arange(l, device=x.device).unsqueeze(0).expand(b * k, -1)
            pos_emb = self.base.model.rotary_emb(x, pos_ids)
            attn_mask = _causal_pad_mask(flat_mask, x.dtype)
            for layer in self.base.model.layers[: self.cfg.span_layers]:
                x = self._run_qwen_layer(layer, x, attn_mask, pos_ids, pos_emb)

        x = x.detach().view(b, k, l, -1)
        sk_dtype = self.slot_key_proj.weight.dtype
        slot_tags = self.slot_id_emb.weight[:k].to(sk_dtype)

        weights = valid_tok.to(sk_dtype).unsqueeze(-1)
        pooled = (x.to(sk_dtype) * weights).sum(dim=2) / weights.sum(dim=2).clamp(min=1.0)
        slot_keys = self.slot_key_proj(pooled) + slot_tags[None, :, :]

        mem = (x + slot_tags[None, :, None, :].to(x.dtype)).reshape(b, k * l, -1)
        flat_valid = valid_tok.reshape(b, k * l)
        return mem, flat_valid, slot_keys, slot_valid

    def _hard_slot_lock_mask(
        self,
        tokens: torch.Tensor,
        flat_valid: torch.Tensor,
        k: int,
        l: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Hard Slot-Lock: CITE(k) locks cross-attention to ONLY slot k; UNLOCK releases lock."""
        _, t = tokens.shape
        v = self.vocab_size
        is_cite = (tokens >= v) & (tokens < v + k)
        is_unlock = tokens == (v + k)
        is_event = is_cite | is_unlock

        pos = torch.arange(t, device=tokens.device)[None, :]
        last_pos = torch.where(is_event, pos, -1).cummax(dim=1).values
        has_event = last_pos >= 0
        last_tok = tokens.gather(1, last_pos.clamp(min=0))
        is_locked = has_event & (last_tok >= v) & (last_tok < v + k)
        locked_slot = (last_tok - v).clamp(0, k - 1)

        slot_ids = torch.arange(k, device=tokens.device)[None, None, :]
        allow_slot = torch.where(is_locked[:, :, None], slot_ids == locked_slot[:, :, None], True)
        allow_tok = allow_slot.repeat_interleave(l, dim=-1) & flat_valid[:, None, :]

        empty_row = ~allow_tok.any(dim=-1, keepdim=True)
        fallback = torch.zeros_like(allow_tok)
        fallback[:, :, 0] = True
        allow_tok = torch.where(empty_row, fallback, allow_tok)

        zero = torch.zeros((), dtype=dtype, device=tokens.device)
        neg = torch.full((), -1e9, dtype=dtype, device=tokens.device)
        return torch.where(allow_tok[:, None, :, :], zero, neg)

    def decode(
        self,
        tokens: torch.Tensor,
        token_valid: torch.Tensor,
        mem: torch.Tensor,
        flat_valid: torch.Tensor,
        slot_keys: torch.Tensor,
        slot_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Decode [B, T] unified token+pointer+unlock IDs -> [B, T, V + K + 1] logits."""
        b, t = tokens.shape
        k = slot_keys.shape[1]
        l = mem.shape[1] // k
        v = self.vocab_size

        base_ids = tokens.clamp(max=v - 1)
        x = self.base.model.embed_tokens(base_ids)

        is_cite = (tokens >= v) & (tokens < v + k)
        is_unlock = tokens == (v + k)
        if is_cite.any():
            cite_idx = (tokens - v).clamp(0, k - 1)
            cite_vec = (self.cite_in_emb + self.slot_id_emb(cite_idx)).to(x.dtype)
            x = torch.where(is_cite.unsqueeze(-1), cite_vec, x)
        if is_unlock.any():
            x = torch.where(is_unlock.unsqueeze(-1), self.unlock_in_emb.to(x.dtype), x)

        pos_ids = torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
        pos_emb = self.base.model.rotary_emb(x, pos_ids)
        self_mask = _causal_pad_mask(token_valid.bool(), x.dtype)
        step_mask = self._hard_slot_lock_mask(tokens, flat_valid, k, l, x.dtype)

        for idx, layer in enumerate(self.base.model.layers):
            x = self._run_qwen_layer(layer, x, self_mask, pos_ids, pos_emb)
            key = str(idx)
            if key in self.cross_layers:
                x = self.cross_layers[key](x, mem, step_mask)

        h = self.base.model.norm(x)
        vocab_logits = self.base.lm_head(h.to(self.base.lm_head.weight.dtype))
        scale = 1.0 / math.sqrt(h.shape[-1])
        h_q = h.to(self.cite_q.weight.dtype)
        sk = slot_keys.to(self.cite_q.weight.dtype)
        cite_logits = torch.bmm(self.cite_q(h_q), sk.transpose(1, 2)) * scale
        cite_logits = cite_logits.masked_fill(~slot_valid[:, None, :], -1e9)
        unlock_logit = self.unlock_head(h_q)
        return torch.cat([vocab_logits.float(), cite_logits.float(), unlock_logit.float()], dim=-1)

    def forward(
        self,
        tokens: torch.Tensor,
        token_valid: torch.Tensor,
        slot_tokens: torch.Tensor,
        slot_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        mem, flat_valid, slot_keys, slot_valid = self.encode_slots(slot_tokens, slot_attn_mask)
        return self.decode(tokens, token_valid, mem, flat_valid, slot_keys, slot_valid)

    @contextmanager
    def base_only(self) -> Iterator[None]:
        """Temporarily disable LoRA adapters so self.base runs as unmodified frozen Qwen."""
        loras = [m for m in self.modules() if isinstance(m, LoRALinear)]
        prev = [m.enabled for m in loras]
        for m in loras:
            m.enabled = False
        try:
            yield
        finally:
            for m, state in zip(loras, prev):
                m.enabled = state

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def save_adapter(self, path: str | Path) -> None:
        state = {
            name: param.detach().to(torch.bfloat16).cpu().contiguous()
            for name, param in self.named_parameters()
            if param.requires_grad
        }
        save_file(
            state,
            str(path),
            metadata={"model_id": self.cfg.model_id, "span_layers": str(self.cfg.span_layers)},
        )

    def load_adapter(self, path: str | Path) -> None:
        loaded = load_file(str(path))
        own = dict(self.named_parameters())
        missing = [k for k in loaded if k not in own]
        if missing:
            raise ValueError(f"Adapter keys not found in model: {missing[:5]}")
        with torch.no_grad():
            for name, tensor in loaded.items():
                own[name].copy_(tensor.to(device=own[name].device, dtype=own[name].dtype))


def tokenize_slots(
    slots: tuple[Chunk, ...],
    tokenizer,
    cfg: GraftConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids_rows: list[list[int]] = []
    mask_rows: list[list[int]] = []
    for i in range(cfg.k_slots):
        if i < len(slots):
            text = f"{slots[i].file}: {slots[i].format_scoped_text()}"
            toks = tokenizer.encode(text, add_special_tokens=False)[: cfg.max_span_len]
            if not toks:
                toks = [pad_id]
            pad_n = cfg.max_span_len - len(toks)
            ids_rows.append(toks + [pad_id] * pad_n)
            mask_rows.append([1] * len(toks) + [0] * pad_n)
        else:
            ids_rows.append([pad_id] * cfg.max_span_len)
            mask_rows.append([0] * cfg.max_span_len)
    return (
        torch.tensor([ids_rows], dtype=torch.long, device=device),
        torch.tensor([mask_rows], dtype=torch.long, device=device),
    )


def format_prompt(question: str, tokenizer) -> list[int]:
    text = f"Question: {question.strip()}\nAnswer:"
    return tokenizer.encode(text, add_special_tokens=True)


def render_graft(
    token_ids: list[int],
    slots: tuple[Chunk, ...],
    tokenizer,
    vocab_size: int,
    k_slots: int,
    prompt_tokens: int,
) -> GraftAnswer:
    buf: list[int] = []
    parts: list[str] = []
    citations: list[str] = []
    unlock_id = vocab_size + k_slots

    def flush() -> None:
        if buf:
            parts.append(tokenizer.decode(buf, skip_special_tokens=True))
            buf.clear()

    for tid in token_ids:
        if tid == tokenizer.eos_token_id:
            break
        if tid < vocab_size:
            buf.append(tid)
        elif tid < vocab_size + len(slots):
            flush()
            ref = slots[tid - vocab_size].format_ref()
            citations.append(ref)
            parts.append(ref)
        elif tid == unlock_id:
            continue

    flush()
    return GraftAnswer(
        text="".join(parts).strip(),
        citations=tuple(citations),
        prompt_tokens=prompt_tokens,
        generated_tokens=len(token_ids),
    )


@torch.no_grad()
def generate_graft(
    model: QwenPointerLM,
    tokenizer,
    index: ChunkIndex,
    question: str,
    *,
    max_new_tokens: int = 128,
    slots_override: tuple[Chunk, ...] | None = None,
) -> tuple[GraftAnswer, tuple[Chunk, ...]]:
    model.eval()
    device = next(model.parameters()).device
    slots = slots_override if slots_override is not None else retrieve_chunks(index, question, k=model.cfg.k_slots)
    slot_ids, slot_mask = tokenize_slots(slots, tokenizer, model.cfg, device)
    mem, flat_valid, slot_keys, slot_valid = model.encode_slots(slot_ids, slot_mask)

    prompt = format_prompt(question, tokenizer)
    seq = list(prompt)
    generated: list[int] = []

    for _ in range(max_new_tokens):
        x = torch.tensor([seq], dtype=torch.long, device=device)
        valid = torch.ones_like(x)
        logits = model.decode(x, valid, mem, flat_valid, slot_keys, slot_valid)
        nxt = int(logits[0, -1].argmax().item())
        if nxt == tokenizer.eos_token_id:
            break
        seq.append(nxt)
        generated.append(nxt)

    return render_graft(generated, slots, tokenizer, model.vocab_size, model.cfg.k_slots, len(prompt)), slots


@torch.no_grad()
def generate_locate_read(
    model: QwenPointerLM,
    tokenizer,
    index: ChunkIndex,
    question: str,
    *,
    max_new_tokens: int = 64,
    max_locate_tokens: int = 4,
    max_candidates: int = 2,
    slots_override: tuple[Chunk, ...] | None = None,
) -> tuple[GraftAnswer, tuple[Chunk, ...]]:
    """2-stage grounded decode: Stage 1 pointer-locates top candidate slots, Stage 2 exact-reads via frozen base."""
    model.eval()
    device = next(model.parameters()).device
    slots = slots_override if slots_override is not None else retrieve_chunks(index, question, k=model.cfg.k_slots)
    if not slots:
        return GraftAnswer("Not found in the provided files.", (), 0, 0), ()

    slot_ids, slot_mask = tokenize_slots(slots, tokenizer, model.cfg, device)
    mem, flat_valid, slot_keys, slot_valid = model.encode_slots(slot_ids, slot_mask)

    # Stage 1: Locate exact slot(s) via trained pointer head (typically 1-2 tokens).
    prompt = format_prompt(question, tokenizer)
    seq = list(prompt)
    candidate_slots: list[int] = []
    locate_steps = 0
    for _ in range(max_locate_tokens):
        x = torch.tensor([seq], dtype=torch.long, device=device)
        valid = torch.ones_like(x)
        logits = model.decode(x, valid, mem, flat_valid, slot_keys, slot_valid)
        last = logits[0, -1]
        nxt = int(last.argmax().item())
        locate_steps += 1
        if nxt == tokenizer.eos_token_id:
            break
        if model.vocab_size <= nxt < model.vocab_size + len(slots):
            cite_scores = last[model.vocab_size : model.vocab_size + len(slots)]
            k_take = min(max_candidates, len(slots))
            candidate_slots = [int(i) for i in torch.topk(cite_scores, k=k_take).indices.tolist()]
            break
        seq.append(nxt)

    if not candidate_slots:
        return GraftAnswer("Not found in the provided files.", (), len(prompt), locate_steps), slots

    # Stage 2: Exact causal read over 1 cited chunk at a time using unmodified frozen Qwen base.
    # Falls back to pointer candidate #2 only if Stage 2 explicitly rejects #1 with "Not found".
    total_prompt = 0
    total_gen = locate_steps
    for slot_idx in candidate_slots:
        chunk = slots[slot_idx]
        ref = chunk.format_ref()
        messages = [
            {
                "role": "system",
                "content": (
                    "Extract the exact answer to the question using ONLY the provided snippet. "
                    "Reply with ONLY the exact value or concise phrase verbatim from the snippet. "
                    "If the snippet does not contain the answer, reply exactly: Not found."
                ),
            },
            {
                "role": "user",
                "content": f"Snippet ({ref}):\n{chunk.text}\n\nQuestion: {question.strip()}",
            },
        ]
        read_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(read_prompt, return_tensors="pt").to(device)
        prompt_len = int(enc["input_ids"].shape[1])
        total_prompt += prompt_len

        with model.base_only():
            out_ids = model.base.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )

        gen_ids = out_ids[0, prompt_len:]
        extracted = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        total_gen += int(gen_ids.shape[0])

        if extracted and not extracted.lower().startswith("not found"):
            return GraftAnswer(f"{ref} {extracted}", (ref,), total_prompt, total_gen), slots

    return GraftAnswer("Not found in the provided files.", (), total_prompt, total_gen), slots


_SNIPPET_TAG_RE = re.compile(r"^\s*\[?S(\d+)\]?:?\s*", re.IGNORECASE)


def _base_generate_with_probs(
    model: QwenPointerLM,
    tokenizer,
    messages: list[dict[str, str]],
    device: torch.device,
    max_new_tokens: int = 64,
) -> tuple[str, float, float, int, int]:
    """Run frozen base Qwen with KV cache and return (text, geom_mean_prob, min_tok_prob, prompt_len, gen_len)."""
    read_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(read_prompt, return_tensors="pt").to(device)
    prompt_len = int(enc["input_ids"].shape[1])

    with model.base_only():
        out = model.base.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.eos_token_id,
            output_scores=True,
            return_dict_in_generate=True,
        )

    gen_ids = out.sequences[0, prompt_len:]
    eos_id = tokenizer.eos_token_id
    tok_probs: list[float] = []
    for step_idx, step_scores in enumerate(out.scores):
        if step_idx >= len(gen_ids):
            break
        tid = int(gen_ids[step_idx].item())
        if tid == eos_id:
            break
        p = float(F.softmax(step_scores[0].float(), dim=-1)[tid].item())
        tok_probs.append(max(p, 1e-12))

    if tok_probs:
        geom_mean = math.exp(sum(math.log(p) for p in tok_probs) / len(tok_probs))
        min_prob = min(tok_probs)
    else:
        geom_mean = 0.0
        min_prob = 0.0

    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, geom_mean, min_prob, prompt_len, int(gen_ids.shape[0])


def _base_yes_no_prob(
    model: QwenPointerLM,
    tokenizer,
    messages: list[dict[str, str]],
    device: torch.device,
) -> tuple[float, int]:
    """Single forward pass on frozen base Qwen returning exact P(Yes) vs P(No)."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = int(enc["input_ids"].shape[1])

    with model.base_only():
        logits = model.base(**enc).logits[0, -1].float()

    probs = F.softmax(logits, dim=-1)
    yes_ids = {tokenizer.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes", "YES")}
    no_ids = {tokenizer.encode(w, add_special_tokens=False)[0] for w in ("No", "no", "NO")}
    p_yes = sum(float(probs[i].item()) for i in yes_ids)
    p_no = sum(float(probs[i].item()) for i in no_ids)
    denom = p_yes + p_no
    return (p_yes / denom if denom > 0.0 else 0.0), prompt_len


@torch.no_grad()
def locate_slots(
    model: QwenPointerLM,
    tokenizer,
    slots: tuple[Chunk, ...],
    question: str,
    *,
    top_k: int = 3,
    abstain_threshold: float = 0.98,
) -> LocatedSlots:
    """Stage 1: Single forward pass on `prompt + ' '` reading P(abstain) at -2 and slot pointer probs at -1."""
    model.eval()
    device = next(model.parameters()).device
    if not slots:
        return LocatedSlots((), 1.0, 0, 0)

    slot_ids, slot_mask = tokenize_slots(slots, tokenizer, model.cfg, device)
    mem, flat_valid, slot_keys, slot_valid = model.encode_slots(slot_ids, slot_mask)

    prompt = format_prompt(question, tokenizer)
    space_toks = tokenizer.encode(" ", add_special_tokens=False)
    not_toks = tokenizer.encode("Not", add_special_tokens=False)
    seq = prompt + space_toks[:1]

    x = torch.tensor([seq], dtype=torch.long, device=device)
    valid = torch.ones_like(x)
    logits = model.decode(x, valid, mem, flat_valid, slot_keys, slot_valid)

    # Position -2 is right after "Answer:" -> compare P("Not") vs P(" " | CITE) for abstention probability.
    step0_probs = F.softmax(logits[0, -2].float(), dim=-1)
    p_abstain = float(step0_probs[not_toks[0]].item()) if not_toks else 0.0

    # Position -1 is right after "Answer: " -> exact pointer logits over all K retrieved slots.
    step1_logits = logits[0, -1].float()
    slot_logits = step1_logits[model.vocab_size : model.vocab_size + len(slots)]
    # Normalize over the retrieved slots so pointer_prob reflects relative confidence across candidates.
    cite_probs = F.softmax(slot_logits, dim=-1)

    if p_abstain >= abstain_threshold:
        return LocatedSlots((), p_abstain, len(prompt), 1)

    order = [int(i) for i in torch.argsort(cite_probs, descending=True).tolist()]
    picked = order[: min(top_k, len(slots))]

    # Ensure at least one distinct-file candidate is included when available for cross-file conflict checks.
    if len(picked) >= 2 and len({slots[i].file for i in picked}) == 1:
        main_file = slots[picked[0]].file
        alt = next((i for i in order[len(picked) :] if slots[i].file != main_file), None)
        if alt is not None:
            picked[-1] = alt

    cands = tuple(
        SlotCandidate(
            slot_idx=i,
            chunk=slots[i],
            citation=slots[i].format_ref(),
            pointer_prob=float(cite_probs[i].item()),
        )
        for i in picked
    )
    return LocatedSlots(cands, p_abstain, len(prompt), 1)


def _read_single_candidate(
    model: QwenPointerLM,
    tokenizer,
    cand: SlotCandidate,
    question: str,
    device: torch.device,
    max_new_tokens: int = 64,
) -> tuple[ExtractedOption | None, int, int]:
    """Read 1 candidate chunk via unmodified frozen Qwen base and return (option_or_None, prompt_len, gen_len)."""
    msgs = [
        {
            "role": "system",
            "content": (
                "Extract the exact answer to the question using ONLY the provided snippet. "
                "Reply with ONLY the exact value (keeping any unit like 'per minute' or 'per second') "
                "or concise phrase verbatim from the snippet — no extra commentary. "
                "If the snippet is about a different subject, entity, property, or environment/scope than the question asks about, "
                "or does not contain the answer, reply exactly: Not found."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Snippet ({cand.citation}"
                + (f" | {cand.chunk.context}" if cand.chunk.context else "")
                + f"):\n{cand.chunk.text}\n\nQuestion: {question.strip()}"
            ),
        },
    ]
    txt, r_prob, min_p, plen, glen = _base_generate_with_probs(
        model, tokenizer, msgs, device, max_new_tokens=max_new_tokens
    )
    cleaned = txt.strip()
    if len(cleaned) >= 2 and cleaned[0] == "[" and cleaned[-1] == "]":
        cleaned = cleaned[1:-1].strip()
    if not cleaned or cleaned.lower().startswith("not found"):
        return None, plen, glen
    return ExtractedOption(cand.citation, cleaned, cand.pointer_prob, r_prob, min_p, cand.chunk.text), plen, glen


@torch.no_grad()
def generate_joint_read(
    model: QwenPointerLM,
    tokenizer,
    index: ChunkIndex,
    question: str,
    *,
    top_k: int = 3,
    check_conflicts: bool = True,
    conflict_threshold: float = 0.5,
    max_new_tokens: int = 64,
    slots_override: tuple[Chunk, ...] | None = None,
) -> tuple[JointReadResult, tuple[Chunk, ...]]:
    """2-stage Locate -> Per-Option Exact Read -> Contextual Conflict Judge with calibrated probabilities."""
    model.eval()
    device = next(model.parameters()).device
    slots = slots_override if slots_override is not None else retrieve_chunks(index, question, k=model.cfg.k_slots)
    if not slots:
        ans = GraftAnswer("Not found in the provided files.", (), 0, 0)
        return JointReadResult(ans, "not_found", 1.0, 0.0, 1.0, ()), ()

    located = locate_slots(model, tokenizer, slots, question, top_k=top_k)
    if not located.candidates:
        ans = GraftAnswer("Not found in the provided files.", (), located.prompt_tokens, located.locate_steps)
        return JointReadResult(ans, "not_found", located.p_abstain, 0.0, located.p_abstain, ()), slots

    cands = located.candidates
    total_prompt = located.prompt_tokens
    total_gen = located.locate_steps

    # Extract exact answer + token probabilities from top candidate chunks.
    # For single-file corpora (or check_conflicts=False), stop on the first valid candidate (fast path).
    # For multi-file corpora with check_conflicts=True, read up to 2 distinct files to compare contextually.
    distinct_files = {c.chunk.file for c in cands}
    multi_file = check_conflicts and len(distinct_files) >= 2
    valid_pairs: list[tuple[SlotCandidate, ExtractedOption]] = []
    seen_files: set[str] = set()

    for cand in cands:
        if multi_file and cand.chunk.file in seen_files:
            continue
        opt, plen, glen = _read_single_candidate(model, tokenizer, cand, question, device, max_new_tokens)
        total_prompt += plen
        total_gen += glen
        if opt is None:
            continue
        seen_files.add(cand.chunk.file)
        valid_pairs.append((cand, opt))
        if not multi_file or len(valid_pairs) >= 2:
            break

    if not valid_pairs:
        ans = GraftAnswer("Not found in the provided files.", (), total_prompt, total_gen)
        return JointReadResult(ans, "not_found", max(located.p_abstain, 0.5), 0.0, located.p_abstain, ()), slots

    # Only 1 source answered (or identical answers across sources): clean single-answer win.
    norm_answers = {
        " ".join(re.sub(r"[^\w\s$%.,/-]+", "", opt.raw_answer.lower()).split()).strip(" .,:;")
        for _, opt in valid_pairs
    }
    if len(valid_pairs) == 1 or len(norm_answers) == 1:
        _, primary = valid_pairs[0]
        all_opts = tuple(opt for _, opt in valid_pairs)
        ans = GraftAnswer(f"{primary.citation} {primary.raw_answer}", (primary.citation,), total_prompt, total_gen)
        return JointReadResult(ans, "ok", primary.read_prob, 0.0, located.p_abstain, all_opts), slots

    # Two distinct files produced DIFFERENT answers -> run 1-forward-pass Contextual Conflict Judge
    # with BOTH full snippets AND BOTH extracted answers laid side-by-side.
    (c1, o1), (c2, o2) = valid_pairs[0], valid_pairs[1]
    judge_msgs = [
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
                f"Question: {question.strip()}\n\n"
                f"Source A ({c1.citation}"
                + (f" | {c1.chunk.context}" if c1.chunk.context else "")
                + f"):\n{c1.chunk.text}\nExtracted A: {o1.raw_answer}\n\n"
                f"Source B ({c2.citation}"
                + (f" | {c2.chunk.context}" if c2.chunk.context else "")
                + f"):\n{c2.chunk.text}\nExtracted B: {o2.raw_answer}\n\n"
                "Do Source A and Source B directly contradict each other? Reply Yes or No."
            ),
        },
    ]
    conflict_prob, j_plen = _base_yes_no_prob(model, tokenizer, judge_msgs, device)
    total_prompt += j_plen
    total_gen += 1

    all_opts = (o1, o2)
    if conflict_prob >= conflict_threshold:
        reason_msgs = [
            {
                "role": "system",
                "content": "In one short sentence (max 25 words), state the contradiction between Source A and Source B.",
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question.strip()}\n"
                    f"Source A ({c1.citation}): {o1.raw_answer}\n"
                    f"Source B ({c2.citation}): {o2.raw_answer}"
                ),
            },
        ]
        reason, _, _, r_plen, r_glen = _base_generate_with_probs(
            model, tokenizer, reason_msgs, device, max_new_tokens=40
        )
        total_prompt += r_plen
        total_gen += r_glen
        summary = f"{o1.citation} {o1.raw_answer} vs {o2.citation} {o2.raw_answer} (conflicting sources)"
        ans = GraftAnswer(summary, (o1.citation, o2.citation), total_prompt, total_gen)
        return (
            JointReadResult(ans, "conflict", conflict_prob, conflict_prob, located.p_abstain, all_opts, reason),
            slots,
        )

    # Judge says compatible (e.g. equivalent units or different scope) -> return highest-confidence option
    # while keeping BOTH options + their probabilities visible in provenance!
    best_opt = max(all_opts, key=lambda o: o.pointer_prob * o.read_prob)
    ans = GraftAnswer(f"{best_opt.citation} {best_opt.raw_answer}", (best_opt.citation,), total_prompt, total_gen)
    return JointReadResult(ans, "ok", best_opt.read_prob, conflict_prob, located.p_abstain, all_opts), slots
