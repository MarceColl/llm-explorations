from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx_lm

DEFAULT_MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


@dataclass(frozen=True, slots=True)
class CachedRun:
    prompt: str
    token_ids: tuple[int, ...]
    token_texts: tuple[str, ...]
    # Each list has length n_layers (28) of float32 arrays [T, D]
    x_in: tuple[mx.array, ...]
    attn_delta: tuple[mx.array, ...]
    x_mid: tuple[mx.array, ...]
    mlp_delta: tuple[mx.array, ...]
    x_out: tuple[mx.array, ...]
    # Length n_layers of float32 arrays [n_heads, T, T]
    attn_weights: tuple[mx.array, ...]
    trace_ms: float


def _pretty_token(tokenizer: Any, tid: int) -> str:
    txt = tokenizer.decode([tid])
    return txt


def _fingerprint(vec_f32: mx.array, bins: int = 48) -> dict[str, Any]:
    """Downsample a [D] float vector into `bins` signed chunk means + summary stats for visual display."""
    d = int(vec_f32.shape[0])
    step = max(1, d // bins)
    trimmed = vec_f32[: step * bins].reshape(bins, step)
    means = mx.mean(trimmed, axis=1)
    l2 = float(mx.sqrt(mx.sum(vec_f32 * vec_f32)).item())
    vmin = float(mx.min(vec_f32).item())
    vmax = float(mx.max(vec_f32).item())
    vstd = float(mx.sqrt(mx.mean(vec_f32 * vec_f32)).item())
    mx.eval(means)
    return {
        "norm": round(l2, 2),
        "min": round(vmin, 2),
        "max": round(vmax, 2),
        "rms": round(vstd, 3),
        "bins": [round(float(x), 3) for x in means.tolist()],
    }


def _cosine(a: mx.array, b: mx.array) -> float:
    denom = mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b))
    val = mx.sum(a * b) / mx.maximum(denom, 1e-8)
    return round(float(val.item()), 3)


class QwenXRayEngine:
    """Layer-by-layer residual stream, Logit Lens, Direct Logit Attribution, and attention inspector."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.model_id = model_id
        t0 = time.perf_counter()
        self.model, self.tokenizer = mlx_lm.load(model_id)
        self.load_ms = (time.perf_counter() - t0) * 1000
        self.n_layers = len(self.model.model.layers)
        self.d_model = int(self.model.args.hidden_size)
        self.n_heads = int(self.model.args.num_attention_heads)
        self.n_kv_heads = int(self.model.args.num_key_value_heads)
        self.vocab_size = int(self.model.args.vocab_size)
        self.tie_word_embeddings = bool(self.model.args.tie_word_embeddings)
        self._last_run: CachedRun | None = None

    def _lm_head(self, h: mx.array) -> mx.array:
        if self.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(h)
        return self.model.lm_head(h)

    def _project_normed(self, h_f32: mx.array) -> mx.array:
        """Apply final RMSNorm + lm_head (Logit Lens)."""
        normed = self.model.model.norm(h_f32.astype(mx.float16))
        return self._lm_head(normed).astype(mx.float32)

    def _project_delta_dla(self, delta_f32: mx.array, ref_state_f32: mx.array) -> mx.array:
        """Direct Logit Attribution: linear contribution of `delta` scaled by ref_state's final RMSNorm scale."""
        eps = float(self.model.args.rms_norm_eps)
        inv_rms = mx.rsqrt(mx.mean(ref_state_f32 * ref_state_f32, axis=-1, keepdims=True) + eps)
        norm_w = self.model.model.norm.weight.astype(mx.float32)
        scaled = (delta_f32 * inv_rms * norm_w).astype(mx.float16)
        return self._lm_head(scaled).astype(mx.float32)

    def _run_attention_with_weights(
        self, attn: Any, x_norm: mx.array, causal_mask: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Exact Qwen2 Attention returning (attn_delta [1, T, D], weights [n_heads, T, T])."""
        b, t, _ = x_norm.shape
        q = attn.q_proj(x_norm).reshape(b, t, attn.n_heads, -1).transpose(0, 2, 1, 3)
        k = attn.k_proj(x_norm).reshape(b, t, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = attn.v_proj(x_norm).reshape(b, t, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        q = attn.rope(q)
        k = attn.rope(k)

        repeats = attn.n_heads // attn.n_kv_heads
        if repeats > 1:
            k = mx.repeat(k, repeats, axis=1)
            v = mx.repeat(v, repeats, axis=1)

        scores = (q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)) * attn.scale
        scores = scores + causal_mask
        weights = mx.softmax(scores, axis=-1)  # [1, n_heads, T, T]
        out = (weights.astype(v.dtype) @ v).transpose(0, 2, 1, 3).reshape(b, t, -1)
        delta = attn.o_proj(out)
        return delta, weights[0]

    def trace_prompt(self, prompt: str, *, max_tokens: int = 64) -> CachedRun:
        t0 = time.perf_counter()
        ids = list(self.tokenizer.encode(prompt))
        if not ids:
            ids = [self.tokenizer.eos_token_id or 0]
        ids = ids[:max_tokens]
        tok_texts = tuple(_pretty_token(self.tokenizer, tid) for tid in ids)
        t_len = len(ids)

        x = self.model.model.embed_tokens(mx.array([ids], dtype=mx.int32))  # [1, T, D]
        causal_mask = mx.triu(mx.full((t_len, t_len), -1e9, dtype=mx.float32), k=1)[None, None, :, :]

        x_in_list: list[mx.array] = []
        attn_d_list: list[mx.array] = []
        x_mid_list: list[mx.array] = []
        mlp_d_list: list[mx.array] = []
        x_out_list: list[mx.array] = []
        attn_w_list: list[mx.array] = []

        for layer in self.model.model.layers:
            x_in_list.append(x[0].astype(mx.float32))
            a_delta, a_weights = self._run_attention_with_weights(
                layer.self_attn, layer.input_layernorm(x), causal_mask
            )
            h_mid = x + a_delta
            m_delta = layer.mlp(layer.post_attention_layernorm(h_mid))
            h_out = h_mid + m_delta

            attn_d_list.append(a_delta[0].astype(mx.float32))
            x_mid_list.append(h_mid[0].astype(mx.float32))
            mlp_d_list.append(m_delta[0].astype(mx.float32))
            x_out_list.append(h_out[0].astype(mx.float32))
            attn_w_list.append(a_weights)
            x = h_out

        mx.eval(*x_in_list, *attn_d_list, *x_mid_list, *mlp_d_list, *x_out_list, *attn_w_list)
        trace_ms = (time.perf_counter() - t0) * 1000
        run = CachedRun(
            prompt=prompt,
            token_ids=tuple(ids),
            token_texts=tok_texts,
            x_in=tuple(x_in_list),
            attn_delta=tuple(attn_d_list),
            x_mid=tuple(x_mid_list),
            mlp_delta=tuple(mlp_d_list),
            x_out=tuple(x_out_list),
            attn_weights=tuple(attn_w_list),
            trace_ms=trace_ms,
        )
        self._last_run = run
        return run

    def inspect_position(
        self,
        pos: int | None = None,
        *,
        top_k: int = 5,
        track_token_id: int | None = None,
    ) -> dict[str, Any]:
        if self._last_run is None:
            raise ValueError("No traced prompt cached yet.")
        run = self._last_run
        t_len = len(run.token_ids)
        pos = (t_len - 1) if pos is None else max(0, min(pos, t_len - 1))

        t0 = time.perf_counter()
        n = self.n_layers

        # Gather [n, D] tensors for this token position across all layers
        xin = mx.stack([run.x_in[i][pos] for i in range(n)], axis=0)
        ad = mx.stack([run.attn_delta[i][pos] for i in range(n)], axis=0)
        xmid = mx.stack([run.x_mid[i][pos] for i in range(n)], axis=0)
        md = mx.stack([run.mlp_delta[i][pos] for i in range(n)], axis=0)
        xout = mx.stack([run.x_out[i][pos] for i in range(n)], axis=0)

        # Batched Logit Lens for x_in[0], x_mid[0..n-1], x_out[0..n-1]
        # Note: x_in[i] == x_out[i-1] for i > 0! So we only project embed(x_in[0]) + x_mid + x_out = 2n + 1 rows!
        lens_inputs = mx.concatenate([xin[:1], xmid, xout], axis=0)  # [2n + 1, D]
        lens_logits = self._project_normed(lens_inputs)  # [2n + 1, V]
        lens_probs = mx.softmax(lens_logits, axis=-1)

        # Direct Logit Attribution for attn_delta and mlp_delta (scaled by final state's RMSNorm scale)
        final_ref = mx.broadcast_to(xout[-1:], (n, self.d_model))
        attn_dla = self._project_delta_dla(ad, final_ref)  # [n, V]
        mlp_dla = self._project_delta_dla(md, final_ref)  # [n, V]

        # Pick tracked token (default: final Layer-27 top-1 prediction)
        final_probs = lens_probs[-1]
        if track_token_id is None:
            track_token_id = int(mx.argmax(final_probs).item())
        track_token_text = _pretty_token(self.tokenizer, track_token_id)

        # Extract top-k indices & values on GPU using argpartition for speed!
        def topk_rows(mat: mx.array, k: int, largest: bool = True) -> tuple[mx.array, mx.array]:
            signed = mat if largest else -mat
            idx = mx.argpartition(signed, kth=-k, axis=-1)[:, -k:]
            vals = mx.take_along_axis(mat, idx, axis=-1)
            order = mx.argsort(-vals if largest else vals, axis=-1)
            return mx.take_along_axis(idx, order, axis=-1), mx.take_along_axis(vals, order, axis=-1)

        lens_top_i, lens_top_p = topk_rows(lens_probs, top_k, largest=True)
        lens_top_l = mx.take_along_axis(lens_logits, lens_top_i, axis=-1)

        ad_pos_i, ad_pos_v = topk_rows(attn_dla, 4, largest=True)
        ad_neg_i, ad_neg_v = topk_rows(attn_dla, 4, largest=False)
        md_pos_i, md_pos_v = topk_rows(mlp_dla, 4, largest=True)
        md_neg_i, md_neg_v = topk_rows(mlp_dla, 4, largest=False)

        # Tracked token probability & logit across all layers + DLA contributions
        track_probs_all = lens_probs[:, track_token_id]
        track_attn_dla = attn_dla[:, track_token_id]
        track_mlp_dla = mlp_dla[:, track_token_id]

        # Entropy of output distribution per layer (bits)
        out_probs = lens_probs[1 + n :]
        entropies = -mx.sum(out_probs * mx.log2(mx.maximum(out_probs, 1e-12)), axis=-1)

        mx.eval(
            lens_top_i, lens_top_p, lens_top_l,
            ad_pos_i, ad_pos_v, ad_neg_i, ad_neg_v,
            md_pos_i, md_pos_v, md_neg_i, md_neg_v,
            track_probs_all, track_attn_dla, track_mlp_dla, entropies,
        )

        lt_i = lens_top_i.tolist()
        lt_p = lens_top_p.tolist()
        lt_l = lens_top_l.tolist()
        ap_i, ap_v = ad_pos_i.tolist(), ad_pos_v.tolist()
        an_i, an_v = ad_neg_i.tolist(), ad_neg_v.tolist()
        mp_i, mp_v = md_pos_i.tolist(), md_pos_v.tolist()
        mn_i, mn_v = md_neg_i.tolist(), md_neg_v.tolist()
        tp_all = track_probs_all.tolist()
        ta_dla = track_attn_dla.tolist()
        tm_dla = track_mlp_dla.tolist()
        ent_list = entropies.tolist()

        def fmt_preds(row_idx: int) -> list[dict[str, Any]]:
            return [
                {
                    "id": int(tid),
                    "token": _pretty_token(self.tokenizer, int(tid)),
                    "prob": round(float(p), 5),
                    "logit": round(float(lg), 2),
                }
                for tid, p, lg in zip(lt_i[row_idx], lt_p[row_idx], lt_l[row_idx])
            ]

        def fmt_dla(ids_row: list[int], vals_row: list[float]) -> list[dict[str, Any]]:
            return [
                {
                    "id": int(tid),
                    "token": _pretty_token(self.tokenizer, int(tid)),
                    "delta_logit": round(float(v), 2),
                }
                for tid, v in zip(ids_row, vals_row)
            ]

        layers_out: list[dict[str, Any]] = []
        for i in range(n):
            in_row = 0 if i == 0 else (1 + n + i - 1)
            mid_row = 1 + i
            out_row = 1 + n + i

            # Attention weights for this token looking at 0..pos
            w_heads = run.attn_weights[i][:, pos, : pos + 1]  # [n_heads, pos+1]
            w_mean = mx.mean(w_heads, axis=0)
            mx.eval(w_heads, w_mean)

            layers_out.append(
                {
                    "layer": i,
                    "input": {
                        "top": fmt_preds(in_row),
                        "track_prob": round(float(tp_all[in_row]), 5),
                        "vec": _fingerprint(xin[i]),
                    },
                    "attn": {
                        "vec": _fingerprint(ad[i]),
                        "cos_to_input": _cosine(ad[i], xin[i]),
                        "track_dla": round(float(ta_dla[i]), 3),
                        "pushed": fmt_dla(ap_i[i], ap_v[i]),
                        "suppressed": fmt_dla(an_i[i], an_v[i]),
                        "weights_mean": [round(float(x), 4) for x in w_mean.tolist()],
                        "weights_heads": [
                            [round(float(x), 4) for x in h_row] for h_row in w_heads.tolist()
                        ],
                    },
                    "mid": {
                        "top": fmt_preds(mid_row),
                        "track_prob": round(float(tp_all[mid_row]), 5),
                        "vec": _fingerprint(xmid[i]),
                    },
                    "mlp": {
                        "vec": _fingerprint(md[i]),
                        "cos_to_mid": _cosine(md[i], xmid[i]),
                        "track_dla": round(float(tm_dla[i]), 3),
                        "pushed": fmt_dla(mp_i[i], mp_v[i]),
                        "suppressed": fmt_dla(mn_i[i], mn_v[i]),
                    },
                    "output": {
                        "top": fmt_preds(out_row),
                        "track_prob": round(float(tp_all[out_row]), 5),
                        "entropy_bits": round(float(ent_list[i]), 2),
                        "vec": _fingerprint(xout[i]),
                    },
                }
            )

        inspect_ms = (time.perf_counter() - t0) * 1000
        return {
            "model": {
                "id": self.model_id,
                "n_layers": self.n_layers,
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_kv_heads": self.n_kv_heads,
                "vocab_size": self.vocab_size,
                "tie_word_embeddings": self.tie_word_embeddings,
            },
            "prompt": run.prompt,
            "tokens": [
                {"pos": idx, "id": tid, "text": txt}
                for idx, (tid, txt) in enumerate(zip(run.token_ids, run.token_texts))
            ],
            "selected_pos": pos,
            "tracked": {"id": track_token_id, "token": track_token_text},
            "final_prediction": layers_out[-1]["output"]["top"][0],
            "embed": {
                "top": fmt_preds(0),
                "track_prob": round(float(tp_all[0]), 5),
                "vec": _fingerprint(xin[0]),
            },
            "layers": layers_out,
            "timing": {
                "trace_ms": round(run.trace_ms, 1),
                "inspect_ms": round(inspect_ms, 1),
            },
        }
