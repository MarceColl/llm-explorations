from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx_lm

DEFAULT_MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


@dataclass(frozen=True, slots=True)
class AblationSpec:
    mute_attn: frozenset[int] = frozenset()
    mute_mlp: frozenset[int] = frozenset()
    mute_heads: frozenset[tuple[int, int]] = frozenset()  # (layer_idx, head_idx)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> AblationSpec:
        if not raw:
            return cls()
        return cls(
            mute_attn=frozenset(int(x) for x in raw.get("mute_attn", [])),
            mute_mlp=frozenset(int(x) for x in raw.get("mute_mlp", [])),
            mute_heads=frozenset((int(pair[0]), int(pair[1])) for pair in raw.get("mute_heads", [])),
        )

    def is_empty(self) -> bool:
        return not (self.mute_attn or self.mute_mlp or self.mute_heads)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mute_attn": sorted(self.mute_attn),
            "mute_mlp": sorted(self.mute_mlp),
            "mute_heads": [[l, h] for l, h in sorted(self.mute_heads)],
        }


@dataclass(frozen=True, slots=True)
class CachedRun:
    prompt: str
    token_ids: tuple[int, ...]
    token_texts: tuple[str, ...]
    ablation: AblationSpec
    # Each tuple has length n_layers (28) of float32 arrays [T, D]
    x_in: tuple[mx.array, ...]
    attn_delta: tuple[mx.array, ...]
    x_mid: tuple[mx.array, ...]
    mlp_delta: tuple[mx.array, ...]
    x_out: tuple[mx.array, ...]
    # Length n_layers: [n_heads, T, T] float32 and [n_heads, T, head_dim] float16
    attn_weights: tuple[mx.array, ...]
    head_outputs: tuple[mx.array, ...]
    trace_ms: float


def _pretty_token(tokenizer: Any, tid: int) -> str:
    return tokenizer.decode([tid])


def _fingerprint(vec_f32: mx.array, bins: int = 48) -> dict[str, Any]:
    """Downsample a [D] float vector into `bins` signed chunk means + summary stats."""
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


def _topk_rows(mat: mx.array, k: int, largest: bool = True) -> tuple[mx.array, mx.array]:
    signed = mat if largest else -mat
    idx = mx.argpartition(signed, kth=-k, axis=-1)[:, -k:]
    vals = mx.take_along_axis(mat, idx, axis=-1)
    order = mx.argsort(-vals if largest else vals, axis=-1)
    return mx.take_along_axis(idx, order, axis=-1), mx.take_along_axis(vals, order, axis=-1)


class QwenXRayEngine:
    """Layer-by-layer residual stream, Logit Lens, Direct Logit Attribution, neuron & head inspector."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.model_id = model_id
        t0 = time.perf_counter()
        self.model, self.tokenizer = mlx_lm.load(model_id)
        self.load_ms = (time.perf_counter() - t0) * 1000
        self.n_layers = len(self.model.model.layers)
        self.d_model = int(self.model.args.hidden_size)
        self.n_heads = int(self.model.args.num_attention_heads)
        self.n_kv_heads = int(self.model.args.num_key_value_heads)
        self.head_dim = self.d_model // self.n_heads
        self.intermediate_size = int(self.model.args.intermediate_size)
        self.vocab_size = int(self.model.args.vocab_size)
        self.tie_word_embeddings = bool(self.model.args.tie_word_embeddings)
        self._last_run: CachedRun | None = None
        self._baseline_run: CachedRun | None = None

    def _lm_head(self, h: mx.array) -> mx.array:
        if self.tie_word_embeddings:
            return self.model.model.embed_tokens.as_linear(h)
        return self.model.lm_head(h)

    def _project_normed(self, h_f32: mx.array) -> mx.array:
        """Apply final RMSNorm + lm_head (Logit Lens)."""
        normed = self.model.model.norm(h_f32.astype(mx.float16))
        return self._lm_head(normed).astype(mx.float32)

    def _project_delta_dla(self, delta_f32: mx.array, ref_state_f32: mx.array) -> mx.array:
        """Direct Logit Attribution: linear contribution of `delta` scaled by ref_state's final RMSNorm."""
        eps = float(self.model.args.rms_norm_eps)
        inv_rms = mx.rsqrt(mx.mean(ref_state_f32 * ref_state_f32, axis=-1, keepdims=True) + eps)
        norm_w = self.model.model.norm.weight.astype(mx.float32)
        scaled = (delta_f32 * inv_rms * norm_w).astype(mx.float16)
        return self._lm_head(scaled).astype(mx.float32)

    def _run_attention_with_weights(
        self,
        attn: Any,
        x_norm: mx.array,
        causal_mask: mx.array,
        muted_heads: frozenset[int] = frozenset(),
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Exact Qwen2 Attention returning (attn_delta [1, T, D], weights [H, T, T], head_out [H, T, Hd])."""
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
        weights = mx.softmax(scores, axis=-1)  # [1, H, T, T]
        head_out = weights.astype(v.dtype) @ v  # [1, H, T, Hd]

        if muted_heads:
            head_mask = mx.array(
                [0.0 if h in muted_heads else 1.0 for h in range(attn.n_heads)],
                dtype=head_out.dtype,
            )[None, :, None, None]
            head_out = head_out * head_mask

        merged = head_out.transpose(0, 2, 1, 3).reshape(b, t, -1)
        delta = attn.o_proj(merged)
        return delta, weights[0], head_out[0]

    def trace_prompt(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        ablation: AblationSpec | None = None,
    ) -> CachedRun:
        ab = ablation or AblationSpec()
        # Keep an unablated baseline cached for the same prompt so the UI can show Before vs After diffs!
        if not ab.is_empty() and (self._baseline_run is None or self._baseline_run.prompt != prompt):
            self.trace_prompt(prompt, max_tokens=max_tokens, ablation=AblationSpec())

        t0 = time.perf_counter()
        ids = list(self.tokenizer.encode(prompt))
        if not ids:
            ids = [self.tokenizer.eos_token_id or 0]
        ids = ids[:max_tokens]
        tok_texts = tuple(_pretty_token(self.tokenizer, tid) for tid in ids)
        t_len = len(ids)

        x = self.model.model.embed_tokens(mx.array([ids], dtype=mx.int32))
        causal_mask = mx.triu(mx.full((t_len, t_len), -1e9, dtype=mx.float32), k=1)[None, None, :, :]

        x_in_list: list[mx.array] = []
        attn_d_list: list[mx.array] = []
        x_mid_list: list[mx.array] = []
        mlp_d_list: list[mx.array] = []
        x_out_list: list[mx.array] = []
        attn_w_list: list[mx.array] = []
        head_o_list: list[mx.array] = []

        for l_idx, layer in enumerate(self.model.model.layers):
            x_in_list.append(x[0].astype(mx.float32))
            muted_h = frozenset(h for (li, h) in ab.mute_heads if li == l_idx)
            a_delta, a_weights, h_out_heads = self._run_attention_with_weights(
                layer.self_attn, layer.input_layernorm(x), causal_mask, muted_heads=muted_h
            )
            if l_idx in ab.mute_attn:
                a_delta = mx.zeros_like(a_delta)
                h_out_heads = mx.zeros_like(h_out_heads)
            h_mid = x + a_delta

            if l_idx in ab.mute_mlp:
                m_delta = mx.zeros_like(h_mid)
            else:
                m_delta = layer.mlp(layer.post_attention_layernorm(h_mid))
            h_out = h_mid + m_delta

            attn_d_list.append(a_delta[0].astype(mx.float32))
            x_mid_list.append(h_mid[0].astype(mx.float32))
            mlp_d_list.append(m_delta[0].astype(mx.float32))
            x_out_list.append(h_out[0].astype(mx.float32))
            attn_w_list.append(a_weights)
            head_o_list.append(h_out_heads)
            x = h_out

        mx.eval(*x_in_list, *attn_d_list, *x_mid_list, *mlp_d_list, *x_out_list, *attn_w_list, *head_o_list)
        trace_ms = (time.perf_counter() - t0) * 1000
        run = CachedRun(
            prompt=prompt,
            token_ids=tuple(ids),
            token_texts=tok_texts,
            ablation=ab,
            x_in=tuple(x_in_list),
            attn_delta=tuple(attn_d_list),
            x_mid=tuple(x_mid_list),
            mlp_delta=tuple(mlp_d_list),
            x_out=tuple(x_out_list),
            attn_weights=tuple(attn_w_list),
            head_outputs=tuple(head_o_list),
            trace_ms=trace_ms,
        )
        self._last_run = run
        if ab.is_empty():
            self._baseline_run = run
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

        xin = mx.stack([run.x_in[i][pos] for i in range(n)], axis=0)
        ad = mx.stack([run.attn_delta[i][pos] for i in range(n)], axis=0)
        xmid = mx.stack([run.x_mid[i][pos] for i in range(n)], axis=0)
        md = mx.stack([run.mlp_delta[i][pos] for i in range(n)], axis=0)
        xout = mx.stack([run.x_out[i][pos] for i in range(n)], axis=0)

        lens_inputs = mx.concatenate([xin[:1], xmid, xout], axis=0)  # [2n + 1, D]
        lens_logits = self._project_normed(lens_inputs)
        lens_probs = mx.softmax(lens_logits, axis=-1)

        final_ref = mx.broadcast_to(xout[-1:], (n, self.d_model))
        attn_dla = self._project_delta_dla(ad, final_ref)
        mlp_dla = self._project_delta_dla(md, final_ref)

        # If ablated, default tracked token to the BASELINE winner so you immediately see what broke!
        baseline_info: dict[str, Any] | None = None
        if not run.ablation.is_empty() and self._baseline_run is not None and self._baseline_run.prompt == run.prompt:
            base_final_logits = self._project_normed(self._baseline_run.x_out[-1][pos : pos + 1])[0]
            base_final_probs = mx.softmax(base_final_logits, axis=-1)
            base_top_id = int(mx.argmax(base_final_probs).item())
            if track_token_id is None:
                track_token_id = base_top_id
            base_track_prob = float(base_final_probs[track_token_id].item())
            base_top_prob = float(base_final_probs[base_top_id].item())
            baseline_info = {
                "top_token": {
                    "id": base_top_id,
                    "token": _pretty_token(self.tokenizer, base_top_id),
                    "prob": round(base_top_prob, 5),
                },
                "track_prob": round(base_track_prob, 5),
            }

        final_probs = lens_probs[-1]
        if track_token_id is None:
            track_token_id = int(mx.argmax(final_probs).item())
        track_token_text = _pretty_token(self.tokenizer, track_token_id)

        lens_top_i, lens_top_p = _topk_rows(lens_probs, top_k, largest=True)
        lens_top_l = mx.take_along_axis(lens_logits, lens_top_i, axis=-1)

        ad_pos_i, ad_pos_v = _topk_rows(attn_dla, 4, largest=True)
        ad_neg_i, ad_neg_v = _topk_rows(attn_dla, 4, largest=False)
        md_pos_i, md_pos_v = _topk_rows(mlp_dla, 4, largest=True)
        md_neg_i, md_neg_v = _topk_rows(mlp_dla, 4, largest=False)

        track_probs_all = lens_probs[:, track_token_id]
        track_attn_dla = attn_dla[:, track_token_id]
        track_mlp_dla = mlp_dla[:, track_token_id]

        out_probs = lens_probs[1 + n :]
        entropies = -mx.sum(out_probs * mx.log2(mx.maximum(out_probs, 1e-12)), axis=-1)

        mx.eval(
            lens_top_i, lens_top_p, lens_top_l,
            ad_pos_i, ad_pos_v, ad_neg_i, ad_neg_v,
            md_pos_i, md_pos_v, md_neg_i, md_neg_v,
            track_probs_all, track_attn_dla, track_mlp_dla, entropies,
        )

        lt_i, lt_p, lt_l = lens_top_i.tolist(), lens_top_p.tolist(), lens_top_l.tolist()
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

            w_heads = run.attn_weights[i][:, pos, : pos + 1]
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
                "intermediate_size": self.intermediate_size,
                "vocab_size": self.vocab_size,
                "tie_word_embeddings": self.tie_word_embeddings,
            },
            "prompt": run.prompt,
            "ablation": run.ablation.to_dict(),
            "baseline": baseline_info,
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

    def inspect_layer_internals(
        self,
        layer_idx: int,
        *,
        pos: int | None = None,
        track_token_id: int | None = None,
        top_neurons: int = 8,
    ) -> dict[str, Any]:
        """Deep dive inside one layer: exact per-head writes (H0..H11), top firing MLP neurons, and T×T matrix."""
        if self._last_run is None:
            raise ValueError("No traced prompt cached yet.")
        run = self._last_run
        t_len = len(run.token_ids)
        pos = (t_len - 1) if pos is None else max(0, min(pos, t_len - 1))
        layer_idx = max(0, min(layer_idx, self.n_layers - 1))
        layer = self.model.model.layers[layer_idx]

        t0 = time.perf_counter()
        final_ref_1 = run.x_out[-1][pos : pos + 1]  # [1, D]
        if track_token_id is None:
            fp = mx.softmax(self._project_normed(final_ref_1)[0], axis=-1)
            track_token_id = int(mx.argmax(fp).item())

        # 1. Exact Per-Head Attention Residual Contributions: Δ_attn = sum(Δ_H0 .. Δ_H11)
        h_pos = run.head_outputs[layer_idx][:, pos, :]  # [H, Hd]
        eye_h = mx.eye(self.n_heads, dtype=h_pos.dtype)[:, :, None]  # [H, H, 1]
        # Block-diagonal [H, H, Hd] -> [H, D] so each row keeps ONLY head h!
        head_blocks = (eye_h * h_pos[None, :, :]).reshape(self.n_heads, self.d_model)
        head_deltas = layer.self_attn.o_proj(head_blocks).astype(mx.float32)  # [H, D]
        head_norms = mx.sqrt(mx.sum(head_deltas * head_deltas, axis=-1))

        # 2. Top Firing MLP Neurons inside the 8,960-D SwiGLU workspace
        mid_norm = layer.post_attention_layernorm(run.x_mid[layer_idx][pos : pos + 1].astype(mx.float16))
        gate = layer.mlp.gate_proj(mid_norm)[0]
        up = layer.mlp.up_proj(mid_norm)[0]
        acts = (nn.silu(gate) * up).astype(mx.float32)  # [8960]
        if layer_idx in run.ablation.mute_mlp:
            acts = mx.zeros_like(acts)

        abs_acts = mx.abs(acts)
        n_gt_05 = int(mx.sum(abs_acts > 0.5).item())
        n_gt_10 = int(mx.sum(abs_acts > 1.0).item())
        n_gt_20 = int(mx.sum(abs_acts > 2.0).item())
        total_energy = float(mx.sum(acts * acts).item())

        top_n_idx = mx.argpartition(abs_acts, kth=-top_neurons)[-top_neurons:]
        top_n_abs = abs_acts[top_n_idx]
        order = mx.argsort(-top_n_abs)
        top_n_idx = top_n_idx[order]
        top_n_vals = acts[top_n_idx]
        top_energy = float(mx.sum(top_n_vals * top_n_vals).item())
        mx.eval(top_n_idx, top_n_vals)

        idx_list = [int(x) for x in top_n_idx.tolist()]
        val_list = [float(x) for x in top_n_vals.tolist()]

        # Build [top_neurons, 8960] scaled one-hot rows -> exact down_proj write per neuron (zero manual dequant!)
        one_hot = mx.zeros((top_neurons, self.intermediate_size), dtype=mx.float16)
        rows_ar = mx.arange(top_neurons, dtype=mx.int32)
        one_hot = one_hot.at[rows_ar, mx.array(idx_list, dtype=mx.int32)].add(
            mx.array(val_list, dtype=mx.float16)
        )
        neuron_deltas = layer.mlp.down_proj(one_hot).astype(mx.float32)  # [top_neurons, D]
        neuron_norms = mx.sqrt(mx.sum(neuron_deltas * neuron_deltas, axis=-1))

        # 3. Single batched Direct Logit Attribution for ALL [H heads + top_neurons] = 20 vectors!
        combined = mx.concatenate([head_deltas, neuron_deltas], axis=0)  # [H + K, D]
        ref_b = mx.broadcast_to(final_ref_1, combined.shape)
        comb_dla = self._project_delta_dla(combined, ref_b)  # [H + K, V]

        pos_i, pos_v = _topk_rows(comb_dla, 3, largest=True)
        neg_i, neg_v = _topk_rows(comb_dla, 3, largest=False)
        track_dlas = comb_dla[:, track_token_id]

        # 4. Full T x T Attention Matrix (mean + per head)
        w_all = run.attn_weights[layer_idx]  # [H, T, T]
        w_mean_mat = mx.mean(w_all, axis=0)  # [T, T]

        mx.eval(head_norms, neuron_norms, pos_i, pos_v, neg_i, neg_v, track_dlas, w_all, w_mean_mat)

        pi_l, pv_l = pos_i.tolist(), pos_v.tolist()
        ni_l, nv_l = neg_i.tolist(), neg_v.tolist()
        td_l = track_dlas.tolist()
        hn_l = head_norms.tolist()
        nn_l = neuron_norms.tolist()
        w_all_l = w_all.tolist()
        w_mean_l = w_mean_mat.tolist()

        def fmt_top(ids_r: list[int], vals_r: list[float]) -> list[dict[str, Any]]:
            return [
                {"id": int(t), "token": _pretty_token(self.tokenizer, int(t)), "delta_logit": round(float(v), 2)}
                for t, v in zip(ids_r, vals_r)
            ]

        heads_out = []
        for h in range(self.n_heads):
            row_w = w_all_l[h][pos][: pos + 1]
            best_t = max(range(len(row_w)), key=lambda j: row_w[j])
            heads_out.append(
                {
                    "head": h,
                    "muted": (layer_idx in run.ablation.mute_attn) or ((layer_idx, h) in run.ablation.mute_heads),
                    "norm": round(float(hn_l[h]), 2),
                    "track_dla": round(float(td_l[h]), 3),
                    "top_attended": {
                        "pos": best_t,
                        "token": run.token_texts[best_t],
                        "weight": round(float(row_w[best_t]), 3),
                    },
                    "pushed": fmt_top(pi_l[h], pv_l[h]),
                    "suppressed": fmt_top(ni_l[h], nv_l[h]),
                }
            )

        neurons_out = []
        for k_i in range(top_neurons):
            row_idx = self.n_heads + k_i
            neurons_out.append(
                {
                    "neuron": idx_list[k_i],
                    "activation": round(float(val_list[k_i]), 3),
                    "norm": round(float(nn_l[k_i]), 2),
                    "track_dla": round(float(td_l[row_idx]), 3),
                    "pushed": fmt_top(pi_l[row_idx], pv_l[row_idx]),
                    "suppressed": fmt_top(ni_l[row_idx], nv_l[row_idx]),
                }
            )

        def round_mat(mat: list[list[float]]) -> list[list[float]]:
            return [[round(v, 3) for v in row] for row in mat]

        return {
            "layer": layer_idx,
            "pos": pos,
            "tracked_id": track_token_id,
            "heads": heads_out,
            "mlp_sparsity": {
                "total": self.intermediate_size,
                "gt_05": n_gt_05,
                "gt_10": n_gt_10,
                "gt_20": n_gt_20,
                "top8_energy_pct": round(100.0 * top_energy / max(total_energy, 1e-8), 1),
                "muted": layer_idx in run.ablation.mute_mlp,
            },
            "neurons": neurons_out,
            "matrix_mean": round_mat(w_mean_l),
            "matrix_heads": [round_mat(m) for m in w_all_l],
            "internals_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _dequant_weight(self, linear: Any) -> mx.array:
        if hasattr(linear, "scales") and linear.scales is not None:
            return mx.dequantize(
                linear.weight,
                linear.scales,
                getattr(linear, "biases", None),
                group_size=linear.group_size,
                bits=linear.bits,
            ).astype(mx.float32)
        return linear.weight.astype(mx.float32)

    def _token_embed_vecs(self, token_ids: list[int]) -> mx.array:
        """Exact unembedding vectors e_w in R^D for a list of token IDs."""
        ids_arr = mx.array(token_ids, dtype=mx.int32)
        emb = self.model.model.embed_tokens
        if self.tie_word_embeddings:
            if hasattr(emb, "scales") and emb.scales is not None:
                w = mx.dequantize(
                    emb.weight[ids_arr],
                    emb.scales[ids_arr],
                    getattr(emb, "biases", None)[ids_arr] if getattr(emb, "biases", None) is not None else None,
                    group_size=emb.group_size,
                    bits=emb.bits,
                ).astype(mx.float32)
                return w
            return emb.weight[ids_arr].astype(mx.float32)
        w_all = self._dequant_weight(self.model.lm_head)
        return w_all[ids_arr]

    def inspect_layer_geometry(
        self,
        layer_idx: int,
        *,
        pos: int | None = None,
        track_token_id: int | None = None,
    ) -> dict[str, Any]:
        """Exact 2D plane span(Δ_attn, Δ_mlp) + 28-layer local PCA trajectory with real hyperplanes & vocab rays."""
        if self._last_run is None:
            raise ValueError("No traced prompt cached yet.")
        import numpy as np

        run = self._last_run
        t_len = len(run.token_ids)
        pos = (t_len - 1) if pos is None else max(0, min(pos, t_len - 1))
        layer_idx = max(0, min(layer_idx, self.n_layers - 1))
        layer = self.model.model.layers[layer_idx]
        t0 = time.perf_counter()

        xin = run.x_in[layer_idx][pos]
        da = run.attn_delta[layer_idx][pos]
        xmid = run.x_mid[layer_idx][pos]
        dm = run.mlp_delta[layer_idx][pos]
        xout = run.x_out[layer_idx][pos]

        # Exact orthonormal basis (e1, e2) spanning (Δ_attn, Δ_mlp) via Gram-Schmidt
        da_norm = float(mx.sqrt(mx.sum(da * da)).item())
        dm_norm = float(mx.sqrt(mx.sum(dm * dm)).item())
        if da_norm > 1e-6:
            e1 = da / da_norm
        else:
            e1 = mx.zeros((self.d_model,), dtype=mx.float32)
            e1 = e1.at[0].add(1.0)
        dm_proj1 = float(mx.sum(dm * e1).item())
        dm_perp = dm - dm_proj1 * e1
        dm_perp_norm = float(mx.sqrt(mx.sum(dm_perp * dm_perp)).item())
        if dm_perp_norm > 1e-6:
            e2 = dm_perp / dm_perp_norm
        else:
            e2 = mx.zeros((self.d_model,), dtype=mx.float32)
            e2 = e2.at[1].add(1.0)

        cos_da_dm = dm_proj1 / max(dm_norm, 1e-8)
        angle_deg = float(np.degrees(np.arccos(np.clip(cos_da_dm, -1.0, 1.0)))) if (da_norm > 1e-6 and dm_norm > 1e-6) else 90.0

        def proj2(v: mx.array) -> tuple[float, float, float, float]:
            u = float(mx.sum(v * e1).item())
            w = float(mx.sum(v * e2).item())
            full_n = float(mx.sqrt(mx.sum(v * v)).item())
            in_n = float((u * u + w * w) ** 0.5)
            pct = round(100.0 * (in_n * in_n) / max(full_n * full_n, 1e-8), 1) if full_n > 1e-6 else 0.0
            return round(u, 3), round(w, 3), round(full_n, 2), pct

        # 1. Exact per-head vectors Δ_H0 .. Δ_H11 projected onto (e1, e2)
        h_pos = run.head_outputs[layer_idx][:, pos, :]
        eye_h = mx.eye(self.n_heads, dtype=h_pos.dtype)[:, :, None]
        head_blocks = (eye_h * h_pos[None, :, :]).reshape(self.n_heads, self.d_model)
        head_deltas = layer.self_attn.o_proj(head_blocks).astype(mx.float32)  # [H, D]

        # 2. Top-8 firing SwiGLU neurons + their exact gate hyperplanes g_k · RMSNorm(x) = 0
        mid_norm = layer.post_attention_layernorm(xmid[None, :].astype(mx.float16))
        acts = (nn.silu(layer.mlp.gate_proj(mid_norm)[0]) * layer.mlp.up_proj(mid_norm)[0]).astype(mx.float32)
        if layer_idx in run.ablation.mute_mlp:
            acts = mx.zeros_like(acts)
        abs_acts = mx.abs(acts)
        top_k_n = 8
        top_idx = mx.argpartition(abs_acts, kth=-top_k_n)[-top_k_n:]
        top_idx = top_idx[mx.argsort(-abs_acts[top_idx])]
        top_vals = acts[top_idx]
        mx.eval(head_deltas, top_idx, top_vals)

        idx_list = [int(x) for x in top_idx.tolist()]
        val_list = [float(x) for x in top_vals.tolist()]

        one_hot = mx.zeros((top_k_n, self.intermediate_size), dtype=mx.float16)
        one_hot = one_hot.at[mx.arange(top_k_n, dtype=mx.int32), mx.array(idx_list, dtype=mx.int32)].add(
            mx.array(val_list, dtype=mx.float16)
        )
        neuron_deltas = layer.mlp.down_proj(one_hot).astype(mx.float32)

        # Direct logit top-1 word per head & per neuron for clean labels
        final_ref_1 = run.x_out[-1][pos : pos + 1]
        comb = mx.concatenate([head_deltas, neuron_deltas], axis=0)
        comb_dla = self._project_delta_dla(comb, mx.broadcast_to(final_ref_1, comb.shape))
        top1_ids = mx.argmax(comb_dla, axis=-1)

        # Exact SwiGLU gate hyperplanes for top neurons (dequantize ONLY top_k_n rows of gate_proj!)
        gp = layer.mlp.gate_proj
        idx_arr = mx.array(idx_list, dtype=mx.int32)
        if hasattr(gp, "scales") and gp.scales is not None:
            g_rows = mx.dequantize(
                gp.weight[idx_arr],
                gp.scales[idx_arr],
                gp.biases[idx_arr] if getattr(gp, "biases", None) is not None else None,
                group_size=gp.group_size,
                bits=gp.bits,
            ).astype(mx.float32)
        else:
            g_rows = gp.weight[idx_arr].astype(mx.float32)
        w_ln = layer.post_attention_layernorm.weight.astype(mx.float32)
        g_tilde = g_rows * w_ln[None, :]  # [top_k_n, D]

        mx.eval(neuron_deltas, top1_ids, g_tilde)
        t1_list = top1_ids.tolist()

        # Heads chained head-to-tail (sorted by in-plane norm descending so biggest arrows stand out cleanly)
        w_all_pos = run.attn_weights[layer_idx][:, pos, : pos + 1].tolist()
        head_vecs = []
        for h in range(self.n_heads):
            u, w, fn, pct = proj2(head_deltas[h])
            row_w = w_all_pos[h]
            bt = max(range(len(row_w)), key=lambda j: row_w[j])
            head_vecs.append(
                {
                    "head": h,
                    "du": u,
                    "dv": w,
                    "norm": fn,
                    "in_plane_pct": pct,
                    "top_token": _pretty_token(self.tokenizer, int(t1_list[h])),
                    "top_attended": run.token_texts[bt],
                    "top_weight": round(float(row_w[bt]), 2),
                }
            )
        head_vecs.sort(key=lambda x: -(x["du"] ** 2 + x["dv"] ** 2))

        neuron_vecs = []
        hyperplanes = []
        for ki in range(top_k_n):
            u, w, fn, pct = proj2(neuron_deltas[ki])
            tok_lbl = _pretty_token(self.tokenizer, int(t1_list[self.n_heads + ki]))
            neuron_vecs.append(
                {
                    "neuron": idx_list[ki],
                    "activation": round(val_list[ki], 2),
                    "du": u,
                    "dv": w,
                    "norm": fn,
                    "in_plane_pct": pct,
                    "top_token": tok_lbl,
                }
            )
            gt = g_tilde[ki]
            a_coef = float(mx.sum(gt * e1).item())
            b_coef = float(mx.sum(gt * e2).item())
            c_in = float(mx.sum(gt * xin).item())
            c_mid = float(mx.sum(gt * xmid).item())
            hyperplanes.append(
                {
                    "neuron": idx_list[ki],
                    "top_token": tok_lbl,
                    "activation": round(val_list[ki], 2),
                    "a": round(a_coef, 4),
                    "b": round(b_coef, 4),
                    "c0": round(c_in, 3),
                    "gate_in": round(c_in, 2),
                    "gate_mid": round(c_mid, 2),
                    "crossed": (c_in * c_mid) < 0,
                }
            )

        # 3. Real lm_head vocabulary rays projected onto (e1, e2)
        all_states = mx.stack([run.x_in[0][pos]] + [run.x_out[i][pos] for i in range(self.n_layers)], axis=0)
        all_logits = self._project_normed(all_states)
        all_top1 = mx.argmax(all_logits, axis=-1).tolist()
        cand_ids: list[int] = []
        if track_token_id is not None:
            cand_ids.append(int(track_token_id))
        # Final top-3 + current layer out top-2 + trajectory unique top-1s + prompt tokens
        final_top3 = _topk_rows(all_logits[-1:], 3, largest=True)[0][0].tolist()
        cur_top2 = _topk_rows(all_logits[layer_idx + 1 : layer_idx + 2], 2, largest=True)[0][0].tolist()
        for tid in [*final_top3, *cur_top2, *all_top1, *run.token_ids]:
            tid_i = int(tid)
            if tid_i not in cand_ids:
                cand_ids.append(tid_i)
        cand_ids = cand_ids[:14]

        e_vecs = self._token_embed_vecs(cand_ids)  # [M, D]
        mx.eval(e_vecs)
        vocab_rays = []
        for idx_m, tid in enumerate(cand_ids):
            ev = e_vecs[idx_m]
            en = float(mx.sqrt(mx.sum(ev * ev)).item())
            if en < 1e-6:
                continue
            ev_u = ev / en
            u = float(mx.sum(ev_u * e1).item())
            w = float(mx.sum(ev_u * e2).item())
            vocab_rays.append(
                {
                    "id": tid,
                    "token": _pretty_token(self.tokenizer, tid),
                    "u": round(u, 4),
                    "v": round(w, 4),
                    "in_plane": round(float((u * u + w * w) ** 0.5), 3),
                }
            )

        # 4. Full 28-Layer Trajectory Local PCA (on RMSNormed residual states so scale is uniform across L0..L27!)
        normed_traj = self.model.model.norm(all_states.astype(mx.float16)).astype(mx.float32)  # [29, D]
        mx.eval(normed_traj)
        X = np.array(normed_traj.tolist(), dtype=np.float32)  # [29, D]
        mean_x = X.mean(axis=0, keepdims=True)
        Xc = X - mean_x
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        var_tot = float(np.sum(S * S))
        var_pc1 = float((S[0] ** 2) / max(var_tot, 1e-8))
        var_pc2 = float((S[1] ** 2) / max(var_tot, 1e-8))
        pcs = Vt[:2]  # [2, D]
        coords = Xc @ pcs.T  # [29, 2]

        traj_pts = []
        for idx_s in range(len(coords)):
            traj_pts.append(
                {
                    "layer": idx_s - 1,  # -1 = Embed, 0..27 = L0..L27
                    "label": "E" if idx_s == 0 else f"L{idx_s - 1}",
                    "x": round(float(coords[idx_s, 0]), 3),
                    "y": round(float(coords[idx_s, 1]), 3),
                    "top1": _pretty_token(self.tokenizer, int(all_top1[idx_s])),
                }
            )

        # Project vocab embeddings (unit-normalized & scaled to mean trajectory radius) into the same PCA plane
        E_np = np.array(e_vecs.tolist(), dtype=np.float32)
        E_unit = E_np / np.maximum(np.linalg.norm(E_np, axis=1, keepdims=True), 1e-8)
        traj_r = float(np.mean(np.linalg.norm(coords, axis=1)))
        E_proj = (E_unit @ pcs.T) * (traj_r * 1.15)
        pca_tokens = [
            {
                "id": cand_ids[m],
                "token": _pretty_token(self.tokenizer, cand_ids[m]),
                "x": round(float(E_proj[m, 0]), 3),
                "y": round(float(E_proj[m, 1]), 3),
            }
            for m in range(len(cand_ids))
        ]

        return {
            "layer": layer_idx,
            "pos": pos,
            "plane": {
                "x_in": [0.0, 0.0],
                "x_mid": [round(da_norm, 3), 0.0],
                "x_out": [round(da_norm + dm_proj1, 3), round(dm_perp_norm, 3)],
                "da_norm": round(da_norm, 2),
                "dm_norm": round(dm_norm, 2),
                "angle_deg": round(angle_deg, 1),
                "heads": head_vecs,
                "neurons": neuron_vecs,
                "hyperplanes": hyperplanes,
                "vocab_rays": vocab_rays,
            },
            "pca": {
                "var_pc1_pct": round(var_pc1 * 100.0, 1),
                "var_pc2_pct": round(var_pc2 * 100.0, 1),
                "points": traj_pts,
                "tokens": pca_tokens,
            },
            "geometry_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
