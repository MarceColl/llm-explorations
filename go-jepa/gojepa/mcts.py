from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

from gojepa.go_rules import BLACK, N_ACTIONS, N_CELLS, PASS_ACTION, GoState, legal_actions
from gojepa.model import ACTION_LUT, GoJEPAEngine


@dataclass
class LatentNode:
    """A single node inside the Latent MCTS tree — holds ONLY a latent tensor `s`, NEVER a Go board!"""
    latent: mx.array                 # [1, 5, 5, C]
    to_play: int                     # +1 Black, -1 White
    prior: float = 1.0
    visits: int = 0
    value_sum: float = 0.0           # Sum of utility values from THIS node's `to_play` perspective
    children: dict[int, LatentNode] = field(default_factory=dict)

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


def _softmax_np(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp(x - m)
    return e / np.maximum(np.sum(e), 1e-12)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def masked_latent_priors(pl_np: np.ndarray, leg_logits_np: np.ndarray, top_k: int = 8) -> dict[int, float]:
    """Use JEPA's own learned legality head (ZERO Go rules!) to mask illegal/occupied cells at depth >= 2."""
    leg_p = _sigmoid_np(leg_logits_np)  # [25]
    masked = pl_np.copy()
    for a in range(N_CELLS):
        if leg_p[a] < 0.25:
            masked[a] = -1e9
    top_idx = np.argsort(-masked)[:top_k]
    valid = [int(a) for a in top_idx if masked[a] > -1e8]
    if not valid:
        valid = [PASS_ACTION]
    sub_p = _softmax_np(masked[valid])
    return {a: float(p) for a, p in zip(valid, sub_p)}


def run_latent_mcts(
    engine: GoJEPAEngine,
    state: GoState,
    *,
    n_sims: int = 120,
    c_puct: float = 1.4,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """
    Pure Latent-Space MCTS harness driving GoJEPA:
      1. Encode the real board ONCE at root -> s_0 in R^{5x5x24}
      2. Inside the search loop: ZERO Go rules called!
         Every child comes from `Predictor(s_parent, move, color)` and is evaluated by
         `(Policy, WinVal, ScoreMargin, Ownership, Legality) = Heads(s_child)`.
    """
    t0 = time.perf_counter()
    model = engine.model
    assert engine.probe is not None

    # 1. Encode real board ONCE -> s_0
    s0 = model.encoder(mx.array(state.to_planes()[None, ...]))
    p_logits0, v_black0, sc_black0, own0, _ = model.heads(s0)
    mx.eval(s0, p_logits0, v_black0, sc_black0, own0)

    root = LatentNode(latent=s0, to_play=state.to_play)
    root_legals = set(legal_actions(state))
    if state.move_count < 8 and len(root_legals) > 1:
        root_legals.discard(PASS_ACTION)

    p0_raw = np.array(p_logits0[0].tolist(), dtype=np.float32)
    mask0 = np.full((N_ACTIONS,), -1e9, dtype=np.float32)
    for a in root_legals:
        mask0[a] = p0_raw[a]
    priors0 = _softmax_np(mask0)

    root_priors = {a: float(priors0[a]) for a in root_legals}
    child_priors: dict[int, dict[int, float]] = {id(root): root_priors}

    # 2. Pure Latent-Space MCTS Loop (ZERO Go rules inside!)
    for _ in range(n_sims):
        node = root
        path: list[LatentNode] = [node]
        leaf_val = 0.0

        while True:
            priors = child_priors.get(id(node))
            if not priors:
                break
            sqrt_n = math.sqrt(max(node.visits, 1))
            best_a = -1
            best_u = -1e18
            for a, pr in priors.items():
                ch = node.children.get(a)
                if ch is None:
                    q_val = 0.0
                    u_val = c_puct * pr * sqrt_n
                else:
                    q_val = -ch.q
                    u_val = c_puct * pr * sqrt_n / (1 + ch.visits)
                score = q_val + u_val
                if score > best_u:
                    best_u = score
                    best_a = a

            if best_a in node.children:
                node = node.children[best_a]
                path.append(node)
                continue

            color_idx = 0 if node.to_play == BLACK else 1
            s_next = model.predictor(node.latent, ACTION_LUT[color_idx, best_a])
            pl_next, vb_next, scb_next, _, leg_next = model.heads(s_next)
            mx.eval(s_next, pl_next, vb_next, scb_next, leg_next)

            child = LatentNode(latent=s_next, to_play=-node.to_play, prior=priors[best_a])
            node.children[best_a] = child
            path.append(child)

            pl_np = np.array(pl_next[0].tolist(), dtype=np.float32)
            leg_np = np.array(leg_next[0].tolist(), dtype=np.float32)
            child_priors[id(child)] = masked_latent_priors(pl_np, leg_np, top_k=8)

            # Combined winrate + score-margin utility (KataGo style) from child's perspective
            util_black = 0.65 * float(vb_next[0].item()) + 0.35 * float(scb_next[0].item())
            leaf_val = util_black * (1.0 if child.to_play == BLACK else -1.0)
            break

        v = leaf_val
        for nd in reversed(path):
            nd.visits += 1
            nd.value_sum += v
            v = -v

    visit_counts = np.zeros((N_ACTIONS,), dtype=np.int32)
    for a, ch in root.children.items():
        visit_counts[a] = ch.visits

    if temperature > 1e-3 and np.sum(visit_counts) > 0:
        probs = visit_counts.astype(np.float64) ** (1.0 / temperature)
        probs /= np.sum(probs)
        chosen = int(np.random.choice(N_ACTIONS, p=probs))
    else:
        chosen = int(np.argmax(visit_counts))

    ranked = sorted(root.children.items(), key=lambda kv: -kv[1].visits)
    top_candidates = []
    for a, ch in ranked[:5]:
        pv_steps = []
        cur_a, cur_nd = a, ch
        for _ in range(4):
            s_np = np.array(cur_nd.latent[0].tolist(), dtype=np.float32)
            q_for_mover = -cur_nd.q
            win_prob_mover = 0.5 * (q_for_mover + 1.0)
            pv_steps.append(
                {
                    "action": int(cur_a),
                    "mover": -cur_nd.to_play,
                    "visits": cur_nd.visits,
                    "win_prob": round(float(win_prob_mover), 3),
                    "imagined_board": engine.probe.decode_board(s_np),
                }
            )
            if not cur_nd.children:
                break
            cur_a, cur_nd = max(cur_nd.children.items(), key=lambda kv: kv[1].visits)

        top_candidates.append(
            {
                "action": int(a),
                "visits": ch.visits,
                "prior": round(ch.prior, 3),
                "win_prob": round(0.5 * (-ch.q + 1.0), 3),
                "pv": pv_steps,
            }
        )

    root_val_black = float(v_black0[0].item())
    root_sc_tanh = float(np.clip(sc_black0[0].item(), -0.96, 0.96))
    root_score_est = float(10.0 * np.arctanh(root_sc_tanh))
    s0_np = np.array(s0[0].tolist(), dtype=np.float32)
    own_list = [round(float(x), 3) for x in own0[0].tolist()]

    return {
        "action": chosen,
        "search_move_count": state.move_count,
        "search_mover": state.to_play,
        "visits": [int(x) for x in visit_counts.tolist()],
        "priors": [round(float(x), 4) for x in priors0.tolist()],
        "root_win_black": round(0.5 * (root_val_black + 1.0), 3),
        "root_score_est": round(root_score_est, 1),
        "root_ownership": own_list,
        "root_imagined_board": engine.probe.decode_board(s0_np),
        "candidates": top_candidates,
        "search_ms": round((time.perf_counter() - t0) * 1000, 1),
        "n_sims": n_sims,
    }
