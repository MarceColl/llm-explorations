from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

from gojepa.go_rules import BLACK, BOARD_SIZE, N_ACTIONS, PASS_ACTION, GoState, legal_actions
from gojepa.model import ACTION_LUT, GoJEPAEngine


@dataclass
class LatentNode:
    """A single node inside the Latent MCTS tree — holds ONLY a latent tensor `s`, NEVER a Go board!"""
    latent: mx.array                 # [1, 5, 5, 32]
    to_play: int                     # +1 Black, -1 White
    prior: float = 1.0
    visits: int = 0
    value_sum: float = 0.0           # Sum of values from THIS node's `to_play` perspective
    children: dict[int, LatentNode] = field(default_factory=dict)

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0


def _softmax_np(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp(x - m)
    return e / np.maximum(np.sum(e), 1e-12)


def run_latent_mcts(
    engine: GoJEPAEngine,
    state: GoState,
    *,
    n_sims: int = 120,
    c_puct: float = 1.4,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """
    The tiny Latent-Space MCTS harness driving GoJEPA!
      1. Encode the real board ONCE at the root -> s_0 in R^{5x5x32}
      2. Inside the search loop (120 simulations): ZERO Go rules called!
         Every imagined child state comes purely from `Predictor(s_parent, move)`
         and is scored by `(Policy, Value) = Heads(s_child)`.
    """
    t0 = time.perf_counter()
    model = engine.model
    assert engine.probe is not None

    # 1. Encode real board ONCE -> s_0
    s0 = model.encoder(mx.array(state.to_planes()[None, ...]))  # [1, 5, 5, 32]
    p_logits0, v_black0 = model.heads(s0)
    mx.eval(s0, p_logits0, v_black0)

    root = LatentNode(latent=s0, to_play=state.to_play)
    root_legals = set(legal_actions(state))
    # Never voluntarily pass on move < 10 if non-pass moves exist
    if state.move_count < 10 and len(root_legals) > 1:
        root_legals.discard(PASS_ACTION)

    p0_raw = np.array(p_logits0[0].tolist(), dtype=np.float32)
    mask0 = np.full((N_ACTIONS,), -1e9, dtype=np.float32)
    for a in root_legals:
        mask0[a] = p0_raw[a]
    priors0 = _softmax_np(mask0)

    # Pre-seed root prior probabilities (children expanded lazily via Predictor!)
    root_priors = {a: float(priors0[a]) for a in root_legals}
    child_priors: dict[int, dict[int, float]] = {id(root): root_priors}

    # 2. Pure Latent-Space MCTS Loop (NO Go rules inside the loop!)
    for _ in range(n_sims):
        node = root
        path: list[LatentNode] = [node]
        leaf_val = 0.0

        # Selection: descend tree via PUCT while current node already expanded a child for the chosen action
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
                    # Child's Q is from opponent's perspective -> negate for current player!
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

            # Expansion: ask JEPA Predictor "what happens if `node.to_play` plays `best_a`?" (ZERO Go rules!)
            color_idx = 0 if node.to_play == BLACK else 1
            s_next = model.predictor(node.latent, ACTION_LUT[color_idx, best_a])
            pl_next, vb_next = model.heads(s_next)
            mx.eval(s_next, pl_next, vb_next)

            child = LatentNode(latent=s_next, to_play=-node.to_play, prior=priors[best_a])
            node.children[best_a] = child
            path.append(child)

            # Store top-8 policy priors for deeper latent expansion (keeps branching clean & fast)
            pl_np = np.array(pl_next[0].tolist(), dtype=np.float32)
            top_idx = np.argsort(-pl_np)[:8]
            sub_p = _softmax_np(pl_np[top_idx])
            child_priors[id(child)] = {int(a): float(p) for a, p in zip(top_idx, sub_p)}

            # Value from leaf `child.to_play` perspective (vb_next is +1 for Black, -1 for White)
            leaf_val = float(vb_next[0].item()) * (1.0 if child.to_play == BLACK else -1.0)
            break

        # Backpropagation: alternate sign up the tree (minimax!)
        v = leaf_val
        for nd in reversed(path):
            nd.visits += 1
            nd.value_sum += v
            v = -v

    # Pick move by visit count
    visit_counts = np.zeros((N_ACTIONS,), dtype=np.int32)
    for a, ch in root.children.items():
        visit_counts[a] = ch.visits

    if temperature > 1e-3 and np.sum(visit_counts) > 0:
        probs = visit_counts.astype(np.float64) ** (1.0 / temperature)
        probs /= np.sum(probs)
        chosen = int(np.random.choice(N_ACTIONS, p=probs))
    else:
        chosen = int(np.argmax(visit_counts))

    # Extract top candidate moves + Principal Variation ("What JEPA Imagined" decoded via frozen probe!)
    ranked = sorted(root.children.items(), key=lambda kv: -kv[1].visits)
    top_candidates = []
    for a, ch in ranked[:5]:
        # Follow greedy visit path 4 plies deep inside JEPA's latent tree!
        pv_steps = []
        cur_a, cur_nd = a, ch
        for _ in range(4):
            s_np = np.array(cur_nd.latent[0].tolist(), dtype=np.float32)
            # Value from Black's perspective for consistent UI display
            q_for_mover = -cur_nd.q  # from parent's perspective (player who made cur_a)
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
    s0_np = np.array(s0[0].tolist(), dtype=np.float32)
    return {
        "action": chosen,
        "search_move_count": state.move_count,
        "search_mover": state.to_play,
        "visits": [int(x) for x in visit_counts.tolist()],
        "priors": [round(float(x), 4) for x in priors0.tolist()],
        "root_win_black": round(0.5 * (root_val_black + 1.0), 3),
        "root_imagined_board": engine.probe.decode_board(s0_np),
        "candidates": top_candidates,
        "search_ms": round((time.perf_counter() - t0) * 1000, 1),
        "n_sims": n_sims,
    }
