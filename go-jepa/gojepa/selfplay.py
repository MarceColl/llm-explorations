from __future__ import annotations

import math
import time
from typing import Any

import mlx.core as mx
import numpy as np

from gojepa.go_rules import (
    BLACK,
    BOARD_SIZE,
    N_ACTIONS,
    N_CELLS,
    PASS_ACTION,
    GoState,
    apply_move,
    is_true_eye,
    legal_actions,
    legal_cell_mask,
    ownership_and_score_chinese,
    score_chinese,
)
from gojepa.mcts import LatentNode, _softmax_np, masked_latent_priors
from gojepa.model import ACTION_LUT, GoJEPA


def _build_dihedral_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute the 8 symmetries of the 5x5 square (4 rotations x 2 flips)."""
    fwd_act = np.zeros((8, N_ACTIONS), dtype=np.int32)
    inv_act = np.zeros((8, N_ACTIONS), dtype=np.int32)
    inv_rc = np.zeros((8, BOARD_SIZE, BOARD_SIZE, 2), dtype=np.int32)

    base = np.arange(N_CELLS, dtype=np.int32).reshape(BOARD_SIZE, BOARD_SIZE)
    for sym in range(8):
        rot = sym % 4
        flip = sym >= 4
        g = np.rot90(base, k=rot)
        if flip:
            g = np.fliplr(g)
        for nr in range(BOARD_SIZE):
            for nc in range(BOARD_SIZE):
                old_idx = int(g[nr, nc])
                new_idx = nr * BOARD_SIZE + nc
                fwd_act[sym, old_idx] = new_idx
                inv_act[sym, new_idx] = old_idx
                inv_rc[sym, nr, nc, 0] = old_idx // BOARD_SIZE
                inv_rc[sym, nr, nc, 1] = old_idx % BOARD_SIZE
        fwd_act[sym, PASS_ACTION] = PASS_ACTION
        inv_act[sym, PASS_ACTION] = PASS_ACTION
    return fwd_act, inv_act, inv_rc


SYM_FWD_ACT, SYM_INV_ACT, SYM_INV_RC = _build_dihedral_tables()


def augment_dihedral_batch(
    b_obs: np.ndarray,
    b_act: np.ndarray,
    b_pol: np.ndarray,
    b_own: np.ndarray,
    b_leg: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply an independent random 8-way dihedral symmetry to each window in a training batch."""
    bsz = b_obs.shape[0]
    unroll_k = b_act.shape[1]
    syms = rng.integers(0, 8, size=bsz)

    aug_obs = np.empty_like(b_obs)
    aug_act = np.empty_like(b_act)
    aug_pol = np.empty_like(b_pol)
    aug_own = np.empty_like(b_own)
    aug_leg = np.empty_like(b_leg)
    aug_ap = np.zeros((bsz, unroll_k, BOARD_SIZE, BOARD_SIZE, 4), dtype=np.float32)

    for i in range(bsz):
        s = int(syms[i])
        rr = SYM_INV_RC[s, :, :, 0]
        cc = SYM_INV_RC[s, :, :, 1]
        inv25 = SYM_INV_ACT[s, :N_CELLS]
        aug_obs[i] = b_obs[i][:, rr, cc]
        aug_act[i] = SYM_FWD_ACT[s, b_act[i]]
        aug_pol[i] = b_pol[i][:, SYM_INV_ACT[s]]
        aug_own[i] = b_own[i][:, inv25]
        aug_leg[i] = b_leg[i][:, inv25]
        for k in range(unroll_k):
            a = int(aug_act[i, k])
            color_idx = 0 if aug_obs[i, k, 0, 0, 2] > 0.5 else 1
            if a == PASS_ACTION:
                aug_ap[i, k, :, :, 2 + color_idx] = 1.0
            else:
                aug_ap[i, k, a // BOARD_SIZE, a % BOARD_SIZE, color_idx] = 1.0

    return aug_obs, aug_ap, aug_act, aug_pol, aug_own, aug_leg


def run_batched_latent_mcts(
    model: GoJEPA,
    states: list[GoState],
    *,
    n_sims: int = 64,
    c_puct: float = 1.4,
    dirichlet_alpha: float = 0.5,
    dirichlet_eps: float = 0.25,
    avoid_self_eyes: bool = False,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, float]]:
    """Run Pure Latent-Space MCTS in lockstep across `B` games in batched Metal calls.
    Uses JEPA's own learned legality head to mask illegal cells at depth >= 2 (ZERO Go rules inside search!).
    """
    bsz = len(states)
    if bsz == 0:
        return []

    planes = np.stack([st.to_planes() for st in states], axis=0)
    s0_batch = model.encoder(mx.array(planes))
    p0_logits_b, _, _, _, _ = model.heads(s0_batch)
    mx.eval(s0_batch, p0_logits_b)

    p0_all = np.array(p0_logits_b.tolist(), dtype=np.float32)

    roots: list[LatentNode] = []
    child_priors: dict[int, dict[int, float]] = {}

    for i, st in enumerate(states):
        root = LatentNode(latent=s0_batch[i : i + 1], to_play=st.to_play)
        roots.append(root)
        legals = set(legal_actions(st))
        if st.move_count < 8 and len(legals) > 1:
            legals.discard(PASS_ACTION)
        if avoid_self_eyes and st.move_count >= 10:
            filtered = {a for a in legals if a == PASS_ACTION or not is_true_eye(st.board, a, st.to_play)}
            if filtered:
                legals = filtered

        mask = np.full((N_ACTIONS,), -1e9, dtype=np.float32)
        for a in legals:
            mask[a] = p0_all[i, a]
        priors = _softmax_np(mask)

        if dirichlet_eps > 0.0 and len(legals) > 1:
            leg_list = sorted(legals)
            noise = rng.dirichlet(np.full((len(leg_list),), dirichlet_alpha))
            r_priors = {
                a: float((1.0 - dirichlet_eps) * priors[a] + dirichlet_eps * noise[j])
                for j, a in enumerate(leg_list)
            }
        else:
            r_priors = {a: float(priors[a]) for a in legals}
        child_priors[id(root)] = r_priors

    for _ in range(n_sims):
        paths: list[list[LatentNode]] = []
        expand_indices: list[int] = []
        expand_parents: list[LatentNode] = []
        expand_actions: list[int] = []
        expand_colors: list[int] = []

        for i in range(bsz):
            node = roots[i]
            path = [node]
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

                expand_indices.append(i)
                expand_parents.append(node)
                expand_actions.append(best_a)
                expand_colors.append(0 if node.to_play == BLACK else 1)
                break
            paths.append(path)

        leaf_vals = [0.0] * bsz
        if expand_indices:
            s_par = mx.concatenate([nd.latent for nd in expand_parents], axis=0)
            ap_b = ACTION_LUT[mx.array(expand_colors, dtype=mx.int32), mx.array(expand_actions, dtype=mx.int32)][:, 0]
            s_nxt = model.predictor(s_par, ap_b)
            pl_nxt, vb_nxt, scb_nxt, _, leg_nxt = model.heads(s_nxt)
            mx.eval(s_nxt, pl_nxt, vb_nxt, scb_nxt, leg_nxt)

            pl_np_all = np.array(pl_nxt.tolist(), dtype=np.float32)
            vb_np_all = np.array(vb_nxt.tolist(), dtype=np.float32)
            scb_np_all = np.array(scb_nxt.tolist(), dtype=np.float32)
            leg_np_all = np.array(leg_nxt.tolist(), dtype=np.float32)

            for e_i, g_i in enumerate(expand_indices):
                parent = expand_parents[e_i]
                act = expand_actions[e_i]
                child = LatentNode(
                    latent=s_nxt[e_i : e_i + 1],
                    to_play=-parent.to_play,
                    prior=child_priors[id(parent)][act],
                )
                parent.children[act] = child
                paths[g_i].append(child)

                child_priors[id(child)] = masked_latent_priors(pl_np_all[e_i], leg_np_all[e_i], top_k=8)
                util_black = 0.65 * float(vb_np_all[e_i]) + 0.35 * float(scb_np_all[e_i])
                leaf_vals[g_i] = util_black * (1.0 if child.to_play == BLACK else -1.0)

        for i in range(bsz):
            v = leaf_vals[i]
            for nd in reversed(paths[i]):
                nd.visits += 1
                nd.value_sum += v
                v = -v

    results: list[tuple[np.ndarray, float]] = []
    for root in roots:
        vc = np.zeros((N_ACTIONS,), dtype=np.float32)
        for a, ch in root.children.items():
            vc[a] = float(ch.visits)
        tot = float(np.sum(vc))
        probs = vc / tot if tot > 0 else np.full((N_ACTIONS,), 1.0 / N_ACTIONS, dtype=np.float32)
        q_black = root.q * (1.0 if root.to_play == BLACK else -1.0)
        results.append((probs, float(q_black)))
    return results


def generate_selfplay_windows(
    model: GoJEPA,
    *,
    n_games: int = 256,
    batch_size: int = 64,
    n_sims: int = 64,
    unroll_k: int = 4,
    temp_moves: int = 6,
    max_moves: int = 36,
    seed: int = 100,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    """Generate clean self-play games purely via batched Latent-Space MCTS.
    Returns (boards, actions, policies, values, scores, ownership, legals, raw, stats).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    win_boards: list[np.ndarray] = []
    win_actions: list[np.ndarray] = []
    win_policies: list[np.ndarray] = []
    win_values: list[np.ndarray] = []
    win_scores: list[np.ndarray] = []
    win_own: list[np.ndarray] = []
    win_legals: list[np.ndarray] = []
    win_raw: list[np.ndarray] = []

    black_wins = 0
    total_len = 0
    completed = 0

    pass_one_hot = np.zeros((N_ACTIONS,), dtype=np.float32)
    pass_one_hot[PASS_ACTION] = 1.0

    while completed < n_games:
        cur_b = min(batch_size, n_games - completed)
        states = [GoState.empty() for _ in range(cur_b)]
        ep_planes: list[list[np.ndarray]] = [[st.to_planes()] for st in states]
        ep_raw: list[list[np.ndarray]] = [[np.array(st.board, dtype=np.int8)] for st in states]
        ep_legals: list[list[np.ndarray]] = [[legal_cell_mask(st)] for st in states]
        ep_acts: list[list[int]] = [[] for _ in range(cur_b)]
        ep_pols: list[list[np.ndarray]] = [[] for _ in range(cur_b)]
        active = list(range(cur_b))

        while active:
            # Auto-pass etiquette: if opponent already passed and current player is already ahead, pass to finish cleanly
            auto_pass_idx: list[int] = []
            search_idx: list[int] = []
            for g_i in active:
                st = states[g_i]
                if st.passes >= 1:
                    _, _, diff = score_chinese(st)
                    ahead = (diff > 0) if st.to_play == BLACK else (diff < 0)
                    if ahead:
                        auto_pass_idx.append(g_i)
                        continue
                search_idx.append(g_i)

            chosen_map: dict[int, tuple[int, np.ndarray]] = {}
            for g_i in auto_pass_idx:
                chosen_map[g_i] = (PASS_ACTION, pass_one_hot)

            if search_idx:
                mcts_res = run_batched_latent_mcts(
                    model,
                    [states[i] for i in search_idx],
                    n_sims=n_sims,
                    dirichlet_eps=0.25,
                    avoid_self_eyes=True,
                    rng=rng,
                )
                for j, g_i in enumerate(search_idx):
                    probs, _ = mcts_res[j]
                    st = states[g_i]
                    if st.move_count < temp_moves:
                        act = int(rng.choice(N_ACTIONS, p=probs / np.sum(probs)))
                    else:
                        act = int(np.argmax(probs))
                    chosen_map[g_i] = (act, probs)

            next_active: list[int] = []
            for g_i in active:
                act, probs = chosen_map[g_i]
                st = states[g_i]
                ep_pols[g_i].append(probs)

                res = apply_move(st, act)
                if res is None:
                    act = PASS_ACTION
                    res = apply_move(st, act)
                    assert res is not None
                nxt, _ = res
                states[g_i] = nxt
                ep_acts[g_i].append(act)
                ep_planes[g_i].append(nxt.to_planes())
                ep_raw[g_i].append(np.array(nxt.board, dtype=np.int8))
                ep_legals[g_i].append(legal_cell_mask(nxt))

                if not nxt.is_over() and nxt.move_count < max_moves:
                    next_active.append(g_i)
            active = next_active

        for g_i in range(cur_b):
            ep_pols[g_i].append(pass_one_hot)
            _, _, diff, own = ownership_and_score_chinese(states[g_i])
            outcome = 1.0 if diff > 0 else -1.0
            score_norm = float(np.tanh(diff / 10.0))
            if outcome > 0:
                black_wins += 1
            total_len += len(ep_acts[g_i])
            completed += 1

            max_start = len(ep_acts[g_i]) - unroll_k
            if max_start < 0:
                continue
            for si in range(max_start + 1):
                win_boards.append(np.stack(ep_planes[g_i][si : si + unroll_k + 1], axis=0))
                win_actions.append(np.array(ep_acts[g_i][si : si + unroll_k], dtype=np.int32))
                win_policies.append(np.stack(ep_pols[g_i][si : si + unroll_k + 1], axis=0))
                win_values.append(np.full((unroll_k + 1,), outcome, dtype=np.float32))
                win_scores.append(np.full((unroll_k + 1,), score_norm, dtype=np.float32))
                win_own.append(np.broadcast_to(own[None, :], (unroll_k + 1, N_CELLS)).copy())
                win_legals.append(np.stack(ep_legals[g_i][si : si + unroll_k + 1], axis=0))
                win_raw.append(np.stack(ep_raw[g_i][si : si + unroll_k + 1], axis=0))

    elapsed = time.perf_counter() - t0
    stats = {
        "n_games": completed,
        "n_windows": len(win_boards),
        "elapsed_s": round(elapsed, 2),
        "games_per_s": round(completed / max(elapsed, 1e-3), 1),
        "black_win_rate": round(black_wins / max(completed, 1), 3),
        "avg_moves": round(total_len / max(completed, 1), 1),
    }
    return (
        np.stack(win_boards, axis=0),
        np.stack(win_actions, axis=0),
        np.stack(win_policies, axis=0),
        np.stack(win_values, axis=0),
        np.stack(win_scores, axis=0),
        np.stack(win_own, axis=0),
        np.stack(win_legals, axis=0),
        np.stack(win_raw, axis=0),
        stats,
    )


def evaluate_match_batched(
    challenger: GoJEPA,
    baseline: GoJEPA,
    *,
    n_games: int = 20,
    n_sims: int = 64,
    seed: int = 777,
) -> dict[str, Any]:
    """Play `n_games` head-to-head between `challenger` and `baseline` (half Black, half White) via Latent MCTS."""
    rng = np.random.default_rng(seed)
    states = [GoState.empty() for _ in range(n_games)]
    chal_color = [BLACK if i % 2 == 0 else -BLACK for i in range(n_games)]
    active = list(range(n_games))

    while active:
        chal_idx = [i for i in active if states[i].to_play == chal_color[i]]
        base_idx = [i for i in active if states[i].to_play != chal_color[i]]

        chosen_map: dict[int, int] = {}
        if chal_idx:
            res = run_batched_latent_mcts(
                challenger,
                [states[i] for i in chal_idx],
                n_sims=n_sims,
                dirichlet_eps=0.0,
                avoid_self_eyes=False,
                rng=rng,
            )
            for j, g_i in enumerate(chal_idx):
                probs = res[j][0]
                if states[g_i].move_count < 2:
                    p = probs ** 2
                    p /= np.sum(p)
                    chosen_map[g_i] = int(rng.choice(N_ACTIONS, p=p))
                else:
                    chosen_map[g_i] = int(np.argmax(probs))

        if base_idx:
            res = run_batched_latent_mcts(
                baseline,
                [states[i] for i in base_idx],
                n_sims=n_sims,
                dirichlet_eps=0.0,
                avoid_self_eyes=False,
                rng=rng,
            )
            for j, g_i in enumerate(base_idx):
                probs = res[j][0]
                if states[g_i].move_count < 2:
                    p = probs ** 2
                    p /= np.sum(p)
                    chosen_map[g_i] = int(rng.choice(N_ACTIONS, p=p))
                else:
                    chosen_map[g_i] = int(np.argmax(probs))

        next_active: list[int] = []
        for g_i in active:
            act = chosen_map[g_i]
            nxt_res = apply_move(states[g_i], act)
            if nxt_res is None:
                nxt_res = apply_move(states[g_i], PASS_ACTION)
                assert nxt_res is not None
            states[g_i] = nxt_res[0]
            if not states[g_i].is_over():
                next_active.append(g_i)
        active = next_active

    wins = 0
    wins_b = 0
    wins_w = 0
    for i in range(n_games):
        _, _, diff = score_chinese(states[i])
        won = (diff > 0) if chal_color[i] == BLACK else (diff < 0)
        if won:
            wins += 1
            if chal_color[i] == BLACK:
                wins_b += 1
            else:
                wins_w += 1
    return {
        "wins": wins,
        "games": n_games,
        "win_rate": round(wins / max(n_games, 1), 3),
        "wins_as_black": wins_b,
        "wins_as_white": wins_w,
    }
