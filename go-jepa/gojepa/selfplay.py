from __future__ import annotations

import math
import time
from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np

from gojepa.go_rules import (
    BLACK,
    GoState,
    apply_move,
    is_true_eye,
    legal_actions,
    legal_cell_mask,
    ownership_and_score_chinese,
    score_chinese,
    score_scale,
)
from gojepa.mcts import LatentNode, _softmax_np, masked_latent_priors
from gojepa.model import GoJEPA, get_action_lut


@lru_cache(maxsize=8)
def get_dihedral_tables(board_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute the 8 symmetries (D4) of a board_size x board_size square."""
    n_cells = board_size * board_size
    n_actions = n_cells + 1
    fwd_act = np.zeros((8, n_actions), dtype=np.int32)
    inv_act = np.zeros((8, n_actions), dtype=np.int32)
    inv_rc = np.zeros((8, board_size, board_size, 2), dtype=np.int32)

    base = np.arange(n_cells, dtype=np.int32).reshape(board_size, board_size)
    for sym in range(8):
        rot = sym % 4
        flip = sym >= 4
        g = np.rot90(base, k=rot)
        if flip:
            g = np.fliplr(g)
        for nr in range(board_size):
            for nc in range(board_size):
                old_idx = int(g[nr, nc])
                new_idx = nr * board_size + nc
                fwd_act[sym, old_idx] = new_idx
                inv_act[sym, new_idx] = old_idx
                inv_rc[sym, nr, nc, 0] = old_idx // board_size
                inv_rc[sym, nr, nc, 1] = old_idx % board_size
        fwd_act[sym, n_cells] = n_cells
        inv_act[sym, n_cells] = n_cells
    return fwd_act, inv_act, inv_rc


def augment_dihedral_batch(
    b_obs: np.ndarray,
    b_act: np.ndarray,
    b_pol: np.ndarray,
    b_own: np.ndarray,
    b_leg: np.ndarray,
    rng: np.random.Generator,
    *,
    board_size: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply an independent random 8-way dihedral symmetry to each window in a training batch."""
    fwd_act, inv_act, inv_rc = get_dihedral_tables(board_size)
    n_cells = board_size * board_size
    pass_act = n_cells
    bsz = b_obs.shape[0]
    unroll_k = b_act.shape[1]
    syms = rng.integers(0, 8, size=bsz)

    aug_obs = np.empty_like(b_obs)
    aug_act = np.empty_like(b_act)
    aug_pol = np.empty_like(b_pol)
    aug_own = np.empty_like(b_own)
    aug_leg = np.empty_like(b_leg)
    aug_ap = np.zeros((bsz, unroll_k, board_size, board_size, 4), dtype=np.float32)

    for i in range(bsz):
        s = int(syms[i])
        rr = inv_rc[s, :, :, 0]
        cc = inv_rc[s, :, :, 1]
        inv_cells = inv_act[s, :n_cells]
        aug_obs[i] = b_obs[i][:, rr, cc]
        aug_act[i] = fwd_act[s, b_act[i]]
        aug_pol[i] = b_pol[i][:, inv_act[s]]
        aug_own[i] = b_own[i][:, inv_cells]
        aug_leg[i] = b_leg[i][:, inv_cells]
        for k in range(unroll_k):
            a = int(aug_act[i, k])
            color_idx = 0 if aug_obs[i, k, 0, 0, 2] > 0.5 else 1
            if a == pass_act:
                aug_ap[i, k, :, :, 2 + color_idx] = 1.0
            else:
                aug_ap[i, k, a // board_size, a % board_size, color_idx] = 1.0

    return aug_obs, aug_ap, aug_act, aug_pol, aug_own, aug_leg


def run_batched_latent_mcts(
    model: GoJEPA,
    states: list[GoState],
    *,
    n_sims: int = 64,
    c_puct: float = 1.4,
    dirichlet_alpha: float | None = None,
    dirichlet_eps: float = 0.25,
    avoid_self_eyes: bool = False,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, float]]:
    """Run Pure Latent-Space MCTS in lockstep across `B` games in batched Metal calls."""
    bsz = len(states)
    if bsz == 0:
        return []

    sz = states[0].board_size
    n_actions = sz * sz + 1
    pass_act = sz * sz
    action_lut = get_action_lut(sz)
    top_k = 8 if sz <= 5 else 10
    min_pass_move = 8 if sz <= 5 else 52
    min_eye_move = 10 if sz <= 5 else 24
    alpha = dirichlet_alpha if dirichlet_alpha is not None else (0.5 if sz <= 5 else 0.25)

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
        if st.move_count < min_pass_move and len(legals) > 1:
            legals.discard(pass_act)
        if avoid_self_eyes and st.move_count >= min_eye_move:
            filtered = {a for a in legals if a == pass_act or not is_true_eye(st.board, a, st.to_play, sz)}
            if filtered:
                legals = filtered

        mask = np.full((n_actions,), -1e9, dtype=np.float32)
        for a in legals:
            mask[a] = p0_all[i, a]
        priors = _softmax_np(mask)

        # On 9x9, restrict root PUCT scan to top-28 legal moves (after noise) so CPU selection stays blazing fast
        if dirichlet_eps > 0.0 and len(legals) > 1:
            leg_list = sorted(legals)
            noise = rng.dirichlet(np.full((len(leg_list),), alpha))
            r_priors = {
                a: float((1.0 - dirichlet_eps) * priors[a] + dirichlet_eps * noise[j])
                for j, a in enumerate(leg_list)
            }
        else:
            r_priors = {a: float(priors[a]) for a in legals}

        if sz >= 9 and len(r_priors) > 28:
            top_items = sorted(r_priors.items(), key=lambda kv: -kv[1])[:28]
            z = sum(p for _, p in top_items)
            r_priors = {a: p / max(z, 1e-12) for a, p in top_items}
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
            ap_b = action_lut[mx.array(expand_colors, dtype=mx.int32), mx.array(expand_actions, dtype=mx.int32)][:, 0]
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

                child_priors[id(child)] = masked_latent_priors(pl_np_all[e_i], leg_np_all[e_i], top_k=top_k)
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
        vc = np.zeros((n_actions,), dtype=np.float32)
        for a, ch in root.children.items():
            vc[a] = float(ch.visits)
        tot = float(np.sum(vc))
        probs = vc / tot if tot > 0 else np.full((n_actions,), 1.0 / n_actions, dtype=np.float32)
        q_black = root.q * (1.0 if root.to_play == BLACK else -1.0)
        results.append((probs, float(q_black)))
    return results


def generate_selfplay_windows(
    model: GoJEPA,
    *,
    board_size: int = 9,
    n_games: int = 256,
    batch_size: int = 64,
    n_sims: int = 64,
    unroll_k: int = 4,
    temp_moves: int | None = None,
    max_moves: int | None = None,
    max_windows_per_game: int | None = None,
    league_models: list[GoJEPA] | None = None,
    league_frac: float = 0.25,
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
    When `league_models` is non-empty, `league_frac` (default 25%) of games play the current
    model against historical checkpoints (half Black, half White) to prevent cyclic forgetting.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    n_cells = board_size * board_size
    n_actions = n_cells + 1
    pass_act = n_cells
    sc_div = score_scale(board_size)
    t_moves = temp_moves if temp_moves is not None else (6 if board_size <= 5 else 10)
    m_moves = max_moves if max_moves is not None else (36 if board_size <= 5 else 92)
    max_wpg = max_windows_per_game if max_windows_per_game is not None else (40 if board_size <= 5 else 24)
    min_auto_pass = 12 if board_size <= 5 else 45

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
    league_games_played = 0

    pass_one_hot = np.zeros((n_actions,), dtype=np.float32)
    pass_one_hot[pass_act] = 1.0

    while completed < n_games:
        cur_b = min(batch_size, n_games - completed)
        states = [GoState.empty(board_size) for _ in range(cur_b)]
        ep_planes: list[list[np.ndarray]] = [[st.to_planes()] for st in states]
        ep_raw: list[list[np.ndarray]] = [[np.array(st.board, dtype=np.int8)] for st in states]
        ep_legals: list[list[np.ndarray]] = [[legal_cell_mask(st)] for st in states]
        ep_acts: list[list[int]] = [[] for _ in range(cur_b)]
        ep_pols: list[list[np.ndarray]] = [[] for _ in range(cur_b)]
        active = list(range(cur_b))

        # Assign per-game opponent: None = mirror self-play, else (league_model_idx, current_color)
        game_opp: list[tuple[int, int] | None] = [None] * cur_b
        if league_models and league_frac > 0.0:
            n_league = int(round(cur_b * league_frac))
            for i in range(n_league):
                lm_idx = int(rng.integers(0, len(league_models)))
                cur_color = BLACK if (i % 2 == 0) else -BLACK
                game_opp[i] = (lm_idx, cur_color)
            league_games_played += n_league

        while active:
            auto_pass_idx: list[int] = []
            # Group active search games by which model is to play (id -> (model, [game_indices]))
            model_groups: dict[int, tuple[GoJEPA, list[int]]] = {}

            for g_i in active:
                st = states[g_i]
                if st.passes >= 1 and st.move_count >= min_auto_pass:
                    _, _, diff = score_chinese(st)
                    ahead = (diff > 0) if st.to_play == BLACK else (diff < 0)
                    if ahead:
                        auto_pass_idx.append(g_i)
                        continue
                opp_info = game_opp[g_i]
                if opp_info is not None and st.to_play != opp_info[1]:
                    assert league_models is not None
                    mdl = league_models[opp_info[0]]
                else:
                    mdl = model
                mid = id(mdl)
                if mid not in model_groups:
                    model_groups[mid] = (mdl, [])
                model_groups[mid][1].append(g_i)

            chosen_map: dict[int, tuple[int, np.ndarray]] = {}
            for g_i in auto_pass_idx:
                chosen_map[g_i] = (pass_act, pass_one_hot)

            for mdl, idxs in model_groups.values():
                mcts_res = run_batched_latent_mcts(
                    mdl,
                    [states[i] for i in idxs],
                    n_sims=n_sims,
                    dirichlet_eps=0.25,
                    avoid_self_eyes=True,
                    rng=rng,
                )
                for j, g_i in enumerate(idxs):
                    probs, _ = mcts_res[j]
                    st = states[g_i]
                    if st.move_count < t_moves:
                        act = int(rng.choice(n_actions, p=probs / np.sum(probs)))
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
                    act = pass_act
                    res = apply_move(st, act)
                    assert res is not None
                nxt, _ = res
                states[g_i] = nxt
                ep_acts[g_i].append(act)
                ep_planes[g_i].append(nxt.to_planes())
                ep_raw[g_i].append(np.array(nxt.board, dtype=np.int8))
                ep_legals[g_i].append(legal_cell_mask(nxt))

                if not nxt.is_over() and nxt.move_count < m_moves:
                    next_active.append(g_i)
            active = next_active

        for g_i in range(cur_b):
            ep_pols[g_i].append(pass_one_hot)
            _, _, diff, own = ownership_and_score_chinese(states[g_i])
            outcome = 1.0 if diff > 0 else -1.0
            score_norm = float(np.tanh(diff / sc_div))
            if outcome > 0:
                black_wins += 1
            total_len += len(ep_acts[g_i])
            completed += 1

            max_start = len(ep_acts[g_i]) - unroll_k
            if max_start < 0:
                continue
            n_avail = max_start + 1
            if n_avail <= max_wpg:
                starts = range(n_avail)
            else:
                starts = rng.choice(n_avail, size=max_wpg, replace=False)
            for si_raw in starts:
                si = int(si_raw)
                win_boards.append(np.stack(ep_planes[g_i][si : si + unroll_k + 1], axis=0))
                win_actions.append(np.array(ep_acts[g_i][si : si + unroll_k], dtype=np.int32))
                win_policies.append(np.stack(ep_pols[g_i][si : si + unroll_k + 1], axis=0))
                win_values.append(np.full((unroll_k + 1,), outcome, dtype=np.float32))
                win_scores.append(np.full((unroll_k + 1,), score_norm, dtype=np.float32))
                win_own.append(np.broadcast_to(own[None, :], (unroll_k + 1, n_cells)).copy())
                win_legals.append(np.stack(ep_legals[g_i][si : si + unroll_k + 1], axis=0))
                win_raw.append(np.stack(ep_raw[g_i][si : si + unroll_k + 1], axis=0))

    elapsed = time.perf_counter() - t0
    stats = {
        "n_games": completed,
        "league_games": league_games_played,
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
    board_size: int = 9,
    n_games: int = 16,
    n_sims: int = 64,
    seed: int = 777,
) -> dict[str, Any]:
    """Play `n_games` head-to-head between `challenger` and `baseline` (half Black, half White) via Latent MCTS."""
    rng = np.random.default_rng(seed)
    n_actions = board_size * board_size + 1
    pass_act = board_size * board_size
    max_m = 50 if board_size <= 5 else 96

    states = [GoState.empty(board_size) for _ in range(n_games)]
    chal_color = [BLACK if i % 2 == 0 else -BLACK for i in range(n_games)]
    active = list(range(n_games))

    while active:
        chal_idx = [i for i in active if states[i].to_play == chal_color[i]]
        base_idx = [i for i in active if states[i].to_play != chal_color[i]]

        chosen_map: dict[int, int] = {}
        for idxs, mdl in ((chal_idx, challenger), (base_idx, baseline)):
            if not idxs:
                continue
            res = run_batched_latent_mcts(
                mdl,
                [states[i] for i in idxs],
                n_sims=n_sims,
                dirichlet_eps=0.0,
                avoid_self_eyes=True,
                rng=rng,
            )
            for j, g_i in enumerate(idxs):
                probs = res[j][0]
                if states[g_i].move_count < 3:
                    p = probs ** 2
                    p /= np.sum(p)
                    chosen_map[g_i] = int(rng.choice(n_actions, p=p))
                else:
                    chosen_map[g_i] = int(np.argmax(probs))

        next_active: list[int] = []
        for g_i in active:
            act = chosen_map[g_i]
            nxt_res = apply_move(states[g_i], act)
            if nxt_res is None:
                nxt_res = apply_move(states[g_i], pass_act)
                assert nxt_res is not None
            states[g_i] = nxt_res[0]
            if not states[g_i].is_over() and states[g_i].move_count < max_m:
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
