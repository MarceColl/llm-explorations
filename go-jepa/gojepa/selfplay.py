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
from gojepa.mcts import _softmax_np
from gojepa.model import FastInferRunner, GoJEPA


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


class _FastNode:
    """Compact slot-based Latent MCTS node with parallel arrays for fast PUCT selection."""

    __slots__ = ("latent", "to_play", "visits", "value_sum", "acts", "priors", "children")

    def __init__(self, latent: mx.array, to_play: int) -> None:
        self.latent = latent          # [H, W, C] fp16
        self.to_play = to_play
        self.visits = 0
        self.value_sum = 0.0
        self.acts: list[int] | None = None
        self.priors: list[float] | None = None
        self.children: list[_FastNode | None] | None = None


def run_batched_latent_mcts(
    runner: FastInferRunner | GoJEPA,
    states: list[GoState],
    *,
    n_sims: int = 64,
    per_game_sims: list[int] | None = None,
    per_game_dirichlet: list[bool] | None = None,
    vl_batch: int = 4,
    c_puct: float = 1.4,
    dirichlet_alpha: float | None = None,
    dirichlet_eps: float = 0.25,
    avoid_self_eyes: bool = False,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, float]]:
    """High-throughput Pure Latent-Space MCTS across `B` games in lockstep on Metal GPU.
    Combines:
      - Compiled fp16 shadow inference + GPU-side legality masking & top-K argpartition
      - Virtual-Loss multi-leaf batching (`vl_batch=4` distinct leaves per tree per GPU call)
      - Variable per-game simulation caps (`per_game_sims`) for KataGo Playout Cap Randomization
    """
    bsz = len(states)
    if bsz == 0:
        return []

    fast = runner if isinstance(runner, FastInferRunner) else FastInferRunner(runner)
    sz = states[0].board_size
    n_actions = sz * sz + 1
    pass_act = sz * sz
    min_pass_move = 8 if sz <= 5 else 52
    min_eye_move = 10 if sz <= 5 else 24
    alpha = dirichlet_alpha if dirichlet_alpha is not None else (0.5 if sz <= 5 else 0.25)

    sim_caps = per_game_sims if per_game_sims is not None else [n_sims] * bsz

    # 1. Encode all B roots in ONE compiled fp16 GPU call
    planes = np.stack([st.to_planes() for st in states], axis=0)
    s0_batch, p0_all = fast.encode_roots(planes)

    roots: list[_FastNode] = []
    for i, st in enumerate(states):
        root = _FastNode(latent=s0_batch[i], to_play=st.to_play)
        legals = legal_actions(st)
        if st.move_count < min_pass_move and len(legals) > 1:
            legals = [a for a in legals if a != pass_act]
        if avoid_self_eyes and st.move_count >= min_eye_move:
            filtered = [a for a in legals if a == pass_act or not is_true_eye(st.board, a, st.to_play, sz)]
            if filtered:
                legals = filtered

        leg_arr = np.array(legals, dtype=np.int32)
        sub_logits = p0_all[i, leg_arr]
        sub_p = _softmax_np(sub_logits)

        use_dir = dirichlet_eps > 0.0 and len(legals) > 1 and (per_game_dirichlet is None or per_game_dirichlet[i])
        if use_dir:
            noise = rng.dirichlet(np.full((len(legals),), alpha))
            sub_p = (1.0 - dirichlet_eps) * sub_p + dirichlet_eps * noise

        if sz >= 9 and len(legals) > 28:
            top_k_idx = np.argpartition(-sub_p, 28)[:28]
            leg_arr = leg_arr[top_k_idx]
            sub_p = sub_p[top_k_idx]
            sub_p = sub_p / max(float(np.sum(sub_p)), 1e-12)

        root.acts = leg_arr.tolist()
        root.priors = sub_p.tolist()
        root.children = [None] * len(root.acts)
        roots.append(root)

    # 2. Pure Latent-Space MCTS Loop with Virtual-Loss Multi-Leaf Batching (ZERO Go rules inside!)
    sims_done = [0] * bsz
    sqrt_fn = math.sqrt
    vl_loss = 1.0

    while True:
        active_games = [i for i in range(bsz) if sims_done[i] < sim_caps[i]]
        if not active_games:
            break

        paths: list[list[_FastNode]] = []
        expand_parents: list[_FastNode] = []
        expand_slot: list[int] = []
        expand_latents: list[mx.array] = []
        expand_actions: list[int] = []
        expand_colors: list[int] = []
        pending_edges: set[tuple[int, int]] = set()

        # Keep GPU batch saturated (~128-256 leaves) without over-batching shallow 16-sim waves
        eff_vl = vl_batch if len(active_games) <= 64 else min(vl_batch, 2)

        for g_i in active_games:
            rem = sim_caps[g_i] - sims_done[g_i]
            k_leaves = min(eff_vl, rem)
            for _ in range(k_leaves):
                node = roots[g_i]
                path = [node]
                hit_dup = False
                while True:
                    acts = node.acts
                    if not acts:
                        hit_dup = True
                        break
                    priors = node.priors
                    children = node.children
                    assert priors is not None and children is not None
                    c_sqrt = c_puct * sqrt_fn(node.visits if node.visits > 1 else 1)

                    best_j = -1
                    best_u = -1e18
                    nid = id(node)
                    for j in range(len(acts)):
                        ch = children[j]
                        if ch is None:
                            if (nid, j) in pending_edges:
                                continue
                            u = c_sqrt * priors[j]
                        else:
                            v_ch = ch.visits
                            u = (-ch.value_sum / v_ch if v_ch > 0 else 0.0) + c_sqrt * priors[j] / (1 + v_ch)
                        if u > best_u:
                            best_u = u
                            best_j = j

                    if best_j < 0:
                        hit_dup = True
                        break

                    chosen_ch = children[best_j]
                    if chosen_ch is not None:
                        node = chosen_ch
                        path.append(node)
                        continue

                    pending_edges.add((nid, best_j))
                    paths.append(path)
                    expand_parents.append(node)
                    expand_slot.append(best_j)
                    expand_latents.append(node.latent)
                    expand_actions.append(acts[best_j])
                    expand_colors.append(0 if node.to_play == BLACK else 1)
                    break

                if hit_dup:
                    break

                # Apply temporary virtual loss so subsequent leaves in same wave branch cleanly
                for nd in path[1:]:
                    nd.visits += 1
                    nd.value_sum += vl_loss
                path[0].visits += 1
                sims_done[g_i] += 1

        if not expand_parents:
            for g_i in active_games:
                sims_done[g_i] = sim_caps[g_i]
            break

        s_nxt, idx_np, prob_np, util_np = fast.expand_batch(expand_latents, expand_colors, expand_actions)
        idx_list = idx_np.tolist()
        prob_list = prob_np.tolist()
        util_list = util_np.tolist()

        for e_i in range(len(expand_parents)):
            parent = expand_parents[e_i]
            slot = expand_slot[e_i]
            child_tp = -parent.to_play
            child = _FastNode(latent=s_nxt[e_i], to_play=child_tp)
            child.acts = idx_list[e_i]
            child.priors = prob_list[e_i]
            child.children = [None] * len(child.acts)
            assert parent.children is not None
            parent.children[slot] = child

            path = paths[e_i]
            # Undo temporary virtual loss
            for nd in path[1:]:
                nd.visits -= 1
                nd.value_sum -= vl_loss
            path[0].visits -= 1

            # Standard minimax backup including newly expanded leaf
            v = util_list[e_i] if child_tp == BLACK else -util_list[e_i]
            child.visits = 1
            child.value_sum = v
            v = -v
            for nd in reversed(path):
                nd.visits += 1
                nd.value_sum += v
                v = -v

    results: list[tuple[np.ndarray, float]] = []
    for root in roots:
        vc = np.zeros((n_actions,), dtype=np.float32)
        if root.acts and root.children:
            for a, ch in zip(root.acts, root.children):
                if ch is not None:
                    vc[a] = float(ch.visits)
        tot = float(np.sum(vc))
        probs = vc / tot if tot > 0 else np.full((n_actions,), 1.0 / n_actions, dtype=np.float32)
        q_root = root.value_sum / root.visits if root.visits > 0 else 0.0
        q_black = q_root if root.to_play == BLACK else -q_root
        results.append((probs, float(q_black)))
    return results


def generate_selfplay_windows(
    model: GoJEPA,
    *,
    board_size: int = 9,
    n_games: int = 128,
    batch_size: int = 128,
    n_sims: int = 64,
    fast_sims: int = 16,
    full_sims: int = 128,
    full_search_prob: float = 0.25,
    playout_cap_rand: bool = True,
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
    np.ndarray,
    dict[str, Any],
]:
    """Generate clean self-play games via compiled fp16 Latent MCTS + Playout Cap Randomization + 25% League.
    Returns (boards, actions, policies, pol_masks, values, scores, ownership, legals, raw, stats).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Pre-compile fp16 inference runners ONCE for the entire self-play generation
    main_runner = FastInferRunner(model)
    league_runners = [FastInferRunner(lm) for lm in league_models] if league_models else []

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
    win_pol_masks: list[np.ndarray] = []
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
        ep_pmasks: list[list[float]] = [[] for _ in range(cur_b)]
        active = list(range(cur_b))

        game_opp: list[tuple[int, int] | None] = [None] * cur_b
        if league_runners and league_frac > 0.0:
            n_league = int(round(cur_b * league_frac))
            # Pick 1 historical league opponent per batch so Metal GPU stays cleanly batched (2 groups max)
            lm_idx = int(rng.integers(0, len(league_runners)))
            for i in range(n_league):
                cur_color = BLACK if (i % 2 == 0) else -BLACK
                game_opp[i] = (lm_idx, cur_color)
            league_games_played += n_league

        while active:
            auto_pass_idx: list[int] = []
            runner_groups: dict[int, tuple[FastInferRunner, list[int]]] = {}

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
                    rnr = league_runners[opp_info[0]]
                else:
                    rnr = main_runner
                rid = id(rnr)
                if rid not in runner_groups:
                    runner_groups[rid] = (rnr, [])
                runner_groups[rid][1].append(g_i)

            chosen_map: dict[int, tuple[int, np.ndarray, float]] = {}
            for g_i in auto_pass_idx:
                chosen_map[g_i] = (pass_act, pass_one_hot, 1.0)

            for rnr, idxs in runner_groups.values():
                if playout_cap_rand:
                    if rnr is main_runner:
                        is_full_list = [bool(rng.random() < full_search_prob) for _ in idxs]
                        caps = [full_sims if f else fast_sims for f in is_full_list]
                        dirs = is_full_list
                    else:
                        # Historical opponent plays fast sharp moves (avoids tiny full-search tail batches)
                        is_full_list = [False] * len(idxs)
                        caps = [max(fast_sims, 24)] * len(idxs)
                        dirs = [False] * len(idxs)
                else:
                    is_full_list = [True] * len(idxs)
                    caps = [n_sims] * len(idxs)
                    dirs = [True] * len(idxs)

                mcts_res = run_batched_latent_mcts(
                    rnr,
                    [states[i] for i in idxs],
                    per_game_sims=caps,
                    per_game_dirichlet=dirs,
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
                    pm = 1.0 if is_full_list[j] else 0.0
                    chosen_map[g_i] = (act, probs, pm)

            next_active: list[int] = []
            for g_i in active:
                act, probs, pm = chosen_map[g_i]
                st = states[g_i]
                ep_pols[g_i].append(probs)
                ep_pmasks[g_i].append(pm)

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
            ep_pmasks[g_i].append(0.0)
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
                win_pol_masks.append(np.array(ep_pmasks[g_i][si : si + unroll_k + 1], dtype=np.float32))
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
        np.stack(win_pol_masks, axis=0),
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
    """Play `n_games` head-to-head between `challenger` and `baseline` using compiled fp16 Latent MCTS."""
    rng = np.random.default_rng(seed)
    chal_runner = FastInferRunner(challenger)
    base_runner = FastInferRunner(baseline)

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
        for idxs, rnr in ((chal_idx, chal_runner), (base_idx, base_runner)):
            if not idxs:
                continue
            res = run_batched_latent_mcts(
                rnr,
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
