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
    legal_actions,
    score_chinese,
)
from gojepa.mcts import LatentNode, _softmax_np
from gojepa.model import ACTION_LUT, GoJEPA


def _build_dihedral_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute the 8 symmetries of the 5x5 square (4 rotations x 2 flips).
    Returns:
      fwd_act: [8, 26] mapping old_action -> new_action (PASS=25 stays 25)
      inv_act: [8, 26] mapping new_action -> old_action (for gathering policy probs)
      inv_rc:  [8, 5, 5, 2] mapping new (r, c) -> old (r, c) (for gathering board planes)
    """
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
        # g[nr, nc] = old_cell_idx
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
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply an independent random 8-way dihedral symmetry to each window in a training batch.
    Inputs:
      b_obs: [B, K+1, 5, 5, 3]
      b_act: [B, K]
      b_pol: [B, K+1, 26]
    Returns:
      aug_obs: [B, K+1, 5, 5, 3]
      aug_ap:  [B, K, 5, 5, 4]  color-conditioned action planes
      aug_act: [B, K]
      aug_pol: [B, K+1, 26]
    """
    bsz, t_tot = b_obs.shape[0], b_obs.shape[1]
    unroll_k = b_act.shape[1]
    syms = rng.integers(0, 8, size=bsz)

    aug_obs = np.empty_like(b_obs)
    aug_act = np.empty_like(b_act)
    aug_pol = np.empty_like(b_pol)
    aug_ap = np.zeros((bsz, unroll_k, BOARD_SIZE, BOARD_SIZE, 4), dtype=np.float32)

    for i in range(bsz):
        s = int(syms[i])
        rr = SYM_INV_RC[s, :, :, 0]
        cc = SYM_INV_RC[s, :, :, 1]
        aug_obs[i] = b_obs[i][:, rr, cc]
        aug_act[i] = SYM_FWD_ACT[s, b_act[i]]
        aug_pol[i] = b_pol[i][:, SYM_INV_ACT[s]]
        for k in range(unroll_k):
            a = int(aug_act[i, k])
            color_idx = 0 if aug_obs[i, k, 0, 0, 2] > 0.5 else 1
            if a == PASS_ACTION:
                aug_ap[i, k, :, :, 2 + color_idx] = 1.0
            else:
                aug_ap[i, k, a // BOARD_SIZE, a % BOARD_SIZE, color_idx] = 1.0

    return aug_obs, aug_ap, aug_act, aug_pol


def run_batched_latent_mcts(
    model: GoJEPA,
    states: list[GoState],
    *,
    n_sims: int = 64,
    c_puct: float = 1.4,
    dirichlet_alpha: float = 0.5,
    dirichlet_eps: float = 0.25,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, float]]:
    """Run Pure Latent-Space MCTS in lockstep across `B` games simultaneously in batched Metal calls!
    Returns a list of (visit_probs[26], root_q_black) per game.
    """
    bsz = len(states)
    if bsz == 0:
        return []

    # 1. Encode all B root boards in ONE batched MLX call
    planes = np.stack([st.to_planes() for st in states], axis=0)  # [B, 5, 5, 3]
    s0_batch = model.encoder(mx.array(planes))                    # [B, 5, 5, 16]
    p0_logits_b, v0_black_b = model.heads(s0_batch)
    mx.eval(s0_batch, p0_logits_b, v0_black_b)

    p0_all = np.array(p0_logits_b.tolist(), dtype=np.float32)

    roots: list[LatentNode] = []
    child_priors: dict[int, dict[int, float]] = {}

    for i, st in enumerate(states):
        root = LatentNode(latent=s0_batch[i : i + 1], to_play=st.to_play)
        roots.append(root)
        legals = set(legal_actions(st))
        if st.move_count < 10 and len(legals) > 1:
            legals.discard(PASS_ACTION)

        mask = np.full((N_ACTIONS,), -1e9, dtype=np.float32)
        for a in legals:
            mask[a] = p0_all[i, a]
        priors = _softmax_np(mask)

        # Add Dirichlet noise at root for self-play opening diversity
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

    # 2. Run n_sims batched latent expansions across all B trees in lockstep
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
            s_par = mx.concatenate([nd.latent for nd in expand_parents], axis=0)  # [E, 5, 5, 16]
            ap_b = ACTION_LUT[mx.array(expand_colors, dtype=mx.int32), mx.array(expand_actions, dtype=mx.int32)][:, 0]
            s_nxt = model.predictor(s_par, ap_b)
            pl_nxt, vb_nxt = model.heads(s_nxt)
            mx.eval(s_nxt, pl_nxt, vb_nxt)

            pl_np_all = np.array(pl_nxt.tolist(), dtype=np.float32)
            vb_np_all = np.array(vb_nxt.tolist(), dtype=np.float32)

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

                pl_np = pl_np_all[e_i]
                top_idx = np.argsort(-pl_np)[:8]
                sub_p = _softmax_np(pl_np[top_idx])
                child_priors[id(child)] = {int(a): float(p) for a, p in zip(top_idx, sub_p)}

                leaf_vals[g_i] = float(vb_np_all[e_i]) * (1.0 if child.to_play == BLACK else -1.0)

        for i in range(bsz):
            v = leaf_vals[i]
            for nd in reversed(paths[i]):
                nd.visits += 1
                nd.value_sum += v
                v = -v

    results: list[tuple[np.ndarray, float]] = []
    for i, root in enumerate(roots):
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
    n_games: int = 160,
    batch_size: int = 32,
    n_sims: int = 64,
    unroll_k: int = 4,
    temp_moves: int = 6,
    seed: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Generate self-play games purely via Latent-Space MCTS (batched on Metal GPU).
    Returns:
      boards:   [M, K+1, 5, 5, 3]
      actions:  [M, K]
      policies: [M, K+1, 26]  (full MCTS visit distributions!)
      values:   [M, K+1]      (exact game outcome: +1 Black win, -1 White win)
      raw:      [M, K+1, 25]
      stats:    dict (elapsed_s, black_win_rate, avg_len, n_windows)
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    win_boards: list[np.ndarray] = []
    win_actions: list[np.ndarray] = []
    win_policies: list[np.ndarray] = []
    win_values: list[np.ndarray] = []
    win_raw: list[np.ndarray] = []

    black_wins = 0
    total_len = 0
    completed = 0

    while completed < n_games:
        cur_b = min(batch_size, n_games - completed)
        states = [GoState.empty() for _ in range(cur_b)]
        ep_planes: list[list[np.ndarray]] = [[st.to_planes()] for st in states]
        ep_raw: list[list[np.ndarray]] = [[np.array(st.board, dtype=np.int8)] for st in states]
        ep_acts: list[list[int]] = [[] for _ in range(cur_b)]
        ep_pols: list[list[np.ndarray]] = [[] for _ in range(cur_b)]
        active = list(range(cur_b))

        while active:
            act_states = [states[i] for i in active]
            mcts_res = run_batched_latent_mcts(
                model,
                act_states,
                n_sims=n_sims,
                dirichlet_eps=0.25,
                rng=rng,
            )
            next_active: list[int] = []
            for idx_in_batch, g_i in enumerate(active):
                probs, _ = mcts_res[idx_in_batch]
                st = states[g_i]
                ep_pols[g_i].append(probs)

                if st.move_count < temp_moves:
                    act = int(rng.choice(N_ACTIONS, p=probs / np.sum(probs)))
                else:
                    act = int(np.argmax(probs))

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

                if not nxt.is_over():
                    next_active.append(g_i)
            active = next_active

        # Finalize batch: append terminal pass policy & slice all trajectories into K+1 windows
        term_pol = np.zeros((N_ACTIONS,), dtype=np.float32)
        term_pol[PASS_ACTION] = 1.0

        for g_i in range(cur_b):
            ep_pols[g_i].append(term_pol)
            _, _, diff = score_chinese(states[g_i])
            outcome = 1.0 if diff > 0 else -1.0
            if outcome > 0:
                black_wins += 1
            total_len += len(ep_acts[g_i])
            completed += 1

            max_start = len(ep_acts[g_i]) - unroll_k
            if max_start < 0:
                continue
            # Keep every overlapping window (typically ~18-24 per game -> rich self-play coverage!)
            for si in range(max_start + 1):
                win_boards.append(np.stack(ep_planes[g_i][si : si + unroll_k + 1], axis=0))
                win_actions.append(np.array(ep_acts[g_i][si : si + unroll_k], dtype=np.int32))
                win_policies.append(np.stack(ep_pols[g_i][si : si + unroll_k + 1], axis=0))
                win_values.append(np.full((unroll_k + 1,), outcome, dtype=np.float32))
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
    """Play `n_games` head-to-head between `challenger` and `baseline` (half as Black, half as White)
    using batched Pure Latent-Space MCTS!"""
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
                rng=rng,
            )
            for j, g_i in enumerate(chal_idx):
                probs = res[j][0]
                # Tiny opening temperature (first 2 moves) so the 20 games don't play identical openings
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
