from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BOARD_SIZE = 5
N_CELLS = BOARD_SIZE * BOARD_SIZE  # 25
PASS_ACTION = N_CELLS              # 25
N_ACTIONS = N_CELLS + 1            # 26
KOMI = 2.5

EMPTY = 0
BLACK = 1
WHITE = -1

_NEIGHBORS: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        nr * BOARD_SIZE + nc
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if 0 <= (nr := r + dr) < BOARD_SIZE and 0 <= (nc := c + dc) < BOARD_SIZE
    )
    for r in range(BOARD_SIZE)
    for c in range(BOARD_SIZE)
)


@dataclass(frozen=True, slots=True)
class GoState:
    board: tuple[int, ...]   # length 25: 0=empty, 1=black, -1=white
    to_play: int = BLACK     # 1=black, -1=white
    passes: int = 0
    ko_point: int = -1       # forbidden simple-ko intersection (-1 if none)
    move_count: int = 0
    captures_b: int = 0
    captures_w: int = 0

    @classmethod
    def empty(cls) -> GoState:
        return cls(board=(0,) * N_CELLS)

    def is_over(self) -> bool:
        return self.passes >= 2 or self.move_count >= 50

    def to_planes(self) -> np.ndarray:
        """Encode board into [5, 5, 3] float32 planes: [black_stones, white_stones, to_play_is_black]."""
        arr = np.array(self.board, dtype=np.int8).reshape(BOARD_SIZE, BOARD_SIZE)
        planes = np.zeros((BOARD_SIZE, BOARD_SIZE, 3), dtype=np.float32)
        planes[:, :, 0] = (arr == BLACK).astype(np.float32)
        planes[:, :, 1] = (arr == WHITE).astype(np.float32)
        planes[:, :, 2] = 1.0 if self.to_play == BLACK else 0.0
        return planes


def _group_and_liberties(board: list[int], start: int) -> tuple[set[int], set[int]]:
    color = board[start]
    group: set[int] = {start}
    libs: set[int] = set()
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in _NEIGHBORS[cur]:
            v = board[nb]
            if v == EMPTY:
                libs.add(nb)
            elif v == color and nb not in group:
                group.add(nb)
                stack.append(nb)
    return group, libs


def apply_move(state: GoState, action: int) -> tuple[GoState, int] | None:
    """Apply legal move `action` (0..24 or PASS_ACTION=25). Returns (new_state, n_captured) or None if illegal."""
    if action == PASS_ACTION:
        return (
            GoState(
                board=state.board,
                to_play=-state.to_play,
                passes=state.passes + 1,
                ko_point=-1,
                move_count=state.move_count + 1,
                captures_b=state.captures_b,
                captures_w=state.captures_w,
            ),
            0,
        )

    if not (0 <= action < N_CELLS) or state.board[action] != EMPTY or action == state.ko_point:
        return None

    b = list(state.board)
    me = state.to_play
    opp = -me
    b[action] = me

    captured: list[int] = []
    checked_opp: set[int] = set()
    for nb in _NEIGHBORS[action]:
        if b[nb] == opp and nb not in checked_opp:
            grp, libs = _group_and_liberties(b, nb)
            checked_opp.update(grp)
            if not libs:
                for p in grp:
                    b[p] = EMPTY
                    captured.append(p)

    # Suicide check
    my_grp, my_libs = _group_and_liberties(b, action)
    if not my_libs:
        return None

    # Simple ko detection: single stone captured by a single stone with 1 liberty
    new_ko = captured[0] if (len(captured) == 1 and len(my_grp) == 1 and len(my_libs) == 1) else -1
    cb = state.captures_b + (len(captured) if me == BLACK else 0)
    cw = state.captures_w + (len(captured) if me == WHITE else 0)
    return (
        GoState(
            board=tuple(b),
            to_play=opp,
            passes=0,
            ko_point=new_ko,
            move_count=state.move_count + 1,
            captures_b=cb,
            captures_w=cw,
        ),
        len(captured),
    )


def legal_actions(state: GoState) -> list[int]:
    out = [a for a in range(N_CELLS) if state.board[a] == EMPTY and a != state.ko_point and apply_move(state, a) is not None]
    out.append(PASS_ACTION)
    return out


def legal_cell_mask(state: GoState) -> np.ndarray:
    """Return [25] float32 mask: 1.0 if intersection is a legal move for state.to_play, else 0.0."""
    mask = np.zeros((N_CELLS,), dtype=np.float32)
    for a in range(N_CELLS):
        if state.board[a] == EMPTY and a != state.ko_point and apply_move(state, a) is not None:
            mask[a] = 1.0
    return mask


def ownership_and_score_chinese(state: GoState) -> tuple[float, float, float, np.ndarray]:
    """Tromp-Taylor / Chinese area score + per-cell ownership map [25] in {-1.0, 0.0, +1.0}.
    Returns (black_score, white_score_with_komi, black_minus_white, ownership[25]).
    """
    b = list(state.board)
    own = np.zeros((N_CELLS,), dtype=np.float32)
    black_pts = 0
    white_pts = 0
    for idx, v in enumerate(b):
        if v == BLACK:
            own[idx] = 1.0
            black_pts += 1
        elif v == WHITE:
            own[idx] = -1.0
            white_pts += 1

    visited: set[int] = set()
    for idx in range(N_CELLS):
        if b[idx] != EMPTY or idx in visited:
            continue
        region: set[int] = {idx}
        borders: set[int] = set()
        stack = [idx]
        while stack:
            cur = stack.pop()
            for nb in _NEIGHBORS[cur]:
                v = b[nb]
                if v == EMPTY and nb not in region:
                    region.add(nb)
                    stack.append(nb)
                elif v != EMPTY:
                    borders.add(v)
        visited.update(region)
        if borders == {BLACK}:
            black_pts += len(region)
            for p in region:
                own[p] = 1.0
        elif borders == {WHITE}:
            white_pts += len(region)
            for p in region:
                own[p] = -1.0
    w_total = white_pts + KOMI
    return float(black_pts), float(w_total), float(black_pts - w_total), own


def score_chinese(state: GoState) -> tuple[float, float, float]:
    """Tromp-Taylor / Chinese area score: returns (black_score, white_score_with_komi, black_minus_white)."""
    bs, ws, diff, _ = ownership_and_score_chinese(state)
    return bs, ws, diff


def is_true_eye(board: tuple[int, ...] | list[int], idx: int, color: int) -> bool:
    if board[idx] != EMPTY:
        return False
    return all(board[nb] == color for nb in _NEIGHBORS[idx])


def _is_true_eye(board: list[int], idx: int, color: int) -> bool:
    return is_true_eye(board, idx, color)


def tactical_policy(state: GoState, rng: np.random.Generator, *, eps: float = 0.15) -> int:
    """Fast tactical 5x5 Go player (captures, atari defense, liberty growth, center control, no self-eye fill)."""
    legals = legal_actions(state)
    non_pass = [a for a in legals if a != PASS_ACTION]
    if not non_pass:
        return PASS_ACTION

    b_list = list(state.board)
    me = state.to_play
    opp = -me

    # Pass if only our own eyes remain or board is mostly decided
    candidates = [a for a in non_pass if not _is_true_eye(b_list, a, me)]
    if not candidates:
        return PASS_ACTION
    if rng.random() < eps:
        return int(rng.choice(candidates))

    best_score = -1e9
    best_moves: list[int] = []
    for a in candidates:
        res = apply_move(state, a)
        if res is None:
            continue
        nxt, cap = res
        nb = list(nxt.board)
        score = 0.0
        # 1. Capturing enemy stones is huge!
        score += 12.0 * cap

        # 2. Check our new group's liberties (avoid self-atari!)
        _, my_libs = _group_and_liberties(nb, a)
        if len(my_libs) == 1:
            score -= 6.5
        elif len(my_libs) == 2:
            score += 0.8
        else:
            score += 2.0

        # 3. Putting enemy groups in atari (1 liberty) or saving our own atari groups!
        for nbi in _NEIGHBORS[a]:
            if nb[nbi] == opp:
                _, opp_libs = _group_and_liberties(nb, nbi)
                if len(opp_libs) == 1:
                    score += 4.5
            if b_list[nbi] == me:
                _, old_libs = _group_and_liberties(b_list, nbi)
                if len(old_libs) == 1 and len(my_libs) >= 2:
                    score += 6.0  # Saved a group from atari!

        # 4. Mild center/star-point preference on 5x5 + small jitter for game diversity
        r, c = divmod(a, BOARD_SIZE)
        dist_center = abs(r - 2) + abs(c - 2)
        score += (4 - dist_center) * 0.35 + float(rng.normal(0.0, 0.7))

        if score > best_score:
            best_score = score
            best_moves = [a]
        elif abs(score - best_score) < 1e-6:
            best_moves.append(a)

    # Pass late if all remaining moves hurt our score (self-atari everywhere)
    if best_score < -4.0 and state.move_count >= 16:
        return PASS_ACTION
    return int(rng.choice(best_moves)) if best_moves else PASS_ACTION


def generate_go_dataset(
    n_games: int = 800,
    unroll_k: int = 4,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate training trajectories from tactical 5x5 Go games.
    Returns arrays of windows of length K+1:
      boards:     [M, K+1, 5, 5, 3]  board planes at t..t+K
      actions:    [M, K]             int32 move played at t..t+K-1
      values:     [M, K+1]           float32 game outcome (+1 if Black won, -1 if White won)
      scores:     [M, K+1]           float32 normalized score margin tanh((B - W) / 10.0)
      ownership:  [M, K+1, 25]       float32 final Chinese ownership map in {-1, 0, +1}
      legals:     [M, K+1, 25]       float32 per-cell legality mask at t..t+K
      boards_raw: [M, K+1, 25]       int8 raw board stones (ONLY for frozen read-only stone probe!)
    """
    rng = np.random.default_rng(seed)
    win_boards: list[np.ndarray] = []
    win_actions: list[np.ndarray] = []
    win_values: list[np.ndarray] = []
    win_scores: list[np.ndarray] = []
    win_own: list[np.ndarray] = []
    win_legals: list[np.ndarray] = []
    win_raw: list[np.ndarray] = []

    for g in range(n_games):
        st = GoState.empty()
        ep_planes: list[np.ndarray] = [st.to_planes()]
        ep_raw: list[np.ndarray] = [np.array(st.board, dtype=np.int8)]
        ep_legals: list[np.ndarray] = [legal_cell_mask(st)]
        ep_acts: list[int] = []
        # Mix strong tactical play (eps=0.08) with exploratory play (eps=0.28)
        eps = 0.08 if (g % 2 == 0) else 0.28
        while not st.is_over():
            act = tactical_policy(st, rng, eps=eps)
            res = apply_move(st, act)
            if res is None:
                act = PASS_ACTION
                res = apply_move(st, act)
            assert res is not None
            st, _ = res
            ep_acts.append(act)
            ep_planes.append(st.to_planes())
            ep_raw.append(np.array(st.board, dtype=np.int8))
            ep_legals.append(legal_cell_mask(st))

        _, _, diff, own = ownership_and_score_chinese(st)
        outcome = 1.0 if diff > 0 else -1.0
        score_norm = float(np.tanh(diff / 10.0))

        max_start = len(ep_acts) - unroll_k
        if max_start < 0:
            continue
        starts = rng.choice(max_start + 1, size=min(10, max_start + 1), replace=False)
        for s_idx in starts:
            si = int(s_idx)
            win_boards.append(np.stack(ep_planes[si : si + unroll_k + 1], axis=0))
            win_actions.append(np.array(ep_acts[si : si + unroll_k], dtype=np.int32))
            win_values.append(np.full((unroll_k + 1,), outcome, dtype=np.float32))
            win_scores.append(np.full((unroll_k + 1,), score_norm, dtype=np.float32))
            win_own.append(np.broadcast_to(own[None, :], (unroll_k + 1, N_CELLS)).copy())
            win_legals.append(np.stack(ep_legals[si : si + unroll_k + 1], axis=0))
            win_raw.append(np.stack(ep_raw[si : si + unroll_k + 1], axis=0))

    return (
        np.stack(win_boards, axis=0),
        np.stack(win_actions, axis=0),
        np.stack(win_values, axis=0),
        np.stack(win_scores, axis=0),
        np.stack(win_own, axis=0),
        np.stack(win_legals, axis=0),
        np.stack(win_raw, axis=0),
    )
