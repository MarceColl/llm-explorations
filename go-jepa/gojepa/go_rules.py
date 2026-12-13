from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

EMPTY = 0
BLACK = 1
WHITE = -1

# Default constants (kept for backward compatibility; all core functions accept explicit board_size)
BOARD_SIZE = 5
N_CELLS = BOARD_SIZE * BOARD_SIZE
PASS_ACTION = N_CELLS
N_ACTIONS = N_CELLS + 1
KOMI = 2.5


def default_komi(board_size: int) -> float:
    if board_size == 5:
        return 2.5
    return 5.5  # Balanced komi for 7x7 and 9x9 self-play (avoids White coasting on komi)


def default_max_moves(board_size: int) -> int:
    return 50 if board_size <= 5 else (board_size * board_size + 30)


def score_scale(board_size: int) -> float:
    return 10.0 if board_size <= 5 else 15.0


@lru_cache(maxsize=8)
def get_neighbors(board_size: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            nr * board_size + nc
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if 0 <= (nr := r + dr) < board_size and 0 <= (nc := c + dc) < board_size
        )
        for r in range(board_size)
        for c in range(board_size)
    )


@dataclass(frozen=True, slots=True)
class GoState:
    board: tuple[int, ...]   # length board_size^2: 0=empty, 1=black, -1=white
    board_size: int = 5
    to_play: int = BLACK     # 1=black, -1=white
    passes: int = 0
    ko_point: int = -1       # forbidden simple-ko intersection (-1 if none)
    move_count: int = 0
    captures_b: int = 0
    captures_w: int = 0

    @property
    def n_cells(self) -> int:
        return self.board_size * self.board_size

    @property
    def pass_action(self) -> int:
        return self.n_cells

    @property
    def n_actions(self) -> int:
        return self.n_cells + 1

    @property
    def komi(self) -> float:
        return default_komi(self.board_size)

    @classmethod
    def empty(cls, board_size: int = 5) -> GoState:
        return cls(board=(0,) * (board_size * board_size), board_size=board_size)

    def is_over(self) -> bool:
        return self.passes >= 2 or self.move_count >= default_max_moves(self.board_size)

    def to_planes(self) -> np.ndarray:
        """Encode board into [H, W, 3] float32 planes: [black_stones, white_stones, to_play_is_black]."""
        sz = self.board_size
        arr = np.array(self.board, dtype=np.int8).reshape(sz, sz)
        planes = np.zeros((sz, sz, 3), dtype=np.float32)
        planes[:, :, 0] = (arr == BLACK).astype(np.float32)
        planes[:, :, 1] = (arr == WHITE).astype(np.float32)
        planes[:, :, 2] = 1.0 if self.to_play == BLACK else 0.0
        return planes


def _group_and_liberties(board: list[int], start: int, neighbors: tuple[tuple[int, ...], ...]) -> tuple[set[int], set[int]]:
    color = board[start]
    group: set[int] = {start}
    libs: set[int] = set()
    stack = [start]
    while stack:
        cur = stack.pop()
        for nb in neighbors[cur]:
            v = board[nb]
            if v == EMPTY:
                libs.add(nb)
            elif v == color and nb not in group:
                group.add(nb)
                stack.append(nb)
    return group, libs


def apply_move(state: GoState, action: int) -> tuple[GoState, int] | None:
    """Apply legal move `action` (0..N_CELLS-1 or pass_action). Returns (new_state, n_captured) or None if illegal."""
    n_cells = state.n_cells
    if action == n_cells:
        return (
            GoState(
                board=state.board,
                board_size=state.board_size,
                to_play=-state.to_play,
                passes=state.passes + 1,
                ko_point=-1,
                move_count=state.move_count + 1,
                captures_b=state.captures_b,
                captures_w=state.captures_w,
            ),
            0,
        )

    if not (0 <= action < n_cells) or state.board[action] != EMPTY or action == state.ko_point:
        return None

    neighbors = get_neighbors(state.board_size)
    b = list(state.board)
    me = state.to_play
    opp = -me
    b[action] = me

    captured: list[int] = []
    checked_opp: set[int] = set()
    for nb in neighbors[action]:
        if b[nb] == opp and nb not in checked_opp:
            grp, libs = _group_and_liberties(b, nb, neighbors)
            checked_opp.update(grp)
            if not libs:
                for p in grp:
                    b[p] = EMPTY
                    captured.append(p)

    # Suicide check
    my_grp, my_libs = _group_and_liberties(b, action, neighbors)
    if not my_libs:
        return None

    # Simple ko detection: single stone captured by a single stone with 1 liberty
    new_ko = captured[0] if (len(captured) == 1 and len(my_grp) == 1 and len(my_libs) == 1) else -1
    cb = state.captures_b + (len(captured) if me == BLACK else 0)
    cw = state.captures_w + (len(captured) if me == WHITE else 0)
    return (
        GoState(
            board=tuple(b),
            board_size=state.board_size,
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
    """Fast exact legal move check: any empty non-ko cell with >=1 empty neighbor is guaranteed non-suicide (O(1))."""
    b = state.board
    n_cells = state.n_cells
    ko = state.ko_point
    neighbors = get_neighbors(state.board_size)
    out: list[int] = []
    for a in range(n_cells):
        if b[a] != EMPTY or a == ko:
            continue
        # Fast path: if any orthogonal neighbor is empty, placing a stone has >=1 liberty -> always legal!
        has_empty_nb = False
        for nb in neighbors[a]:
            if b[nb] == EMPTY:
                has_empty_nb = True
                break
        if has_empty_nb or apply_move(state, a) is not None:
            out.append(a)
    out.append(n_cells)
    return out


def legal_cell_mask(state: GoState) -> np.ndarray:
    """Return [N_CELLS] float32 mask: 1.0 if intersection is a legal move for state.to_play, else 0.0."""
    b = state.board
    n_cells = state.n_cells
    ko = state.ko_point
    neighbors = get_neighbors(state.board_size)
    mask = np.zeros((n_cells,), dtype=np.float32)
    for a in range(n_cells):
        if b[a] != EMPTY or a == ko:
            continue
        has_empty_nb = False
        for nb in neighbors[a]:
            if b[nb] == EMPTY:
                has_empty_nb = True
                break
        if has_empty_nb or apply_move(state, a) is not None:
            mask[a] = 1.0
    return mask


def ownership_and_score_chinese(state: GoState) -> tuple[float, float, float, np.ndarray]:
    """Tromp-Taylor / Chinese area score + per-cell ownership map [N_CELLS] in {-1.0, 0.0, +1.0}.
    Returns (black_score, white_score_with_komi, black_minus_white, ownership[N_CELLS]).
    """
    n_cells = state.n_cells
    neighbors = get_neighbors(state.board_size)
    b = list(state.board)
    own = np.zeros((n_cells,), dtype=np.float32)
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
    for idx in range(n_cells):
        if b[idx] != EMPTY or idx in visited:
            continue
        region: set[int] = {idx}
        borders: set[int] = set()
        stack = [idx]
        while stack:
            cur = stack.pop()
            for nb in neighbors[cur]:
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
    w_total = white_pts + state.komi
    return float(black_pts), float(w_total), float(black_pts - w_total), own


def score_chinese(state: GoState) -> tuple[float, float, float]:
    """Tromp-Taylor / Chinese area score: returns (black_score, white_score_with_komi, black_minus_white)."""
    bs, ws, diff, _ = ownership_and_score_chinese(state)
    return bs, ws, diff


def is_true_eye(board: tuple[int, ...] | list[int], idx: int, color: int, board_size: int = 5) -> bool:
    if board[idx] != EMPTY:
        return False
    neighbors = get_neighbors(board_size)
    return all(board[nb] == color for nb in neighbors[idx])


def tactical_policy(state: GoState, rng: np.random.Generator, *, eps: float = 0.15) -> int:
    """Fast tactical Go player (captures, atari defense, liberty growth, center/star control, no self-eye fill)."""
    sz = state.board_size
    pass_act = state.pass_action
    neighbors = get_neighbors(sz)
    legals = legal_actions(state)
    non_pass = [a for a in legals if a != pass_act]
    if not non_pass:
        return pass_act

    b_list = list(state.board)
    me = state.to_play
    opp = -me

    candidates = [a for a in non_pass if not is_true_eye(b_list, a, me, sz)]
    if not candidates:
        return pass_act
    if rng.random() < eps:
        return int(rng.choice(candidates))

    # On 9x9, cap candidate evaluation slightly if board is wide open for fast dataset generation
    if len(candidates) > 36 and state.move_count < 12:
        # Always include moves adjacent to existing stones + a random subset of open moves
        near = [a for a in candidates if any(b_list[nb] != EMPTY for nb in neighbors[a])]
        far = [a for a in candidates if a not in near]
        if len(far) > 20:
            far = [int(x) for x in rng.choice(far, size=20, replace=False)]
        candidates = near + far

    center = (sz - 1) / 2.0
    best_score = -1e9
    best_moves: list[int] = []
    for a in candidates:
        res = apply_move(state, a)
        if res is None:
            continue
        nxt, cap = res
        nb = list(nxt.board)
        score = 0.0
        score += 12.0 * cap

        _, my_libs = _group_and_liberties(nb, a, neighbors)
        if len(my_libs) == 1:
            score -= 6.5
        elif len(my_libs) == 2:
            score += 0.8
        else:
            score += 2.0

        for nbi in neighbors[a]:
            if nb[nbi] == opp:
                _, opp_libs = _group_and_liberties(nb, nbi, neighbors)
                if len(opp_libs) == 1:
                    score += 4.5
            if b_list[nbi] == me:
                _, old_libs = _group_and_liberties(b_list, nbi, neighbors)
                if len(old_libs) == 1 and len(my_libs) >= 2:
                    score += 6.0

        r, c = divmod(a, sz)
        dist_center = abs(r - center) + abs(c - center)
        # Prefer 3rd/4th line and center on 9x9; avoid 1st-line edge moves early
        edge_pen = -1.2 if (sz >= 7 and (r == 0 or r == sz - 1 or c == 0 or c == sz - 1) and state.move_count < 24) else 0.0
        score += (sz - dist_center) * 0.25 + edge_pen + float(rng.normal(0.0, 0.7))

        if score > best_score:
            best_score = score
            best_moves = [a]
        elif abs(score - best_score) < 1e-6:
            best_moves.append(a)

    min_pass_moves = 16 if sz <= 5 else 48
    if best_score < -4.0 and state.move_count >= min_pass_moves:
        return pass_act
    return int(rng.choice(best_moves)) if best_moves else pass_act


def generate_go_dataset(
    n_games: int = 800,
    unroll_k: int = 4,
    *,
    board_size: int = 5,
    windows_per_game: int = 12,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate training trajectories from tactical Go games for any `board_size` (5 or 9)."""
    rng = np.random.default_rng(seed)
    n_cells = board_size * board_size
    pass_act = n_cells
    sc_div = score_scale(board_size)
    max_cap = 50 if board_size <= 5 else 96

    win_boards: list[np.ndarray] = []
    win_actions: list[np.ndarray] = []
    win_values: list[np.ndarray] = []
    win_scores: list[np.ndarray] = []
    win_own: list[np.ndarray] = []
    win_legals: list[np.ndarray] = []
    win_raw: list[np.ndarray] = []

    for g in range(n_games):
        st = GoState.empty(board_size)
        ep_planes: list[np.ndarray] = [st.to_planes()]
        ep_raw: list[np.ndarray] = [np.array(st.board, dtype=np.int8)]
        ep_legals: list[np.ndarray] = [legal_cell_mask(st)]
        ep_acts: list[int] = []
        eps = 0.08 if (g % 2 == 0) else 0.25
        while not st.is_over() and st.move_count < max_cap:
            if st.passes >= 1:
                _, _, diff = score_chinese(st)
                if (diff > 0) if st.to_play == BLACK else (diff < 0):
                    act = pass_act
                else:
                    act = tactical_policy(st, rng, eps=eps)
            else:
                act = tactical_policy(st, rng, eps=eps)
            res = apply_move(st, act)
            if res is None:
                act = pass_act
                res = apply_move(st, act)
            assert res is not None
            st, _ = res
            ep_acts.append(act)
            ep_planes.append(st.to_planes())
            ep_raw.append(np.array(st.board, dtype=np.int8))
            ep_legals.append(legal_cell_mask(st))

        _, _, diff, own = ownership_and_score_chinese(st)
        outcome = 1.0 if diff > 0 else -1.0
        score_norm = float(np.tanh(diff / sc_div))

        max_start = len(ep_acts) - unroll_k
        if max_start < 0:
            continue
        starts = rng.choice(max_start + 1, size=min(windows_per_game, max_start + 1), replace=False)
        for s_idx in starts:
            si = int(s_idx)
            win_boards.append(np.stack(ep_planes[si : si + unroll_k + 1], axis=0))
            win_actions.append(np.array(ep_acts[si : si + unroll_k], dtype=np.int32))
            win_values.append(np.full((unroll_k + 1,), outcome, dtype=np.float32))
            win_scores.append(np.full((unroll_k + 1,), score_norm, dtype=np.float32))
            win_own.append(np.broadcast_to(own[None, :], (unroll_k + 1, n_cells)).copy())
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
