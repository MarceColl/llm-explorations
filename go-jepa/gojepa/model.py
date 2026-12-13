from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as mxu
import numpy as np

from gojepa.go_rules import generate_go_dataset


def default_arch(board_size: int) -> tuple[int, int, int, int, bool]:
    """Return (latent_c, hidden_c, enc_blocks, pred_blocks, use_global_pool) for a board size."""
    if board_size <= 5:
        return (24, 64, 2, 3, False)
    # 9x9: 32 latent channels, 96 conv width, 4+4 global-pooled ResBlocks (~1.4M params, full-board RF)
    return (32, 96, 4, 4, True)


@lru_cache(maxsize=8)
def get_action_lut(board_size: int) -> mx.array:
    """Color-conditioned action LUT: shape [2, N_ACTIONS, 1, H, W, 4].
    dim 0: 0 = BLACK (+1), 1 = WHITE (-1)
    channels: [black_move_loc, white_move_loc, black_pass, white_pass]
    """
    n_cells = board_size * board_size
    n_actions = n_cells + 1
    lut = np.zeros((2, n_actions, 1, board_size, board_size, 4), dtype=np.float32)
    for color_idx in (0, 1):
        for a in range(n_cells):
            lut[color_idx, a, 0, a // board_size, a % board_size, color_idx] = 1.0
        lut[color_idx, n_cells, 0, :, :, 2 + color_idx] = 1.0
    return mx.array(lut)


@lru_cache(maxsize=8)
def get_action_lut_fp16(board_size: int) -> mx.array:
    """Cached float16 copy of action LUT [2, N_ACTIONS, H, W, 4] for fast fp16 MCTS inference."""
    arr = get_action_lut(board_size)[:, :, 0].astype(mx.float16)
    mx.eval(arr)
    return arr


def _action_planes(actions: mx.array, is_black: mx.array, board_size: int) -> mx.array:
    """Convert [B] action IDs and [B] is_black flags into [B, H, W, 4] spatial action planes."""
    color_idx = mx.where(is_black > 0.5, 0, 1)
    return get_action_lut(board_size)[color_idx, actions][:, 0]


class ResBlock2D(nn.Module):
    def __init__(self, channels: int, *, use_global_pool: bool = False) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.c2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.n1 = nn.LayerNorm(channels)
        self.n2 = nn.LayerNorm(channels)
        self.use_global_pool = use_global_pool
        if use_global_pool:
            # KataGo-style global pooling bias: propagates global board context in every block
            self.g_proj = nn.Linear(channels * 2, channels)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.gelu(self.n1(self.c1(x)))
        if self.use_global_pool:
            g_mean = mx.mean(h, axis=(1, 2))
            g_max = mx.max(h, axis=(1, 2))
            g_bias = self.g_proj(mx.concatenate([g_mean, g_max], axis=-1))[:, None, None, :]
            h = h + g_bias
        h = self.n2(self.c2(h))
        return nn.gelu(x + h)


class GoEncoder(nn.Module):
    """Encodes [B, H, W, 3] Go board -> spatial latent state s in R^{H x W x C}."""

    def __init__(
        self,
        c: int,
        h_dim: int,
        n_blocks: int = 2,
        *,
        use_global_pool: bool = False,
    ) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, h_dim, kernel_size=3, stride=1, padding=1)
        self.blocks = [ResBlock2D(h_dim, use_global_pool=use_global_pool) for _ in range(n_blocks)]
        self.out_proj = nn.Conv2d(h_dim, c, kernel_size=1, stride=1, padding=0)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.gelu(self.stem(x))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(h)


class GoPredictor(nn.Module):
    """Spatial JEPA dynamics predictor: P(s_t, move_t, color_t) -> s_{t+1} in R^{H x W x C}."""

    def __init__(
        self,
        c: int,
        h_dim: int,
        n_blocks: int = 3,
        *,
        use_global_pool: bool = False,
    ) -> None:
        super().__init__()
        self.fuse = nn.Conv2d(c + 4, h_dim, kernel_size=3, stride=1, padding=1)
        self.blocks = [ResBlock2D(h_dim, use_global_pool=use_global_pool) for _ in range(n_blocks)]
        self.delta = nn.Conv2d(h_dim, c, kernel_size=1, stride=1, padding=0)

    def __call__(self, s: mx.array, action_planes: mx.array) -> mx.array:
        inp = mx.concatenate([s, action_planes], axis=-1)
        h = nn.gelu(self.fuse(inp))
        for blk in self.blocks:
            h = blk(h)
        return s + self.delta(h)


class GoValuePolicyHead(nn.Module):
    """Multi-head evaluator reading ONLY spatial latent tensor s in R^{H x W x C}:
      - policy_logits: [B, H*W + 1]
      - val_black:     [B] in [-1, +1] (binary win outcome for Black)
      - score_black:   [B] in [-1, +1] (continuous normalized score margin)
      - ownership:     [B, H*W] in [-1, +1] (per-cell final territory / life-and-death)
      - legal_logits:  [B, H*W] (per-cell legality logits for masking depth >= 2 latent MCTS)
    """

    def __init__(self, c: int, board_size: int) -> None:
        super().__init__()
        self.board_size = board_size
        self.n_cells = board_size * board_size
        v_ch = 6 if board_size <= 5 else 4
        self.v_ch = v_ch

        self.p_conv = nn.Conv2d(c, 16, kernel_size=1, stride=1, padding=0)
        self.p_cell = nn.Conv2d(16, 1, kernel_size=1, stride=1, padding=0)
        self.p_pass = nn.Linear(c * 2, 1)

        # Spatial value + score margin head (preserves exact H x W geometry + global pool)
        self.v_conv = nn.Conv2d(c, v_ch, kernel_size=1, stride=1, padding=0)
        self.v_fc1 = nn.Linear(self.n_cells * v_ch + c * 2, 128)
        self.v_fc2 = nn.Linear(128, 2)

        self.own_conv = nn.Conv2d(c, 1, kernel_size=1, stride=1, padding=0)
        self.leg_conv = nn.Conv2d(c, 1, kernel_size=1, stride=1, padding=0)

    def __call__(self, s: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        bsz = s.shape[0]
        ph = nn.gelu(self.p_conv(s))
        cell_logits = self.p_cell(ph).reshape(bsz, self.n_cells)
        g_mean = mx.mean(s, axis=(1, 2))
        g_max = mx.max(s, axis=(1, 2))
        g_cat = mx.concatenate([g_mean, g_max], axis=-1)
        pass_logit = self.p_pass(g_cat)
        policy_logits = mx.concatenate([cell_logits, pass_logit], axis=-1)

        vf = nn.gelu(self.v_conv(s)).reshape(bsz, self.n_cells * self.v_ch)
        vh = nn.gelu(self.v_fc1(mx.concatenate([vf, g_cat], axis=-1)))
        vs = mx.tanh(self.v_fc2(vh))
        val_black = vs[:, 0]
        score_black = vs[:, 1]

        ownership = mx.tanh(self.own_conv(s)).reshape(bsz, self.n_cells)
        legal_logits = self.leg_conv(s).reshape(bsz, self.n_cells)
        return policy_logits, val_black, score_black, ownership, legal_logits


class GoJEPA(nn.Module):
    def __init__(
        self,
        board_size: int = 9,
        latent_c: int | None = None,
        hidden_c: int | None = None,
        enc_blocks: int | None = None,
        pred_blocks: int | None = None,
        use_global_pool: bool | None = None,
    ) -> None:
        super().__init__()
        dc, dh, deb, dpb, dgp = default_arch(board_size)
        self.board_size = board_size
        self.latent_c = latent_c if latent_c is not None else dc
        self.hidden_c = hidden_c if hidden_c is not None else dh
        self.enc_blocks = enc_blocks if enc_blocks is not None else deb
        self.pred_blocks = pred_blocks if pred_blocks is not None else dpb
        self.use_global_pool = use_global_pool if use_global_pool is not None else dgp

        self.encoder = GoEncoder(self.latent_c, self.hidden_c, self.enc_blocks, use_global_pool=self.use_global_pool)
        self.predictor = GoPredictor(self.latent_c, self.hidden_c, self.pred_blocks, use_global_pool=self.use_global_pool)
        self.heads = GoValuePolicyHead(self.latent_c, board_size)


def _vicreg_spatial(z: mx.array) -> tuple[mx.array, mx.array]:
    """Anti-collapse variance + covariance regularizer across [N, C] spatial latent vectors."""
    flat = z.reshape(-1, z.shape[-1])
    n, d = flat.shape
    zc = flat - mx.mean(flat, axis=0, keepdims=True)
    std = mx.sqrt(mx.mean(zc * zc, axis=0) + 1e-4)
    var_loss = mx.mean(nn.relu(1.0 - std))
    cov = (zc.T @ zc) / max(n - 1, 1)
    off = cov * (1.0 - mx.eye(d, dtype=cov.dtype))
    cov_loss = mx.sum(off * off) / d
    return var_loss, cov_loss


class FastInferRunner:
    """Compiled float16 inference shadow copy of a GoJEPA model for high-throughput MCTS.
    Fuses GoPredictor + GoValuePolicyHead + learned legality masking + top-K argpartition + softmax
    directly on Metal GPU with power-of-two batch bucketing (zero recompilations, zero .tolist()).
    """

    def __init__(self, src: GoJEPA, *, top_k: int | None = None) -> None:
        self.board_size = src.board_size
        self.n_cells = self.board_size * self.board_size
        self.top_k = top_k if top_k is not None else (8 if self.board_size <= 5 else 10)
        self.lut16 = get_action_lut_fp16(self.board_size)

        m16 = GoJEPA(
            src.board_size,
            latent_c=src.latent_c,
            hidden_c=src.hidden_c,
            enc_blocks=src.enc_blocks,
            pred_blocks=src.pred_blocks,
            use_global_pool=src.use_global_pool,
        )
        m16.load_weights([(k, v.astype(mx.float16)) for k, v in mxu.tree_flatten(src.parameters())])
        mx.eval(m16.parameters())
        self.m16 = m16

        nc = self.n_cells
        tk = self.top_k
        neg_inf = mx.array(-1e9, dtype=mx.float32)

        def _encode_root(planes16: mx.array) -> tuple[mx.array, mx.array]:
            s0 = m16.encoder(planes16)
            pl0, _, _, _, _ = m16.heads(s0)
            return s0, pl0.astype(mx.float32)

        def _expand_step(s_par16: mx.array, ap16: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
            s_nxt = m16.predictor(s_par16, ap16)
            pl, vb, scb, _, leg = m16.heads(s_nxt)
            pl32 = pl.astype(mx.float32)
            leg_ok = mx.sigmoid(leg.astype(mx.float32)) >= 0.25
            masked_cells = mx.where(leg_ok, pl32[:, :nc], neg_inf)
            masked = mx.concatenate([masked_cells, pl32[:, nc : nc + 1]], axis=-1)
            idx = mx.argpartition(-masked, kth=tk, axis=-1)[:, :tk]
            vals = mx.take_along_axis(masked, idx, axis=-1)
            probs = mx.softmax(vals, axis=-1)
            util = 0.65 * vb.astype(mx.float32) + 0.35 * scb.astype(mx.float32)
            return s_nxt, idx, probs, util

        self._encode_fn = mx.compile(_encode_root)
        self._expand_fn = mx.compile(_expand_step)

    @staticmethod
    def _bucket(n: int) -> int:
        if n <= 16:
            return 16
        if n <= 32:
            return 32
        if n <= 64:
            return 64
        if n <= 128:
            return 128
        if n <= 256:
            return 256
        if n <= 512:
            return 512
        return ((n + 127) // 128) * 128

    def encode_roots(self, planes_np: np.ndarray) -> tuple[mx.array, np.ndarray]:
        n = planes_np.shape[0]
        b = self._bucket(n)
        if b > n:
            pad = np.zeros((b - n,) + planes_np.shape[1:], dtype=np.float32)
            x = mx.array(np.concatenate([planes_np, pad], axis=0), dtype=mx.float16)
        else:
            x = mx.array(planes_np, dtype=mx.float16)
        s0, pl0 = self._encode_fn(x)
        mx.eval(s0, pl0)
        return s0[:n], np.asarray(pl0[:n])

    def expand_batch(
        self,
        s_list: list[mx.array],
        colors: list[int],
        actions: list[int],
    ) -> tuple[mx.array, np.ndarray, np.ndarray, np.ndarray]:
        n = len(s_list)
        b = self._bucket(n)
        s_par = mx.stack(s_list, axis=0)  # [n, H, W, C] fp16
        c_arr = mx.array(colors, dtype=mx.int32)
        a_arr = mx.array(actions, dtype=mx.int32)
        ap = self.lut16[c_arr, a_arr]     # [n, H, W, 4] fp16
        if b > n:
            pad_s = mx.zeros((b - n,) + s_par.shape[1:], dtype=mx.float16)
            pad_a = mx.zeros((b - n,) + ap.shape[1:], dtype=mx.float16)
            s_par = mx.concatenate([s_par, pad_s], axis=0)
            ap = mx.concatenate([ap, pad_a], axis=0)
        s_nxt, idx, probs, util = self._expand_fn(s_par, ap)
        mx.eval(s_nxt, idx, probs, util)
        return (
            s_nxt[:n],
            np.asarray(idx[:n]),
            np.asarray(probs[:n]),
            np.asarray(util[:n]),
        )


def _soft_cross_entropy(logits: mx.array, target_probs: mx.array) -> mx.array:
    log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return -mx.mean(mx.sum(target_probs * log_p, axis=-1))


def _soft_cross_entropy_masked(logits: mx.array, target_probs: mx.array, mask: mx.array) -> mx.array:
    """Masked soft cross-entropy for Playout Cap Randomization (only supervises policy on deep-search moves)."""
    log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    per_ex = -mx.sum(target_probs * log_p, axis=-1)
    denom = mx.maximum(mx.sum(mask), mx.array(1.0, dtype=mx.float32))
    return mx.sum(per_ex * mask) / denom


def _bce_with_logits(logits: mx.array, targets: mx.array) -> mx.array:
    return mx.mean(mx.maximum(logits, 0.0) - logits * targets + mx.log(1.0 + mx.exp(-mx.abs(logits))))


def _extract_3x3_patches(s_np: np.ndarray) -> np.ndarray:
    """Extract zero-padded 3x3 spatial patches around every cell: [N, H, W, C] -> [N*H*W, 9*C]."""
    if s_np.ndim == 3:
        s_np = s_np[None, ...]
    n, h, w, c = s_np.shape
    pad = np.pad(s_np, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    patches = np.empty((n, h, w, 9, c), dtype=np.float32)
    idx = 0
    for dr in range(3):
        for dc in range(3):
            patches[:, :, :, idx, :] = pad[:, dr : dr + h, dc : dc + w, :]
            idx += 1
    return patches.reshape(n * h * w, 9 * c)


@dataclass
class LinearStoneProbe:
    """Read-only 3x3 spatial linear probe mapping each cell's 3x3 latent neighborhood -> [Empty, Black, White]."""
    W: np.ndarray  # [9 * C, 3]
    b: np.ndarray  # [3]
    val_acc: float
    imagined_acc: float

    def decode_board(self, s_np: np.ndarray) -> list[int]:
        feats = _extract_3x3_patches(s_np)
        logits = feats @ self.W + self.b
        cls = np.argmax(logits, axis=-1)
        mapping = (0, 1, -1)
        return [mapping[int(c)] for c in cls]


def fit_stone_probe(
    model: GoJEPA,
    eval_boards: np.ndarray,
    eval_actions: np.ndarray,
    eval_raw: np.ndarray,
) -> LinearStoneProbe:
    """Fit a regularized 3x3 spatial linear probe on frozen encoder states & test on encoded + 1-step imagined states."""
    sz = model.board_size
    b0 = eval_boards[:, 0]
    r0 = eval_raw[:, 0]
    z0_chunks = []
    s1_chunks = []
    for i in range(0, len(b0), 128):
        zb = model.encoder(mx.array(b0[i : i + 128]))
        is_b = mx.array(eval_boards[i : i + 128, 0, 0, 0, 2], dtype=mx.float32)
        ap = _action_planes(mx.array(eval_actions[i : i + 128, 0]), is_b, sz)
        s1b = model.predictor(zb, ap)
        mx.eval(zb, s1b)
        z0_chunks.append(np.asarray(zb, dtype=np.float32))
        s1_chunks.append(np.asarray(s1b, dtype=np.float32))

    Z0_np = np.concatenate(z0_chunks, axis=0)
    Z1_np = np.concatenate(s1_chunks, axis=0)
    Z = _extract_3x3_patches(Z0_np)

    y_raw = r0.reshape(-1)
    Y_cls = np.where(y_raw == 0, 0, np.where(y_raw == 1, 1, 2))
    Y_oh = np.eye(3, dtype=np.float32)[Y_cls]

    split = int(0.8 * len(Z))
    X_tr = np.concatenate([Z[:split], np.ones((split, 1), dtype=np.float32)], axis=1)
    reg_scale = max(50.0, 0.0025 * split)
    reg = reg_scale * np.eye(X_tr.shape[1], dtype=np.float32)
    reg[-1, -1] = 0.0
    Wb = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_oh[:split])
    W, b = Wb[:-1], Wb[-1]

    val_pred = np.argmax(Z[split:] @ W + b, axis=-1)
    val_acc = float(np.mean(val_pred == Y_cls[split:]))

    Z1 = _extract_3x3_patches(Z1_np)
    y1_raw = eval_raw[:, 1].reshape(-1)
    Y1_cls = np.where(y1_raw == 0, 0, np.where(y1_raw == 1, 1, 2))
    im_pred = np.argmax(Z1 @ W + b, axis=-1)
    im_acc = float(np.mean(im_pred == Y1_cls))

    return LinearStoneProbe(W=W, b=b, val_acc=round(val_acc, 4), imagined_acc=round(im_acc, 4))


class GoJEPAEngine:
    def __init__(
        self,
        *,
        board_size: int = 9,
        n_games: int = 800,
        steps: int = 1500,
        unroll_k: int = 4,
        seed: int = 42,
        checkpoint_path: str | Path | None = None,
        selfplay_gens: int = 0,
        selfplay_games: int = 256,
        selfplay_sims: int = 64,
        selfplay_steps: int = 600,
    ) -> None:
        mx.random.seed(seed)
        self.board_size = board_size
        self.unroll_k = unroll_k
        self.model = GoJEPA(board_size)
        self.probe: LinearStoneProbe | None = None
        self.train_history: list[dict[str, float]] = []
        self.selfplay_history: list[dict[str, Any]] = []
        self.generation = 0
        self.champion_gen = 0
        self.train_ms = 0.0
        self.n_windows = 0
        self.param_count = int(sum(p.size for _, p in mxu.tree_flatten(self.model.parameters())))
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self._ckpt_mtime: float = 0.0

        # Held-out evaluation set for consistent probe fitting across all generations
        ev_games = 100 if board_size <= 5 else 60
        ev_b, ev_a, _, _, _, _, ev_raw = generate_go_dataset(
            n_games=ev_games,
            unroll_k=unroll_k,
            board_size=board_size,
            windows_per_game=10,
            seed=999,
        )
        self._eval_data = (ev_b, ev_a, ev_raw)
        self._gen0_model: GoJEPA | None = None
        self._champion_model: GoJEPA | None = None
        self._league_models: list[GoJEPA] = []

        # Sliding self-play replay buffer
        self._buf_b: list[np.ndarray] = []
        self._buf_a: list[np.ndarray] = []
        self._buf_p: list[np.ndarray] = []
        self._buf_pm: list[np.ndarray] = []
        self._buf_v: list[np.ndarray] = []
        self._buf_sc: list[np.ndarray] = []
        self._buf_own: list[np.ndarray] = []
        self._buf_leg: list[np.ndarray] = []

        if self.checkpoint_path and self.checkpoint_path.exists():
            self.load_checkpoint(self.checkpoint_path)
        else:
            self.train(n_games=n_games, steps=steps, unroll_k=unroll_k)
            if self.checkpoint_path:
                self.save_checkpoint(self.checkpoint_path)
            for _ in range(selfplay_gens):
                self.run_selfplay_generation(
                    n_games=selfplay_games,
                    n_sims=selfplay_sims,
                    steps=selfplay_steps,
                )

    def _clone_model(self, src: GoJEPA) -> GoJEPA:
        dst = GoJEPA(self.board_size)
        flat = [(k, mx.array(v)) for k, v in mxu.tree_flatten(src.parameters())]
        dst.load_weights(flat)
        mx.eval(dst.parameters())
        return dst

    def _copy_weights(self, src: GoJEPA, dst: GoJEPA) -> None:
        flat = [(k, mx.array(v)) for k, v in mxu.tree_flatten(src.parameters())]
        dst.load_weights(flat)
        mx.eval(dst.parameters())

    def _snapshot_gen0(self) -> None:
        self._gen0_model = self._clone_model(self.model)
        self._champion_model = self._clone_model(self.model)
        self.champion_gen = 0
        self._league_models = [self._gen0_model]

    def _add_to_league(self, mdl: GoJEPA, max_league: int = 6) -> None:
        snap = self._clone_model(mdl)
        if not self._league_models and self._gen0_model is not None:
            self._league_models.append(self._gen0_model)
        self._league_models.append(snap)
        # Always keep Gen 0 at index 0 + most recent (max_league - 1) champions
        if len(self._league_models) > max_league:
            self._league_models.pop(1)

    def maybe_reload_checkpoint(self) -> bool:
        """Hot-reload checkpoint if an external trainer updated weights or metadata on disk."""
        if not self.checkpoint_path or not self.checkpoint_path.exists():
            return False
        meta_path = self.checkpoint_path.with_suffix(".json")
        m_w = self.checkpoint_path.stat().st_mtime
        m_m = meta_path.stat().st_mtime if meta_path.exists() else 0.0
        latest = max(m_w, m_m)
        if latest > self._ckpt_mtime + 1e-3:
            self.load_checkpoint(self.checkpoint_path)
            return True
        return False

    def train(self, *, n_games: int = 800, steps: int = 1500, unroll_k: int = 4, batch_size: int = 128) -> None:
        from gojepa.selfplay import augment_dihedral_batch

        sz = self.board_size
        n_actions = sz * sz + 1
        pass_act = sz * sz
        latent_c = self.model.latent_c
        wpg = 12 if sz <= 5 else 20

        t0 = time.perf_counter()
        tr_b, tr_a, tr_v, tr_sc, tr_own, tr_leg, _ = generate_go_dataset(
            n_games=n_games,
            unroll_k=unroll_k,
            board_size=sz,
            windows_per_game=wpg,
            seed=42,
        )
        ev_b, ev_a, ev_raw = self._eval_data
        self.n_windows = len(tr_b)

        tr_p = np.zeros((len(tr_a), unroll_k + 1, n_actions), dtype=np.float32)
        for i in range(len(tr_a)):
            for k in range(unroll_k):
                tr_p[i, k, int(tr_a[i, k])] = 1.0
            tr_p[i, unroll_k, pass_act] = 1.0

        lr_max = 2.0e-3 if sz <= 5 else 1.6e-3
        lr_sched = optim.cosine_decay(lr_max, max(steps, 1), end=lr_max * 0.1)
        opt = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)
        mdl = self.model

        # True AMP: fp32 master weights + bf16 forward/backward compute inside mx.compile
        def loss_fn(
            params: Any,
            b_obs: mx.array,
            b_ap: mx.array,
            b_act: mx.array,
            b_val: mx.array,
            b_sc: mx.array,
            b_own: mx.array,
            b_leg: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array]]:
            p_bf16 = mxu.tree_map(lambda x: x.astype(mx.bfloat16) if x.dtype == mx.float32 else x, params)
            mdl.update(p_bf16)
            x_in = b_obs.astype(mx.bfloat16)
            ap_in = b_ap.astype(mx.bfloat16)

            bsz, t_tot = x_in.shape[0], x_in.shape[1]
            all_z = mdl.encoder(x_in.reshape(bsz * t_tot, sz, sz, 3)).reshape(bsz, t_tot, sz, sz, latent_c)
            s = all_z[:, 0]
            p0, v0, sc0, own0, leg0 = mdl.heads(s)
            pol_loss = mx.mean(nn.losses.cross_entropy(p0.astype(mx.float32), b_act[:, 0]))
            val_loss = mx.mean((v0.astype(mx.float32) - b_val[:, 0]) ** 2)
            sc_loss = mx.mean((sc0.astype(mx.float32) - b_sc[:, 0]) ** 2)
            own_loss = mx.mean((own0.astype(mx.float32) - b_own[:, 0]) ** 2)
            leg_loss = _bce_with_logits(leg0.astype(mx.float32), b_leg[:, 0])
            dyn_loss = mx.array(0.0, dtype=mx.float32)

            for k in range(unroll_k):
                s = mdl.predictor(s, ap_in[:, k])
                dyn_loss = dyn_loss + mx.mean((s.astype(mx.float32) - all_z[:, k + 1].astype(mx.float32)) ** 2) / unroll_k
                pk, vk, sck, ownk, legk = mdl.heads(s)
                val_loss = val_loss + mx.mean((vk.astype(mx.float32) - b_val[:, k + 1]) ** 2) / unroll_k
                sc_loss = sc_loss + mx.mean((sck.astype(mx.float32) - b_sc[:, k + 1]) ** 2) / unroll_k
                own_loss = own_loss + mx.mean((ownk.astype(mx.float32) - b_own[:, k + 1]) ** 2) / unroll_k
                leg_loss = leg_loss + _bce_with_logits(legk.astype(mx.float32), b_leg[:, k + 1]) / unroll_k
                if k + 1 < unroll_k:
                    pol_loss = pol_loss + mx.mean(nn.losses.cross_entropy(pk.astype(mx.float32), b_act[:, k + 1])) / unroll_k

            var_l, cov_l = _vicreg_spatial(all_z.astype(mx.float32))
            total = (
                5.0 * dyn_loss
                + 1.0 * val_loss
                + 1.0 * sc_loss
                + 1.5 * own_loss
                + 0.5 * leg_loss
                + 0.8 * pol_loss
                + 0.5 * var_l
                + 0.05 * cov_l
            )
            return total, (dyn_loss, val_loss, own_loss, pol_loss)

        vg = mx.value_and_grad(loss_fn)

        def step_raw(params, b_obs, b_ap, b_act, b_val, b_sc, b_own, b_leg):
            (tot, aux), grads = vg(params, b_obs, b_ap, b_act, b_val, b_sc, b_own, b_leg)
            new_params = opt.apply_gradients(grads, params)
            return new_params, tot, aux[0], aux[1], aux[2], aux[3]

        step_fn = mx.compile(step_raw, inputs=[opt.state], outputs=[opt.state])
        params = mdl.trainable_parameters()
        rng = np.random.default_rng(7)
        self.train_history = []

        for step in range(1, steps + 1):
            idx = rng.integers(0, len(tr_b), size=batch_size)
            aug_obs, aug_ap, aug_act, _, aug_own, aug_leg = augment_dihedral_batch(
                tr_b[idx], tr_a[idx], tr_p[idx], tr_own[idx], tr_leg[idx], rng, board_size=sz
            )
            params, tot, dl, vl, ol, pl = step_fn(
                params,
                mx.array(aug_obs),
                mx.array(aug_ap),
                mx.array(aug_act),
                mx.array(tr_v[idx]),
                mx.array(tr_sc[idx]),
                mx.array(aug_own),
                mx.array(aug_leg),
            )
            if step == 1 or step % 300 == 0 or step == steps:
                mx.eval(params, opt.state, tot, dl, vl, ol, pl)
                self.train_history.append(
                    {
                        "step": step,
                        "total": round(float(tot.item()), 4),
                        "dyn": round(float(dl.item()), 4),
                        "val": round(float(vl.item()) * 0.5, 4),
                        "own": round(float(ol.item()) * 0.5, 4),
                        "pol": round(float(pl.item()), 4),
                    }
                )
            elif step % 8 == 0:
                mx.eval(params, opt.state)
            else:
                mx.async_eval(params, opt.state)

        mdl.update(params)
        mx.eval(mdl.parameters())
        self.train_ms = (time.perf_counter() - t0) * 1000
        self.param_count = int(sum(p.size for _, p in mxu.tree_flatten(self.model.parameters())))
        self.probe = fit_stone_probe(self.model, ev_b, ev_a, ev_raw)
        self._snapshot_gen0()

    def run_selfplay_generation(
        self,
        *,
        n_games: int = 128,
        batch_size_games: int = 128,
        n_sims: int = 56,
        fast_sims: int = 16,
        full_sims: int = 96,
        full_search_prob: float = 0.35,
        playout_cap_rand: bool = False,
        steps: int = 200,
        batch_size: int = 128,
        lr: float = 4.0e-4,
        max_buffer_gens: int = 6,
        eval_games: int = 16,
        league_frac: float = 0.25,
        promote_threshold: float = 0.55,
        rollback_threshold: float = 0.375,
        run_gen0_arena: bool = False,
    ) -> dict[str, Any]:
        """Run one gated, compiled AMP MuZero-style Latent Self-Play generation:
        - fp16 compiled GPU-topk inference + B=128 lockstep games
        - KataGo Playout Cap Randomization (75% fast 16-sim moves + 25% deep 128-sim policy moves)
        - 75% mirror self-play + 25% historical league opponents
        - Champion gating: promote >= 55%, automatic rollback < 37.5%
        """
        from gojepa.selfplay import augment_dihedral_batch, evaluate_match_batched, generate_selfplay_windows

        if self._gen0_model is None or self._champion_model is None:
            self._snapshot_gen0()

        sz = self.board_size
        latent_c = self.model.latent_c
        gen_num = self.generation + 1
        t0 = time.perf_counter()

        # 1. Batched Latent MCTS Self-Play (fp16 compiled + Playout Cap Randomization + 25% League)
        sp_b, sp_a, sp_p, sp_pm, sp_v, sp_sc, sp_own, sp_leg, _, sp_stats = generate_selfplay_windows(
            self.model,
            board_size=sz,
            n_games=n_games,
            batch_size=batch_size_games,
            n_sims=n_sims,
            fast_sims=fast_sims,
            full_sims=full_sims,
            full_search_prob=full_search_prob,
            playout_cap_rand=playout_cap_rand,
            unroll_k=self.unroll_k,
            league_models=self._league_models,
            league_frac=league_frac,
            seed=2000 + gen_num * 97,
        )

        # 2. Sliding replay buffer
        self._buf_b.append(sp_b)
        self._buf_a.append(sp_a)
        self._buf_p.append(sp_p)
        self._buf_pm.append(sp_pm)
        self._buf_v.append(sp_v)
        self._buf_sc.append(sp_sc)
        self._buf_own.append(sp_own)
        self._buf_leg.append(sp_leg)
        if len(self._buf_b) > max_buffer_gens:
            self._buf_b.pop(0)
            self._buf_a.pop(0)
            self._buf_p.pop(0)
            self._buf_pm.pop(0)
            self._buf_v.pop(0)
            self._buf_sc.pop(0)
            self._buf_own.pop(0)
            self._buf_leg.pop(0)

        buf_b = np.concatenate(self._buf_b, axis=0)
        buf_a = np.concatenate(self._buf_a, axis=0)
        buf_p = np.concatenate(self._buf_p, axis=0)
        buf_pm = np.concatenate(self._buf_pm, axis=0)
        buf_v = np.concatenate(self._buf_v, axis=0)
        buf_sc = np.concatenate(self._buf_sc, axis=0)
        buf_own = np.concatenate(self._buf_own, axis=0)
        buf_leg = np.concatenate(self._buf_leg, axis=0)

        # 3. Compiled AMP (fp32 master + bf16 compute) training on replay buffer with 8x dihedral symmetry
        t_train = time.perf_counter()
        unroll_k = self.unroll_k
        lr_sched = optim.cosine_decay(lr, max(steps, 1), end=lr * 0.15)
        opt = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)
        mdl = self.model

        def sp_loss_fn(
            params: Any,
            b_obs: mx.array,
            b_ap: mx.array,
            b_pol: mx.array,
            b_pm: mx.array,
            b_val: mx.array,
            b_sc: mx.array,
            b_own: mx.array,
            b_leg: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array]]:
            p_bf16 = mxu.tree_map(lambda x: x.astype(mx.bfloat16) if x.dtype == mx.float32 else x, params)
            mdl.update(p_bf16)
            x_in = b_obs.astype(mx.bfloat16)
            ap_in = b_ap.astype(mx.bfloat16)

            bsz, t_tot = x_in.shape[0], x_in.shape[1]
            all_z = mdl.encoder(x_in.reshape(bsz * t_tot, sz, sz, 3)).reshape(bsz, t_tot, sz, sz, latent_c)
            s = all_z[:, 0]
            p0, v0, sc0, own0, leg0 = mdl.heads(s)
            pol_loss = _soft_cross_entropy_masked(p0.astype(mx.float32), b_pol[:, 0], b_pm[:, 0])
            val_loss = mx.mean((v0.astype(mx.float32) - b_val[:, 0]) ** 2)
            sc_loss = mx.mean((sc0.astype(mx.float32) - b_sc[:, 0]) ** 2)
            own_loss = mx.mean((own0.astype(mx.float32) - b_own[:, 0]) ** 2)
            leg_loss = _bce_with_logits(leg0.astype(mx.float32), b_leg[:, 0])
            dyn_loss = mx.array(0.0, dtype=mx.float32)

            for k in range(unroll_k):
                s = mdl.predictor(s, ap_in[:, k])
                dyn_loss = dyn_loss + mx.mean((s.astype(mx.float32) - all_z[:, k + 1].astype(mx.float32)) ** 2) / unroll_k
                pk, vk, sck, ownk, legk = mdl.heads(s)
                val_loss = val_loss + mx.mean((vk.astype(mx.float32) - b_val[:, k + 1]) ** 2) / unroll_k
                sc_loss = sc_loss + mx.mean((sck.astype(mx.float32) - b_sc[:, k + 1]) ** 2) / unroll_k
                own_loss = own_loss + mx.mean((ownk.astype(mx.float32) - b_own[:, k + 1]) ** 2) / unroll_k
                leg_loss = leg_loss + _bce_with_logits(legk.astype(mx.float32), b_leg[:, k + 1]) / unroll_k
                pol_loss = pol_loss + _soft_cross_entropy_masked(pk.astype(mx.float32), b_pol[:, k + 1], b_pm[:, k + 1]) / unroll_k

            var_l, cov_l = _vicreg_spatial(all_z.astype(mx.float32))
            total = (
                5.0 * dyn_loss
                + 1.2 * val_loss
                + 1.2 * sc_loss
                + 1.5 * own_loss
                + 0.6 * leg_loss
                + 1.0 * pol_loss
                + 0.5 * var_l
                + 0.05 * cov_l
            )
            return total, (dyn_loss, val_loss, own_loss, pol_loss)

        vg = mx.value_and_grad(sp_loss_fn)

        def step_raw(params, b_obs, b_ap, b_pol, b_pm, b_val, b_sc, b_own, b_leg):
            (tot, aux), grads = vg(params, b_obs, b_ap, b_pol, b_pm, b_val, b_sc, b_own, b_leg)
            new_params = opt.apply_gradients(grads, params)
            return new_params, tot, aux[0], aux[1], aux[2], aux[3]

        step_fn = mx.compile(step_raw, inputs=[opt.state], outputs=[opt.state])
        params = mdl.trainable_parameters()
        rng = np.random.default_rng(700 + gen_num * 31)
        last_losses = (0.0, 0.0, 0.0, 0.0)

        for step in range(1, steps + 1):
            idx = rng.integers(0, len(buf_b), size=batch_size)
            aug_obs, aug_ap, _, aug_pol, aug_own, aug_leg = augment_dihedral_batch(
                buf_b[idx], buf_a[idx], buf_p[idx], buf_own[idx], buf_leg[idx], rng, board_size=sz
            )
            params, tot, dl, vl, ol, pl = step_fn(
                params,
                mx.array(aug_obs),
                mx.array(aug_ap),
                mx.array(aug_pol),
                mx.array(buf_pm[idx]),
                mx.array(buf_v[idx]),
                mx.array(buf_sc[idx]),
                mx.array(aug_own),
                mx.array(aug_leg),
            )
            # Pipeline CPU augmentation with Metal GPU execution; sync every 8 steps + final step
            if step == steps:
                mx.eval(params, opt.state, tot, dl, vl, ol, pl)
                last_losses = (float(dl.item()), float(vl.item()), float(ol.item()), float(pl.item()))
            elif step % 8 == 0:
                mx.eval(params, opt.state)
            else:
                mx.async_eval(params, opt.state)

        mdl.update(params)
        mx.eval(mdl.parameters())
        train_s = time.perf_counter() - t_train
        self.generation = gen_num
        self.n_windows = len(buf_b)

        # 4. Champion Gating Arena: challenger (self.model) vs frozen champion (self._champion_model)
        assert self._champion_model is not None
        champ_arena = evaluate_match_batched(
            self.model,
            self._champion_model,
            board_size=sz,
            n_games=eval_games,
            n_sims=n_sims,
            seed=900 + gen_num * 13,
        )
        wr_champ = float(champ_arena["win_rate"])
        prev_champ_gen = self.champion_gen

        if wr_champ >= promote_threshold:
            gate_status = "PROMOTED"
            self._copy_weights(self.model, self._champion_model)
            self.champion_gen = gen_num
            self._add_to_league(self._champion_model)
            save_w = True
        elif wr_champ < rollback_threshold:
            gate_status = "ROLLBACK"
            # Revert challenger back to proven champion so a bad spike never poisons future self-play
            self._copy_weights(self._champion_model, self.model)
            save_w = False
        else:
            gate_status = "HOLD"
            save_w = False

        # 5. Refit read-only 3x3 probe on the active model (champion if promoted/rolled back, else challenger)
        ev_b, ev_a, ev_raw = self._eval_data
        self.probe = fit_stone_probe(self._champion_model, ev_b, ev_a, ev_raw)

        # 6. Optional milestone arena: Champion vs Gen 0
        gen0_arena: dict[str, Any] | None = None
        if run_gen0_arena and self._gen0_model is not None:
            gen0_arena = evaluate_match_batched(
                self._champion_model,
                self._gen0_model,
                board_size=sz,
                n_games=eval_games,
                n_sims=n_sims,
                seed=1900 + gen_num * 17,
            )

        record = {
            "gen": gen_num,
            "gate_status": gate_status,
            "champion_gen": self.champion_gen,
            "prev_champion_gen": prev_champ_gen,
            "selfplay_games": sp_stats["n_games"],
            "league_games": sp_stats.get("league_games", 0),
            "selfplay_s": sp_stats["elapsed_s"],
            "games_per_s": sp_stats["games_per_s"],
            "black_win_rate": sp_stats["black_win_rate"],
            "avg_moves": sp_stats["avg_moves"],
            "buffer_windows": len(buf_b),
            "train_s": round(train_s, 2),
            "total_s": round(time.perf_counter() - t0, 2),
            "dyn_loss": round(last_losses[0], 4),
            "val_loss": round(last_losses[1] * 0.5, 4),
            "own_loss": round(last_losses[2] * 0.5, 4),
            "pol_loss": round(last_losses[3], 4),
            "probe_val_acc": self.probe.val_acc,
            "probe_imagined_acc": self.probe.imagined_acc,
            "vs_champ_wins": champ_arena["wins"],
            "vs_champ_games": champ_arena["games"],
            "vs_champ_win_rate": champ_arena["win_rate"],
            "vs_gen0_wins": gen0_arena["wins"] if gen0_arena else None,
            "vs_gen0_games": gen0_arena["games"] if gen0_arena else None,
            "vs_gen0_win_rate": gen0_arena["win_rate"] if gen0_arena else None,
        }
        self.selfplay_history.append(record)
        if self.checkpoint_path:
            self.save_checkpoint(self.checkpoint_path, save_weights=save_w)
        return record

    def save_checkpoint(self, path: str | Path, *, save_weights: bool = True) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Always persist the proven CHAMPION weights to the live checkpoint file (never a regressed challenger!)
        export_model = self._champion_model if self._champion_model is not None else self.model

        meta_path = p.with_suffix(".json")
        tmp_m = p.with_name(p.stem + ".tmp.json")
        meta = {
            "board_size": self.board_size,
            "latent_c": self.model.latent_c,
            "hidden_c": self.model.hidden_c,
            "generation": self.generation,
            "champion_gen": self.champion_gen,
            "train_ms": self.train_ms,
            "n_windows": self.n_windows,
            "train_history": self.train_history,
            "selfplay_history": self.selfplay_history,
        }
        tmp_m.write_text(json.dumps(meta, indent=2))

        if save_weights or not p.exists():
            tmp_w = p.with_name(p.stem + ".tmp.safetensors")
            weights = {k: v for k, v in mxu.tree_flatten(export_model.parameters())}
            mx.save_safetensors(str(tmp_w), weights)
            os.replace(tmp_w, p)
        os.replace(tmp_m, meta_path)
        self._ckpt_mtime = max(p.stat().st_mtime, meta_path.stat().st_mtime)

        if self._gen0_model is not None:
            g0_path = p.with_name(p.stem + "_gen0.safetensors")
            if not g0_path.exists():
                mx.save_safetensors(str(g0_path), {k: v for k, v in mxu.tree_flatten(self._gen0_model.parameters())})

        # Persist sliding replay buffer so resumed runs never overfit on a cold 1-gen buffer
        if self._buf_b:
            buf_path = p.with_name(p.stem + "_buffer.npz")
            tmp_buf = p.with_name(p.stem + "_buffer.tmp.npz")
            # Keep last 4 gens on disk (~40-60 MB) for fast save/load
            keep = min(len(self._buf_b), 4)
            np.savez(
                tmp_buf,
                b=np.concatenate(self._buf_b[-keep:], axis=0).astype(np.float16),
                a=np.concatenate(self._buf_a[-keep:], axis=0).astype(np.int16),
                p=np.concatenate(self._buf_p[-keep:], axis=0).astype(np.float16),
                pm=np.concatenate(self._buf_pm[-keep:], axis=0).astype(np.float16),
                v=np.concatenate(self._buf_v[-keep:], axis=0).astype(np.float16),
                sc=np.concatenate(self._buf_sc[-keep:], axis=0).astype(np.float16),
                own=np.concatenate(self._buf_own[-keep:], axis=0).astype(np.float16),
                leg=np.concatenate(self._buf_leg[-keep:], axis=0).astype(np.float16),
            )
            os.replace(tmp_buf, buf_path)

    def load_checkpoint(self, path: str | Path, *, load_buffer: bool = False) -> None:
        p = Path(path)
        loaded = mx.load(str(p))
        self.model.load_weights(list(loaded.items()))
        mx.eval(self.model.parameters())
        meta_path = p.with_suffix(".json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self.generation = int(meta.get("generation", 0))
            self.champion_gen = int(meta.get("champion_gen", self.generation))
            self.train_ms = float(meta.get("train_ms", 0.0))
            self.n_windows = int(meta.get("n_windows", 0))
            self.train_history = meta.get("train_history", [])
            self.selfplay_history = meta.get("selfplay_history", [])
        self._ckpt_mtime = max(p.stat().st_mtime, meta_path.stat().st_mtime if meta_path.exists() else 0.0)
        self._champion_model = self._clone_model(self.model)
        g0_path = p.with_name(p.stem + "_gen0.safetensors")
        if g0_path.exists():
            gen0 = GoJEPA(self.board_size)
            gen0.load_weights(list(mx.load(str(g0_path)).items()))
            mx.eval(gen0.parameters())
            self._gen0_model = gen0
        else:
            self._gen0_model = self._clone_model(self.model)
        self._league_models = [self._gen0_model]
        if self.champion_gen > 0:
            self._league_models.append(self._clone_model(self._champion_model))
        if load_buffer:
            buf_path = p.with_name(p.stem + "_buffer.npz")
            if buf_path.exists():
                d = np.load(buf_path)
                self._buf_b = [d["b"].astype(np.float32)]
                self._buf_a = [d["a"].astype(np.int32)]
                self._buf_p = [d["p"].astype(np.float32)]
                self._buf_pm = [d["pm"].astype(np.float32)]
                self._buf_v = [d["v"].astype(np.float32)]
                self._buf_sc = [d["sc"].astype(np.float32)]
                self._buf_own = [d["own"].astype(np.float32)]
                self._buf_leg = [d["leg"].astype(np.float32)]
        ev_b, ev_a, ev_raw = self._eval_data
        self.probe = fit_stone_probe(self.model, ev_b, ev_a, ev_raw)
