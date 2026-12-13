from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as mxu
import numpy as np

from gojepa.go_rules import BOARD_SIZE, N_ACTIONS, N_CELLS, PASS_ACTION, generate_go_dataset

LATENT_C = 16  # Spatial latent state s in R^{5 x 5 x 16} (400 floats preserving exact 5x5 geometry)
HIDDEN_C = 48  # Internal conv width for encoder & dynamics predictor


def _build_action_lut() -> mx.array:
    """Color-conditioned action LUT: shape [2, N_ACTIONS, 1, 5, 5, 4].
    dim 0: 0 = BLACK (+1), 1 = WHITE (-1)
    channels: [black_move_loc, white_move_loc, black_pass, white_pass]
    """
    lut = np.zeros((2, N_ACTIONS, 1, BOARD_SIZE, BOARD_SIZE, 4), dtype=np.float32)
    for color_idx in (0, 1):
        for a in range(N_CELLS):
            lut[color_idx, a, 0, a // BOARD_SIZE, a % BOARD_SIZE, color_idx] = 1.0
        lut[color_idx, PASS_ACTION, 0, :, :, 2 + color_idx] = 1.0
    return mx.array(lut)


ACTION_LUT = _build_action_lut()


def _action_planes(actions: mx.array, is_black: mx.array) -> mx.array:
    """Convert [B] action IDs and [B] bool/int is_black flags into [B, 5, 5, 4] spatial action planes."""
    color_idx = mx.where(is_black > 0.5, 0, 1)
    return ACTION_LUT[color_idx, actions][:, 0]


class ResBlock2D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.c2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.n1 = nn.LayerNorm(channels)
        self.n2 = nn.LayerNorm(channels)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.gelu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return nn.gelu(x + h)


class GoEncoder(nn.Module):
    """Encodes [B, 5, 5, 3] Go board -> spatial latent state s in R^{5 x 5 x 16}."""

    def __init__(self, c: int = LATENT_C, h_dim: int = HIDDEN_C) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, h_dim, kernel_size=3, stride=1, padding=1)
        self.b1 = ResBlock2D(h_dim)
        self.b2 = ResBlock2D(h_dim)
        self.out_proj = nn.Conv2d(h_dim, c, kernel_size=1, stride=1, padding=0)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.gelu(self.stem(x))
        h = self.b1(h)
        h = self.b2(h)
        return self.out_proj(h)


class GoPredictor(nn.Module):
    """Spatial JEPA dynamics predictor: P(s_t, move_t) -> s_{t+1} in R^{5 x 5 x 16}.
    Learns Go stone placement, liberties, and multi-stone captures purely in latent space!
    """

    def __init__(self, c: int = LATENT_C, h_dim: int = HIDDEN_C) -> None:
        super().__init__()
        self.fuse = nn.Conv2d(c + 4, h_dim, kernel_size=3, stride=1, padding=1)
        self.b1 = ResBlock2D(h_dim)
        self.b2 = ResBlock2D(h_dim)
        self.b3 = ResBlock2D(h_dim)
        self.delta = nn.Conv2d(h_dim, c, kernel_size=1, stride=1, padding=0)

    def __call__(self, s: mx.array, action_planes: mx.array) -> mx.array:
        inp = mx.concatenate([s, action_planes], axis=-1)
        h = nn.gelu(self.fuse(inp))
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        return s + self.delta(h)


class GoValuePolicyHead(nn.Module):
    """Evaluator / Critic reading ONLY latent state s in R^{5 x 5 x 32} -> (policy_logits [26], value [-1..+1] for Black)."""

    def __init__(self, c: int = LATENT_C) -> None:
        super().__init__()
        # Spatial policy logits (25 cells) + global pass logit
        self.p_conv = nn.Conv2d(c, 8, kernel_size=1, stride=1, padding=0)
        self.p_cell = nn.Conv2d(8, 1, kernel_size=1, stride=1, padding=0)
        self.p_pass = nn.Linear(c, 1)

        # Spatial value head (preserves exact 5x5 geometry: [B, 5, 5, 4] -> 100 -> 64 -> 1)
        self.v_conv = nn.Conv2d(c, 4, kernel_size=1, stride=1, padding=0)
        self.v_fc1 = nn.Linear(N_CELLS * 4, 64)
        self.v_fc2 = nn.Linear(64, 1)

    def __call__(self, s: mx.array) -> tuple[mx.array, mx.array]:
        # s: [B, 5, 5, C]
        bsz = s.shape[0]
        ph = nn.gelu(self.p_conv(s))
        cell_logits = self.p_cell(ph).reshape(bsz, N_CELLS)  # [B, 25]
        mean_pool = mx.mean(s, axis=(1, 2))  # [B, C]
        pass_logit = self.p_pass(mean_pool)  # [B, 1]
        policy_logits = mx.concatenate([cell_logits, pass_logit], axis=-1)  # [B, 26]

        vf = nn.gelu(self.v_conv(s)).reshape(bsz, N_CELLS * 4)
        vh = nn.gelu(self.v_fc1(vf))
        val_black = mx.tanh(self.v_fc2(vh)).squeeze(-1)  # [B] in [-1, +1] (+1 = Black wins)
        return policy_logits, val_black


class GoJEPA(nn.Module):
    def __init__(self, c: int = LATENT_C) -> None:
        super().__init__()
        self.encoder = GoEncoder(c)
        self.predictor = GoPredictor(c)
        self.heads = GoValuePolicyHead(c)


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


def _extract_3x3_patches(s_np: np.ndarray) -> np.ndarray:
    """Extract zero-padded 3x3 spatial patches around every cell.
    Input:  [N, 5, 5, C] (or [5, 5, C])
    Output: [N * 25, 9 * C]
    """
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
    """Read-only 3x3 spatial linear probe mapping each cell's 3x3 latent neighborhood in R^{144} -> [Empty, Black, White].
    Fit AFTER JEPA is frozen (using only encoded s_0) to visualize what stones JEPA is representing in latent space.
    """
    W: np.ndarray  # [9 * LATENT_C, 3]
    b: np.ndarray  # [3]
    val_acc: float
    imagined_acc: float

    def decode_board(self, s_np: np.ndarray) -> list[int]:
        """Decode [5, 5, C] latent state -> list[25] of {0, 1, -1}."""
        feats = _extract_3x3_patches(s_np)  # [25, 9 * C]
        logits = feats @ self.W + self.b
        cls = np.argmax(logits, axis=-1)  # 0=Empty, 1=Black, 2=White
        mapping = (0, 1, -1)
        return [mapping[int(c)] for c in cls]


def fit_stone_probe(
    model: GoJEPA,
    eval_boards: np.ndarray,
    eval_actions: np.ndarray,
    eval_raw: np.ndarray,
) -> LinearStoneProbe:
    """Fit a 3x3 spatial linear probe on frozen encoder states & test on BOTH encoded boards AND 1-step imagined boards."""
    b0 = eval_boards[:, 0]  # [M, 5, 5, 3]
    r0 = eval_raw[:, 0]     # [M, 25]
    z0 = model.encoder(mx.array(b0))
    mx.eval(z0)
    Z0_np = np.array(z0.tolist(), dtype=np.float32)  # [M, 5, 5, C]
    Z = _extract_3x3_patches(Z0_np)                  # [M * 25, 9 * C]
    # Classes: 0=Empty(0), 1=Black(1), 2=White(-1)
    y_raw = r0.reshape(-1)
    Y_cls = np.where(y_raw == 0, 0, np.where(y_raw == 1, 1, 2))
    Y_oh = np.eye(3, dtype=np.float32)[Y_cls]

    split = int(0.8 * len(Z))
    X_tr = np.concatenate([Z[:split], np.ones((split, 1), dtype=np.float32)], axis=1)
    # Regularize proportionally to sample count (~24k rows) so W stays well-conditioned across s1..s4 latent drift
    reg = 50.0 * np.eye(X_tr.shape[1], dtype=np.float32)
    reg[-1, -1] = 0.0
    Wb = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_oh[:split])
    W, b = Wb[:-1], Wb[-1]

    val_pred = np.argmax(Z[split:] @ W + b, axis=-1)
    val_acc = float(np.mean(val_pred == Y_cls[split:]))

    # Now test on 1-step IMAGINED latent states s_1 = Predictor(s_0, a_0, color_0) (ZERO rules engine!)
    is_black0 = mx.array(eval_boards[:, 0, 0, 0, 2], dtype=mx.float32)
    ap0 = _action_planes(mx.array(eval_actions[:, 0]), is_black0)
    s1_hat = model.predictor(z0, ap0)
    mx.eval(s1_hat)
    Z1 = _extract_3x3_patches(np.array(s1_hat.tolist(), dtype=np.float32))
    y1_raw = eval_raw[:, 1].reshape(-1)
    Y1_cls = np.where(y1_raw == 0, 0, np.where(y1_raw == 1, 1, 2))
    im_pred = np.argmax(Z1 @ W + b, axis=-1)
    im_acc = float(np.mean(im_pred == Y1_cls))

    return LinearStoneProbe(W=W, b=b, val_acc=round(val_acc, 4), imagined_acc=round(im_acc, 4))


def _soft_cross_entropy(logits: mx.array, target_probs: mx.array) -> mx.array:
    """Soft cross-entropy H(target_probs, softmax(logits)) averaged over batch."""
    log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return -mx.mean(mx.sum(target_probs * log_p, axis=-1))


class GoJEPAEngine:
    def __init__(
        self,
        *,
        n_games: int = 1200,
        steps: int = 1500,
        unroll_k: int = 4,
        seed: int = 42,
        checkpoint_path: str | Path | None = None,
        selfplay_gens: int = 0,
        selfplay_games: int = 160,
        selfplay_sims: int = 64,
        selfplay_steps: int = 450,
    ) -> None:
        mx.random.seed(seed)
        self.unroll_k = unroll_k
        self.model = GoJEPA(LATENT_C)
        self.probe: LinearStoneProbe | None = None
        self.train_history: list[dict[str, float]] = []
        self.selfplay_history: list[dict[str, Any]] = []
        self.generation = 0
        self.train_ms = 0.0
        self.n_windows = 0
        self.param_count = int(sum(p.size for _, p in mxu.tree_flatten(self.model.parameters())))
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None

        # Held-out evaluation set for consistent probe fitting across all generations
        self._eval_data = generate_go_dataset(n_games=120, unroll_k=unroll_k, seed=999)
        self._gen0_model: GoJEPA | None = None

        # Sliding self-play replay buffer (stores up to max_buf_windows recent self-play windows)
        self._buf_b: list[np.ndarray] = []
        self._buf_a: list[np.ndarray] = []
        self._buf_p: list[np.ndarray] = []
        self._buf_v: list[np.ndarray] = []

        if self.checkpoint_path and self.checkpoint_path.exists():
            self.load_checkpoint(self.checkpoint_path)
        else:
            self.train(n_games=n_games, steps=steps, unroll_k=unroll_k)
            for _ in range(selfplay_gens):
                self.run_selfplay_generation(
                    n_games=selfplay_games,
                    n_sims=selfplay_sims,
                    steps=selfplay_steps,
                )
            if self.checkpoint_path:
                self.save_checkpoint(self.checkpoint_path)

    def _snapshot_gen0(self) -> None:
        gen0 = GoJEPA(LATENT_C)
        flat = [(k, mx.array(v)) for k, v in mxu.tree_flatten(self.model.parameters())]
        gen0.load_weights(flat)
        mx.eval(gen0.parameters())
        self._gen0_model = gen0

    def train(self, *, n_games: int = 1200, steps: int = 1500, unroll_k: int = 4, batch_size: int = 64) -> None:
        t0 = time.perf_counter()
        tr_b, tr_a, tr_v, _ = generate_go_dataset(n_games=n_games, unroll_k=unroll_k, seed=42)
        ev_b, ev_a, _, ev_raw = self._eval_data
        self.n_windows = len(tr_b)

        # Precompute color-conditioned action planes [M, K, 5, 5, 4] for fast Metal steps
        tr_ap = np.zeros((len(tr_a), unroll_k, BOARD_SIZE, BOARD_SIZE, 4), dtype=np.float32)
        for i in range(len(tr_a)):
            for k in range(unroll_k):
                a = int(tr_a[i, k])
                color_idx = 0 if tr_b[i, k, 0, 0, 2] > 0.5 else 1
                if a == PASS_ACTION:
                    tr_ap[i, k, :, :, 2 + color_idx] = 1.0
                else:
                    tr_ap[i, k, a // BOARD_SIZE, a % BOARD_SIZE, color_idx] = 1.0

        opt = optim.AdamW(learning_rate=2.5e-3, weight_decay=1e-4)

        def loss_fn(
            model: GoJEPA,
            b_obs: mx.array,
            b_ap: mx.array,
            b_act: mx.array,
            b_val: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array]]:
            bsz, t_tot = b_obs.shape[0], b_obs.shape[1]
            all_z = model.encoder(b_obs.reshape(bsz * t_tot, BOARD_SIZE, BOARD_SIZE, 3)).reshape(
                bsz, t_tot, BOARD_SIZE, BOARD_SIZE, LATENT_C
            )
            s = all_z[:, 0]
            p_logits0, v0 = model.heads(s)
            pol_loss = mx.mean(nn.losses.cross_entropy(p_logits0, b_act[:, 0]))
            val_loss = mx.mean((v0 - b_val[:, 0]) ** 2)
            dyn_loss = mx.array(0.0)

            for k in range(unroll_k):
                s = model.predictor(s, b_ap[:, k])
                dyn_loss = dyn_loss + mx.mean((s - all_z[:, k + 1]) ** 2) / unroll_k
                pk, vk = model.heads(s)
                val_loss = val_loss + mx.mean((vk - b_val[:, k + 1]) ** 2) / unroll_k
                if k + 1 < unroll_k:
                    pol_loss = pol_loss + mx.mean(nn.losses.cross_entropy(pk, b_act[:, k + 1])) / unroll_k

            var_l, cov_l = _vicreg_spatial(all_z)
            total = 5.0 * dyn_loss + 1.0 * val_loss + 0.8 * pol_loss + 0.6 * var_l + 0.05 * cov_l
            return total, (dyn_loss, val_loss, pol_loss)

        loss_and_grad = nn.value_and_grad(self.model, loss_fn)
        rng = np.random.default_rng(7)
        self.train_history = []

        for step in range(1, steps + 1):
            prog = (step - 1) / max(steps - 1, 1)
            opt.learning_rate = float(2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog))))
            idx = rng.integers(0, len(tr_b), size=batch_size)
            (tot, (dl, vl, pl)), grads = loss_and_grad(
                self.model,
                mx.array(tr_b[idx]),
                mx.array(tr_ap[idx]),
                mx.array(tr_a[idx]),
                mx.array(tr_v[idx]),
            )
            opt.update(self.model, grads)
            mx.eval(self.model.parameters(), opt.state, tot, dl, vl, pl)

            if step == 1 or step % 200 == 0 or step == steps:
                self.train_history.append(
                    {
                        "step": step,
                        "total": round(float(tot.item()), 4),
                        "dyn": round(float(dl.item()), 4),
                        "val": round(float(vl.item()), 4),
                        "pol": round(float(pl.item()), 4),
                    }
                )

        self.train_ms = (time.perf_counter() - t0) * 1000
        self.param_count = int(sum(p.size for _, p in mxu.tree_flatten(self.model.parameters())))
        self.probe = fit_stone_probe(self.model, ev_b, ev_a, ev_raw)
        self._snapshot_gen0()

    def run_selfplay_generation(
        self,
        *,
        n_games: int = 160,
        batch_size_games: int = 32,
        n_sims: int = 64,
        steps: int = 450,
        batch_size: int = 64,
        lr: float = 1.2e-3,
        max_buffer_gens: int = 3,
        eval_games: int = 20,
    ) -> dict[str, Any]:
        """Run one MuZero-style Latent Self-Play generation:
        1. Play `n_games` self-play games purely via batched Latent MCTS (zero rules inside search).
        2. Add trajectories (with full MCTS visit distributions pi_MCTS) to a sliding replay buffer.
        3. Train with 8x dihedral symmetry augmentation, soft-policy CE, value MSE, 4-step latent MSE, & VICReg.
        4. Refit frozen 3x3 probe & play head-to-head match vs Gen 0 to measure real Elo progress!
        """
        from gojepa.selfplay import augment_dihedral_batch, evaluate_match_batched, generate_selfplay_windows

        if self._gen0_model is None:
            self._snapshot_gen0()

        gen_num = self.generation + 1
        t0 = time.perf_counter()

        # 1. Batched Latent MCTS Self-Play
        sp_b, sp_a, sp_p, sp_v, _, sp_stats = generate_selfplay_windows(
            self.model,
            n_games=n_games,
            batch_size=batch_size_games,
            n_sims=n_sims,
            unroll_k=self.unroll_k,
            seed=1000 + gen_num * 97,
        )

        # 2. Sliding replay buffer (keeps last `max_buffer_gens` generations)
        self._buf_b.append(sp_b)
        self._buf_a.append(sp_a)
        self._buf_p.append(sp_p)
        self._buf_v.append(sp_v)
        if len(self._buf_b) > max_buffer_gens:
            self._buf_b.pop(0)
            self._buf_a.pop(0)
            self._buf_p.pop(0)
            self._buf_v.pop(0)

        buf_b = np.concatenate(self._buf_b, axis=0)
        buf_a = np.concatenate(self._buf_a, axis=0)
        buf_p = np.concatenate(self._buf_p, axis=0)
        buf_v = np.concatenate(self._buf_v, axis=0)

        # 3. Train on self-play replay buffer with 8x dihedral symmetry & soft MCTS policy targets
        t_train = time.perf_counter()
        unroll_k = self.unroll_k
        opt = optim.AdamW(learning_rate=lr, weight_decay=1e-4)

        def sp_loss_fn(
            model: GoJEPA,
            b_obs: mx.array,
            b_ap: mx.array,
            b_pol: mx.array,
            b_val: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array]]:
            bsz, t_tot = b_obs.shape[0], b_obs.shape[1]
            all_z = model.encoder(b_obs.reshape(bsz * t_tot, BOARD_SIZE, BOARD_SIZE, 3)).reshape(
                bsz, t_tot, BOARD_SIZE, BOARD_SIZE, LATENT_C
            )
            s = all_z[:, 0]
            p_logits0, v0 = model.heads(s)
            pol_loss = _soft_cross_entropy(p_logits0, b_pol[:, 0])
            val_loss = mx.mean((v0 - b_val[:, 0]) ** 2)
            dyn_loss = mx.array(0.0)

            for k in range(unroll_k):
                s = model.predictor(s, b_ap[:, k])
                dyn_loss = dyn_loss + mx.mean((s - all_z[:, k + 1]) ** 2) / unroll_k
                pk, vk = model.heads(s)
                val_loss = val_loss + mx.mean((vk - b_val[:, k + 1]) ** 2) / unroll_k
                pol_loss = pol_loss + _soft_cross_entropy(pk, b_pol[:, k + 1]) / unroll_k

            var_l, cov_l = _vicreg_spatial(all_z)
            total = 5.0 * dyn_loss + 1.5 * val_loss + 1.0 * pol_loss + 0.6 * var_l + 0.05 * cov_l
            return total, (dyn_loss, val_loss, pol_loss)

        loss_and_grad = nn.value_and_grad(self.model, sp_loss_fn)
        rng = np.random.default_rng(500 + gen_num * 31)
        last_losses = (0.0, 0.0, 0.0)

        for step in range(1, steps + 1):
            prog = (step - 1) / max(steps - 1, 1)
            opt.learning_rate = float(lr * (0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * prog))))
            idx = rng.integers(0, len(buf_b), size=batch_size)
            aug_obs, aug_ap, _, aug_pol = augment_dihedral_batch(
                buf_b[idx], buf_a[idx], buf_p[idx], rng
            )
            (tot, (dl, vl, pl)), grads = loss_and_grad(
                self.model,
                mx.array(aug_obs),
                mx.array(aug_ap),
                mx.array(aug_pol),
                mx.array(buf_v[idx]),
            )
            opt.update(self.model, grads)
            mx.eval(self.model.parameters(), opt.state, tot, dl, vl, pl)
            if step == steps:
                last_losses = (float(dl.item()), float(vl.item()), float(pl.item()))

        train_s = time.perf_counter() - t_train
        self.generation = gen_num
        self.n_windows = len(buf_b)

        # 4. Refit read-only 3x3 probe on held-out eval set
        ev_b, ev_a, _, ev_raw = self._eval_data
        self.probe = fit_stone_probe(self.model, ev_b, ev_a, ev_raw)

        # 5. Head-to-head match vs Gen 0 baseline!
        assert self._gen0_model is not None
        arena = evaluate_match_batched(
            self.model,
            self._gen0_model,
            n_games=eval_games,
            n_sims=n_sims,
            seed=900 + gen_num * 13,
        )

        record = {
            "gen": gen_num,
            "selfplay_games": sp_stats["n_games"],
            "selfplay_s": sp_stats["elapsed_s"],
            "games_per_s": sp_stats["games_per_s"],
            "black_win_rate": sp_stats["black_win_rate"],
            "avg_moves": sp_stats["avg_moves"],
            "buffer_windows": len(buf_b),
            "train_s": round(train_s, 2),
            "total_s": round(time.perf_counter() - t0, 2),
            "dyn_loss": round(last_losses[0], 4),
            "val_loss": round(last_losses[1], 4),
            "pol_loss": round(last_losses[2], 4),
            "probe_val_acc": self.probe.val_acc,
            "probe_imagined_acc": self.probe.imagined_acc,
            "vs_gen0_wins": arena["wins"],
            "vs_gen0_games": arena["games"],
            "vs_gen0_win_rate": arena["win_rate"],
        }
        self.selfplay_history.append(record)
        if self.checkpoint_path:
            self.save_checkpoint(self.checkpoint_path)
        return record

    def save_checkpoint(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        weights = {k: v for k, v in mxu.tree_flatten(self.model.parameters())}
        mx.save_safetensors(str(p), weights)
        meta_path = p.with_suffix(".json")
        meta = {
            "generation": self.generation,
            "train_ms": self.train_ms,
            "n_windows": self.n_windows,
            "train_history": self.train_history,
            "selfplay_history": self.selfplay_history,
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        if self._gen0_model is not None:
            g0_path = p.with_name(p.stem + "_gen0.safetensors")
            if not g0_path.exists():
                mx.save_safetensors(str(g0_path), {k: v for k, v in mxu.tree_flatten(self._gen0_model.parameters())})

    def load_checkpoint(self, path: str | Path) -> None:
        p = Path(path)
        loaded = mx.load(str(p))
        self.model.load_weights(list(loaded.items()))
        mx.eval(self.model.parameters())
        meta_path = p.with_suffix(".json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self.generation = int(meta.get("generation", 0))
            self.train_ms = float(meta.get("train_ms", 0.0))
            self.n_windows = int(meta.get("n_windows", 0))
            self.train_history = meta.get("train_history", [])
            self.selfplay_history = meta.get("selfplay_history", [])
        g0_path = p.with_name(p.stem + "_gen0.safetensors")
        if g0_path.exists():
            gen0 = GoJEPA(LATENT_C)
            gen0.load_weights(list(mx.load(str(g0_path)).items()))
            mx.eval(gen0.parameters())
            self._gen0_model = gen0
        else:
            self._snapshot_gen0()
        ev_b, ev_a, _, ev_raw = self._eval_data
        self.probe = fit_stone_probe(self.model, ev_b, ev_a, ev_raw)
