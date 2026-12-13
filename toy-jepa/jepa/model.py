from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from jepa.sim import BARRIER, BallState, is_valid_pos, render_frame, render_goal_obs, render_obs, sample_episodes, step_physics

LATENT_DIM = 8


class PixelEncoder(nn.Module):
    """Encodes a 2-frame raw pixel observation [B, 32, 32, 2] -> latent state s in R^8.
    Notice: NO coordinate inputs, NO pixel decoder!
    """

    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        # MLX Conv2d uses NHWC layout: [B, H, W, C]
        self.c1 = nn.Conv2d(2, 16, kernel_size=4, stride=2, padding=1)    # 32 -> 16
        self.c2 = nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1)   # 16 -> 8
        self.c3 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)   # 8 -> 4
        self.fc1 = nn.Linear(4 * 4 * 64, 128)
        self.fc2 = nn.Linear(128, latent_dim)

    def __call__(self, x: mx.array) -> mx.array:
        h = nn.gelu(self.c1(x))
        h = nn.gelu(self.c2(h))
        h = nn.gelu(self.c3(h))
        h = h.reshape(h.shape[0], -1)
        h = nn.gelu(self.fc1(h))
        return self.fc2(h)


class LatentPredictor(nn.Module):
    """Residual latent dynamics predictor: P(s_t, a_t) -> s_{t+1} in R^8."""

    def __init__(self, latent_dim: int = LATENT_DIM, action_dim: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(latent_dim + action_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, latent_dim)

    def __call__(self, s: mx.array, a: mx.array) -> mx.array:
        inp = mx.concatenate([s, a], axis=-1)
        h = nn.gelu(self.fc1(inp))
        h = nn.gelu(self.fc2(h))
        # Pure residual update in latent space!
        return s + self.fc3(h)


class ToyJEPA(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = PixelEncoder(latent_dim)
        self.predictor = LatentPredictor(latent_dim)

    def rollout(self, s0: mx.array, actions: mx.array) -> list[mx.array]:
        """Unroll predictor in pure latent space for H steps: actions [B, H, 2]."""
        s = s0
        preds: list[mx.array] = []
        for t in range(actions.shape[1]):
            s = self.predictor(s, actions[:, t, :])
            preds.append(s)
        return preds


def _vicreg_loss(z: mx.array) -> tuple[mx.array, mx.array]:
    """Variance + Covariance anti-collapse regularizer (VICReg / SIGReg-style) on [N, D] latents."""
    n, d = z.shape
    z_centered = z - mx.mean(z, axis=0, keepdims=True)
    std = mx.sqrt(mx.mean(z_centered * z_centered, axis=0) + 1e-4)
    # Hinge: keep every latent dimension's std >= 1.0 so nothing collapses to a constant!
    var_loss = mx.mean(nn.relu(1.0 - std))
    # Off-diagonal covariance penalty: encourage decorrelated / isotropic latent dimensions!
    cov = (z_centered.T @ z_centered) / max(n - 1, 1)
    off_diag = cov * (1.0 - mx.eye(d, dtype=cov.dtype))
    cov_loss = mx.sum(off_diag * off_diag) / d
    return var_loss, cov_loss


@dataclass
class LinearPhysicsProbe:
    """Read-only diagnostic linear map s in R^32 -> (x, y, vx, vy), fit AFTER JEPA is frozen."""
    W: np.ndarray  # [32, 4]
    b: np.ndarray  # [4]
    r2_pos: float
    r2_vel: float
    mae_pos: float

    def predict(self, s_np: np.ndarray) -> np.ndarray:
        return s_np @ self.W + self.b


def fit_linear_probe(encoder: PixelEncoder, obs: np.ndarray, states: np.ndarray) -> LinearPhysicsProbe:
    """Fit ridge regression from frozen JEPA latents -> ground-truth (x, y, vx, vy)."""
    flat_obs = obs.reshape(-1, 32, 32, 2)
    flat_st = states.reshape(-1, 4)

    # Encode in chunks
    latents_list = []
    for i in range(0, len(flat_obs), 256):
        z = encoder(mx.array(flat_obs[i : i + 256]))
        mx.eval(z)
        latents_list.append(np.array(z.tolist(), dtype=np.float32))
    Z = np.concatenate(latents_list, axis=0)  # [N, 32]

    # Split 80/20 train/val for honest R^2
    split = int(0.8 * len(Z))
    Z_tr, Y_tr = Z[:split], flat_st[:split]
    Z_va, Y_va = Z[split:], flat_st[split:]

    # Closed-form ridge regression with bias column
    X_tr = np.concatenate([Z_tr, np.ones((len(Z_tr), 1), dtype=np.float32)], axis=1)
    reg = 1e-2 * np.eye(X_tr.shape[1], dtype=np.float32)
    reg[-1, -1] = 0.0
    Wb = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)
    W, b = Wb[:-1], Wb[-1]

    pred = Z_va @ W + b

    def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-8)

    r2_pos = r2(Y_va[:, :2], pred[:, :2])
    r2_vel = r2(Y_va[:, 2:], pred[:, 2:])
    mae_pos = float(np.mean(np.abs(Y_va[:, :2] - pred[:, :2])))
    return LinearPhysicsProbe(W=W, b=b, r2_pos=round(r2_pos, 4), r2_vel=round(r2_vel, 4), mae_pos=round(mae_pos, 4))


class ToyJEPAEngine:
    """Trains ToyJEPA from raw pixels, fits read-only diagnostic probe, and runs live latent-space MPC planning."""

    def __init__(self, *, steps: int = 2000, n_episodes: int = 1800, unroll_k: int = 8) -> None:
        self.model = ToyJEPA(LATENT_DIM)
        self.target_encoder = PixelEncoder(LATENT_DIM)
        self.target_encoder.update(self.model.encoder.parameters())
        self.probe: LinearPhysicsProbe | None = None
        self.train_history: list[dict[str, float]] = []
        self.train_ms = 0.0
        self.manifold_pca: dict[str, Any] = {}
        self.train(steps=steps, n_episodes=n_episodes, unroll_k=unroll_k)

    def _ema_update(self, decay: float = 0.99) -> None:
        def blend(t_p: Any, s_p: Any) -> Any:
            if isinstance(t_p, dict):
                return {k: blend(t_p[k], s_p[k]) for k in t_p}
            if isinstance(t_p, list):
                return [blend(a, b) for a, b in zip(t_p, s_p)]
            return decay * t_p + (1.0 - decay) * s_p

        self.target_encoder.update(blend(self.target_encoder.parameters(), self.model.encoder.parameters()))

    def train(self, *, steps: int = 2000, n_episodes: int = 1800, unroll_k: int = 8, batch_size: int = 64) -> None:
        t0 = time.perf_counter()
        obs_np, act_np, st_np = sample_episodes(n_episodes, horizon=unroll_k, seed=42)
        eval_obs, eval_act, eval_st = sample_episodes(120, horizon=unroll_k, seed=999)

        opt = optim.AdamW(learning_rate=2.5e-3, weight_decay=1e-4)

        def loss_fn(model: ToyJEPA, batch_obs: mx.array, batch_act: mx.array) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array]]:
            # LeWorldModel / VICReg-JEPA: VICReg prevents collapse mathematically, so gradients flow cleanly
            # into BOTH s0 and future encoded targets, organizing the latent manifold for linear/smooth physics!
            b_sz, t_tot = batch_obs.shape[0], batch_obs.shape[1]
            all_z = model.encoder(batch_obs.reshape(b_sz * t_tot, 32, 32, 2)).reshape(b_sz, t_tot, LATENT_DIM)
            s0 = all_z[:, 0]
            targets = all_z[:, 1:]  # [B, K, D]

            preds = model.rollout(s0, batch_act)
            pred_stack = mx.stack(preds, axis=1)  # [B, K, D]
            pred_loss = mx.mean((pred_stack - targets) ** 2)

            z_flat = all_z.reshape(b_sz * t_tot, LATENT_DIM)
            var_loss, cov_loss = _vicreg_loss(z_flat)
            mean_loss = mx.mean(mx.mean(z_flat, axis=0) ** 2)
            total = 2.0 * pred_loss + 2.5 * var_loss + 0.25 * cov_loss + 0.1 * mean_loss
            return total, (pred_loss, var_loss, cov_loss)

        loss_and_grad = nn.value_and_grad(self.model, loss_fn)
        rng = np.random.default_rng(7)
        self.train_history = []

        for step in range(1, steps + 1):
            # Cosine LR decay for sharp late convergence
            prog = (step - 1) / max(steps - 1, 1)
            opt.learning_rate = float(2.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * prog))))
            idx = rng.integers(0, n_episodes, size=batch_size)
            b_obs = mx.array(obs_np[idx])
            b_act = mx.array(act_np[idx])

            (total, (p_loss, v_loss, c_loss)), grads = loss_and_grad(self.model, b_obs, b_act)
            opt.update(self.model, grads)
            mx.eval(self.model.parameters(), opt.state, total, p_loss, v_loss)

            if step == 1 or step % 100 == 0 or step == steps:
                self.train_history.append(
                    {
                        "step": step,
                        "total": round(float(total.item()), 4),
                        "pred": round(float(p_loss.item()), 4),
                        "var": round(float(v_loss.item()), 4),
                    }
                )

        self.target_encoder.update(self.model.encoder.parameters())
        self.train_ms = (time.perf_counter() - t0) * 1000
        self.probe = fit_linear_probe(self.model.encoder, eval_obs, eval_st)
        self._build_manifold_pca()

    def _build_manifold_pca(self) -> None:
        """Encode an 11x11 static grid of valid ball positions to visualize the learned latent manifold via PCA."""
        coords = np.linspace(0.11, 0.89, 11, dtype=np.float32)
        grid_obs = []
        grid_meta = []
        for r, y in enumerate(coords):
            for c, x in enumerate(coords):
                if is_valid_pos(float(x), float(y)):
                    grid_obs.append(render_goal_obs(float(x), float(y)))
                    grid_meta.append((r, c, float(x), float(y)))
        Z = self.model.encoder(mx.array(np.stack(grid_obs, axis=0)))
        mx.eval(Z)
        X = np.array(Z.tolist(), dtype=np.float32)
        Xc = X - X.mean(axis=0, keepdims=True)
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        vt = float(np.sum(S * S))
        proj = Xc @ Vt[:2].T
        self.manifold_pca = {
            "var_pct": round(100.0 * float(S[0] ** 2 + S[1] ** 2) / max(vt, 1e-8), 1),
            "points": [
                {
                    "r": grid_meta[i][0],
                    "c": grid_meta[i][1],
                    "x": round(grid_meta[i][2], 3),
                    "y": round(grid_meta[i][3], 3),
                    "pc1": round(float(proj[i, 0]), 3),
                    "pc2": round(float(proj[i, 1]), 3),
                }
                for i in range(len(grid_meta))
            ],
        }

    def rollout_comparison(
        self,
        prev_state: BallState,
        curr_state: BallState,
        actions: list[tuple[float, float]],
    ) -> dict[str, Any]:
        """Compare true 2D physics vs. open-loop JEPA latent rollout (decoded via frozen read-only probe)."""
        assert self.probe is not None
        s0 = self.model.encoder(mx.array(render_obs(prev_state, curr_state)[None, ...]))
        act_arr = mx.array(np.array(actions, dtype=np.float32)[None, ...])
        preds = self.model.rollout(s0, act_arr)
        pred_stack = mx.stack([s0[0]] + [p[0] for p in preds], axis=0)
        mx.eval(pred_stack)
        pred_xy = self.probe.predict(np.array(pred_stack.tolist(), dtype=np.float32))

        true_pts = [curr_state.as_array()]
        st = curr_state
        for a in actions:
            st = step_physics(st, a)
            true_pts.append(st.as_array())

        return {
            "true": [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4), "vx": round(float(p[2]), 4), "vy": round(float(p[3]), 4)} for p in true_pts],
            "jepa": [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4), "vx": round(float(p[2]), 4), "vy": round(float(p[3]), 4)} for p in pred_xy],
        }

    def plan_mpc(
        self,
        prev_state: BallState,
        curr_state: BallState,
        goal_xy: tuple[float, float],
        *,
        horizon: int = 16,
        n_segments: int = 4,
        n_samples: int = 512,
        n_iters: int = 5,
    ) -> dict[str, Any]:
        """Hierarchical waypoint CEM planning purely in latent space: finds curved detours around the barrier!"""
        assert self.probe is not None
        t0 = time.perf_counter()

        s0 = self.model.encoder(mx.array(render_obs(prev_state, curr_state)[None, ...]))  # [1, D]
        s_goal = self.model.encoder(mx.array(render_goal_obs(goal_xy[0], goal_xy[1])[None, ...]))  # [1, D]
        mx.eval(s0, s_goal)

        s0_b = mx.broadcast_to(s0, (n_samples, LATENT_DIM))
        sg_b = mx.broadcast_to(s_goal, (n_samples, LATENT_DIM))

        seg_len = max(1, horizon // n_segments)
        actual_h = seg_len * n_segments
        mean = np.zeros((n_segments, 2), dtype=np.float32)
        std = np.ones((n_segments, 2), dtype=np.float32) * 0.95
        rng = np.random.default_rng()

        best_actions = np.zeros((actual_h, 2), dtype=np.float32)
        best_energy = 1e9
        best_traj_latents = None
        sample_trajs: list[list[dict[str, float]]] = []

        for it in range(n_iters):
            seg_acts = np.clip(
                rng.normal(mean[None, :, :], std[None, :, :], size=(n_samples, n_segments, 2)),
                -1.0,
                1.0,
            ).astype(np.float32)
            # Keep 20% global exploration on early iters so CEM discovers non-convex detours around the wall!
            if it < n_iters - 1:
                n_exp = n_samples // 5
                seg_acts[:n_exp] = rng.uniform(-1.0, 1.0, size=(n_exp, n_segments, 2)).astype(np.float32)
            seg_acts[0] = 0.0
            seg_acts[1] = np.clip(mean, -1.0, 1.0)

            acts_np = np.repeat(seg_acts, seg_len, axis=1)  # [N, actual_h, 2]
            acts_mx = mx.array(acts_np)

            roll = self.model.rollout(s0_b, acts_mx)  # list of actual_h arrays [N, D]
            roll_stack = mx.stack(roll, axis=1)  # [N, H, D]
            step_dists = mx.sum((roll_stack - sg_b[:, None, :]) ** 2, axis=-1)  # [N, H]
            # Reward reaching goal at ANY step t <= H + staying near goal at terminal step
            e_min = mx.min(step_dists, axis=-1)
            e_final = step_dists[:, -1]
            e_effort = 0.02 * mx.sum(acts_mx * acts_mx, axis=(1, 2))
            energies = 0.7 * e_final + 0.5 * e_min + e_effort
            mx.eval(energies)

            e_np = np.array(energies.tolist(), dtype=np.float32)
            order = np.argsort(e_np)
            elites = seg_acts[order[:32]]
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), 0.12)

            if float(e_np[order[0]]) < best_energy:
                best_energy = float(e_np[order[0]])
                best_actions = acts_np[order[0]].copy()
            if it == n_iters - 1:
                pick_idxs = [int(order[0]), int(order[4]), int(order[12]), int(order[30]), int(order[80])]
                stacked = mx.concatenate([s0_b[:, None, :], roll_stack], axis=1)  # [N, H+1, D]
                mx.eval(stacked)
                st_np = np.array(stacked.tolist(), dtype=np.float32)
                for pi in pick_idxs:
                    xy = self.probe.predict(st_np[pi])
                    sample_trajs.append(
                        [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4)} for p in xy]
                    )
                best_traj_latents = st_np[int(order[0])]

        assert best_traj_latents is not None
        best_xy = self.probe.predict(best_traj_latents)
        return {
            "action": [round(float(best_actions[0, 0]), 3), round(float(best_actions[0, 1]), 3)],
            "actions": [[round(float(a[0]), 3), round(float(a[1]), 3)] for a in best_actions],
            "energy": round(best_energy, 3),
            "best_traj": [{"x": round(float(p[0]), 4), "y": round(float(p[1]), 4)} for p in best_xy],
            "candidate_trajs": sample_trajs[1:],
            "plan_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def energy_landscape(
        self,
        prev_state: BallState,
        curr_state: BallState,
        action: tuple[float, float] = (0.0, 0.0),
        grid_n: int = 16,
    ) -> dict[str, Any]:
        """Evaluate JEPA energy ||P(s_t, a) - E(candidate_next_pos)||^2 across a 16x16 spatial grid!"""
        s0 = self.model.encoder(mx.array(render_obs(prev_state, curr_state)[None, ...]))
        a = mx.array(np.array([action], dtype=np.float32))
        s_pred = self.model.predictor(s0, a)[0]  # [D]

        coords = np.linspace(0.09, 0.91, grid_n, dtype=np.float32)
        curr_f = render_frame(curr_state.x, curr_state.y)
        cand_obs = []
        for y in coords:
            for x in coords:
                cand_obs.append(np.stack([curr_f, render_frame(float(x), float(y))], axis=-1))
        s_cands = self.model.encoder(mx.array(np.stack(cand_obs, axis=0)))  # [G*G, D]
        energies = mx.sum((s_cands - s_pred[None, :]) ** 2, axis=-1).reshape(grid_n, grid_n)
        mx.eval(energies)

        # True next position for ground-truth crosshair overlay
        nxt = step_physics(curr_state, action)
        return {
            "grid_n": grid_n,
            "coords": [round(float(c), 3) for c in coords],
            "energies": [[round(float(v), 3) for v in row] for row in energies.tolist()],
            "true_next": {"x": round(nxt.x, 4), "y": round(nxt.y, 4)},
        }
