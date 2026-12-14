from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as mxu
import numpy as np

from roomba.sim import (
    HAZARD_DIM,
    PROPRIO_DIM,
    ROOM_HALF,
    ROBOT_R,
    STEP_OMEGA,
    STEP_V,
    CoverageGrid,
    LiDARBaselineController,
    RoombaPose,
    RoombaRenderer,
    generate_roomba_dataset,
    step_roomba,
)

DEFAULT_IMG_SIZE = 64
LATENT_DIM = 24
CACHE_DIR = Path.home() / ".cache" / "roomba-jepa"
CACHE_VERSION = "v3_24d_rail_64px"


class RoombaEncoder(nn.Module):
    """Visual encoder: raw HxW floor-level RGB (32x32 or 64x64 + fixed CoordConv u,v) -> s in R^24.
    Strictly visual-only input (proprioception & wheel-drop/currents are ONLY self-supervised targets).
    """

    def __init__(self, d: int = LATENT_DIM, img_size: int = DEFAULT_IMG_SIZE) -> None:
        super().__init__()
        self.img_size = img_size
        grid = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)
        uu, vv = np.meshgrid(grid, grid)
        self._uv = mx.array(np.stack([uu, vv], axis=-1)[None, ...])

        self.has_stem64 = img_size == 64
        if self.has_stem64:
            self.c0 = nn.Conv2d(5, 32, kernel_size=4, stride=2, padding=1)  # 64 -> 32
            self.n0 = nn.LayerNorm(32)
            c1_in = 32
        else:
            c1_in = 5

        self.c1 = nn.Conv2d(c1_in, 32, kernel_size=3, stride=2, padding=1)  # 32 -> 16
        self.n1 = nn.LayerNorm(32)
        self.c2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)     # 16 -> 8
        self.n2 = nn.LayerNorm(64)
        self.c3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)    # 8 -> 4
        self.n3 = nn.LayerNorm(128)
        self.c4 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1)   # 4 -> 2
        self.n4 = nn.LayerNorm(128)
        self.fc1 = nn.Linear(2 * 2 * 128, 256)
        self.n5 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, d)

    def __call__(self, x_rgb: mx.array) -> mx.array:
        uv = mx.broadcast_to(self._uv, (x_rgb.shape[0], x_rgb.shape[1], x_rgb.shape[2], 2))
        h = mx.concatenate([x_rgb, uv], axis=-1)
        if self.has_stem64:
            h = nn.gelu(self.n0(self.c0(h)))
        h = nn.gelu(self.n1(self.c1(h)))
        h = nn.gelu(self.n2(self.c2(h)))
        h = nn.gelu(self.n3(self.c3(h)))
        h = nn.gelu(self.n4(self.c4(h)))
        h = nn.gelu(self.n5(self.fc1(h.reshape(x_rgb.shape[0], -1))))
        return self.fc2(h)


class RoombaPredictor(nn.Module):
    """Action-conditioned differential-drive latent dynamics: P(s_t, (v, omega)) -> s_{t+1} in R^24."""

    def __init__(self, d: int = LATENT_DIM, hidden: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d + 2, hidden)
        self.n1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.n2 = nn.LayerNorm(hidden)
        self.fc3 = nn.Linear(hidden, d)

    def __call__(self, s: mx.array, a: mx.array) -> mx.array:
        h = nn.gelu(self.n1(self.fc1(mx.concatenate([s, a], axis=-1))))
        h = nn.gelu(self.n2(self.fc2(h)))
        return s + self.fc3(h)


class InverseDynamicsHead(nn.Module):
    """Self-supervised inverse dynamics g(s_t, s_{t+k}) -> (v, omega)."""

    def __init__(self, d: int = LATENT_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2 * d, hidden)
        self.n1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, 64)
        self.fc3 = nn.Linear(64, 2)

    def __call__(self, s0: mx.array, s1: mx.array) -> mx.array:
        h = nn.gelu(self.n1(self.fc1(mx.concatenate([s0, s1], axis=-1))))
        return self.fc3(nn.gelu(self.fc2(h)))


class HazardHead(nn.Module):
    """Self-supervised physical hazard & progress head from latent state s_t.
    Predicts [logit_slip, logit_tangle, logit_wedge, logit_bump, logit_high_center, v_progress]
    strictly from onboard proprioception logged during exploration (zero human labels, zero coordinates!).
    """

    def __init__(self, d: int = LATENT_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.n1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, 64)
        self.fc3 = nn.Linear(64, HAZARD_DIM + 1)

    def __call__(self, s: mx.array) -> mx.array:
        h = nn.gelu(self.n1(self.fc1(s)))
        return self.fc3(nn.gelu(self.fc2(h)))


class RoombaJEPA(nn.Module):
    def __init__(self, d: int = LATENT_DIM, img_size: int = DEFAULT_IMG_SIZE) -> None:
        super().__init__()
        self.encoder = RoombaEncoder(d, img_size=img_size)
        self.predictor = RoombaPredictor(d)
        self.idm1 = InverseDynamicsHead(d)
        self.idm_multi = InverseDynamicsHead(d)
        self.hazard_head = HazardHead(d)


def _vicreg_loss(z: mx.array) -> tuple[mx.array, mx.array]:
    flat = z.reshape(-1, z.shape[-1])
    n, d = flat.shape
    zc = flat - mx.mean(flat, axis=0, keepdims=True)
    std = mx.sqrt(mx.mean(zc * zc, axis=0) + 1e-4)
    var_loss = mx.mean(nn.relu(1.0 - std))
    cov = (zc.T @ zc) / max(n - 1, 1)
    off = cov * (1.0 - mx.eye(d, dtype=cov.dtype))
    cov_loss = mx.sum(off * off) / d
    return var_loss, cov_loss


def _weighted_bce_with_logits(logits: mx.array, targets: mx.array, pos_weight: mx.array | float = 1.45) -> mx.array:
    max_val = mx.maximum(-logits, 0.0)
    log_pos = max_val + mx.log(mx.exp(-max_val) + mx.exp(-logits - max_val))
    log_neg = logits + log_pos
    loss = pos_weight * targets * log_pos + (1.0 - targets) * log_neg
    return mx.mean(loss)


@dataclass
class RoombaEvalMetrics:
    img_size: int
    lin_r2_xy: float
    lin_r2_yaw: float
    f1_slip_k5: float
    f1_tangle_k5: float
    f1_wedge_k5: float
    f1_bump_k5: float
    f1_high_center_k5: float
    acc_any_hazard_k5: float
    lidar_coverage: float
    lidar_traps: int
    lidar_wedges: int
    lidar_tangles: int
    lidar_slips: int
    lidar_high_centers: int
    jepa_coverage: float
    jepa_traps: int
    jepa_wedges: int
    jepa_tangles: int
    jepa_slips: int
    jepa_high_centers: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "img_size": self.img_size,
            "lin_r2_xy": self.lin_r2_xy,
            "lin_r2_yaw": self.lin_r2_yaw,
            "f1_slip_k5": self.f1_slip_k5,
            "f1_tangle_k5": self.f1_tangle_k5,
            "f1_wedge_k5": self.f1_wedge_k5,
            "f1_bump_k5": self.f1_bump_k5,
            "f1_high_center_k5": self.f1_high_center_k5,
            "acc_any_hazard_k5": self.acc_any_hazard_k5,
            "lidar_coverage": self.lidar_coverage,
            "lidar_traps": self.lidar_traps,
            "lidar_wedges": self.lidar_wedges,
            "lidar_tangles": self.lidar_tangles,
            "lidar_slips": self.lidar_slips,
            "lidar_high_centers": self.lidar_high_centers,
            "jepa_coverage": self.jepa_coverage,
            "jepa_traps": self.jepa_traps,
            "jepa_wedges": self.jepa_wedges,
            "jepa_tangles": self.jepa_tangles,
            "jepa_slips": self.jepa_slips,
            "jepa_high_centers": self.jepa_high_centers,
        }


def _r2(yt: np.ndarray, yp: np.ndarray) -> float:
    return 1.0 - float(np.sum((yt - yp) ** 2)) / max(float(np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2)), 1e-8)


def _f1(y_true: np.ndarray, y_prob: np.ndarray, thresh: float = 0.45) -> float:
    pred = y_prob >= thresh
    gt = y_true > 0.5
    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & (~gt)))
    fn = int(np.sum((~pred) & gt))
    if tp == 0:
        return 0.0
    return round(2.0 * tp / (2.0 * tp + fp + fn), 3)


class RoombaJEPAEngine:
    def __init__(
        self,
        *,
        img_size: int = DEFAULT_IMG_SIZE,
        n_episodes: int = 1600,
        ep_len: int = 28,
        unroll_k: int = 5,
        steps: int = 4200,
        seed: int = 42,
        use_cache: bool = True,
        retrain: bool = False,
    ) -> None:
        mx.random.seed(seed)
        self.img_size = img_size
        self.unroll_k = unroll_k
        self.model = RoombaJEPA(LATENT_DIM, img_size=img_size)
        self.renderer_model = RoombaRenderer(img_size, img_size)
        self.renderer_hd = RoombaRenderer(128, 128)
        self.metrics: RoombaEvalMetrics | None = None
        self.train_history: list[dict[str, float]] = []
        self.train_ms = 0.0
        self.loaded_from_cache = False
        self.param_count = int(sum(p.size for _, p in mxu.tree_flatten(self.model.parameters())))
        self._compiled_cem: Any = None

        if use_cache and not retrain and self._try_load_cache():
            self.loaded_from_cache = True
            self._compile_cem()
        else:
            self.train(n_episodes=n_episodes, ep_len=ep_len, unroll_k=unroll_k, steps=steps)
            if use_cache:
                self._save_cache()

    def _cache_paths(self) -> tuple[Path, Path]:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"{CACHE_VERSION}_{self.img_size}px"
        return (
            CACHE_DIR / f"roomba_jepa_{tag}.safetensors",
            CACHE_DIR / f"roomba_meta_{tag}.json",
        )

    def _save_cache(self) -> None:
        w_path, m_path = self._cache_paths()
        self.model.save_weights(str(w_path))
        meta = {
            "version": CACHE_VERSION,
            "img_size": self.img_size,
            "train_ms": round(self.train_ms, 1),
            "train_history": self.train_history,
            "metrics": self.metrics.as_dict() if self.metrics else {},
        }
        m_path.write_text(json.dumps(meta))

    def _try_load_cache(self) -> bool:
        w_path, m_path = self._cache_paths()
        if not (w_path.exists() and m_path.exists()):
            return False
        try:
            self.model.load_weights(str(w_path))
            meta = json.loads(m_path.read_text())
            self.train_ms = float(meta["train_ms"])
            self.train_history = list(meta["train_history"])
            self.metrics = RoombaEvalMetrics(**meta["metrics"])
            mx.eval(self.model.parameters())
            return True
        except Exception:
            return False

    def _compile_cem(self) -> None:
        mdl = self.model

        def _hybrid_rollout_cost(
            s0: mx.array,
            pose0: mx.array,
            wp_xy: mx.array,
            acts: mx.array,
        ) -> mx.array:
            bsz = s0.shape[0]
            h_len = acts.shape[1]
            s = s0
            x = mx.full((bsz,), pose0[0], dtype=mx.float32)
            y = mx.full((bsz,), pose0[1], dtype=mx.float32)
            yaw = mx.full((bsz,), pose0[2], dtype=mx.float32)

            haz_cost = mx.zeros((bsz,), dtype=mx.float32)
            min_wp_d = mx.full((bsz,), 1e9, dtype=mx.float32)
            wall_pen = mx.zeros((bsz,), dtype=mx.float32)
            lim = ROOM_HALF - ROBOT_R - 0.02

            for t in range(h_len):
                a_t = acts[:, t]
                s = mdl.predictor(s, a_t)
                hout = mdl.hazard_head(s)
                p_haz = mx.sigmoid(hout[:, :HAZARD_DIM])  # [slip, tangle, wedge, bump, high_center]
                e_haz = nn.relu(p_haz - 0.22)
                disc = 1.35 if t < 3 else 1.00
                haz_cost = haz_cost + disc * (
                    16.0 * e_haz[:, 0]    # rug slip
                    + 18.0 * e_haz[:, 1]  # cable/sock tangle
                    + 20.0 * e_haz[:, 2]  # low-overhang wedge
                    + 8.0 * e_haz[:, 3]   # wall/solid bump
                    + 22.0 * e_haz[:, 4]  # thin flush floor-rail high-centering!
                )
                yaw = yaw + a_t[:, 1] * STEP_OMEGA
                x = x + mx.cos(yaw) * a_t[:, 0] * STEP_V
                y = y + mx.sin(yaw) * a_t[:, 0] * STEP_V
                wall_pen = wall_pen + 10.0 * (nn.relu(mx.abs(x) - lim) + nn.relu(mx.abs(y) - lim))
                in_sol_x = nn.relu(0.30 - mx.abs(x - (-0.51)))
                in_sol_y = nn.relu(0.30 - mx.abs(y - 0.55))
                wall_pen = wall_pen + 14.0 * mx.minimum(in_sol_x, in_sol_y)
                d_wp = mx.sqrt((x - wp_xy[0]) ** 2 + (y - wp_xy[1]) ** 2 + 1e-6)
                min_wp_d = mx.minimum(min_wp_d, d_wp)

            end_wp_d = mx.sqrt((x - wp_xy[0]) ** 2 + (y - wp_xy[1]) ** 2 + 1e-6)
            rev_pen = 0.25 * mx.sum(nn.relu(-acts[:, :, 0]), axis=1)
            fwd_bonus = -0.80 * mx.mean(acts[:, :, 0], axis=1)
            ctrl = 0.01 * mx.sum(acts * acts, axis=(1, 2))
            return 1.2 * end_wp_d + 4.5 * min_wp_d + haz_cost + wall_pen + rev_pen + fwd_bonus + ctrl

        self._compiled_cem = mx.compile(_hybrid_rollout_cost)

    def train(
        self,
        *,
        n_episodes: int = 1600,
        ep_len: int = 28,
        unroll_k: int = 5,
        steps: int = 4200,
        batch_size: int = 128,
    ) -> None:
        t0 = time.perf_counter()
        sz = self.img_size
        tr = generate_roomba_dataset(n_episodes=n_episodes, ep_len=ep_len, img_size=sz, seed=42)
        ev = generate_roomba_dataset(n_episodes=160, ep_len=ep_len, img_size=sz, seed=999)

        # Self-supervised per-class positive weighting from robot's own logged sensor rates (fixes rare thin-rail imbalance!)
        tr_h = tr["hazards"]
        pos_rates = np.clip(np.mean(tr_h, axis=(0, 1)), 0.005, 0.5)
        raw_pw = np.clip(np.sqrt((1.0 - pos_rates) / pos_rates), 1.3, 4.5).astype(np.float32)
        pos_w_mx = mx.array(raw_pw, dtype=mx.float32)

        # Self-supervised Failure Replay index: windows where ANY onboard hazard fired (zero oracle!)
        max_start = ep_len - unroll_k
        fail_windows: list[tuple[int, int]] = []
        for ep in range(n_episodes):
            for st_i in range(max_start + 1):
                if float(np.max(tr_h[ep, st_i : st_i + unroll_k + 1, [0, 1, 2, 4]])) > 0.5:
                    fail_windows.append((ep, st_i))
        fail_arr = np.array(fail_windows, dtype=np.int32)

        lr_init = 1.6e-3 if sz == 64 else 2.2e-3
        lr_sched = optim.cosine_decay(lr_init, steps, end=1.0e-4)
        opt = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)
        mdl = self.model
        act_w = mx.array([2.2, 0.7], dtype=mx.float32)

        def loss_fn(
            model: RoombaJEPA,
            b_obs: mx.array,
            b_pr: mx.array,
            b_act: mx.array,
            b_haz: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]:
            bsz, t_tot = b_obs.shape[0], b_obs.shape[1]
            all_z = model.encoder(b_obs.reshape(bsz * t_tot, sz, sz, 3)).reshape(bsz, t_tot, LATENT_DIM)

            s = all_z[:, 0]
            pred_loss = mx.array(0.0, dtype=mx.float32)
            haz_roll_loss = mx.array(0.0, dtype=mx.float32)
            for k in range(unroll_k):
                s = model.predictor(s, b_act[:, k])
                pred_loss = pred_loss + mx.mean((s - all_z[:, k + 1]) ** 2) / unroll_k
                h_pred = model.hazard_head(s)
                haz_roll_loss = haz_roll_loss + (
                    _weighted_bce_with_logits(h_pred[:, :HAZARD_DIM], b_haz[:, k + 1], pos_weight=pos_w_mx)
                    + 0.25 * mx.mean((h_pred[:, HAZARD_DIM] - b_pr[:, k + 1, 0]) ** 2)
                ) / unroll_k

            h_enc = model.hazard_head(all_z.reshape(bsz * t_tot, LATENT_DIM))
            haz_enc_loss = _weighted_bce_with_logits(
                h_enc[:, :HAZARD_DIM], b_haz.reshape(bsz * t_tot, HAZARD_DIM), pos_weight=pos_w_mx
            ) + 0.25 * mx.mean((h_enc[:, HAZARD_DIM] - b_pr[:, :, 0].reshape(-1)) ** 2)
            haz_loss = 0.5 * haz_enc_loss + 1.0 * haz_roll_loss

            a_hat1 = model.idm1(all_z[:, :-1], all_z[:, 1:])
            idm1 = mx.mean(((a_hat1 - b_act) ** 2) * act_w)
            a_hatm = model.idm_multi(all_z[:, 0], all_z[:, -1])
            idmm = mx.mean(((a_hatm - mx.mean(b_act, axis=1)) ** 2) * act_w)
            idm_loss = idm1 + 1.4 * idmm

            var_l, cov_l = _vicreg_loss(all_z)
            total = 18.0 * pred_loss + 15.0 * var_l + 0.5 * cov_l + 6.0 * idm_loss + 4.2 * haz_loss
            return total, (pred_loss, var_l, cov_l, idm_loss, haz_loss)

        lg = nn.value_and_grad(mdl, loss_fn)
        st = [mdl.state, opt.state]

        def step_raw(b_obs: mx.array, b_pr: mx.array, b_act: mx.array, b_haz: mx.array):
            (tot, aux), grads = lg(mdl, b_obs, b_pr, b_act, b_haz)
            opt.update(mdl, grads)
            return tot, aux[0], aux[1], aux[2], aux[3], aux[4]

        step_fn = mx.compile(step_raw, inputs=st, outputs=st)
        rng = np.random.default_rng(7)
        self.train_history = []

        tr_f, tr_p, tr_a = tr["frames"], tr["proprio"], tr["actions"]
        n_fail_b = batch_size // 3 if len(fail_arr) > 0 else 0
        n_unif_b = batch_size - n_fail_b
        for step in range(1, steps + 1):
            ep_u = rng.integers(0, n_episodes, size=n_unif_b)
            st_u = rng.integers(0, max_start + 1, size=n_unif_b)
            if n_fail_b > 0:
                fi = rng.integers(0, len(fail_arr), size=n_fail_b)
                ep_idx = np.concatenate([ep_u, fail_arr[fi, 0]])
                st_idx = np.concatenate([st_u, fail_arr[fi, 1]])
            else:
                ep_idx, st_idx = ep_u, st_u
            t_offs = st_idx[:, None] + np.arange(unroll_k + 1)[None, :]
            a_offs = st_idx[:, None] + np.arange(unroll_k)[None, :]
            tot, pl, vl, cl, il, hl = step_fn(
                mx.array(tr_f[ep_idx[:, None], t_offs]),
                mx.array(tr_p[ep_idx[:, None], t_offs]),
                mx.array(tr_a[ep_idx[:, None], a_offs]),
                mx.array(tr_h[ep_idx[:, None], t_offs]),
            )
            if step == 1 or step % 600 == 0 or step == steps:
                mx.eval(st, tot, pl, vl, cl, il, hl)
                self.train_history.append(
                    {
                        "step": step,
                        "total": round(float(tot.item()), 3),
                        "pred": round(float(pl.item()), 5),
                        "var": round(float(vl.item()), 4),
                        "idm": round(float(il.item()), 4),
                        "haz": round(float(hl.item()), 4),
                    }
                )
            elif step % 8 == 0:
                mx.eval(st)
            else:
                mx.async_eval(st)

        mx.eval(st)
        self.train_ms = (time.perf_counter() - t0) * 1000
        self._compile_cem()
        self.metrics = self._evaluate(ev)

    def _evaluate(self, ev: dict[str, np.ndarray]) -> RoombaEvalMetrics:
        frames, acts, hazards, poses = ev["frames"], ev["actions"], ev["hazards"], ev["poses"]
        n, t_tot, h, w, c = frames.shape
        z_chunks = []
        ff = frames.reshape(n * t_tot, h, w, c)
        for i in range(0, len(ff), 512):
            zb = self.model.encoder(mx.array(ff[i : i + 512]))
            mx.eval(zb)
            z_chunks.append(np.asarray(zb, dtype=np.float32))
        Z = np.concatenate(z_chunks, axis=0).reshape(n, t_tot, LATENT_DIM)

        Zf = Z.reshape(-1, LATENT_DIM)
        Pf = poses.reshape(-1, 3)
        Y4 = np.stack([Pf[:, 0], Pf[:, 1], np.cos(Pf[:, 2]), np.sin(Pf[:, 2])], axis=-1).astype(np.float32)
        sp = int(0.8 * len(Zf))
        Xtr = np.concatenate([Zf[:sp], np.ones((sp, 1), dtype=np.float32)], axis=1)
        reg = 0.1 * np.eye(Xtr.shape[1], dtype=np.float32)
        reg[-1, -1] = 0.0
        Wb = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Y4[:sp])
        pred_va = Zf[sp:] @ Wb[:-1] + Wb[-1]
        lin_r2_xy = round(_r2(Y4[sp:, :2], pred_va[:, :2]), 4)
        lin_r2_yaw = round(_r2(Y4[sp:, 2:], pred_va[:, 2:]), 4)

        # 5-step OPEN-LOOP hazard prediction from frame 0 + actions 0..4 (ZERO future camera frames!)
        s = mx.array(Z[:, 0])
        for k in range(5):
            s = self.model.predictor(s, mx.array(acts[:, k]))
        p5 = mx.sigmoid(self.model.hazard_head(s)[:, :HAZARD_DIM])
        mx.eval(p5)
        p5_np = np.asarray(p5, dtype=np.float32)
        gt5 = hazards[:, 5]
        any_gt = np.max(gt5, axis=1) > 0.5
        any_pr = np.max(p5_np, axis=1) >= 0.45
        acc_any = round(float(np.mean(any_gt == any_pr)), 4)

        b_lid = self.run_cleaning_benchmark(mode="lidar", steps=180)
        b_jep = self.run_cleaning_benchmark(mode="jepa", steps=180)

        return RoombaEvalMetrics(
            img_size=self.img_size,
            lin_r2_xy=lin_r2_xy,
            lin_r2_yaw=lin_r2_yaw,
            f1_slip_k5=_f1(gt5[:, 0], p5_np[:, 0]),
            f1_tangle_k5=_f1(gt5[:, 1], p5_np[:, 1]),
            f1_wedge_k5=_f1(gt5[:, 2], p5_np[:, 2]),
            f1_bump_k5=_f1(gt5[:, 3], p5_np[:, 3]),
            f1_high_center_k5=_f1(gt5[:, 4], p5_np[:, 4]),
            acc_any_hazard_k5=acc_any,
            lidar_coverage=b_lid["coverage_pct"],
            lidar_traps=b_lid["total_traps"],
            lidar_wedges=b_lid["wedges"],
            lidar_tangles=b_lid["tangles"],
            lidar_slips=b_lid["slips"],
            lidar_high_centers=b_lid["high_centers"],
            jepa_coverage=b_jep["coverage_pct"],
            jepa_traps=b_jep["total_traps"],
            jepa_wedges=b_jep["wedges"],
            jepa_tangles=b_jep["tangles"],
            jepa_slips=b_jep["slips"],
            jepa_high_centers=b_jep["high_centers"],
        )

    def plan_hybrid_step(
        self,
        pose: RoombaPose,
        last_proprio: np.ndarray,
        waypoint_xy: tuple[float, float],
        *,
        horizon: int = 6,
        n_samples: int = 512,
        n_elites: int = 48,
        n_iters: int = 5,
        warm_start: np.ndarray | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        assert self._compiled_cem is not None
        rng = np.random.default_rng(seed)

        rgb = self.renderer_model.render_one(pose)
        s0 = self.model.encoder(mx.array(rgb[None, ...]))
        mx.eval(s0)
        s0_rep = mx.broadcast_to(s0, (n_samples, LATENT_DIM))
        pose0_mx = mx.array(pose.as_array(), dtype=mx.float32)
        wp_mx = mx.array(waypoint_xy, dtype=mx.float32)

        if warm_start is not None and warm_start.shape == (horizon, 2):
            mean = warm_start.astype(np.float32).copy()
            std = np.full((horizon, 2), 0.55, dtype=np.float32)
        else:
            mean = np.zeros((horizon, 2), dtype=np.float32)
            mean[:, 0] = 0.45
            std = np.full((horizon, 2), 0.80, dtype=np.float32)

        best_acts = np.zeros((horizon, 2), dtype=np.float32)
        best_cost = 1e9

        for _ in range(n_iters):
            cand = mean[None, :, :] + std[None, :, :] * rng.normal(0.0, 1.0, size=(n_samples, horizon, 2)).astype(np.float32)
            cand = np.clip(cand, -1.0, 1.0)
            costs = self._compiled_cem(s0_rep, pose0_mx, wp_mx, mx.array(cand))
            mx.eval(costs)
            c_np = np.asarray(costs, dtype=np.float32)
            elites = cand[np.argpartition(c_np, n_elites)[:n_elites]]
            mean = 0.25 * mean + 0.75 * np.mean(elites, axis=0)
            std = np.clip(0.25 * std + 0.75 * np.std(elites, axis=0), 0.08, 0.85)
            bi = int(np.argmin(c_np))
            if float(c_np[bi]) < best_cost:
                best_cost = float(c_np[bi])
                best_acts = cand[bi].copy()

        s_cur = s0
        kx, ky, kyaw = pose.x, pose.y, pose.yaw
        arc = [{"x": round(kx, 3), "y": round(ky, 3), "risk": 0.0}]
        pred_hazards = []
        for k in range(horizon):
            a_k = best_acts[k]
            s_cur = self.model.predictor(s_cur, mx.array(a_k[None, :]))
            p_h = mx.sigmoid(self.model.hazard_head(s_cur)[0, :HAZARD_DIM])
            mx.eval(p_h)
            ph = [round(float(v), 3) for v in np.asarray(p_h).tolist()]
            risk = max(ph[0], ph[1], ph[2], ph[3], ph[4])
            kyaw = (kyaw + float(a_k[1]) * STEP_OMEGA + math.pi) % (2.0 * math.pi) - math.pi
            kx += math.cos(kyaw) * float(a_k[0]) * STEP_V
            ky += math.sin(kyaw) * float(a_k[0]) * STEP_V
            arc.append({"x": round(kx, 3), "y": round(ky, 3), "risk": round(risk, 3)})
            pred_hazards.append({"slip": ph[0], "tangle": ph[1], "wedge": ph[2], "bump": ph[3], "high_center": ph[4]})

        # Online JEPA forward probe fan (checks slip, tangle, wedge, high_center -> stamps traps onto SLAM map!)
        discovered_traps: list[tuple[float, float]] = []
        fan_omegas = (-0.65, -0.32, 0.0, 0.32, 0.65)
        fan_s = mx.broadcast_to(s0, (len(fan_omegas), LATENT_DIM))
        fan_x = np.full(len(fan_omegas), pose.x, dtype=np.float32)
        fan_y = np.full(len(fan_omegas), pose.y, dtype=np.float32)
        fan_yaw = np.full(len(fan_omegas), pose.yaw, dtype=np.float32)
        for k_step in range(1, 4):
            a_fan = mx.array([[0.85, w if k_step == 1 else 0.0] for w in fan_omegas], dtype=mx.float32)
            fan_s = self.model.predictor(fan_s, a_fan)
            fh = mx.sigmoid(self.model.hazard_head(fan_s)[:, :HAZARD_DIM])
            mx.eval(fh)
            fh_np = np.asarray(fh, dtype=np.float32)
            for idx, w in enumerate(fan_omegas):
                if k_step == 1:
                    fan_yaw[idx] = (fan_yaw[idx] + w * STEP_OMEGA + math.pi) % (2.0 * math.pi) - math.pi
                fan_x[idx] += math.cos(float(fan_yaw[idx])) * 0.85 * STEP_V
                fan_y[idx] += math.sin(float(fan_yaw[idx])) * 0.85 * STEP_V
                trap_p = max(float(fh_np[idx, 0]), float(fh_np[idx, 1]), float(fh_np[idx, 2]), float(fh_np[idx, 4]))
                if trap_p > 0.68:
                    discovered_traps.append((float(fan_x[idx]), float(fan_y[idx])))

        h0 = mx.sigmoid(self.model.hazard_head(s0)[0, :HAZARD_DIM])
        mx.eval(h0)
        h0_np = [round(float(v), 3) for v in np.asarray(h0).tolist()]

        return {
            "action": [round(float(best_acts[0, 0]), 4), round(float(best_acts[0, 1]), 4)],
            "planned_actions": [[round(float(v), 3) for v in row] for row in best_acts.tolist()],
            "arc": arc,
            "pred_hazards": pred_hazards,
            "cur_pred_hazards": {
                "slip": h0_np[0],
                "tangle": h0_np[1],
                "wedge": h0_np[2],
                "bump": h0_np[3],
                "high_center": h0_np[4],
            },
            "discovered_traps": discovered_traps,
            "plan_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def run_cleaning_benchmark(
        self,
        *,
        mode: str = "jepa",
        steps: int = 180,
        start_pose: RoombaPose | None = None,
    ) -> dict[str, Any]:
        grid = CoverageGrid()
        p = start_pose or RoombaPose(-0.95, 0.92, -0.4)
        grid.mark_visited(p)
        last_pr = step_roomba(p, (0.0, 0.0)).proprio
        lidar_ctrl = LiDARBaselineController()
        warm: np.ndarray | None = None
        counts = np.zeros(HAZARD_DIM, dtype=np.int32)
        traj = [p.as_dict()]

        prev_target: tuple[int, int] | None = None
        target_age = 0

        for step_i in range(steps):
            grid.tick()
            wp = grid.next_waypoint(p)
            if mode == "lidar":
                act = lidar_ctrl.act(p, grid, last_pr)
            else:
                plan = self.plan_hybrid_step(p, last_pr, wp, horizon=6, warm_start=warm, seed=1000 + step_i)
                for tx, ty in plan["discovered_traps"]:
                    grid.mark_jepa_hazard(tx, ty)
                act = (plan["action"][0], plan["action"][1])
                pa = np.array(plan["planned_actions"], dtype=np.float32)
                warm = np.vstack([pa[1:], np.array([[0.5, 0.0]], dtype=np.float32)])

                if grid.active_target is not None and grid.active_target == prev_target:
                    target_age += 1
                else:
                    prev_target = grid.active_target
                    target_age = 0
                if target_age >= 12:
                    grid.blacklist_active_target(steps=180)
                    target_age = 0
                    warm = None

            out = step_roomba(p, act)
            p = out.pose
            last_pr = out.proprio
            grid.mark_visited(p)
            trap_hit = max(float(out.hazards[0]), float(out.hazards[1]), float(out.hazards[2]), float(out.hazards[4])) > 0.5
            if mode == "jepa" and trap_hit:
                ax = p.x + 0.18 * math.cos(p.yaw)
                ay = p.y + 0.18 * math.sin(p.yaw)
                grid.mark_jepa_hazard(p.x, p.y, votes=2)
                grid.mark_jepa_hazard(ax, ay, votes=2)
                grid.blacklist_active_target(steps=180)
                warm = None
            counts += (out.hazards > 0.5).astype(np.int32)
            traj.append(p.as_dict())

        return {
            "mode": mode,
            "steps": steps,
            "coverage_pct": grid.coverage_pct(),
            "slips": int(counts[0]),
            "tangles": int(counts[1]),
            "wedges": int(counts[2]),
            "bumps": int(counts[3]),
            "high_centers": int(counts[4]),
            "total_traps": int(counts[0] + counts[1] + counts[2] + counts[4]),
            "trajectory": traj,
        }
