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

from flat.sim import (
    FLAT_HALF,
    HAZARD_DIM,
    PROPRIO_DIM,
    ROBOT_R,
    STEP_OMEGA,
    STEP_V,
    FlatCoverageMap,
    FlatLayout,
    FlatLiDARBaseline,
    FlatPose,
    FlatRenderer,
    generate_procedural_flat_dataset,
    sample_random_flat,
    step_flat_robot,
)

IMG_SIZE = 64
LATENT_H = 8
LATENT_W = 8
LATENT_C = 24
CACHE_DIR = Path.home() / ".cache" / "flat-jepa"
CACHE_VERSION = "v2_8x8x24_1m_recurrent"


class FlatSpatialEncoder(nn.Module):
    """Maps raw 64x64 floor-level RGB (+ fixed CoordConv u,v) -> spatial latent grid s_enc in R^{8x8x24}.
    Scaled encoder (~1.1M total JEPA params) with residual 8x8 refinement block for crisp thin rails,
    ajar door edges, floor clutter, and dynamic pets.
    """

    def __init__(self, c_lat: int = LATENT_C, img_size: int = IMG_SIZE) -> None:
        super().__init__()
        grid = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)
        uu, vv = np.meshgrid(grid, grid)
        self._uv = mx.array(np.stack([uu, vv], axis=-1)[None, ...])

        self.c1 = nn.Conv2d(5, 48, kernel_size=4, stride=2, padding=1)     # 64 -> 32
        self.n1 = nn.LayerNorm(48)
        self.c2 = nn.Conv2d(48, 96, kernel_size=4, stride=2, padding=1)    # 32 -> 16
        self.n2 = nn.LayerNorm(96)
        self.c3 = nn.Conv2d(96, 144, kernel_size=4, stride=2, padding=1)   # 16 -> 8
        self.n3 = nn.LayerNorm(144)
        self.c4 = nn.Conv2d(144, 144, kernel_size=3, stride=1, padding=1)  # 8 -> 8 residual
        self.n4 = nn.LayerNorm(144)
        self.c5 = nn.Conv2d(144, 96, kernel_size=3, stride=1, padding=1)   # 8 -> 8
        self.n5 = nn.LayerNorm(96)
        self.proj = nn.Conv2d(96, c_lat, kernel_size=1, stride=1, padding=0)

    def __call__(self, x_rgb: mx.array) -> mx.array:
        uv = mx.broadcast_to(self._uv, (x_rgb.shape[0], x_rgb.shape[1], x_rgb.shape[2], 2))
        h = mx.concatenate([x_rgb, uv], axis=-1)
        h = nn.gelu(self.n1(self.c1(h)))
        h = nn.gelu(self.n2(self.c2(h)))
        h = nn.gelu(self.n3(self.c3(h)))
        h = h + nn.gelu(self.n4(self.c4(h)))
        h = nn.gelu(self.n5(self.c5(h)))
        return self.proj(h)  # [B, 8, 8, 24]


class SpatialBeliefCell(nn.Module):
    """Recurrent latent belief state update: s_t = Fuse(P(s_{t-1}, a_{t-1}), Encoder(rgb_t)).
    Takes prediction residual (s_enc - s_pred) so moving-pet velocity & blind-spot obstacle memory
    are encoded directly inside the 8x8x24 spatial latent grid!
    """

    def __init__(self, c_lat: int = LATENT_C) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(c_lat * 3, 96, kernel_size=3, stride=1, padding=1)
        self.n1 = nn.LayerNorm(96)
        self.c2 = nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1)
        self.n2 = nn.LayerNorm(96)
        self.cg = nn.Conv2d(96, c_lat, kernel_size=3, stride=1, padding=1)
        self.cc = nn.Conv2d(96, c_lat, kernel_size=3, stride=1, padding=1)

    def __call__(self, s_pred: mx.array, s_enc: mx.array) -> mx.array:
        x = mx.concatenate([s_pred, s_enc, s_enc - s_pred], axis=-1)
        h = nn.gelu(self.n1(self.c1(x)))
        h = h + nn.gelu(self.n2(self.c2(h)))
        gate = mx.sigmoid(self.cg(h))
        corr = self.cc(h)
        return (1.0 - gate) * s_pred + gate * (s_enc + 0.25 * corr)


class FlatSpatialPredictor(nn.Module):
    """Action-conditioned spatial dynamics: P(s_t in R^{8x8x24}, a_t=(v, omega)) -> s_{t+1} in R^{8x8x24}."""

    def __init__(self, c_lat: int = LATENT_C, hidden: int = 112) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(c_lat + 2, hidden, kernel_size=3, stride=1, padding=1)
        self.n1 = nn.LayerNorm(hidden)
        self.c2 = nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1)
        self.n2 = nn.LayerNorm(hidden)
        self.c3 = nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1)
        self.n3 = nn.LayerNorm(hidden)
        self.c4 = nn.Conv2d(hidden, c_lat, kernel_size=3, stride=1, padding=1)

    def __call__(self, s: mx.array, a: mx.array) -> mx.array:
        bsz, h_g, w_g, _ = s.shape
        a_map = mx.broadcast_to(a[:, None, None, :], (bsz, h_g, w_g, 2))
        h = nn.gelu(self.n1(self.c1(mx.concatenate([s, a_map], axis=-1))))
        h = h + nn.gelu(self.n2(self.c2(h)))
        h = h + nn.gelu(self.n3(self.c3(h)))
        return s + self.c4(h)


class SpatialHazardHead(nn.Module):
    """Spatial + max-pool hazard head from s in R^{8x8x24} -> [6 hazard logits, v_progress]."""

    def __init__(self, c_lat: int = LATENT_C) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(c_lat, 64, kernel_size=3, stride=1, padding=1)
        self.n1 = nn.LayerNorm(64)
        self.fc1 = nn.Linear(128, 96)
        self.n2 = nn.LayerNorm(96)
        self.fc2 = nn.Linear(96, HAZARD_DIM + 1)

    def spatial_features(self, s: mx.array) -> mx.array:
        return nn.gelu(self.n1(self.c1(s)))  # [B, 8, 8, 64]

    def __call__(self, s: mx.array) -> mx.array:
        f = self.spatial_features(s)
        f_mean = mx.mean(f, axis=(1, 2))
        f_max = mx.max(f, axis=(1, 2))
        h = nn.gelu(self.n2(self.fc1(mx.concatenate([f_mean, f_max], axis=-1))))
        return self.fc2(h)


class SpatialIDMHead(nn.Module):
    """Self-supervised inverse dynamics g(s_t, s_{t+k}) -> (v, omega)."""

    def __init__(self, c_lat: int = LATENT_C) -> None:
        super().__init__()
        self.fc1 = nn.Linear(c_lat * 4, 128)
        self.n1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 2)

    def __call__(self, s0: mx.array, s1: mx.array) -> mx.array:
        p0 = mx.concatenate([mx.mean(s0, axis=(1, 2)), mx.max(s0, axis=(1, 2))], axis=-1)
        p1 = mx.concatenate([mx.mean(s1, axis=(1, 2)), mx.max(s1, axis=(1, 2))], axis=-1)
        h = nn.gelu(self.n1(self.fc1(mx.concatenate([p0, p1], axis=-1))))
        return self.fc2(h)


class FlatSpatialJEPA(nn.Module):
    def __init__(self, c_lat: int = LATENT_C) -> None:
        super().__init__()
        self.encoder = FlatSpatialEncoder(c_lat)
        self.belief = SpatialBeliefCell(c_lat)
        self.predictor = FlatSpatialPredictor(c_lat)
        self.hazard_head = SpatialHazardHead(c_lat)
        self.idm1 = SpatialIDMHead(c_lat)
        self.idm_multi = SpatialIDMHead(c_lat)


def _spatial_vicreg(z: mx.array) -> tuple[mx.array, mx.array]:
    """Channel-wise VICReg over spatial tokens [..., C] preventing collapse across all 16 latent channels."""
    flat = z.reshape(-1, z.shape[-1])
    n, d = flat.shape
    zc = flat - mx.mean(flat, axis=0, keepdims=True)
    std = mx.sqrt(mx.mean(zc * zc, axis=0) + 1e-4)
    var_loss = mx.mean(nn.relu(1.0 - std))
    cov = (zc.T @ zc) / max(n - 1, 1)
    off = cov * (1.0 - mx.eye(d, dtype=cov.dtype))
    cov_loss = mx.sum(off * off) / d
    return var_loss, cov_loss


def _weighted_bce_logits(logits: mx.array, targets: mx.array, pos_weight: mx.array) -> mx.array:
    max_val = mx.maximum(-logits, 0.0)
    log_pos = max_val + mx.log(mx.exp(-max_val) + mx.exp(-logits - max_val))
    log_neg = logits + log_pos
    return mx.mean(pos_weight * targets * log_pos + (1.0 - targets) * log_neg)


@dataclass
class FlatEvalMetrics:
    # Zero-shot open-loop (k=4 steps ahead, zero future camera frames!) on UNSEEN randomized 4-room flats!
    unseen_acc_any_k4: float
    unseen_f1_rug_k4: float
    unseen_f1_tangle_k4: float
    unseen_f1_wedge_k4: float
    unseen_f1_rail_k4: float
    unseen_f1_pet_k4: float
    # Zero-shot 250-step cleaning average across 3 UNSEEN procedural 4-room flats (seeds 9901..9903)
    lidar_cov: float
    lidar_traps: float
    lidar_wedges: float
    lidar_tangles: float
    lidar_slips: float
    lidar_rails: float
    lidar_pets: float
    jepa_cov: float
    jepa_traps: float
    jepa_wedges: float
    jepa_tangles: float
    jepa_slips: float
    jepa_rails: float
    jepa_pets: float

    def as_dict(self) -> dict[str, float]:
        return {
            "unseen_acc_any_k4": self.unseen_acc_any_k4,
            "unseen_f1_rug_k4": self.unseen_f1_rug_k4,
            "unseen_f1_tangle_k4": self.unseen_f1_tangle_k4,
            "unseen_f1_wedge_k4": self.unseen_f1_wedge_k4,
            "unseen_f1_rail_k4": self.unseen_f1_rail_k4,
            "unseen_f1_pet_k4": self.unseen_f1_pet_k4,
            "lidar_cov": self.lidar_cov,
            "lidar_traps": self.lidar_traps,
            "lidar_wedges": self.lidar_wedges,
            "lidar_tangles": self.lidar_tangles,
            "lidar_slips": self.lidar_slips,
            "lidar_rails": self.lidar_rails,
            "lidar_pets": self.lidar_pets,
            "jepa_cov": self.jepa_cov,
            "jepa_traps": self.jepa_traps,
            "jepa_wedges": self.jepa_wedges,
            "jepa_tangles": self.jepa_tangles,
            "jepa_slips": self.jepa_slips,
            "jepa_rails": self.jepa_rails,
            "jepa_pets": self.jepa_pets,
        }


def _f1(gt: np.ndarray, pr: np.ndarray, th: float = 0.45) -> float:
    p = pr >= th
    y = gt > 0.5
    tp = int(np.sum(p & y))
    if tp == 0:
        return 0.0
    return round(2.0 * tp / (2.0 * tp + int(np.sum(p & (~y))) + int(np.sum((~p) & y))), 3)


class FlatJEPAEngine:
    def __init__(
        self,
        *,
        n_episodes: int = 1800,
        ep_len: int = 24,
        burn_in: int = 2,
        unroll_k: int = 4,
        steps: int = 6500,
        seed: int = 42,
        use_cache: bool = True,
        retrain: bool = False,
    ) -> None:
        mx.random.seed(seed)
        self.burn_in = burn_in
        self.unroll_k = unroll_k
        self.model = FlatSpatialJEPA(LATENT_C)
        self.renderer_model = FlatRenderer(IMG_SIZE, IMG_SIZE)
        self.renderer_hd = FlatRenderer(128, 128)
        self.metrics: FlatEvalMetrics | None = None
        self.train_history: list[dict[str, float]] = []
        self.train_ms = 0.0
        self.loaded_from_cache = False
        self.param_count = int(sum(p.size for _, p in mxu.tree_flatten(self.model.parameters())))
        self._compiled_cem: Any = None

        if use_cache and not retrain and self._try_load_cache():
            self.loaded_from_cache = True
            self._compile_cem()
        else:
            self.train(n_episodes=n_episodes, ep_len=ep_len, burn_in=burn_in, unroll_k=unroll_k, steps=steps)
            if use_cache:
                self._save_cache()

    def _cache_paths(self) -> tuple[Path, Path]:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return (
            CACHE_DIR / f"flat_jepa_{CACHE_VERSION}.safetensors",
            CACHE_DIR / f"flat_meta_{CACHE_VERSION}.json",
        )

    def _save_cache(self) -> None:
        w_path, m_path = self._cache_paths()
        self.model.save_weights(str(w_path))
        meta = {
            "version": CACHE_VERSION,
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
            self.metrics = FlatEvalMetrics(**meta["metrics"])
            mx.eval(self.model.parameters())
            return True
        except Exception:
            return False

    def _compile_cem(self) -> None:
        mdl = self.model

        def _cem_cost(
            s0: mx.array,       # [N, 8, 8, 16] recurrent spatial belief state!
            pose0: mx.array,    # [3]
            wp_xy: mx.array,    # [2]
            acts: mx.array,     # [N, H, 2]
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
            lim = FLAT_HALF - ROBOT_R - 0.02

            for t in range(h_len):
                a_t = acts[:, t]
                s = mdl.predictor(s, a_t)
                hout = mdl.hazard_head(s)
                p_haz = mx.sigmoid(hout[:, :HAZARD_DIM])  # [rug, tangle, wedge, bump, rail_hc, pet]
                e_haz = nn.relu(p_haz - 0.24)
                disc = 1.35 if t < 3 else 0.95
                haz_cost = haz_cost + disc * (
                    14.0 * e_haz[:, 0]    # rug slip
                    + 18.0 * e_haz[:, 1]  # cable tangle
                    + 20.0 * e_haz[:, 2]  # sofa overhang wedge
                    + 12.0 * e_haz[:, 3]  # wall / closed-or-ajar door bump!
                    + 22.0 * e_haz[:, 4]  # thin flush sled-leg rail high-center!
                    + 24.0 * e_haz[:, 5]  # moving pet safety yield!
                )
                yaw = yaw + a_t[:, 1] * STEP_OMEGA
                x = x + mx.cos(yaw) * a_t[:, 0] * STEP_V
                y = y + mx.sin(yaw) * a_t[:, 0] * STEP_V
                wall_pen = wall_pen + 10.0 * (nn.relu(mx.abs(x) - lim) + nn.relu(mx.abs(y) - lim))
                d_wp = mx.sqrt((x - wp_xy[0]) ** 2 + (y - wp_xy[1]) ** 2 + 1e-6)
                min_wp_d = mx.minimum(min_wp_d, d_wp)

            end_wp_d = mx.sqrt((x - wp_xy[0]) ** 2 + (y - wp_xy[1]) ** 2 + 1e-6)
            # Strong reverse penalty + forward-camera alignment: never moonwalk backwards to hide traps from FOV!
            rev_pen = 3.5 * mx.sum(nn.relu(-acts[:, :, 0]), axis=1)
            fwd_bonus = -0.75 * mx.mean(acts[:, :, 0], axis=1)
            ctrl = 0.012 * mx.sum(acts * acts, axis=(1, 2))
            return 1.2 * end_wp_d + 4.4 * min_wp_d + haz_cost + wall_pen + rev_pen + fwd_bonus + ctrl

        self._compiled_cem = mx.compile(_cem_cost)

    def train(
        self,
        *,
        n_episodes: int = 1800,
        ep_len: int = 24,
        burn_in: int = 2,
        unroll_k: int = 4,
        steps: int = 6500,
        batch_size: int = 64,
    ) -> None:
        t0 = time.perf_counter()
        tr = generate_procedural_flat_dataset(n_episodes=n_episodes, ep_len=ep_len, img_size=IMG_SIZE, base_seed=10)
        ev = generate_procedural_flat_dataset(n_episodes=160, ep_len=ep_len, img_size=IMG_SIZE, base_seed=777)

        tr_h = tr["hazards"]
        pos_rates = np.clip(np.mean(tr_h, axis=(0, 1)), 0.005, 0.5)
        raw_pw = np.clip(np.sqrt((1.0 - pos_rates) / pos_rates), 1.4, 5.0).astype(np.float32)
        pos_w_mx = mx.array(raw_pw, dtype=mx.float32)

        win_len = burn_in + unroll_k
        max_start = ep_len - win_len
        fail_windows: list[tuple[int, int]] = []
        for ep in range(n_episodes):
            for st_i in range(max_start + 1):
                if float(np.max(tr_h[ep, st_i : st_i + win_len + 1, [0, 1, 2, 4, 5]])) > 0.5:
                    fail_windows.append((ep, st_i))
        fail_arr = np.array(fail_windows, dtype=np.int32)

        lr_sched = optim.cosine_decay(1.4e-3, steps, end=6.0e-5)
        opt = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)
        mdl = self.model
        act_w = mx.array([2.2, 0.8], dtype=mx.float32)

        def loss_fn(
            model: FlatSpatialJEPA,
            b_obs: mx.array,   # [B, win_len+1, 64, 64, 3]
            b_pr: mx.array,    # [B, win_len+1, 8]
            b_act: mx.array,   # [B, win_len, 2]
            b_haz: mx.array,   # [B, win_len+1, 6]
        ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]:
            bsz, t_tot = b_obs.shape[0], b_obs.shape[1]
            all_e = model.encoder(b_obs.reshape(bsz * t_tot, IMG_SIZE, IMG_SIZE, 3)).reshape(
                bsz, t_tot, LATENT_H, LATENT_W, LATENT_C
            )

            # 1. Recurrent belief burn-in over t = 0..burn_in (fuses temporal velocity + blind-spot memory!)
            b = all_e[:, 0]
            for bi in range(burn_in):
                b_pred = model.predictor(b, b_act[:, bi])
                b = model.belief(b_pred, all_e[:, bi + 1])

            # Train hazard head on recurrent belief state b_{burn_in}
            hb0 = model.hazard_head(b)
            haz_b0 = _weighted_bce_logits(hb0[:, :HAZARD_DIM], b_haz[:, burn_in], pos_w_mx) + 0.25 * mx.mean(
                (hb0[:, HAZARD_DIM] - b_pr[:, burn_in, 0]) ** 2
            )

            # 2. Multi-step OPEN-LOOP rollout from belief state b_{burn_in} -> k=1..unroll_k
            s = b
            pred_loss = mx.array(0.0, dtype=mx.float32)
            haz_roll = mx.array(0.0, dtype=mx.float32)
            for k in range(unroll_k):
                t_a = burn_in + k
                s = model.predictor(s, b_act[:, t_a])
                pred_loss = pred_loss + mx.mean((s - all_e[:, t_a + 1]) ** 2) / unroll_k
                hp = model.hazard_head(s)
                haz_roll = haz_roll + (
                    _weighted_bce_logits(hp[:, :HAZARD_DIM], b_haz[:, t_a + 1], pos_w_mx)
                    + 0.25 * mx.mean((hp[:, HAZARD_DIM] - b_pr[:, t_a + 1, 0]) ** 2)
                ) / unroll_k

            haz_loss = 0.5 * haz_b0 + 1.0 * haz_roll

            # 3. Self-supervised 1-step & multi-step inverse dynamics on spatial latents
            idm1 = mx.mean(((model.idm1(all_e[:, :-1].reshape(-1, LATENT_H, LATENT_W, LATENT_C), all_e[:, 1:].reshape(-1, LATENT_H, LATENT_W, LATENT_C)) - b_act.reshape(-1, 2)) ** 2) * act_w)
            idmm = mx.mean(((model.idm_multi(all_e[:, 0], all_e[:, -1]) - mx.mean(b_act, axis=1)) ** 2) * act_w)
            idm_loss = idm1 + 1.2 * idmm

            # 4. Spatial channel VICReg
            var_l, cov_l = _spatial_vicreg(all_e)
            total = 16.0 * pred_loss + 14.0 * var_l + 0.4 * cov_l + 5.0 * idm_loss + 5.5 * haz_loss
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
        n_fail_b = int(batch_size * 0.38) if len(fail_arr) > 0 else 0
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
            t_offs = st_idx[:, None] + np.arange(win_len + 1)[None, :]
            a_offs = st_idx[:, None] + np.arange(win_len)[None, :]

            tot, pl, vl, cl, il, hl = step_fn(
                mx.array(tr_f[ep_idx[:, None], t_offs]),
                mx.array(tr_p[ep_idx[:, None], t_offs]),
                mx.array(tr_a[ep_idx[:, None], a_offs]),
                mx.array(tr_h[ep_idx[:, None], t_offs]),
            )
            if step == 1 or step % 1000 == 0 or step == steps:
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
        self.metrics = self._evaluate_zero_shot(ev)

    def update_belief(self, prev_belief: mx.array | None, prev_act: tuple[float, float] | None, rgb64: np.ndarray) -> mx.array:
        """Online recurrent latent belief update: s_t = Fuse(P(s_{t-1}, a_{t-1}), Encoder(rgb_t))."""
        s_enc = self.model.encoder(mx.array(rgb64[None, ...]))  # [1, 8, 8, 16]
        if prev_belief is None or prev_act is None:
            mx.eval(s_enc)
            return s_enc
        s_pred = self.model.predictor(prev_belief, mx.array([[prev_act[0], prev_act[1]]], dtype=mx.float32))
        s_new = self.model.belief(s_pred, s_enc)
        mx.eval(s_new)
        return s_new

    def spatial_energy_grid(self, belief: mx.array) -> list[list[float]]:
        """8x8 spatial latent activation heatmap from HazardHead's spatial conv features (for UI visualization)."""
        f = self.model.hazard_head.spatial_features(belief)[0]  # [8, 8, 32]
        e = mx.sqrt(mx.mean(f * f, axis=-1))
        mx.eval(e)
        arr = np.asarray(e, dtype=np.float32)
        arr = arr / max(float(np.max(arr)), 1e-4)
        return np.round(arr, 3).tolist()

    def plan_hybrid_step(
        self,
        belief: mx.array,
        pose: FlatPose,
        waypoint_xy: tuple[float, float],
        *,
        horizon: int = 5,
        n_samples: int = 256,
        n_elites: int = 28,
        n_iters: int = 4,
        warm_start: np.ndarray | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Hybrid 32x32 Bayesian SLAM + Recurrent Spatial JEPA (8x8x16) Local MPC."""
        t0 = time.perf_counter()
        assert self._compiled_cem is not None
        rng = np.random.default_rng(seed)

        s0_rep = mx.broadcast_to(belief, (n_samples, LATENT_H, LATENT_W, LATENT_C))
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
            # Camera-first control: CEM plans forward drive & in-place pivots (v in [-0.10, 1.0]);
            # full reverse is reserved for the proprioceptive escape reflex so the robot always looks where it drives!
            cand[:, :, 0] = np.clip(cand[:, :, 0], -0.10, 1.0)
            cand[:, :, 1] = np.clip(cand[:, :, 1], -1.0, 1.0)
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

        # Roll out chosen trajectory + collect 5-step open-loop hazard lookahead
        s_cur = belief
        kx, ky, kyaw = pose.x, pose.y, pose.yaw
        arc = [{"x": round(kx, 3), "y": round(ky, 3), "risk": 0.0}]
        pred_hazards = []
        for k in range(horizon):
            a_k = best_acts[k]
            s_cur = self.model.predictor(s_cur, mx.array(a_k[None, :]))
            ph = mx.sigmoid(self.model.hazard_head(s_cur)[0, :HAZARD_DIM])
            mx.eval(ph)
            v = [round(float(z), 3) for z in np.asarray(ph).tolist()]
            risk = max(v[0], v[1], v[2], v[4], v[5])
            kyaw = (kyaw + float(a_k[1]) * STEP_OMEGA + math.pi) % (2.0 * math.pi) - math.pi
            kx += math.cos(kyaw) * float(a_k[0]) * STEP_V
            ky += math.sin(kyaw) * float(a_k[0]) * STEP_V
            arc.append({"x": round(kx, 3), "y": round(ky, 3), "risk": round(risk, 3)})
            pred_hazards.append({"slip": v[0], "tangle": v[1], "wedge": v[2], "bump": v[3], "high_center": v[4], "pet": v[5]})

        # Online 5-ray Bayesian costmap probe fan (updates static_log_odds & dynamic pet_log_odds separately!)
        static_obs: list[tuple[float, float, float]] = []
        dynamic_obs: list[tuple[float, float, float]] = []
        fan_omegas = (-0.65, -0.32, 0.0, 0.32, 0.65)
        fan_s = mx.broadcast_to(belief, (len(fan_omegas), LATENT_H, LATENT_W, LATENT_C))
        fx = np.full(len(fan_omegas), pose.x, dtype=np.float32)
        fy = np.full(len(fan_omegas), pose.y, dtype=np.float32)
        fyaw = np.full(len(fan_omegas), pose.yaw, dtype=np.float32)
        for ks in range(1, 4):
            af = mx.array([[0.85, w if ks == 1 else 0.0] for w in fan_omegas], dtype=mx.float32)
            fan_s = self.model.predictor(fan_s, af)
            fh = mx.sigmoid(self.model.hazard_head(fan_s)[:, :HAZARD_DIM])
            mx.eval(fh)
            fh_np = np.asarray(fh, dtype=np.float32)
            for idx, w in enumerate(fan_omegas):
                if ks == 1:
                    fyaw[idx] = (fyaw[idx] + w * STEP_OMEGA + math.pi) % (2.0 * math.pi) - math.pi
                fx[idx] += math.cos(float(fyaw[idx])) * 0.85 * STEP_V
                fy[idx] += math.sin(float(fyaw[idx])) * 0.85 * STEP_V
                p_st = max(float(fh_np[idx, 0]), float(fh_np[idx, 1]), float(fh_np[idx, 2]), float(fh_np[idx, 4]))
                p_pet = float(fh_np[idx, 5])
                if p_st > 0.62 or p_st < 0.14:
                    static_obs.append((float(fx[idx]), float(fy[idx]), p_st))
                if p_pet > 0.55:
                    dynamic_obs.append((float(fx[idx]), float(fy[idx]), p_pet))

        h0 = mx.sigmoid(self.model.hazard_head(belief)[0, :HAZARD_DIM])
        mx.eval(h0)
        h0_np = [round(float(z), 3) for z in np.asarray(h0).tolist()]

        return {
            "action": [round(float(best_acts[0, 0]), 4), round(float(best_acts[0, 1]), 4)],
            "planned_actions": [[round(float(z), 3) for z in row] for row in best_acts.tolist()],
            "arc": arc,
            "pred_hazards": pred_hazards,
            "cur_pred_hazards": {
                "slip": h0_np[0],
                "tangle": h0_np[1],
                "wedge": h0_np[2],
                "bump": h0_np[3],
                "high_center": h0_np[4],
                "pet": h0_np[5],
            },
            "static_obs": static_obs,
            "dynamic_obs": dynamic_obs,
            "spatial_energy": self.spatial_energy_grid(belief),
            "plan_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def run_unseen_flat_benchmark(self, flat_seed: int, *, mode: str = "jepa", steps: int = 250) -> dict[str, Any]:
        """Run a 250-step multi-room clean on an UNSEEN procedural 4-room flat!"""
        layout = sample_random_flat(flat_seed)
        cmap = FlatCoverageMap(layout)
        rng = np.random.default_rng(flat_seed + 77)
        p = FlatPose(-1.65, 1.65, -0.4)
        cmap.mark_visited(p)
        pr = step_flat_robot(layout, p, (0.0, 0.0), rng, advance_pets=False).proprio
        last_haz = np.zeros(HAZARD_DIM, dtype=np.float32)

        lidar_ctrl = FlatLiDARBaseline()
        belief: mx.array | None = None
        prev_act: tuple[float, float] | None = None
        warm: np.ndarray | None = None
        escape_steps = 0
        escape_dir = 1.0
        prev_tgt: tuple[int, int] | None = None
        best_d = 1e9
        no_prog = 0
        counts = np.zeros(HAZARD_DIM, dtype=np.int32)

        for i in range(steps):
            cmap.tick()
            wp = cmap.next_waypoint(p)
            if mode == "lidar":
                act = lidar_ctrl.act(layout, p, cmap, pr)
            else:
                rgb = self.renderer_model.render_one(layout, p)
                belief = self.update_belief(belief, prev_act, rgb)
                trap_now = max(float(last_haz[0]), float(last_haz[1]), float(last_haz[2]), float(last_haz[4]), float(last_haz[5])) > 0.5
                if trap_now:
                    if escape_steps == 0:
                        escape_dir = -escape_dir
                    escape_steps = 3
                    act = (-1.0, 0.0)
                    warm = None
                elif escape_steps > 0:
                    escape_steps -= 1
                    act = (-0.65, 0.0) if escape_steps == 2 else (0.15, 1.0 * escape_dir)
                    warm = None
                else:
                    plan = self.plan_hybrid_step(belief, p, wp, horizon=5, warm_start=warm, seed=3000 + i)
                    for sx, sy, sp in plan["static_obs"]:
                        cmap.update_static_hazard(sx, sy, sp, strength=0.45 if sp > 0.62 else 0.15)
                    for dx, dy, dp in plan["dynamic_obs"]:
                        cmap.update_dynamic_hazard(dx, dy, dp, strength=1.1)
                    act = (plan["action"][0], plan["action"][1])
                    pa = np.array(plan["planned_actions"], dtype=np.float32)
                    warm = np.vstack([pa[1:], np.array([[0.5, 0.0]], dtype=np.float32)])

                    tgt = cmap.active_target
                    if tgt is not None:
                        tx, ty = cmap.cell_center(tgt[0], tgt[1])
                        d_tgt = math.hypot(p.x - tx, p.y - ty)
                        if tgt != prev_tgt:
                            prev_tgt, best_d, no_prog = tgt, d_tgt, 0
                        elif d_tgt < best_d - 0.06:
                            best_d, no_prog = d_tgt, 0
                        else:
                            no_prog += 1
                        if no_prog >= 10:
                            cmap.blacklist_active_target(steps=10000)
                            prev_tgt, best_d, no_prog, warm = None, 1e9, 0, None

            out = step_flat_robot(layout, p, act, rng, advance_pets=True)
            p, pr, last_haz = out.pose, out.proprio, out.hazards
            prev_act = act
            cmap.mark_visited(p)
            if mode == "jepa":
                st_hit = max(float(last_haz[0]), float(last_haz[1]), float(last_haz[2]), float(last_haz[4])) > 0.5
                if st_hit:
                    ax, ay = p.x + 0.18 * math.cos(p.yaw), p.y + 0.18 * math.sin(p.yaw)
                    cmap.update_static_hazard(p.x, p.y, 0.96, strength=1.8)
                    cmap.update_static_hazard(ax, ay, 0.96, strength=1.8)
                    cmap.blacklist_active_target(steps=10000)
                    warm = None
                if float(last_haz[5]) > 0.5:
                    cmap.update_dynamic_hazard(p.x + 0.18 * math.cos(p.yaw), p.y + 0.18 * math.sin(p.yaw), 0.95, strength=2.0)
            counts += (last_haz > 0.5).astype(np.int32)

        return {
            "coverage_pct": cmap.coverage_pct(),
            "slips": int(counts[0]),
            "tangles": int(counts[1]),
            "wedges": int(counts[2]),
            "bumps": int(counts[3]),
            "rails": int(counts[4]),
            "pets": int(counts[5]),
            "total_traps": int(counts[0] + counts[1] + counts[2] + counts[4] + counts[5]),
        }

    def _evaluate_zero_shot(self, ev: dict[str, np.ndarray]) -> FlatEvalMetrics:
        # 1. Zero-shot 4-step OPEN-LOOP hazard F1 on 120 UNSEEN procedural flats!
        frames, acts, hazards = ev["frames"], ev["actions"], ev["hazards"]
        n, t_tot, h, w, c = frames.shape
        # Burn-in 0..2, roll open-loop k=1..4 -> evaluate at t=6!
        e_chunks = []
        ff = frames[:, : self.burn_in + 1].reshape(n * (self.burn_in + 1), h, w, c)
        for i in range(0, len(ff), 128):
            eb = self.model.encoder(mx.array(ff[i : i + 128]))
            mx.eval(eb)
            e_chunks.append(eb)
        E_burn = mx.concatenate(e_chunks, axis=0).reshape(n, self.burn_in + 1, LATENT_H, LATENT_W, LATENT_C)
        b = E_burn[:, 0]
        for bi in range(self.burn_in):
            b = self.model.belief(self.model.predictor(b, mx.array(acts[:, bi])), E_burn[:, bi + 1])
        s = b
        for k in range(self.unroll_k):
            s = self.model.predictor(s, mx.array(acts[:, self.burn_in + k]))
        p4 = mx.sigmoid(self.model.hazard_head(s)[:, :HAZARD_DIM])
        mx.eval(p4)
        p4_np = np.asarray(p4, dtype=np.float32)
        gt4 = hazards[:, self.burn_in + self.unroll_k]
        any_acc = round(float(np.mean((np.max(gt4, axis=1) > 0.5) == (np.max(p4_np, axis=1) >= 0.45))), 4)

        # 2. Average 250-step head-to-head benchmark across 3 UNSEEN 4-room flats (seeds 9901, 9902, 9903)
        unseen_seeds = (9901, 9902, 9903)
        bl_list = [self.run_unseen_flat_benchmark(sd, mode="lidar", steps=250) for sd in unseen_seeds]
        bj_list = [self.run_unseen_flat_benchmark(sd, mode="jepa", steps=250) for sd in unseen_seeds]

        def _avg(lst: list[dict[str, Any]], key: str) -> float:
            return round(float(np.mean([d[key] for d in lst])), 1)

        return FlatEvalMetrics(
            unseen_acc_any_k4=any_acc,
            unseen_f1_rug_k4=_f1(gt4[:, 0], p4_np[:, 0]),
            unseen_f1_tangle_k4=_f1(gt4[:, 1], p4_np[:, 1]),
            unseen_f1_wedge_k4=_f1(gt4[:, 2], p4_np[:, 2]),
            unseen_f1_rail_k4=_f1(gt4[:, 4], p4_np[:, 4]),
            unseen_f1_pet_k4=_f1(gt4[:, 5], p4_np[:, 5]),
            lidar_cov=_avg(bl_list, "coverage_pct"),
            lidar_traps=_avg(bl_list, "total_traps"),
            lidar_wedges=_avg(bl_list, "wedges"),
            lidar_tangles=_avg(bl_list, "tangles"),
            lidar_slips=_avg(bl_list, "slips"),
            lidar_rails=_avg(bl_list, "rails"),
            lidar_pets=_avg(bl_list, "pets"),
            jepa_cov=_avg(bj_list, "coverage_pct"),
            jepa_traps=_avg(bj_list, "total_traps"),
            jepa_wedges=_avg(bj_list, "wedges"),
            jepa_tangles=_avg(bj_list, "tangles"),
            jepa_slips=_avg(bj_list, "slips"),
            jepa_rails=_avg(bj_list, "rails"),
            jepa_pets=_avg(bj_list, "pets"),
        )
