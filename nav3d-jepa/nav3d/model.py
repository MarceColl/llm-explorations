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

from nav3d.sim3d import Pose3D, Renderer3D, generate_goal_3d_dataset, random_valid_pose, step_pose

IMG_SIZE = 32
LATENT_DIM = 24  # Compact 24D latent state for 3D pose (x, y, z, cos yaw, sin yaw) + obstacle geometry
CACHE_DIR = Path.home() / ".cache" / "nav3d-jepa"
CACHE_VERSION = "v2_24d_sadl_intact"


# ---------------------------------------------------------------------------
# SADL Exact SPD Log-Determinant & Excitation F_exc(U) (arXiv:2611.21596)
# ---------------------------------------------------------------------------
@mx.custom_function
def _spd_logdet(A: mx.array) -> mx.array:
    L = mx.linalg.cholesky(A, stream=mx.cpu)
    return 2.0 * mx.sum(mx.log(mx.diag(L)))


@_spd_logdet.vjp
def _spd_logdet_vjp(primals, cotangent, outputs):
    A = primals[0] if isinstance(primals, (tuple, list)) else primals
    c = cotangent[0] if isinstance(cotangent, (tuple, list)) else cotangent
    L = mx.linalg.cholesky(A, stream=mx.cpu)
    invA = mx.linalg.cholesky_inv(L, stream=mx.cpu)
    return c * invA


def sadl_f_exc(u: mx.array, gamma: float = 9.0, eps: float = 1e-6) -> mx.array:
    """SADL Excitation F_exc(U) in [0, 1] (Eq. 3 of arXiv:2611.21596).
    Normalizes centered covariance Sigma_U by uncentered energy e_U so both low effective rank
    and shared batch-mean dominance are captured in a single scale-invariant score.
    """
    flat = u.reshape(-1, u.shape[-1])
    n, d = flat.shape
    mu = mx.mean(flat, axis=0, keepdims=True)
    uc = flat - mu
    cov = (uc.T @ uc) / n
    e_u = mx.maximum(mx.mean(flat * flat), eps)
    eye = mx.eye(d, dtype=mx.float32)
    mat = eye + (gamma / e_u) * cov
    logdet = _spd_logdet(mat)
    m_u = min(d, n - 1)
    denom = m_u * math.log(1.0 + gamma * d / m_u)
    return logdet / denom


def compute_sadl_geometry(H: np.ndarray, Z: np.ndarray) -> dict[str, float]:
    """Compute SADL representation diagnostics on encoder H and projector Z."""
    def _stats(arr: np.ndarray) -> dict[str, float]:
        flat = arr.reshape(-1, arr.shape[-1]).astype(np.float64)
        n, d = flat.shape
        zc = flat - flat.mean(axis=0, keepdims=True)
        cov = (zc.T @ zc) / n
        e_u = max(float(np.mean(flat * flat)), 1e-12)
        eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        tr_cov = float(np.sum(eigvals))
        f_u = tr_cov / (d * e_u)
        p = eigvals / max(tr_cov, 1e-12)
        p_pos = p[p > 1e-12]
        erank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
        gamma = 9.0
        m_u = min(d, n - 1)
        f_exc = float(np.sum(np.log(1.0 + (gamma / e_u) * eigvals)) / (m_u * math.log(1.0 + gamma * d / m_u)))
        sub = flat[:256]
        sub_n = sub / (np.linalg.norm(sub, axis=1, keepdims=True) + 1e-12)
        cos_mat = sub_n @ sub_n.T
        mean_cos = float((np.sum(cos_mat) - len(sub)) / max(len(sub) * (len(sub) - 1), 1))
        return {
            "f": round(f_u, 4),
            "erank": round(erank, 2),
            "f_exc": round(f_exc, 4),
            "mean_cos": round(mean_cos, 4),
        }

    hs = _stats(H)
    zs = _stats(Z)
    return {
        "f_H": hs["f"],
        "erank_H": hs["erank"],
        "F_exc_H": hs["f_exc"],
        "mean_cos_H": hs["mean_cos"],
        "f_Z": zs["f"],
        "erank_Z": zs["erank"],
        "F_exc_Z": zs["f_exc"],
        "mean_cos_Z": zs["mean_cos"],
    }


# ---------------------------------------------------------------------------
# Model Components: Encoder + BN Projector + Forward Predictor + INTACT Actor
# ---------------------------------------------------------------------------
class Nav3DEncoder(nn.Module):
    """Maps raw [B, 32, 32, 3] first-person RGB camera frame -> encoder feature h in R^24.
    Appends fixed sensor-plane pixel coordinates (u, v) in [-1, 1] (CoordConv) so perspective horizon
    row and azimuth column are directly readable from pixels (zero 3D world coordinates).
    """

    def __init__(self, d: int = LATENT_DIM, img_size: int = IMG_SIZE) -> None:
        super().__init__()
        grid = np.linspace(-1.0, 1.0, img_size, dtype=np.float32)
        uu, vv = np.meshgrid(grid, grid)
        self._uv = mx.array(np.stack([uu, vv], axis=-1)[None, ...])  # [1, H, W, 2]

        self.c1 = nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1)     # 32 -> 16
        self.n1 = nn.LayerNorm(32)
        self.c2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)    # 16 -> 8
        self.n2 = nn.LayerNorm(64)
        self.c3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)   # 8 -> 4
        self.n3 = nn.LayerNorm(128)
        self.c4 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1)  # 4 -> 2
        self.n4 = nn.LayerNorm(128)
        self.fc1 = nn.Linear(2 * 2 * 128, 256)
        self.n5 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, d)

    def __call__(self, x: mx.array) -> mx.array:
        uv = mx.broadcast_to(self._uv, (x.shape[0], x.shape[1], x.shape[2], 2))
        h = mx.concatenate([x, uv], axis=-1)
        h = nn.gelu(self.n1(self.c1(h)))
        h = nn.gelu(self.n2(self.c2(h)))
        h = nn.gelu(self.n3(self.c3(h)))
        h = nn.gelu(self.n4(self.c4(h)))
        h = h.reshape(x.shape[0], -1)
        h = nn.gelu(self.n5(self.fc1(h)))
        return self.fc2(h)


class BNProjector(nn.Module):
    """2-layer BatchNorm MLP projector (H -> Z), supervised on H via SADL one-sided supply gate."""

    def __init__(self, d: int = LATENT_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.bn1 = nn.BatchNorm(hidden)
        self.fc2 = nn.Linear(hidden, d)
        self.bn2 = nn.BatchNorm(d)

    def __call__(self, h: mx.array) -> mx.array:
        shape = h.shape
        x = h.reshape(-1, shape[-1])
        x = nn.gelu(self.bn1(self.fc1(x)))
        x = self.bn2(self.fc2(x))
        return x.reshape(shape)


class Nav3DPredictor(nn.Module):
    """Action-conditioned 3D egocentric latent dynamics: P(z_t, a_t in R^3) -> z_{t+1} in R^24."""

    def __init__(self, d: int = LATENT_DIM, hidden: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d + 3, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, d)
        self.n1 = nn.LayerNorm(hidden)
        self.n2 = nn.LayerNorm(hidden)

    def __call__(self, s: mx.array, a: mx.array) -> mx.array:
        h = nn.gelu(self.n1(self.fc1(mx.concatenate([s, a], axis=-1))))
        h = nn.gelu(self.n2(self.fc2(h)))
        return s + self.fc3(h)


class INTACTActionOperator(nn.Module):
    """INTACT shared 4-slot diagonal-Gaussian action operator (Eq. 4 of arXiv:2607.26056):
      x_s(m) = [z_s; m; z_s * m; a_prev] -> (mu, log_std)
    Trained simultaneously on attached local intent (z_{t+1} - z_t) and detached goal intent (sg(z_g) - z_t).
    """

    def __init__(self, d: int = LATENT_DIM, hidden: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3 * d + 3, hidden)
        self.n1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.n2 = nn.LayerNorm(hidden)
        self.fc3 = nn.Linear(hidden, 6)  # 3 mean + 3 log_std

    def __call__(self, z: mx.array, m: mx.array, a_prev: mx.array) -> tuple[mx.array, mx.array]:
        x = mx.concatenate([z, m, z * m, a_prev], axis=-1)
        h = nn.gelu(self.n1(self.fc1(x)))
        h = nn.gelu(self.n2(self.fc2(h)))
        out = self.fc3(h)
        mu = mx.tanh(out[..., :3]) * 1.05
        log_std = mx.clip(out[..., 3:], -2.5, 1.5)
        return mu, log_std


def _gaussian_nll(target: mx.array, mu: mx.array, log_std: mx.array) -> mx.array:
    inv_var = mx.exp(-2.0 * log_std)
    return 0.5 * mx.mean(((target - mu) ** 2) * inv_var + 2.0 * log_std)


class Nav3DJEPA(nn.Module):
    def __init__(self, d: int = LATENT_DIM) -> None:
        super().__init__()
        self.encoder = Nav3DEncoder(d)
        self.projector = BNProjector(d, hidden=128)
        self.predictor = Nav3DPredictor(d)
        self.actor = INTACTActionOperator(d, hidden=256)

    def encode_z(self, obs: mx.array) -> tuple[mx.array, mx.array]:
        """Return (encoder output H, projected latent Z)."""
        h = self.encoder(obs)
        return h, self.projector(h)


class FrozenMLPPoseProbe(nn.Module):
    """Read-only 2-layer MLP probe fit AFTER JEPA is completely frozen (zero gradient into JEPA).
    Decodes curved SE(2) x R egocentric latent geometry into world (x, y, z, cos_yaw, sin_yaw)
    for accurate minimap visualization of imagined latent rollouts.
    """

    def __init__(self, d: int = LATENT_DIM, hidden: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 5)

    def __call__(self, s: mx.array) -> mx.array:
        h = nn.gelu(self.fc1(s))
        h = nn.gelu(self.fc2(h))
        return self.fc3(h)


def _vicreg_loss(z: mx.array) -> tuple[mx.array, mx.array]:
    """Variance + covariance anti-collapse loss over [N, D] latent vectors."""
    flat = z.reshape(-1, z.shape[-1])
    n, d = flat.shape
    zc = flat - mx.mean(flat, axis=0, keepdims=True)
    std = mx.sqrt(mx.mean(zc * zc, axis=0) + 1e-4)
    var_loss = mx.mean(nn.relu(1.0 - std))
    cov = (zc.T @ zc) / max(n - 1, 1)
    off = cov * (1.0 - mx.eye(d, dtype=cov.dtype))
    cov_loss = mx.sum(off * off) / d
    return var_loss, cov_loss


@dataclass
class Pose3DProbeMetrics:
    """Both linear AND nonlinear read-only probe accuracy, fit strictly AFTER JEPA is frozen."""

    lin_r2_xyz: float
    lin_r2_x: float
    lin_r2_y: float
    lin_r2_z: float
    lin_r2_yaw: float
    lin_mae_xyz: float
    lin_mae_yaw_deg: float
    mlp_r2_xyz: float
    mlp_r2_x: float
    mlp_r2_y: float
    mlp_r2_z: float
    mlp_r2_yaw: float
    mlp_mae_xyz: float
    mlp_mae_yaw_deg: float
    rollout8_r2_xyz: float
    rollout8_mae_xyz: float
    rollout8_mae_deg: float

    def as_dict(self) -> dict[str, float]:
        return {
            "lin_r2_xyz": self.lin_r2_xyz,
            "lin_r2_x": self.lin_r2_x,
            "lin_r2_y": self.lin_r2_y,
            "lin_r2_z": self.lin_r2_z,
            "lin_r2_yaw": self.lin_r2_yaw,
            "lin_mae_xyz": self.lin_mae_xyz,
            "lin_mae_yaw_deg": self.lin_mae_yaw_deg,
            "mlp_r2_xyz": self.mlp_r2_xyz,
            "mlp_r2_x": self.mlp_r2_x,
            "mlp_r2_y": self.mlp_r2_y,
            "mlp_r2_z": self.mlp_r2_z,
            "mlp_r2_yaw": self.mlp_r2_yaw,
            "mlp_mae_xyz": self.mlp_mae_xyz,
            "mlp_mae_yaw_deg": self.mlp_mae_yaw_deg,
            "rollout8_r2_xyz": self.rollout8_r2_xyz,
            "rollout8_mae_xyz": self.rollout8_mae_xyz,
            "rollout8_mae_deg": self.rollout8_mae_deg,
        }


def _pose_to_5d(poses: np.ndarray) -> np.ndarray:
    return np.stack(
        [poses[..., 0], poses[..., 1], poses[..., 2], np.cos(poses[..., 3]), np.sin(poses[..., 3])],
        axis=-1,
    ).astype(np.float32)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-8)


def _yaw_mae_deg(true_cs: np.ndarray, pred_cs: np.ndarray) -> float:
    yt = np.arctan2(true_cs[:, 1], true_cs[:, 0])
    yp = np.arctan2(pred_cs[:, 1], pred_cs[:, 0])
    ang = np.abs((yp - yt + math.pi) % (2.0 * math.pi) - math.pi)
    return float(np.degrees(np.mean(ang)))


def fit_frozen_pose_probes(
    model: Nav3DJEPA,
    eval_frames: np.ndarray,
    eval_actions: np.ndarray,
    eval_poses: np.ndarray,
    rollout_k: int = 8,
) -> tuple[FrozenMLPPoseProbe, Pose3DProbeMetrics, dict[str, float]]:
    """Fit frozen read-only linear & MLP pose probes strictly AFTER JEPA weights are frozen."""
    model.eval()
    n, t_tot, h, w, c = eval_frames.shape
    flat_f = eval_frames.reshape(n * t_tot, h, w, c)
    h_chunks, z_chunks = [], []
    for i in range(0, len(flat_f), 512):
        hb, zb = model.encode_z(mx.array(flat_f[i : i + 512]))
        mx.eval(hb, zb)
        h_chunks.append(np.asarray(hb, dtype=np.float32))
        z_chunks.append(np.asarray(zb, dtype=np.float32))
    H_all = np.concatenate(h_chunks, axis=0)
    Z_all = np.concatenate(z_chunks, axis=0).reshape(n, t_tot, -1)
    sadl_geo = compute_sadl_geometry(H_all[:2048], Z_all.reshape(-1, Z_all.shape[-1])[:2048])

    Z_flat = Z_all.reshape(-1, Z_all.shape[-1])
    Y_flat = _pose_to_5d(eval_poses).reshape(-1, 5)
    split = int(0.8 * len(Z_flat))
    Z_tr, Y_tr = Z_flat[:split], Y_flat[:split]
    Z_va, Y_va = Z_flat[split:], Y_flat[split:]

    # 1. Exact ridge linear probe
    X_tr = np.concatenate([Z_tr, np.ones((len(Z_tr), 1), dtype=np.float32)], axis=1)
    reg = 1e-1 * np.eye(X_tr.shape[1], dtype=np.float32)
    reg[-1, -1] = 0.0
    Wb = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)
    lin_pred = Z_va @ Wb[:-1] + Wb[-1]

    # 2. Frozen read-only 2-layer MLP probe
    mlp = FrozenMLPPoseProbe(Z_flat.shape[-1], hidden=128)
    opt = optim.AdamW(learning_rate=3e-3, weight_decay=1e-4)

    def probe_loss(p: FrozenMLPPoseProbe, x: mx.array, y: mx.array) -> mx.array:
        return mx.mean((p(x) - y) ** 2)

    lg = nn.value_and_grad(mlp, probe_loss)
    st = [mlp.state, opt.state]

    def p_step(x: mx.array, y: mx.array) -> mx.array:
        loss, grads = lg(mlp, x, y)
        opt.update(mlp, grads)
        return loss

    p_step_c = mx.compile(p_step, inputs=st, outputs=st)
    rng = np.random.default_rng(101)
    z_tr_mx = mx.array(Z_tr)
    y_tr_mx = mx.array(Y_tr)
    for it in range(600):
        idx = mx.array(rng.integers(0, len(Z_tr), size=256))
        p_step_c(z_tr_mx[idx], y_tr_mx[idx])
        if it % 20 == 0:
            mx.eval(st)
    mx.eval(st)

    mlp_va = np.asarray(mlp(mx.array(Z_va)), dtype=np.float32)

    # 3. 8-step PURE OPEN-LOOP LATENT ROLLOUT
    s = mx.array(Z_all[:, 0])
    for k in range(rollout_k):
        s = model.predictor(s, mx.array(eval_actions[:, k]))
    p8 = mlp(s)
    mx.eval(p8)
    p8_np = np.asarray(p8, dtype=np.float32)
    t8 = _pose_to_5d(eval_poses[:, rollout_k])

    metrics = Pose3DProbeMetrics(
        lin_r2_xyz=round(_r2(Y_va[:, :3], lin_pred[:, :3]), 4),
        lin_r2_x=round(_r2(Y_va[:, 0:1], lin_pred[:, 0:1]), 4),
        lin_r2_y=round(_r2(Y_va[:, 1:2], lin_pred[:, 1:2]), 4),
        lin_r2_z=round(_r2(Y_va[:, 2:3], lin_pred[:, 2:3]), 4),
        lin_r2_yaw=round(_r2(Y_va[:, 3:], lin_pred[:, 3:]), 4),
        lin_mae_xyz=round(float(np.mean(np.abs(Y_va[:, :3] - lin_pred[:, :3]))), 4),
        lin_mae_yaw_deg=round(_yaw_mae_deg(Y_va[:, 3:], lin_pred[:, 3:]), 2),
        mlp_r2_xyz=round(_r2(Y_va[:, :3], mlp_va[:, :3]), 4),
        mlp_r2_x=round(_r2(Y_va[:, 0:1], mlp_va[:, 0:1]), 4),
        mlp_r2_y=round(_r2(Y_va[:, 1:2], mlp_va[:, 1:2]), 4),
        mlp_r2_z=round(_r2(Y_va[:, 2:3], mlp_va[:, 2:3]), 4),
        mlp_r2_yaw=round(_r2(Y_va[:, 3:], mlp_va[:, 3:]), 4),
        mlp_mae_xyz=round(float(np.mean(np.abs(Y_va[:, :3] - mlp_va[:, :3]))), 4),
        mlp_mae_yaw_deg=round(_yaw_mae_deg(Y_va[:, 3:], mlp_va[:, 3:]), 2),
        rollout8_r2_xyz=round(_r2(t8[:, :3], p8_np[:, :3]), 4),
        rollout8_mae_xyz=round(float(np.mean(np.abs(t8[:, :3] - p8_np[:, :3]))), 4),
        rollout8_mae_deg=round(_yaw_mae_deg(t8[:, 3:], p8_np[:, 3:]), 2),
    )
    return mlp, metrics, sadl_geo


class Nav3DJEPAEngine:
    def __init__(
        self,
        *,
        n_episodes: int = 2000,
        ep_len: int = 24,
        unroll_k: int = 5,
        steps: int = 5000,
        seed: int = 42,
        use_cache: bool = True,
        retrain: bool = False,
    ) -> None:
        mx.random.seed(seed)
        self.unroll_k = unroll_k
        self.model = Nav3DJEPA(LATENT_DIM)
        self.probe_mlp = FrozenMLPPoseProbe(LATENT_DIM, hidden=128)
        self.renderer_model = Renderer3D(IMG_SIZE, IMG_SIZE)
        self.renderer_hd = Renderer3D(128, 128)
        self.probe_metrics: Pose3DProbeMetrics | None = None
        self.sadl_geometry: dict[str, float] = {}
        self.train_history: list[dict[str, float]] = []
        self.train_ms = 0.0
        self.loaded_from_cache = False
        self.param_count = int(sum(p.size for _, p in mxu.tree_flatten(self.model.parameters())))
        self.manifold_pca: dict[str, Any] = {}
        self._compiled_rollout: Any = None
        self._compiled_direct: dict[int, Any] = {}

        if use_cache and not retrain and self._try_load_cache():
            self.loaded_from_cache = True
            self.model.eval()
            self._compile_planners()
        else:
            self.train(n_episodes=n_episodes, ep_len=ep_len, unroll_k=unroll_k, steps=steps)
            if use_cache:
                self._save_cache()

    def _cache_paths(self) -> tuple[Path, Path, Path]:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return (
            CACHE_DIR / f"nav3d_jepa_{CACHE_VERSION}.safetensors",
            CACHE_DIR / f"nav3d_probe_{CACHE_VERSION}.safetensors",
            CACHE_DIR / f"nav3d_meta_{CACHE_VERSION}.json",
        )

    def _save_cache(self) -> None:
        w_path, p_path, m_path = self._cache_paths()
        self.model.save_weights(str(w_path))
        self.probe_mlp.save_weights(str(p_path))
        meta = {
            "version": CACHE_VERSION,
            "train_ms": round(self.train_ms, 1),
            "train_history": self.train_history,
            "probe_metrics": self.probe_metrics.as_dict() if self.probe_metrics else {},
            "sadl_geometry": self.sadl_geometry,
            "manifold_pca": self.manifold_pca,
        }
        m_path.write_text(json.dumps(meta))

    def _try_load_cache(self) -> bool:
        w_path, p_path, m_path = self._cache_paths()
        if not (w_path.exists() and p_path.exists() and m_path.exists()):
            return False
        try:
            self.model.load_weights(str(w_path))
            self.probe_mlp.load_weights(str(p_path))
            meta = json.loads(m_path.read_text())
            self.train_ms = float(meta["train_ms"])
            self.train_history = list(meta["train_history"])
            self.probe_metrics = Pose3DProbeMetrics(**meta["probe_metrics"])
            self.sadl_geometry = dict(meta.get("sadl_geometry", {}))
            self.manifold_pca = dict(meta["manifold_pca"])
            mx.eval(self.model.parameters(), self.probe_mlp.parameters())
            return True
        except Exception:
            return False

    def _compile_planners(self) -> None:
        mdl = self.model

        def _rollout_cost(s0: mx.array, s_goal: mx.array, acts: mx.array, a_prev: mx.array) -> mx.array:
            """s0: [N, D], s_goal: [1, D], acts: [N, H, 3], a_prev: [1, 3] -> costs [N]."""
            s = s0
            h_len = acts.shape[1]
            min_d = mx.full((s0.shape[0],), 1e9, dtype=mx.float32)
            sum_d = mx.zeros((s0.shape[0],), dtype=mx.float32)
            for t in range(h_len):
                s = mdl.predictor(s, acts[:, t])
                d_t = mx.sum((s - s_goal) ** 2, axis=-1)
                min_d = mx.minimum(min_d, d_t)
                sum_d = sum_d + d_t
            end_d = mx.sum((s - s_goal) ** 2, axis=-1)
            ctrl = 0.012 * mx.sum(acts * acts, axis=(1, 2))
            # Mild temporal smoothness penalty (reduces jitter without blocking sharp 180-deg turns)
            smooth = 0.035 * mx.sum((acts[:, 1:, :] - acts[:, :-1, :]) ** 2, axis=(1, 2))
            step0_smooth = 0.02 * mx.sum((acts[:, 0, :] - a_prev) ** 2, axis=-1)
            return end_d + 0.35 * min_d + 0.15 * (sum_d / h_len) + ctrl + smooth + step0_smooth

        self._compiled_rollout = mx.compile(_rollout_cost)
        self._compiled_direct = {}

    def _get_direct_fn(self, horizon: int):
        if horizon not in self._compiled_direct:
            mdl = self.model

            def _direct_rollout(s0: mx.array, s_goal: mx.array, a_prev: mx.array) -> tuple[mx.array, mx.array]:
                """Zero-search INTACT Direct rollout: alternates actor(z_k, z_g - z_k, a_{k-1}) and Predictor."""
                s = s0
                ap = a_prev
                acts = []
                states = [s[0]]
                for _ in range(horizon):
                    mu, _ = mdl.actor(s, s_goal - s, ap)
                    a = mx.clip(mu, -1.0, 1.0)
                    acts.append(a)
                    s = mdl.predictor(s, a)
                    states.append(s[0])
                    ap = a
                return mx.stack(acts, axis=1), mx.stack(states, axis=0)  # [1, H, 3], [H+1, D]

            self._compiled_direct[horizon] = mx.compile(_direct_rollout)
        return self._compiled_direct[horizon]

    def train(
        self,
        *,
        n_episodes: int = 2000,
        ep_len: int = 24,
        unroll_k: int = 5,
        steps: int = 5000,
        batch_size: int = 128,
    ) -> None:
        t0 = time.perf_counter()
        tr_frames, tr_acts, _, tr_arr = generate_goal_3d_dataset(
            n_episodes=n_episodes, ep_len=ep_len, img_size=IMG_SIZE, seed=42
        )
        ev_frames, ev_acts, ev_poses, _ = generate_goal_3d_dataset(
            n_episodes=160, ep_len=ep_len, img_size=IMG_SIZE, seed=999
        )

        lr_sched = optim.cosine_decay(2.0e-3, steps, end=1.0e-4)
        opt = optim.AdamW(learning_rate=lr_sched, weight_decay=1e-4)
        mdl = self.model
        mdl.train()

        def loss_fn(
            model: Nav3DJEPA,
            b_obs: mx.array,
            b_goal: mx.array,
            b_act: mx.array,
            b_aprev: mx.array,
        ) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array, mx.array, mx.array]]:
            bsz, t_tot = b_obs.shape[0], b_obs.shape[1]
            cat_obs = mx.concatenate([b_obs.reshape(bsz * t_tot, IMG_SIZE, IMG_SIZE, 3), b_goal], axis=0)
            h_all, z_all = model.encode_z(cat_obs)
            h_seq = h_all[: bsz * t_tot].reshape(bsz, t_tot, LATENT_DIM)
            z_seq = z_all[: bsz * t_tot].reshape(bsz, t_tot, LATENT_DIM)
            z_goal = z_all[bsz * t_tot :]

            # 1. Forward world-model prediction (unroll_k = 5)
            s = z_seq[:, 0]
            pred_loss = mx.array(0.0, dtype=mx.float32)
            for k in range(unroll_k):
                s = model.predictor(s, b_act[:, k])
                pred_loss = pred_loss + mx.mean((s - z_seq[:, k + 1]) ** 2) / unroll_k

            # 2. INTACT isomorphic shared operator: attached local + detached goal
            z_cur = z_seq[:, :-1]
            z_nxt = z_seq[:, 1:]
            z_g_rep = mx.broadcast_to(mx.stop_gradient(z_goal)[:, None, :], z_cur.shape)

            mu_l, ls_l = model.actor(z_cur, z_nxt - z_cur, b_aprev)
            mu_g, ls_g = model.actor(z_cur, z_g_rep - z_cur, b_aprev)
            i2a_loss = (
                1.0 * _gaussian_nll(b_act, mu_l, ls_l)
                + 1.5 * _gaussian_nll(b_act, mu_g, ls_g)
                + 2.0 * mx.mean((mu_g - b_act) ** 2)
            )

            # 3. VICReg on projector Z + exact SADL one-sided supply gate S(H, sg(Z)) on encoder H
            var_l, cov_l = _vicreg_loss(z_seq)
            q_exc = mx.stop_gradient(sadl_f_exc(z_seq))
            q_reg = mx.stop_gradient(mx.clip(1.0 - (var_l + 0.1 * cov_l), 0.0, 1.0))
            q = mx.sqrt(mx.maximum(q_exc * q_reg, 1e-6))
            k_exc = sadl_f_exc(h_seq)
            deficit = nn.relu(mx.log((q + 1e-6) / (k_exc + 1e-6)))
            sadl_l = deficit * deficit

            total = 18.0 * pred_loss + 15.0 * var_l + 0.5 * cov_l + 0.05 * sadl_l + 1.8 * i2a_loss
            return total, (pred_loss, var_l, cov_l, i2a_loss, k_exc)

        lg = nn.value_and_grad(mdl, loss_fn)
        st = [mdl.state, opt.state]

        def step_raw(b_obs: mx.array, b_goal: mx.array, b_act: mx.array, b_aprev: mx.array):
            (tot, aux), grads = lg(mdl, b_obs, b_goal, b_act, b_aprev)
            opt.update(mdl, grads)
            return tot, aux[0], aux[1], aux[2], aux[3], aux[4]

        step_fn = mx.compile(step_raw, inputs=st, outputs=st)
        rng = np.random.default_rng(7)
        tr_acts_pad = np.concatenate([np.zeros((n_episodes, 1, 3), dtype=np.float32), tr_acts], axis=1)
        self.train_history = []

        for step in range(1, steps + 1):
            ep_idx = rng.integers(0, n_episodes, size=batch_size)
            arr = tr_arr[ep_idx]
            max_st = np.maximum(arr - unroll_k, 0)
            st_idx = np.minimum((rng.random(batch_size) * (max_st + 1)).astype(np.int32), max_st)
            lo_g = np.minimum(st_idx + unroll_k, arr)
            rand_g = np.minimum(lo_g + (rng.random(batch_size) * (arr - lo_g + 1)).astype(np.int32), arr)
            g_idx = np.where(rng.random(batch_size) < 0.55, arr, rand_g)

            t_offs = st_idx[:, None] + np.arange(unroll_k + 1)[None, :]
            a_offs = st_idx[:, None] + np.arange(unroll_k)[None, :]

            tot, pl, vl, cl, il, fexc = step_fn(
                mx.array(tr_frames[ep_idx[:, None], t_offs]),
                mx.array(tr_frames[ep_idx, g_idx]),
                mx.array(tr_acts[ep_idx[:, None], a_offs]),
                mx.array(tr_acts_pad[ep_idx[:, None], a_offs]),
            )
            if step == 1 or step % 500 == 0 or step == steps:
                mx.eval(st, tot, pl, vl, cl, il, fexc)
                self.train_history.append(
                    {
                        "step": step,
                        "total": round(float(tot.item()), 4),
                        "pred": round(float(pl.item()), 5),
                        "var": round(float(vl.item()), 4),
                        "cov": round(float(cl.item()), 4),
                        "i2a": round(float(il.item()), 4),
                        "f_exc_H": round(float(fexc.item()), 4),
                    }
                )
            elif step % 8 == 0:
                mx.eval(st)
            else:
                mx.async_eval(st)

        mx.eval(st)
        self.model.eval()
        self.train_ms = (time.perf_counter() - t0) * 1000
        self.probe_mlp, self.probe_metrics, self.sadl_geometry = fit_frozen_pose_probes(
            self.model, ev_frames, ev_acts, ev_poses, rollout_k=8
        )
        self._build_manifold_pca()
        self._compile_planners()

    def _build_manifold_pca(self, n_pts: int = 420) -> None:
        """Compute 3D PCA of the learned latent manifold M = {Z(x)} for interactive inspection."""
        self.model.eval()
        rng = np.random.default_rng(1234)
        poses = np.stack([random_valid_pose(rng).as_array() for _ in range(n_pts)], axis=0)
        frames = self.renderer_model.render_batch(poses)
        _, z = self.model.encode_z(mx.array(frames))
        mx.eval(z)
        Z = np.asarray(z, dtype=np.float32)
        Zc = Z - np.mean(Z, axis=0, keepdims=True)
        _, svals, vt = np.linalg.svd(Zc, full_matrices=False)
        coords3 = Zc @ vt[:3].T
        var_exp = (svals[:3] ** 2) / max(float(np.sum(svals**2)), 1e-8)
        self.manifold_pca = {
            "points": [
                {
                    "p0": round(float(coords3[i, 0]), 3),
                    "p1": round(float(coords3[i, 1]), 3),
                    "p2": round(float(coords3[i, 2]), 3),
                    "x": round(float(poses[i, 0]), 3),
                    "y": round(float(poses[i, 1]), 3),
                    "z": round(float(poses[i, 2]), 3),
                    "yaw": round(float(poses[i, 3]), 3),
                }
                for i in range(n_pts)
            ],
            "var_explained": [round(float(v), 3) for v in var_exp],
        }

    def decode_latents_probe(self, s: mx.array) -> np.ndarray:
        """Decode [..., D] latent tensor -> [..., 4] (x, y, z, yaw_rad) via frozen read-only MLP probe."""
        out5 = self.probe_mlp(s)
        mx.eval(out5)
        arr = np.asarray(out5, dtype=np.float32)
        yaw = np.arctan2(arr[..., 4], arr[..., 3])
        return np.concatenate([arr[..., :3], yaw[..., None]], axis=-1)

    def encode_and_probe(self, pose: Pose3D) -> tuple[mx.array, dict[str, float]]:
        self.model.eval()
        rgb = self.renderer_model.render_one(pose)
        _, z = self.model.encode_z(mx.array(rgb[None, ...]))
        dec = self.decode_latents_probe(z)[0]
        return z[0], {
            "x": round(float(dec[0]), 3),
            "y": round(float(dec[1]), 3),
            "z": round(float(dec[2]), 3),
            "yaw": round(float(dec[3]), 3),
        }

    def plan_step(
        self,
        cur_pose: Pose3D,
        goal_pose: Pose3D,
        *,
        mode: str = "direct",  # "direct" (0 cands), "actor_cem" (1024 cands), "pure_cem" (3072 cands)
        horizon: int = 12,
        warm_start: np.ndarray | None = None,
        prev_action: list[float] | np.ndarray | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Pure pixel-space 3D visual control supporting three matched planners on the same SADL+INTACT model:
          - direct:    0 search candidates (~0.7 ms) via INTACT shared intent-to-action operator
          - actor_cem: 256 x 4 = 1,024 guarded CEM candidates initialized from the Direct rollout (~5.5 ms)
          - pure_cem:  512 x 6 = 3,072 classic actor-free CEM candidates (~9.2 ms)
        """
        t0 = time.perf_counter()
        assert self._compiled_rollout is not None
        self.model.eval()
        rng = np.random.default_rng(seed)

        pair_rgb = self.renderer_model.render_batch(np.stack([cur_pose.as_array(), goal_pose.as_array()], axis=0))
        _, z_pair = self.model.encode_z(mx.array(pair_rgb))
        mx.eval(z_pair)
        s0 = z_pair[0:1]
        s_goal = z_pair[1:2]

        ap_arr = np.zeros((1, 3), dtype=np.float32)
        if prev_action is not None:
            ap_arr[0] = np.clip(np.asarray(prev_action, dtype=np.float32), -1.0, 1.0)
        ap_mx = mx.array(ap_arr)

        candidates = 0
        if mode == "direct":
            # Measure exact zero-search action latency (single actor forward pass)
            t_act = time.perf_counter()
            mu0, _ = self.model.actor(s0, s_goal - s0, ap_mx)
            a0_mx = mx.clip(mu0, -1.0, 1.0)
            mx.eval(a0_mx)
            plan_ms = (time.perf_counter() - t_act) * 1000.0

            # Also roll out horizon steps through Predictor purely for UI visualization
            direct_fn = self._get_direct_fn(horizon)
            acts_mx, states_mx = direct_fn(s0, s_goal, ap_mx)
            mx.eval(acts_mx, states_mx)
            best_acts = np.asarray(acts_mx[0], dtype=np.float32)
            im_poses = self.decode_latents_probe(states_mx)
            best_cost = float(mx.sum((states_mx[-1:] - s_goal) ** 2).item())

        elif mode == "actor_cem":
            t_act = time.perf_counter()
            direct_fn = self._get_direct_fn(horizon)
            d_acts_mx, _ = direct_fn(s0, s_goal, ap_mx)
            mx.eval(d_acts_mx)
            d_np = np.asarray(d_acts_mx[0], dtype=np.float32)

            n_samples, n_elites, n_iters = 256, 28, 4
            candidates = n_samples * n_iters
            s0_rep = mx.broadcast_to(s0, (n_samples, LATENT_DIM))
            mean = d_np.copy()
            std = np.full((horizon, 3), 0.55, dtype=np.float32)
            best_acts = d_np.copy()
            best_cost = 1e9
            rho = 0.55
            s_rho = math.sqrt(1.0 - rho * rho)

            for _ in range(n_iters):
                # AR(1) temporally correlated perturbations (smooth arcs instead of white-noise jitter)
                eps = rng.normal(0.0, 1.0, size=(n_samples, horizon, 3)).astype(np.float32)
                for t_k in range(1, horizon):
                    eps[:, t_k, :] = rho * eps[:, t_k - 1, :] + s_rho * eps[:, t_k, :]
                cand = np.clip(mean[None, :, :] + std[None, :, :] * eps, -1.0, 1.0)
                cand[0] = d_np
                cand[1] = best_acts
                cand[2] = np.clip(mean, -1.0, 1.0)
                costs = self._compiled_rollout(s0_rep, s_goal, mx.array(cand), ap_mx)
                mx.eval(costs)
                c_np = np.asarray(costs, dtype=np.float32)
                bi = int(np.argmin(c_np))
                if float(c_np[bi]) < best_cost:
                    best_cost = float(c_np[bi])
                    best_acts = cand[bi].copy()
                elites = cand[np.argpartition(c_np, n_elites)[:n_elites]]
                mean = 0.25 * mean + 0.75 * np.mean(elites, axis=0)
                std = np.clip(0.25 * std + 0.75 * np.std(elites, axis=0), 0.05, 0.60)

            # Re-score smooth final elite mean against Direct & global best (INTACT Guarded A rule)
            finals = np.stack([d_np, best_acts, np.clip(mean, -1.0, 1.0)], axis=0)
            f_costs = self._compiled_rollout(mx.broadcast_to(s0, (3, LATENT_DIM)), s_goal, mx.array(finals), ap_mx)
            mx.eval(f_costs)
            fc_np = np.asarray(f_costs, dtype=np.float32)
            fi = int(np.argmin(fc_np))
            best_acts = finals[fi].copy()
            best_cost = float(fc_np[fi])
            plan_ms = (time.perf_counter() - t_act) * 1000.0

            s_cur = s0
            imagined_list = [s_cur[0]]
            for k in range(horizon):
                s_cur = self.model.predictor(s_cur, mx.array(best_acts[k : k + 1]))
                imagined_list.append(s_cur[0])
            im_poses = self.decode_latents_probe(mx.stack(imagined_list, axis=0))

        else:  # pure_cem
            t_act = time.perf_counter()
            n_samples, n_elites, n_iters = 512, 48, 6
            candidates = n_samples * n_iters
            s0_rep = mx.broadcast_to(s0, (n_samples, LATENT_DIM))
            if warm_start is not None and warm_start.shape == (horizon, 3):
                mean = warm_start.astype(np.float32).copy()
                std = np.full((horizon, 3), 0.50, dtype=np.float32)
            else:
                mean = np.zeros((horizon, 3), dtype=np.float32)
                std = np.full((horizon, 3), 0.80, dtype=np.float32)
            best_acts = np.zeros((horizon, 3), dtype=np.float32)
            best_cost = 1e9
            rho = 0.55
            s_rho = math.sqrt(1.0 - rho * rho)

            for _ in range(n_iters):
                eps = rng.normal(0.0, 1.0, size=(n_samples, horizon, 3)).astype(np.float32)
                for t_k in range(1, horizon):
                    eps[:, t_k, :] = rho * eps[:, t_k - 1, :] + s_rho * eps[:, t_k, :]
                cand = np.clip(mean[None, :, :] + std[None, :, :] * eps, -1.0, 1.0)
                cand[0] = np.clip(mean, -1.0, 1.0)
                costs = self._compiled_rollout(s0_rep, s_goal, mx.array(cand), ap_mx)
                mx.eval(costs)
                c_np = np.asarray(costs, dtype=np.float32)
                elites = cand[np.argpartition(c_np, n_elites)[:n_elites]]
                mean = 0.25 * mean + 0.75 * np.mean(elites, axis=0)
                std = np.clip(0.25 * std + 0.75 * np.std(elites, axis=0), 0.06, 0.80)
                bi = int(np.argmin(c_np))
                if float(c_np[bi]) < best_cost:
                    best_cost = float(c_np[bi])
                    best_acts = cand[bi].copy()

            finals = np.stack([best_acts, np.clip(mean, -1.0, 1.0)], axis=0)
            f_costs = self._compiled_rollout(mx.broadcast_to(s0, (2, LATENT_DIM)), s_goal, mx.array(finals), ap_mx)
            mx.eval(f_costs)
            fc_np = np.asarray(f_costs, dtype=np.float32)
            fi = int(np.argmin(fc_np))
            best_acts = finals[fi].copy()
            best_cost = float(fc_np[fi])
            plan_ms = (time.perf_counter() - t_act) * 1000.0

            s_cur = s0
            imagined_list = [s_cur[0]]
            for k in range(horizon):
                s_cur = self.model.predictor(s_cur, mx.array(best_acts[k : k + 1]))
                imagined_list.append(s_cur[0])
            im_poses = self.decode_latents_probe(mx.stack(imagined_list, axis=0))

        cur_dist = float(mx.sum((s0 - s_goal) ** 2).item())
        return {
            "mode": mode,
            "candidates": candidates,
            "action": [round(float(x), 4) for x in best_acts[0].tolist()],
            "planned_actions": [[round(float(x), 3) for x in row] for row in best_acts.tolist()],
            "imagined_poses": [
                {"x": round(float(r[0]), 3), "y": round(float(r[1]), 3), "z": round(float(r[2]), 3), "yaw": round(float(r[3]), 3)}
                for r in im_poses
            ],
            "latent_dist_now": round(cur_dist, 4),
            "latent_dist_end": round(best_cost, 4),
            "plan_ms": round(plan_ms, 2),
            "total_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def plan_cem_step(
        self,
        cur_pose: Pose3D,
        goal_pose: Pose3D,
        *,
        horizon: int = 12,
        warm_start: np.ndarray | None = None,
        seed: int | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        return self.plan_step(cur_pose, goal_pose, mode="pure_cem", horizon=horizon, warm_start=warm_start, seed=seed)

    def rollout_navigation_episode(
        self,
        start_pose: Pose3D,
        goal_pose: Pose3D,
        *,
        mode: str = "direct",
        max_steps: int = 36,
        horizon: int = 12,
    ) -> dict[str, Any]:
        cur = start_pose
        traj = [cur.as_dict()]
        actions: list[list[float]] = []
        dists_xyz: list[float] = []
        warm: np.ndarray | None = None
        prev_act: list[float] | None = None
        for _ in range(max_steps):
            plan = self.plan_step(cur, goal_pose, mode=mode, horizon=horizon, warm_start=warm, prev_action=prev_act)
            act = plan["action"]
            prev_act = act
            planned = np.array(plan["planned_actions"], dtype=np.float32)
            warm = np.vstack([planned[1:], np.zeros((1, 3), dtype=np.float32)])
            cur = step_pose(cur, act)
            traj.append(cur.as_dict())
            actions.append(act)
            d_xyz = math.sqrt((cur.x - goal_pose.x) ** 2 + (cur.y - goal_pose.y) ** 2 + (cur.z - goal_pose.z) ** 2)
            dists_xyz.append(round(d_xyz, 4))
            ang_err = abs((cur.yaw - goal_pose.yaw + math.pi) % (2 * math.pi) - math.pi)
            if d_xyz < 0.16 and ang_err < 0.35:
                break
        final_ang = math.degrees(abs((cur.yaw - goal_pose.yaw + math.pi) % (2 * math.pi) - math.pi))
        return {
            "mode": mode,
            "steps": len(actions),
            "final_pose": cur.as_dict(),
            "final_xyz_err": dists_xyz[-1] if dists_xyz else 0.0,
            "final_yaw_err_deg": round(final_ang, 1),
            "trajectory": traj,
        }
