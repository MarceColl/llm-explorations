# LLM Explorations

Hands-on experiments in language model architectures, grounding, and local inference on Apple Silicon.

## Projects

| Project | Summary | Highlights |
|---|---|---|
| [**`graft-pointer/`**](graft-pointer/) | Local **~1.1 GB** Apple Silicon pointer-cited external-memory LLM (`Qwen2.5-1.5B-Instruct-4bit` + [`124 MB` `v6` adapter](https://huggingface.co/mcoll/graft-pointer-v6-qwen2.5-1.5b)) for grounded Q&A, cross-document conflict detection, and batched typed JSON extraction. | **100% (45/45)** messy HTML extraction at **945 ms/page** · **9/10** adversarial cross-doc conflicts · **11/11** on 30K offline English Wikipedia (`tantivy` + `Qwen3-Reranker-0.6B`) |
| [**`transformer-xray/`**](transformer-xray/) | Interactive local web app for inspecting `Qwen2.5-1.5B-Instruct-4bit` layer-by-layer (`x_in → +Δ_attn → x_mid → +Δ_mlp → x_out`), Logit Lens, Direct Logit Attribution, per-head writes, SwiGLU neurons, live ablation, and 2D layer geometry. | ~25ms full 28-layer trace · exact Gram-Schmidt 2D plane + hyperplanes · zero-build stdlib + MLX |
| [**`toy-jepa/`**](toy-jepa/) | Minimal bouncing-ball **JEPA world model** in MLX trained purely from raw `32×32` pixels (zero coordinates, zero pixel decoder) with interactive latent-space MPC planning, wall-bounce rollouts, energy landscape heatmap, and unfolded latent manifold PCA. | Trains in **~9s** on M4 Pro · frozen linear probe **`R² = 0.96`** on `(x, y)` · **3.5ms** latent MPC planning |
| [**`go-jepa/`**](go-jepa/) | Playable `5×5` (`407K` params) & `9×9` (`1.57M` params, global-pooled ResBlocks) Go driven by a **Spatial JEPA World Model**, **Latent-Space MCTS** (zero Go rules inside search; learned legality, score-margin, and ownership heads), and a **resumable MuZero-style self-play trainer** (`go-jepa-train`) with live UI hot-reload. | `5×5` Gen 16: **40/40 vs Gen 0 & 20/20 vs tactical bot**, probe **100.0% / 99.8%** · `9×9` Gen 100 (`13K` games / `104K` w/ $D_4$): **22/24 (91.7%) vs Gen 0**, probe **100.0% / 99.8%** |
| [**`nav3d-jepa/`**](nav3d-jepa/) | Real-time vectorized MLX Metal **3D raytraced room simulator** (`55K FPS` @ `32×32`) + **pixel-only 24D Visual JEPA world model** (`490K` params, `CoordConv` + multi-step inverse dynamics + VICReg, zero coordinates, zero pixel decoder) with pure latent-space 3D visual MPC and interactive 3D camera & manifold UI. | Frozen probe **`R²_xyz = 0.914`**, **`R²_yaw = 0.971`** (`6.2°` MAE) · 8-step open-loop rollout **`R²_xyz = 0.899`** (`8.0°` MAE) · clears central 3D monolith (flies over/around) purely from `32×32` RGB frames |
| [**`roomba-jepa/`**](roomba-jepa/) | Sim-first **Hybrid Dijkstra SLAM + Visual JEPA Local Hazard MPC** (`502K` params) in a floor-level MLX Metal 3D apartment (`42K FPS`) reproducing LiDAR-blind vacuum traps: loose fringed rugs (wheel slip), floor cables/socks (brush stall), and low sofa overhangs (`z = 9.2 cm` turret wedging). | Frozen probe **`R²_xy = 0.921`**, **`R²_yaw = 0.882`** · 180-step clean: **`54.2%` cov / `14` traps (`0` tangles, `1` slip)** vs. Q10-style 2D LiDAR baseline **`43.8%` cov / `106` traps** (`7.6×` fewer traps) |

---

Each subdirectory is a self-contained project with its own `README.md`, `pyproject.toml`, and runnable examples.
