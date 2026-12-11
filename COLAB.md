# Training `QwenPointerLM` on Colab Pro+ (L4 / A100)

### 1. Setup on Colab GPU runtime
```python
!pip install -q torch transformers datasets safetensors
%cd /content/llm-explorations
```

### 2. Train `v6` (`Qwen2.5-1.5B-Instruct`, `span_layers=10`)
Uses ~13.4 GB VRAM on an L4 (~35 min for 800 steps):
```bash
python -u -m graft.train \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --span-layers 10 \
  --cross-layers 10,13,16,19,22,25 \
  --steps 800 \
  --batch-size 2 \
  --grad-accum 16 \
  --lr 3e-4 \
  --gate-lr-mult 30.0 \
  --abstain-max 1500 \
  --conflict-max 0 \
  --eval-every 200 \
  --save qwen_pointer_v6_1_5b_s10_adapter.safetensors
```

### 3. Download the ~125 MB adapter to your Mac
```python
from google.colab import files
files.download("qwen_pointer_v6_1_5b_s10_adapter.safetensors")
```

Drop the downloaded `.safetensors` file in `~/Downloads/` or `./adapters/` — `graft` auto-discovers the newest adapter automatically:
```bash
uv run --extra mlx graft ask examples/conflict_demo
```
