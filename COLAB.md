# Training `QwenPointerLM` on Colab Pro+ (A100 / L4)

Paste these 3 cells into a **Colab Pro+ GPU runtime (A100 recommended)**:

### Cell 1 — Setup & clone
```python
!pip install -q torch transformers datasets safetensors
# Upload or git clone this repo into /content/llm-explorations
%cd /content/llm-explorations
```

### Cell 2 — Train (~15–25 min on A100)
```python
!python -m graft.train \
  --steps 2000 \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 2e-4 \
  --eval-every 400 \
  --save qwen_pointer_adapter.safetensors
```

### Cell 3 — Download the ~45 MB adapter to your Mac
```python
from google.colab import files
files.download("qwen_pointer_adapter.safetensors")
```

---

### Query any real folder on your Mac
Drop `qwen_pointer_adapter.safetensors` into this repo and run:

```bash
uv run --with torch --with transformers --with safetensors \
  python -m graft.ask --dir /path/to/your/folder --adapter qwen_pointer_adapter.safetensors
```
