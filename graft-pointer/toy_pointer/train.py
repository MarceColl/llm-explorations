from __future__ import annotations

import argparse
import math
import random
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

from index import Index, Span, build_index, retrieve
from model import (
    BOS,
    EOS,
    PAD,
    SEP,
    VOCAB_SIZE,
    MemPointerLM,
    ModelConfig,
    generate,
)
from world import Cite, Episode, World, make_world, sample_episode


def encode_episode(
    ep: Episode,
    slots: tuple[Span, ...],
    cfg: ModelConfig,
) -> tuple[list[int], int, list[list[int]]] | None:
    """Encode (question, answer+cites) and K slots. Returns None if a required cite wasn't retrieved."""
    slot_lookup = {(s.file, s.line): i for i, s in enumerate(slots)}

    q_bytes = list(ep.question.encode("utf-8"))
    ans_tokens: list[int] = []
    for part in ep.parts:
        if isinstance(part, str):
            ans_tokens.extend(part.encode("utf-8"))
        elif isinstance(part, Cite):
            idx = slot_lookup.get((part.file, part.line))
            if idx is None:
                return None
            ans_tokens.append(VOCAB_SIZE + idx)

    seq = [BOS, *q_bytes, SEP, *ans_tokens, EOS]
    if len(seq) > cfg.max_seq_len:
        return None

    slot_rows: list[list[int]] = []
    for i in range(cfg.k_slots):
        if i < len(slots):
            raw = list(slots[i].text.encode("utf-8"))[: cfg.max_span_len]
            slot_rows.append(raw + [PAD] * (cfg.max_span_len - len(raw)))
        else:
            slot_rows.append([PAD] * cfg.max_span_len)

    ans_start = len(q_bytes) + 1  # index in y=seq[1:] where first answer token appears
    return seq, ans_start, slot_rows


def make_batch(
    rng: random.Random,
    pool: list[tuple[World, Index]],
    batch_size: int,
    cfg: ModelConfig,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    seqs: list[list[int]] = []
    ans_starts: list[int] = []
    all_slots: list[list[list[int]]] = []

    while len(seqs) < batch_size:
        world, index = rng.choice(pool)
        ep = sample_episode(rng, world)
        slots = list(retrieve(index, ep.question, k=cfg.k_slots))
        rng.shuffle(slots)  # prevent rank-order shortcuts
        encoded = encode_episode(ep, tuple(slots), cfg)
        if encoded is None:
            continue
        seq, ans_start, slot_rows = encoded
        seqs.append(seq)
        ans_starts.append(ans_start)
        all_slots.append(slot_rows)

    max_len = cfg.max_seq_len
    x_rows, y_rows, m_rows = [], [], []
    for seq, ans_start in zip(seqs, ans_starts):
        pad_n = max_len - len(seq)
        padded = seq + [PAD] * pad_n
        x_rows.append(padded[:-1])
        y_rows.append(padded[1:])
        valid_end = len(seq) - 1
        m_rows.append(
            [1.0 if ans_start <= i < valid_end else 0.0 for i in range(max_len - 1)]
        )

    return (
        mx.array(x_rows, dtype=mx.int32),
        mx.array(y_rows, dtype=mx.int32),
        mx.array(m_rows, dtype=mx.float32),
        mx.array(all_slots, dtype=mx.int32),
    )


def expected_rendered(ep: Episode) -> tuple[str, tuple[tuple[str, int], ...]]:
    chunks: list[str] = []
    cites: list[tuple[str, int]] = []
    for part in ep.parts:
        if isinstance(part, str):
            chunks.append(part)
        else:
            cites.append((part.file, part.line))
            chunks.append(f"[{part.file}:{part.line}]")
    return "".join(chunks), tuple(cites)


def evaluate(
    model: MemPointerLM,
    seed: int = 999,
    n_episodes: int = 60,
    n_files: int = 80,
) -> dict[str, tuple[int, int]]:
    rng = random.Random(seed)
    world = make_world(rng, n_files=n_files, split="eval")
    index = build_index(world.files)

    stats: dict[str, list[int]] = {
        "single_exact": [0, 0],
        "compare_exact": [0, 0],
        "abstain_exact": [0, 0],
        "cite_exact": [0, 0],
    }

    for _ in range(n_episodes):
        ep = sample_episode(rng, world)
        slots = list(retrieve(index, ep.question, k=model.cfg.k_slots))
        rng.shuffle(slots)  # test with shuffled slots to verify zero rank bias
        pred, _ = generate(model, index, ep.question, slots_override=tuple(slots))
        exp_text, exp_cites = expected_rendered(ep)

        key = f"{ep.kind}_exact"
        stats[key][1] += 1
        stats["cite_exact"][1] += 1
        if pred.text == exp_text:
            stats[key][0] += 1
        if pred.citations == exp_cites:
            stats["cite_exact"][0] += 1

    return {k: (v[0], v[1]) for k, v in stats.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--save", type=str, default="weights.safetensors")
    args = parser.parse_args()

    cfg = ModelConfig()
    model = MemPointerLM(cfg)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in tree_flatten(model.parameters()))
    print(f"MemPointerLM: {n_params / 1e6:.2f}M params (fp32) on {mx.default_device()}")

    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.01)

    def loss_fn(model: MemPointerLM, x: mx.array, y: mx.array, mask: mx.array, slots: mx.array) -> mx.array:
        logits = model(x, slots)
        ce = nn.losses.cross_entropy(logits, y, reduction="none")
        return (ce * mask).sum() / mx.maximum(mask.sum(), 1.0)

    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x: mx.array, y: mx.array, mask: mx.array, slots: mx.array) -> mx.array:
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x, y, mask, slots)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        return loss

    rng = random.Random(42)
    pool: list[tuple[World, Index]] = []
    for _ in range(16):
        w = make_world(rng, n_files=40, split="train")
        pool.append((w, build_index(w.files)))

    t_start = time.perf_counter()
    running_loss = 0.0
    warmup = min(100, args.steps // 10)

    for step in range(1, args.steps + 1):
        # Cosine LR schedule with linear warmup.
        if step <= warmup:
            lr = args.lr * (step / max(warmup, 1))
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        optimizer.learning_rate = lr

        # Refresh one training world every 25 steps so worlds stay fresh.
        if step % 25 == 0:
            w = make_world(rng, n_files=40, split="train")
            pool[rng.randrange(len(pool))] = (w, build_index(w.files))

        x, y, mask, slots = make_batch(rng, pool, args.batch_size, cfg)
        loss = train_step(x, y, mask, slots)
        mx.eval(state, loss)
        running_loss += float(loss.item())

        if step % 100 == 0:
            elapsed = time.perf_counter() - t_start
            print(
                f"step {step:4d}/{args.steps} | loss={running_loss / 100:.4f} | "
                f"lr={lr:.2e} | {elapsed:.1f}s"
            )
            running_loss = 0.0

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, seed=999, n_episodes=60, n_files=80)
            summary = " | ".join(f"{k}={ok}/{tot}" for k, (ok, tot) in metrics.items())
            print(f"  [unseen eval] {summary}")

    model.save_weights(args.save)
    print(f"Saved weights to {args.save}")


if __name__ == "__main__":
    main()
