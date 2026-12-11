from __future__ import annotations

import argparse
import math
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from graft import default_cross_layers
from graft.chunker import build_chunk_index
from graft.data import (
    ABSTAIN_TEXT,
    CiteRef,
    GroundedExample,
    collate_examples,
    load_codesearchnet_examples,
    load_dolly_examples,
    load_hotpot_examples,
    load_msmarco_examples,
    load_sciq_examples,
    load_squad_v2_examples,
    load_synthetic_examples,
    make_contradiction_examples,
    make_cross_domain_abstentions,
)
from graft.model import GraftConfig, QwenPointerLM, generate_graft


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _expected_cites(ex: GroundedExample) -> tuple[str, ...]:
    return tuple(
        ex.slots[p.slot_idx].format_ref()
        for p in ex.target_parts
        if isinstance(p, CiteRef)
    )


def evaluate(
    model: QwenPointerLM,
    tokenizer,
    val_examples: list[GroundedExample],
    *,
    n_eval: int = 20,
    show_samples: int = 3,
) -> dict[str, tuple[int, int]]:
    model.eval()
    subset = val_examples[:n_eval]
    stats = {
        "cite_exact": [0, 0],
        "abstain_exact": [0, 0],
        "conflict_exact": [0, 0],
    }

    for i, ex in enumerate(subset):
        idx = build_chunk_index(ex.slots)
        ans, _ = generate_graft(
            model,
            tokenizer,
            idx,
            ex.question,
            max_new_tokens=96,
            slots_override=ex.slots,
        )
        exp_cites = _expected_cites(ex)
        stats["cite_exact"][1] += 1
        if set(ans.citations) == set(exp_cites) and len(ans.citations) == len(exp_cites):
            stats["cite_exact"][0] += 1
        if ex.kind == "abstain":
            stats["abstain_exact"][1] += 1
            if "not found" in ans.text.lower() and len(ans.citations) == 0:
                stats["abstain_exact"][0] += 1
        elif ex.kind == "conflict":
            stats["conflict_exact"][1] += 1
            if set(ans.citations) == set(exp_cites) and "conflict" in ans.text.lower():
                stats["conflict_exact"][0] += 1

        if i < show_samples:
            print(f"    [{ex.kind:7s}] Q: {ex.question}")
            print(f"              A: {ans.text}")
            print(f"          CITES: pred={ans.citations} exp={exp_cites}")

    model.train()
    return {k: (v[0], v[1]) for k, v in stats.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--span-layers", type=int, default=2, help="Frozen prefix layers used to encode memory slots")
    parser.add_argument("--cross-layers", type=str, default=None, help="Comma-separated layer indices for cross-attention")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--squad-max", type=int, default=10000)
    parser.add_argument("--hotpot-max", type=int, default=6000)
    parser.add_argument("--msmarco-max", type=int, default=8000)
    parser.add_argument("--code-max", type=int, default=8000)
    parser.add_argument("--dolly-max", type=int, default=2000)
    parser.add_argument("--sciq-max", type=int, default=2000)
    parser.add_argument("--abstain-max", type=int, default=4500)
    parser.add_argument("--conflict-max", type=int, default=3500)
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--save", type=str, default="qwen_pointer_adapter.safetensors")
    parser.add_argument("--resume", type=str, default=None, help="Resume adapter weights from safetensors")
    parser.add_argument("--gate-lr-mult", type=float, default=15.0, help="LR multiplier for scalar cross-attn gates")
    parser.add_argument("--synthetic", action="store_true", help="Use fast synthetic data (no HF datasets download)")
    args = parser.parse_args()

    device = _pick_device()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Device: {device} | bf16={use_bf16}")

    if args.cross_layers:
        cross_layers = tuple(int(x.strip()) for x in args.cross_layers.split(",") if x.strip())
    else:
        cross_layers = default_cross_layers(args.model_id, args.span_layers)

    cfg = GraftConfig(model_id=args.model_id, span_layers=args.span_layers, cross_attn_layers=cross_layers)
    print(f"Config: model={cfg.model_id} | span_layers={cfg.span_layers} | cross_layers={cfg.cross_attn_layers}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    model = QwenPointerLM(cfg).to(device)
    if use_bf16:
        # Keep frozen base weights in bf16 for speed/VRAM, trainable adapter weights in fp32 for exact AdamW updates.
        for p in model.parameters():
            if not p.requires_grad:
                p.data = p.data.to(torch.bfloat16)

    if args.resume:
        model.load_adapter(args.resume)
        print(f"Resumed adapter from {args.resume}")

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.trainable_parameters())
    print(f"QwenPointerLM: {n_total / 1e6:.1f}M total | {n_train / 1e6:.2f}M trainable adapter params")

    if args.synthetic:
        train_data = load_synthetic_examples("train", max_examples=512, k_slots=cfg.k_slots)
        val_data = load_synthetic_examples("eval", max_examples=40, k_slots=cfg.k_slots, seed=999)
    else:
        print("Loading 6-dataset real-world mix + cross-domain abstentions + contradiction pairs...")
        base_train = (
            load_squad_v2_examples("train", max_examples=args.squad_max, k_slots=cfg.k_slots)
            + load_hotpot_examples("train", max_examples=args.hotpot_max, k_slots=cfg.k_slots)
            + load_msmarco_examples("train", max_examples=args.msmarco_max, k_slots=cfg.k_slots)
            + load_codesearchnet_examples("train", max_examples=args.code_max, k_slots=cfg.k_slots)
            + load_dolly_examples("train", max_examples=args.dolly_max, k_slots=cfg.k_slots)
            + load_sciq_examples("train", max_examples=args.sciq_max, k_slots=cfg.k_slots)
        )
        train_data = (
            base_train
            + make_cross_domain_abstentions(base_train, n_examples=args.abstain_max)
            + make_contradiction_examples(base_train, n_examples=args.conflict_max)
        )
        base_val = (
            load_squad_v2_examples("validation", max_examples=25, k_slots=cfg.k_slots, seed=999)
            + load_hotpot_examples("validation", max_examples=20, k_slots=cfg.k_slots, seed=999)
            + load_msmarco_examples("validation", max_examples=25, k_slots=cfg.k_slots, seed=999)
            + load_codesearchnet_examples("validation", max_examples=25, k_slots=cfg.k_slots, seed=999)
            + load_dolly_examples("validation", max_examples=10, k_slots=cfg.k_slots, seed=999)
            + load_sciq_examples("validation", max_examples=10, k_slots=cfg.k_slots, seed=999)
        )
        val_data = (
            base_val
            + make_cross_domain_abstentions(base_val, n_examples=20, seed=999)
            + make_contradiction_examples(base_val, n_examples=15, seed=999)
        )
        random.Random(999).shuffle(val_data)

    print(f"Loaded {len(train_data)} train examples | {len(val_data)} val examples")

    gate_params = [p for n, p in model.named_parameters() if p.requires_grad and n.endswith(".gate")]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.endswith(".gate")]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr, "lr_mult": 1.0, "weight_decay": 0.01},
            {"params": gate_params, "lr": args.lr * args.gate_lr_mult, "lr_mult": args.gate_lr_mult, "weight_decay": 0.0},
        ]
    )
    rng = random.Random(42)
    warmup = min(100, max(10, args.steps // 10))
    t0 = time.perf_counter()
    running_loss = 0.0

    model.train()
    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(args.steps - warmup, 1)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * pg["lr_mult"]

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            batch = [rng.choice(train_data) for _ in range(args.batch_size)]
            x, xv, y, mask, s_ids, s_mask = collate_examples(batch, tokenizer, cfg, model.vocab_size)
            x, xv, y = x.to(device), xv.to(device), y.to(device)
            mask, s_ids, s_mask = mask.to(device), s_ids.to(device), s_mask.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(x, xv, s_ids, s_mask)
                ce = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                    reduction="none",
                ).view_as(y)
                loss = (ce * mask).sum() / mask.sum().clamp(min=1.0)
                scaled = loss / args.grad_accum

            scaled.backward()
            step_loss += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
        optimizer.step()
        running_loss += step_loss

        if step % 50 == 0 or step == 1:
            denom = 1 if step == 1 else 50
            gates = [round(float(torch.tanh(m.gate).item()), 3) for m in model.cross_layers.values()]
            print(
                f"step {step:4d}/{args.steps} | loss={running_loss / denom:.4f} | "
                f"lr={lr:.2e} | gates={gates} | {time.perf_counter() - t0:.1f}s"
            )
            running_loss = 0.0

        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, tokenizer, val_data)
            summary = " | ".join(f"{k}={ok}/{tot}" for k, (ok, tot) in metrics.items())
            print(f"  [unseen val] {summary}")
            model.save_adapter(args.save)
            print(f"  Saved adapter -> {args.save}")


if __name__ == "__main__":
    main()
