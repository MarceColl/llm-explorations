from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from graft.chunker import Chunk, build_chunk_index, chunk_sentences, retrieve_chunks
from graft.model import GraftConfig, format_prompt
from world import Cite, make_world, sample_episode

ABSTAIN_TEXT = " Not found in the provided files."


@dataclass(frozen=True, slots=True)
class CiteRef:
    slot_idx: int


@dataclass(frozen=True, slots=True)
class UnlockRef:
    pass


@dataclass(frozen=True, slots=True)
class GroundedExample:
    question: str
    slots: tuple[Chunk, ...]
    target_parts: tuple[str | CiteRef | UnlockRef, ...]
    kind: str  # "single" | "multi" | "abstain"


def _find_sentence_for_offset(context: str, chunks: list[Chunk], char_offset: int, answer_text: str) -> Chunk | None:
    cursor = 0
    for chunk in chunks:
        pos = context.find(chunk.text, cursor)
        if pos == -1:
            continue
        cursor = pos + len(chunk.text)
        if pos <= char_offset < cursor:
            return chunk
    low = answer_text.lower()
    for chunk in chunks:
        if low in chunk.text.lower():
            return chunk
    return None


def load_squad_v2_examples(
    split: str = "train",
    *,
    max_examples: int = 12000,
    k_slots: int = 8,
    seed: int = 42,
) -> list[GroundedExample]:
    """Build grounded single-fact + abstention examples from HuggingFace SQuAD v2."""
    from datasets import load_dataset

    ds = load_dataset("rajpurkar/squad_v2", split=split)
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    # Pre-split a pool of distractor articles so BM25 retrieves across multiple files.
    distractor_pool: list[list[Chunk]] = []
    for i in indices[: min(400, len(indices))]:
        row = ds[i]
        title = row["title"].replace(" ", "_")
        distractor_pool.append(chunk_sentences(f"{title}.md", row["context"]))

    examples: list[GroundedExample] = []
    for i in indices:
        if len(examples) >= max_examples:
            break
        row = ds[i]
        title = row["title"].replace(" ", "_")
        doc_chunks = chunk_sentences(f"{title}.md", row["context"])
        if not doc_chunks:
            continue

        all_chunks = list(doc_chunks)
        for _ in range(3):
            all_chunks.extend(rng.choice(distractor_pool))

        index = build_chunk_index(all_chunks)
        slots = list(retrieve_chunks(index, row["question"], k=k_slots))
        if not slots:
            continue
        rng.shuffle(slots)

        answers = row["answers"]
        if not answers["text"]:
            examples.append(
                GroundedExample(
                    question=row["question"],
                    slots=tuple(slots),
                    target_parts=(ABSTAIN_TEXT,),
                    kind="abstain",
                )
            )
            continue

        ans_text = answers["text"][0].strip()
        ans_start = answers["answer_start"][0]
        target_chunk = _find_sentence_for_offset(row["context"], doc_chunks, ans_start, ans_text)
        if target_chunk is None:
            continue
        slot_map = {(c.file, c.line_start): idx for idx, c in enumerate(slots)}
        slot_idx = slot_map.get((target_chunk.file, target_chunk.line_start))
        if slot_idx is None:
            continue

        examples.append(
            GroundedExample(
                question=row["question"],
                slots=tuple(slots),
                target_parts=(" ", CiteRef(slot_idx), f" {ans_text}", UnlockRef()),
                kind="single",
            )
        )

    return examples


def load_hotpot_examples(
    split: str = "train",
    *,
    max_examples: int = 8000,
    k_slots: int = 8,
    seed: int = 43,
) -> list[GroundedExample]:
    """Build grounded 2-file synthesis examples from HuggingFace HotpotQA (distractor)."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    examples: list[GroundedExample] = []
    for i in indices:
        if len(examples) >= max_examples:
            break
        row = ds[i]
        all_chunks: list[Chunk] = []
        sent_lookup: dict[tuple[str, int], Chunk] = {}

        for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
            fname = f"{title.replace(' ', '_')}.md"
            for sent_id, text in enumerate(sents):
                clean = text.strip()
                if not clean:
                    continue
                chunk = Chunk(file=fname, line_start=sent_id + 1, line_end=sent_id + 1, text=clean)
                all_chunks.append(chunk)
                sent_lookup[(title, sent_id)] = chunk

        supp_chunks: list[Chunk] = []
        seen_keys: set[tuple[str, int]] = set()
        for title, sent_id in zip(row["supporting_facts"]["title"], row["supporting_facts"]["sent_id"]):
            key = (title, sent_id)
            if key in seen_keys or key not in sent_lookup:
                continue
            seen_keys.add(key)
            supp_chunks.append(sent_lookup[key])

        if len(supp_chunks) < 2 or len(supp_chunks) > 3:
            continue

        index = build_chunk_index(all_chunks)
        slots = list(retrieve_chunks(index, row["question"], k=k_slots))
        slot_map = {(c.file, c.line_start): idx for idx, c in enumerate(slots)}
        if not all((c.file, c.line_start) in slot_map for c in supp_chunks):
            continue

        rng.shuffle(slots)
        slot_map = {(c.file, c.line_start): idx for idx, c in enumerate(slots)}

        parts: list[str | CiteRef | UnlockRef] = []
        for idx_c, c in enumerate(supp_chunks):
            prefix = " " if idx_c == 0 else "; "
            parts.extend([prefix, CiteRef(slot_map[(c.file, c.line_start)]), f" {c.text}", UnlockRef()])
        parts.append(f" -> {row['answer'].strip()}")

        examples.append(
            GroundedExample(
                question=row["question"],
                slots=tuple(slots),
                target_parts=tuple(parts),
                kind="multi",
            )
        )

    return examples


def load_synthetic_examples(
    split: str = "train",
    *,
    max_examples: int = 512,
    k_slots: int = 8,
    seed: int = 42,
) -> list[GroundedExample]:
    """Fast zero-download synthetic grounded examples for local smoke testing."""
    rng = random.Random(seed)
    examples: list[GroundedExample] = []
    worlds = [make_world(rng, n_files=40, split=split) for _ in range(8)]
    indexes = []
    for w in worlds:
        chunks = [
            Chunk(file=path, line_start=ln, line_end=ln, text=line.strip())
            for path, body in sorted(w.files.items())
            for ln, line in enumerate(body.splitlines(), start=1)
            if line.strip() and not line.strip().startswith("#")
        ]
        indexes.append((w, build_chunk_index(chunks)))

    while len(examples) < max_examples:
        w, idx = rng.choice(indexes)
        ep = sample_episode(rng, w)
        slots = list(retrieve_chunks(idx, ep.question, k=k_slots))
        rng.shuffle(slots)
        slot_map = {(c.file, c.line_start): i for i, c in enumerate(slots)}

        parts: list[str | CiteRef | UnlockRef] = []
        ok = True
        for p in ep.parts:
            if isinstance(p, Cite):
                sid = slot_map.get((p.file, p.line))
                if sid is None:
                    ok = False
                    break
                parts.append(CiteRef(sid))
            else:
                parts.append(p)
        if not ok:
            continue
        if ep.kind != "abstain":
            parts.append(UnlockRef())
        examples.append(
            GroundedExample(
                question=ep.question,
                slots=tuple(slots),
                target_parts=(" ", *parts),
                kind="multi" if ep.kind == "compare" else ep.kind,
            )
        )
    return examples


def collate_examples(
    batch: list[GroundedExample],
    tokenizer,
    cfg: GraftConfig,
    vocab_size: int,
    *,
    max_seq_len: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate GroundedExamples into (x, x_valid, y, loss_mask, slot_ids, slot_mask)."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    unlock_id = vocab_size + cfg.k_slots

    seqs: list[list[int]] = []
    ans_starts: list[int] = []
    slot_id_batch: list[list[list[int]]] = []
    slot_mask_batch: list[list[list[int]]] = []

    for ex in batch:
        prompt = format_prompt(ex.question, tokenizer)
        ans_ids: list[int] = []
        for part in ex.target_parts:
            if isinstance(part, str):
                ans_ids.extend(tokenizer.encode(part, add_special_tokens=False))
            elif isinstance(part, CiteRef):
                ans_ids.append(vocab_size + part.slot_idx)
            elif isinstance(part, UnlockRef):
                ans_ids.append(unlock_id)

        seq = (prompt + ans_ids + [eos_id])[:max_seq_len]
        seqs.append(seq)
        ans_starts.append(len(prompt) - 1)

        s_ids: list[list[int]] = []
        s_masks: list[list[int]] = []
        for i in range(cfg.k_slots):
            if i < len(ex.slots):
                text = f"{ex.slots[i].file}: {ex.slots[i].text}"
                toks = tokenizer.encode(text, add_special_tokens=False)[: cfg.max_span_len]
                if not toks:
                    toks = [pad_id]
                pad_n = cfg.max_span_len - len(toks)
                s_ids.append(toks + [pad_id] * pad_n)
                s_masks.append([1] * len(toks) + [0] * pad_n)
            else:
                s_ids.append([pad_id] * cfg.max_span_len)
                s_masks.append([0] * cfg.max_span_len)
        slot_id_batch.append(s_ids)
        slot_mask_batch.append(s_masks)

    max_len = max(len(s) for s in seqs)
    x_rows, xv_rows, y_rows, m_rows = [], [], [], []
    for seq, ans_start in zip(seqs, ans_starts):
        valid_len = len(seq) - 1
        pad_n = max_len - len(seq)
        padded = seq + [pad_id] * pad_n
        x_rows.append(padded[:-1])
        xv_rows.append([1 if i < valid_len else 0 for i in range(max_len - 1)])
        y_rows.append(padded[1:])
        m_rows.append([1.0 if ans_start <= i < valid_len else 0.0 for i in range(max_len - 1)])

    return (
        torch.tensor(x_rows, dtype=torch.long),
        torch.tensor(xv_rows, dtype=torch.long),
        torch.tensor(y_rows, dtype=torch.long),
        torch.tensor(m_rows, dtype=torch.float32),
        torch.tensor(slot_id_batch, dtype=torch.long),
        torch.tensor(slot_mask_batch, dtype=torch.long),
    )
