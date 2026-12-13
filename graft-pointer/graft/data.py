from __future__ import annotations

import random
import re
from dataclasses import dataclass

import torch

from graft.chunker import Chunk, build_chunk_index, chunk_file, chunk_sentences, retrieve_chunks
from graft.model import GraftConfig, format_prompt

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


def _short_url(url: str, fallback: str) -> str:
    cleaned = url.replace("https://", "").replace("http://", "").strip("/")
    return (cleaned[:48] if cleaned else fallback).replace(" ", "_")


def load_msmarco_examples(
    split: str = "train",
    *,
    max_examples: int = 8000,
    k_slots: int = 8,
    seed: int = 51,
) -> list[GroundedExample]:
    """Build grounded web-search QA + real abstention examples from MS MARCO v2.1."""
    from datasets import load_dataset

    ds = load_dataset("microsoft/ms_marco", "v2.1", split=split)
    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    examples: list[GroundedExample] = []
    abstain_cap = max_examples // 5
    abstain_count = 0

    for i in indices:
        if len(examples) >= max_examples:
            break
        row = ds[i]
        passages = row["passages"]
        texts = passages["passage_text"]
        selected = passages["is_selected"]
        urls = passages["url"]
        if not texts:
            continue

        chunks: list[Chunk] = []
        sel_keys: list[tuple[str, int]] = []
        for idx_p, (pt, is_sel, url) in enumerate(zip(texts, selected, urls)):
            clean = pt.strip()
            if not clean:
                continue
            fname = _short_url(url, f"web_{i}.md")
            chunk = Chunk(file=fname, line_start=idx_p + 1, line_end=idx_p + 1, text=clean)
            chunks.append(chunk)
            if is_sel:
                sel_keys.append((fname, idx_p + 1))

        if not chunks:
            continue

        index = build_chunk_index(chunks)
        slots = list(retrieve_chunks(index, row["query"], k=k_slots))
        if not slots:
            continue
        rng.shuffle(slots)

        wf = [a.strip() for a in row.get("wellFormedAnswers", []) if a and a.strip()]
        raw_ans = [a.strip() for a in row.get("answers", []) if a and a.strip()]
        ans = wf[0] if wf else (raw_ans[0] if raw_ans else "")

        if not ans or ans.lower() == "no answer present." or not sel_keys:
            if abstain_count >= abstain_cap:
                continue
            abstain_count += 1
            examples.append(
                GroundedExample(
                    question=row["query"],
                    slots=tuple(slots),
                    target_parts=(ABSTAIN_TEXT,),
                    kind="abstain",
                )
            )
            continue

        slot_map = {(c.file, c.line_start): j for j, c in enumerate(slots)}
        hit = next((slot_map[k] for k in sel_keys if k in slot_map), None)
        if hit is None or len(ans) > 220:
            continue

        examples.append(
            GroundedExample(
                question=row["query"],
                slots=tuple(slots),
                target_parts=(" ", CiteRef(hit), f" {ans}", UnlockRef()),
                kind="single",
            )
        )

    return examples


def load_codesearchnet_examples(
    split: str = "train",
    *,
    max_examples: int = 8000,
    k_slots: int = 8,
    seed: int = 61,
) -> list[GroundedExample]:
    """Build real open-source Python code QA from Nan-Do/code-search-net-python."""
    from datasets import load_dataset

    ds = load_dataset("Nan-Do/code-search-net-python", split="train")
    rng = random.Random(seed)
    n_total = len(ds)
    # Disjoint index slice for train vs validation (zero leakage).
    pool_range = range(0, min(350_000, n_total - 20_000)) if split == "train" else range(n_total - 20_000, n_total)
    sample_idxs = rng.sample(pool_range, min(len(pool_range), max_examples * 3))

    def _make_code_chunk(row: dict) -> Chunk | None:
        code = (row.get("code") or "").strip()
        path = (row.get("path") or "").strip()
        if not code or not path:
            return None
        lines = code.splitlines()[:12]
        return Chunk(file=path, line_start=1, line_end=len(lines), text="\n".join(lines))

    distractor_pool: list[Chunk] = []
    for idx in sample_idxs[: min(1500, len(sample_idxs))]:
        ch = _make_code_chunk(ds[idx])
        if ch is not None:
            distractor_pool.append(ch)

    examples: list[GroundedExample] = []
    for idx in sample_idxs:
        if len(examples) >= max_examples:
            break
        row = ds[idx]
        target = _make_code_chunk(row)
        func_name = (row.get("func_name") or "").strip()
        summary = (row.get("summary") or "").strip().splitlines()[0].strip() if row.get("summary") else ""
        if target is None or not func_name or not (15 <= len(summary) <= 180):
            continue

        short_name = func_name.split(".")[-1]
        first_line = target.text.splitlines()[0].strip()
        r = rng.random()
        if r < 0.40:
            q = rng.choice((
                f"Which Python function {summary[0].lower()}{summary[1:].rstrip('.')}?",
                f"What function implements: {summary.rstrip('.')}?",
                f"Which method in the codebase handles: {summary.rstrip('.')}?",
            ))
            ans = func_name
        elif r < 0.80:
            q = rng.choice((
                f"What does {func_name} do?",
                f"Explain what {short_name} in {target.file} does.",
                f"What is the purpose of {func_name}?",
            ))
            ans = summary
        else:
            q = rng.choice((
                f"What is the function signature of {func_name}?",
                f"How is {short_name} defined in {target.file}?",
            ))
            ans = first_line

        candidates = [target, *rng.sample(distractor_pool, min(14, len(distractor_pool)))]
        index = build_chunk_index(candidates)
        slots = list(retrieve_chunks(index, q, k=k_slots))
        rng.shuffle(slots)
        hit = next((j for j, c in enumerate(slots) if c.file == target.file and c.text == target.text), None)
        if hit is None:
            continue

        examples.append(
            GroundedExample(
                question=q,
                slots=tuple(slots),
                target_parts=(" ", CiteRef(hit), f" {ans}", UnlockRef()),
                kind="single",
            )
        )

    return examples


def load_dolly_examples(
    split: str = "train",
    *,
    max_examples: int = 2000,
    k_slots: int = 8,
    seed: int = 71,
) -> list[GroundedExample]:
    """Build grounded closed-QA / extraction examples from Databricks Dolly 15k."""
    from datasets import load_dataset

    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    rows = [
        r for r in ds
        if r["category"] in ("closed_qa", "information_extraction")
        and r["context"].strip()
        and r["response"].strip()
        and len(r["response"]) <= 240
    ]
    rng = random.Random(seed)
    rng.shuffle(rows)
    cut = int(len(rows) * 0.9)
    rows = rows[:cut] if split == "train" else rows[cut:]

    distractor_pool: list[Chunk] = []
    for i, r in enumerate(rows[: min(400, len(rows))]):
        distractor_pool.extend(chunk_file(f"doc_{i}.md", r["context"], lines_per_chunk=6, stride=4)[:2])

    examples: list[GroundedExample] = []
    for i, r in enumerate(rows):
        if len(examples) >= max_examples:
            break
        fname = f"dolly_{i}.md"
        doc_chunks = chunk_sentences(fname, r["context"])
        if not doc_chunks:
            continue
        all_chunks = doc_chunks + rng.sample(distractor_pool, min(10, len(distractor_pool)))
        index = build_chunk_index(all_chunks)
        slots = list(retrieve_chunks(index, r["instruction"], k=k_slots))
        if not slots:
            continue
        rng.shuffle(slots)

        resp_words = set(r["response"].lower().split())
        best_idx = max(
            (j for j, c in enumerate(slots) if c.file == fname),
            key=lambda j: len(resp_words & set(slots[j].text.lower().split())),
            default=None,
        )
        if best_idx is None:
            continue

        examples.append(
            GroundedExample(
                question=r["instruction"].strip(),
                slots=tuple(slots),
                target_parts=(" ", CiteRef(best_idx), f" {r['response'].strip()}", UnlockRef()),
                kind="single",
            )
        )

    return examples


def load_sciq_examples(
    split: str = "train",
    *,
    max_examples: int = 2000,
    k_slots: int = 8,
    seed: int = 81,
) -> list[GroundedExample]:
    """Build grounded technical/science QA examples from AllenAI SciQ."""
    from datasets import load_dataset

    ds = load_dataset("allenai/sciq", split=split)
    rng = random.Random(seed)
    indices = [i for i in range(len(ds)) if ds[i]["support"].strip()]
    rng.shuffle(indices)

    distractor_pool = [
        Chunk(file=f"sci_{i}.md", line_start=1, line_end=1, text=ds[i]["support"].strip())
        for i in indices[: min(500, len(indices))]
    ]

    examples: list[GroundedExample] = []
    for i in indices:
        if len(examples) >= max_examples:
            break
        row = ds[i]
        target = Chunk(file=f"sciq_{i}.md", line_start=1, line_end=1, text=row["support"].strip())
        candidates = [target, *rng.sample(distractor_pool, min(12, len(distractor_pool)))]
        index = build_chunk_index(candidates)
        slots = list(retrieve_chunks(index, row["question"], k=k_slots))
        rng.shuffle(slots)
        hit = next((j for j, c in enumerate(slots) if c.file == target.file), None)
        if hit is None:
            continue
        examples.append(
            GroundedExample(
                question=row["question"].strip(),
                slots=tuple(slots),
                target_parts=(" ", CiteRef(hit), f" {row['correct_answer'].strip()}", UnlockRef()),
                kind="single",
            )
        )

    return examples


_NUM_RE = re.compile(r"\b(\d{1,5})\b")


def make_cross_domain_abstentions(
    source_examples: list[GroundedExample],
    *,
    n_examples: int = 4500,
    seed: int = 91,
) -> list[GroundedExample]:
    """Pair real questions with unrelated real (mostly code/web) chunks so code abstention generalizes."""
    rng = random.Random(seed)
    pool = [e for e in source_examples if e.slots]
    if len(pool) < 2:
        return []

    # Bias slot donors toward real code chunks (.py) so the model learns to abstain on code too.
    code_donors = [e for e in pool if any(c.file.endswith(".py") for c in e.slots)]
    out: list[GroundedExample] = []

    for _ in range(n_examples):
        q_ex = rng.choice(pool)
        if code_donors and rng.random() < 0.25:
            s_ex = rng.choice(code_donors)
        else:
            s_ex = rng.choice(pool)
        if q_ex is s_ex:
            continue
        # Ensure zero file overlap between the question's true slots and donor slots.
        q_files = {c.file for c in q_ex.slots}
        if any(c.file in q_files for c in s_ex.slots):
            continue
        slots = list(s_ex.slots)
        rng.shuffle(slots)
        out.append(
            GroundedExample(
                question=q_ex.question,
                slots=tuple(slots),
                target_parts=(ABSTAIN_TEXT,),
                kind="abstain",
            )
        )
    return out


def make_contradiction_examples(
    source_examples: list[GroundedExample],
    *,
    n_examples: int = 3500,
    seed: int = 92,
) -> list[GroundedExample]:
    """Clone real single-fact chunks with a mutated number into a 2nd slot to teach conflict detection."""
    rng = random.Random(seed)
    candidates = [
        e
        for e in source_examples
        if e.kind == "single"
        and len(e.slots) >= 2
        and len(e.target_parts) >= 3
        and isinstance(e.target_parts[1], CiteRef)
        and isinstance(e.target_parts[2], str)
    ]
    rng.shuffle(candidates)
    alt_prefixes = ("archive/", "legacy/", "v1/", "old_", "alt_")
    out: list[GroundedExample] = []

    for ex in candidates:
        if len(out) >= n_examples:
            break
        cite = ex.target_parts[1]
        assert isinstance(cite, CiteRef)
        ans = ex.target_parts[2].strip()
        m = _NUM_RE.search(ans)
        if not m:
            continue
        orig_str = m.group(1)
        orig_chunk = ex.slots[cite.slot_idx]
        if orig_str not in orig_chunk.text:
            continue

        orig_val = int(orig_str)
        delta = rng.choice((-3, -2, -1, 1, 2, 3, 5, 10, 20, 50))
        new_val = max(1, orig_val + delta)
        if new_val == orig_val:
            new_val = orig_val + 7
        new_str = str(new_val)

        alt_chunk = Chunk(
            file=f"{rng.choice(alt_prefixes)}{orig_chunk.file}",
            line_start=orig_chunk.line_start,
            line_end=orig_chunk.line_end,
            text=orig_chunk.text.replace(orig_str, new_str, 1),
        )
        alt_ans = ans.replace(orig_str, new_str, 1)

        # Replace one distractor slot with the conflicting chunk and shuffle all slots.
        distractors = [c for i, c in enumerate(ex.slots) if i != cite.slot_idx]
        new_slots = [orig_chunk, alt_chunk, *distractors[: len(ex.slots) - 2]]
        rng.shuffle(new_slots)

        k1 = new_slots.index(orig_chunk)
        k2 = new_slots.index(alt_chunk)
        # Cite in deterministic slot-index order? Better: random order (already shuffled) matching k1, k2.
        if rng.random() < 0.5:
            k1, k2 = k2, k1
            ans, alt_ans = alt_ans, ans

        out.append(
            GroundedExample(
                question=ex.question,
                slots=tuple(new_slots),
                target_parts=(
                    " ",
                    CiteRef(k1),
                    f" {ans}",
                    UnlockRef(),
                    " vs ",
                    CiteRef(k2),
                    f" {alt_ans}",
                    UnlockRef(),
                    " (conflicting sources)",
                ),
                kind="conflict",
            )
        )

    return out


def load_synthetic_examples(
    split: str = "train",
    *,
    max_examples: int = 512,
    k_slots: int = 8,
    seed: int = 42,
) -> list[GroundedExample]:
    """Fast zero-download synthetic grounded examples for local smoke testing."""
    from toy_pointer.world import Cite, make_world, sample_episode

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
