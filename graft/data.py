from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from graft.chunker import Chunk, build_chunk_index, chunk_file, chunk_sentences, retrieve_chunks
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


_CODE_MODULES = (
    "auth", "billing", "cache", "cli", "deploy", "engine", "gateway", "indexer",
    "ingest", "metrics", "model", "parser", "queue", "router", "scheduler", "server",
    "storage", "sync", "trainer", "worker",
)
_CODE_ORGS = ("acme", "nova", "qwen", "meta", "mistral", "hf", "internal", "core")
_CODE_MODELS = ("coder-0.5b", "mini-1.5b", "embed-v2", "pointer-v1", "base-3b", "fast-7b")
_CODE_REGIONS = ("us-east-1", "us-west-2", "eu-west-1", "eu-central-1", "ap-south-1")
_MISSING_SECRETS = (
    ("What is the database password for production?", "database password"),
    ("What Stripe API key is configured?", "stripe api key"),
    ("What is the Redis TLS certificate path?", "redis tls cert"),
    ("What AWS secret access key is used?", "aws secret key"),
    ("What is the default batch_norm_eps?", "batch_norm_eps"),
    ("What is the webhook signing secret?", "webhook signing secret"),
    ("What SMTP password is configured for alerts?", "smtp password"),
    ("What is the Kubernetes ingress IP address?", "ingress ip"),
)


def load_code_config_examples(
    split: str = "train",
    *,
    max_examples: int = 6000,
    k_slots: int = 8,
    seed: int = 101,
) -> list[GroundedExample]:
    """Generate realistic multi-file Python/YAML/TOML code & config QA + abstention examples."""
    rng = random.Random(seed if split == "train" else seed + 777)
    examples: list[GroundedExample] = []

    while len(examples) < max_examples:
        mods = rng.sample(_CODE_MODULES, 6)
        pkg = mods[0]
        cls_name = f"{mods[1].title()}Config"
        cli_file = f"{pkg}/{mods[2]}.py"
        cfg_file = f"{pkg}/{mods[1]}.py"
        yaml_file = f"deploy/{mods[3]}.yaml"
        toml_file = f"{mods[4]}.toml"
        srv_file = f"{pkg}/{mods[5]}.py"

        lr = rng.choice(("1e-4", "2e-4", "3e-4", "5e-4", "1e-3", "2e-5", "4e-5"))
        steps = str(rng.choice((500, 800, 1000, 1500, 2000, 3000, 5000)))
        bs = str(rng.choice((4, 8, 16, 32, 64)))
        model_id = f"{rng.choice(_CODE_ORGS)}/{rng.choice(_CODE_MODELS)}"
        k_val = str(rng.choice((4, 6, 8, 12, 16)))
        max_len = str(rng.choice((64, 96, 128, 256, 512)))
        timeout = str(rng.randint(10, 240))
        port = str(rng.randint(3000, 9999))
        workers = str(rng.choice((2, 4, 8, 16)))
        region = rng.choice(_CODE_REGIONS)
        replicas = str(rng.randint(2, 12))
        version = f"{rng.randint(0, 4)}.{rng.randint(0, 19)}.{rng.randint(0, 9)}"
        cache_ttl = str(rng.choice((60, 120, 300, 600, 900, 3600)))

        files = {
            cli_file: (
                "import argparse\n\n"
                "def build_parser():\n"
                "    parser = argparse.ArgumentParser()\n"
                f'    parser.add_argument("--steps", type=int, default={steps})\n'
                f'    parser.add_argument("--batch-size", type=int, default={bs})\n'
                f'    parser.add_argument("--lr", type=float, default={lr})\n'
                "    return parser\n"
            ),
            cfg_file: (
                "from dataclasses import dataclass\n\n"
                "@dataclass(frozen=True)\n"
                f"class {cls_name}:\n"
                f'    model_id: str = "{model_id}"\n'
                f"    k_slots: int = {k_val}\n"
                f"    max_span_len: int = {max_len}\n"
                f"    timeout_sec: int = {timeout}\n"
            ),
            yaml_file: (
                f"service: {mods[3]}\n"
                f"region: {region}\n"
                f"replicas: {replicas}\n"
                f"cache_ttl: {cache_ttl}\n"
                "healthcheck:\n"
                "  path: /healthz\n"
                "  interval: 15s\n"
            ),
            toml_file: (
                "[project]\n"
                f'name = "{mods[4]}"\n'
                f'version = "{version}"\n'
                'requires-python = ">=3.11"\n'
            ),
            srv_file: (
                "import logging\n\n"
                f'def start_{mods[5]}(host: str = "0.0.0.0", port: int = {port}, workers: int = {workers}):\n'
                "    logging.info('starting server')\n"
                "    return (host, port, workers)\n"
            ),
        }

        chunks: list[Chunk] = []
        for path, body in sorted(files.items()):
            chunks.extend(chunk_file(path, body, lines_per_chunk=6, stride=4))
        index = build_chunk_index(chunks)

        # Sample 4 grounded QA + 2 abstention questions per generated mini-repo.
        candidates = [
            (f"What is the default learning rate in {cli_file}?", lr, cli_file, lr),
            (f"What is the default batch size in {cli_file}?", bs, cli_file, f"default={bs}"),
            (f"What is the default steps count in {cli_file}?", steps, cli_file, f"default={steps}"),
            (f"Which model ID is used by default in {cls_name}?", model_id, cfg_file, model_id),
            (f"What is the default k_slots in {cls_name}?", k_val, cfg_file, f"k_slots: int = {k_val}"),
            (f"What is timeout_sec in {cls_name}?", timeout, cfg_file, f"timeout_sec: int = {timeout}"),
            (f"Which region is configured in {yaml_file}?", region, yaml_file, f"region: {region}"),
            (f"What is cache_ttl in {yaml_file}?", cache_ttl, yaml_file, f"cache_ttl: {cache_ttl}"),
            (f"What version is set in {toml_file}?", version, toml_file, version),
            (f"What default port does start_{mods[5]} use?", port, srv_file, f"port: int = {port}"),
            (f"How many default workers does start_{mods[5]} use?", workers, srv_file, f"workers: int = {workers}"),
        ]
        rng.shuffle(candidates)

        for q, ans, target_file, needle in candidates[:4]:
            if len(examples) >= max_examples:
                break
            slots = list(retrieve_chunks(index, q, k=k_slots))
            rng.shuffle(slots)
            hit_idx = next(
                (i for i, c in enumerate(slots) if c.file == target_file and needle in c.text),
                None,
            )
            if hit_idx is None:
                continue
            examples.append(
                GroundedExample(
                    question=q,
                    slots=tuple(slots),
                    target_parts=(" ", CiteRef(hit_idx), f" {ans}", UnlockRef()),
                    kind="single",
                )
            )

        for q_abs, _ in rng.sample(_MISSING_SECRETS, 2):
            if len(examples) >= max_examples:
                break
            slots = list(retrieve_chunks(index, q_abs, k=k_slots))
            if not slots:
                slots = rng.sample(chunks, min(k_slots, len(chunks)))
            rng.shuffle(slots)
            examples.append(
                GroundedExample(
                    question=q_abs,
                    slots=tuple(slots),
                    target_parts=(ABSTAIN_TEXT,),
                    kind="abstain",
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
