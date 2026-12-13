from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Sequence

from graft.chunker import Chunk, ChunkIndex, _terms, build_chunk_index, load_directory_chunks, retrieve_scored_chunks

if TYPE_CHECKING:
    from graft.model import QwenPointerLM

FieldType = Literal["str", "int", "float", "bool", "list[str]"]
ExtractionStatus = Literal["ok", "not_found", "parse_error", "conflict"]
DecodeMode = Literal["exact", "direct"]

_VALID_TYPES: frozenset[str] = frozenset({"str", "int", "float", "bool", "list[str]"})
_CITE_TAG_RE = re.compile(r"\[[^\[\]\s]+:\d+(?:-\d+)?\]")
_INT_RE = re.compile(
    r"(?<![a-zA-Z0-9_.-])(-?\d+(?:,\d{3})*)(?!\.\d)(?:(?=[/\s,;:.)%-]|$)|(?=(?:ms|s|rps|kb|mb|gb|tb)\b))",
    re.IGNORECASE,
)
_FLOAT_RE = re.compile(
    r"(?<![a-zA-Z0-9_.-])(-?\d+(?:,\d{3})*(?:\.\d+)?)(?:(?=[/\s,;:.)%-]|$)|(?=(?:ms|s|rps|kb|mb|gb|tb)\b))",
    re.IGNORECASE,
)
_LIST_SPLIT_RE = re.compile(r"(?:\s*(?:,|;|\band\b)\s*|\n+\s*(?:[-*•]\s*)?)")
_TRUTHY: frozenset[str] = frozenset({"true", "yes", "enabled", "1"})
_FALSY: frozenset[str] = frozenset({"false", "no", "disabled", "none", "0"})
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for", "from",
        "has", "have", "how", "in", "is", "it", "of", "on", "or", "per", "that",
        "the", "this", "to", "what", "when", "where", "which", "who", "why", "with",
    }
)


def compute_term_coverage(query: str, slots: Sequence[Chunk]) -> float:
    """Fraction of non-stopword query terms that appear in at least one retrieved slot."""
    q_terms = {t for t in _terms(query) if len(t) > 1 and t not in _STOPWORDS}
    if not q_terms:
        return 1.0 if slots else 0.0
    slot_terms: set[str] = set()
    for c in slots:
        slot_terms.update(_terms(f"{c.file} {c.context} {c.text}"))
    return len(q_terms & slot_terms) / len(q_terms)


@dataclass(frozen=True, slots=True)
class FieldSpec:
    name: str
    query: str
    type: FieldType = "str"
    required: bool = False
    default: Any = None
    min_score: float = 0.0
    min_coverage: float = 0.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("FieldSpec.name must be non-empty")
        if not self.query.strip():
            raise ValueError(f"FieldSpec({self.name!r}).query must be non-empty")
        if self.type not in _VALID_TYPES:
            raise ValueError(f"Unsupported field type {self.type!r}; expected one of {sorted(_VALID_TYPES)}")


@dataclass(frozen=True, slots=True)
class ExtractionOption:
    value: Any
    raw_text: str
    citation: str
    status: ExtractionStatus
    pointer_prob: float
    read_prob: float
    min_token_prob: float
    excerpt: str = ""


@dataclass(frozen=True, slots=True)
class FieldExtraction:
    name: str
    value: Any
    raw_text: str
    citations: tuple[str, ...]
    status: ExtractionStatus
    bm25_score: float
    term_coverage: float
    read_ms: float
    gen_ms: float
    ctx_tokens: int
    confidence: float = 1.0
    conflict_prob: float = 0.0
    options: tuple[ExtractionOption, ...] = ()
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    fields: tuple[FieldExtraction, ...]
    corpus_files: int = 0
    corpus_bytes: int = 0

    @property
    def data(self) -> dict[str, Any]:
        return {f.name: f.value for f in self.fields}

    def failures(self, schema: Sequence[FieldSpec]) -> tuple[str, ...]:
        required_map = {s.name: s.required for s in schema}
        bad: list[str] = []
        for f in self.fields:
            if f.status == "parse_error":
                bad.append(f"{f.name}: parse_error ({f.raw_text!r})")
            elif f.status == "conflict":
                bad.append(f"{f.name}: conflict ({f.raw_text!r})")
            elif f.status == "not_found" and required_map.get(f.name, False):
                bad.append(f"{f.name}: required field not_found")
        return tuple(bad)

    def to_dict(self, *, include_provenance: bool = True) -> dict[str, Any]:
        if not include_provenance:
            return self.data
        return {
            "data": self.data,
            "provenance": {
                f.name: {
                    "status": f.status,
                    "confidence": round(f.confidence, 4),
                    "conflict_prob": round(f.conflict_prob, 4),
                    "citations": list(f.citations),
                    "raw": f.raw_text,
                    "options": [
                        {
                            "value": o.value,
                            "citation": o.citation,
                            "status": o.status,
                            "pointer_prob": round(o.pointer_prob, 4),
                            "read_prob": round(o.read_prob, 4),
                            "min_token_prob": round(o.min_token_prob, 4),
                            **({"excerpt": o.excerpt} if o.excerpt else {}),
                        }
                        for o in f.options
                    ],
                    **({"reason": f.reason} if f.reason else {}),
                    "bm25_score": round(f.bm25_score, 3),
                    "term_coverage": round(f.term_coverage, 3),
                    "read_ms": round(f.read_ms, 2),
                    "gen_ms": round(f.gen_ms, 1),
                    "ctx_tokens": f.ctx_tokens,
                }
                for f in self.fields
            },
            "stats": {
                "corpus_files": self.corpus_files,
                "corpus_bytes": self.corpus_bytes,
                "total_read_ms": round(sum(f.read_ms for f in self.fields), 2),
                "total_gen_ms": round(sum(f.gen_ms for f in self.fields), 1),
                "total_ctx_tokens": sum(f.ctx_tokens for f in self.fields),
            },
        }

    def to_json(self, *, include_provenance: bool = True, indent: int = 2) -> str:
        return json.dumps(self.to_dict(include_provenance=include_provenance), indent=indent)


def strip_citations(raw_text: str, citations: Sequence[str] = ()) -> str:
    cleaned = raw_text
    for cite in citations:
        cleaned = cleaned.replace(cite, " ")
    cleaned = _CITE_TAG_RE.sub(" ", cleaned)
    return " ".join(cleaned.split()).strip()


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def find_answer_sentence(excerpt: str, answer: str) -> str | None:
    """Deterministically locate the sentence in `excerpt` that contains `answer`."""
    ans = strip_citations(answer).strip(" .,:;\"'`")
    if not excerpt.strip() or not ans:
        return None
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(excerpt.strip()) if s.strip()]
    if not sents:
        return None

    ans_lower = ans.lower()
    for s in sents:
        if ans_lower in s.lower():
            return s

    # Fallback: rank sentences by content-token + digit overlap with the answer.
    ans_tokens = {t for t in _terms(ans) if t not in _STOPWORDS}
    if not ans_tokens:
        return None
    best_sent: str | None = None
    best_score = 0.0
    for s in sents:
        s_tokens = set(_terms(s))
        overlap = ans_tokens & s_tokens
        if not overlap:
            continue
        score = sum(2.0 if t.isdigit() else 1.0 for t in overlap) / sum(
            2.0 if t.isdigit() else 1.0 for t in ans_tokens
        )
        if score > best_score:
            best_score = score
            best_sent = s
    return best_sent if best_score >= 0.45 else None


def format_highlighted_excerpt(excerpt: str, answer: str, *, ansi: bool = True) -> str:
    """Render `excerpt` with the matched sentence (and exact answer span) highlighted deterministically."""
    target = find_answer_sentence(excerpt, answer)
    ans = strip_citations(answer).strip(" .,:;\"'`")
    if not target:
        return excerpt

    if ansi:
        dim, yellow, green, reset = "\033[2m", "\033[1;33m", "\033[1;92m", "\033[0m"
    else:
        dim, yellow, green, reset = "", ">>> ", "", " <<<"

    highlighted_sent = target
    if ans:
        m = re.search(re.escape(ans), target, flags=re.IGNORECASE)
        if m:
            if ansi:
                highlighted_sent = (
                    target[: m.start()] + green + target[m.start() : m.end()] + reset + yellow + target[m.end() :]
                )
            else:
                highlighted_sent = target[: m.start()] + "[" + target[m.start() : m.end()] + "]" + target[m.end() :]

    idx = excerpt.find(target)
    if idx < 0:
        return excerpt
    before = excerpt[:idx]
    after = excerpt[idx + len(target) :]
    if ansi:
        parts = []
        if before:
            parts.append(f"{dim}{before}{reset}")
        parts.append(f"{yellow}{highlighted_sent}{reset}")
        if after:
            parts.append(f"{dim}{after}{reset}")
        return "".join(parts)
    return f"{before}{yellow}{highlighted_sent}{reset}{after}"


def _norm_compare(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s$%.,/-]+", "", text.lower()).split()).strip(" .,:;")


def format_repl_answer(
    f: FieldExtraction,
    *,
    compact: bool = False,
    ansi: bool = True,
) -> str:
    """Format a FieldExtraction for interactive terminal REPL display."""
    red = "\033[1;31m" if ansi else ""
    red_bg = "\033[1;97;41m" if ansi else ""
    yellow = "\033[1;33m" if ansi else ""
    yellow_bg = "\033[1;30;43m" if ansi else ""
    purple = "\033[35m" if ansi else ""
    cyan = "\033[1;36m" if ansi else ""
    bold = "\033[1m" if ansi else ""
    dim = "\033[2m" if ansi else ""
    reset = "\033[0m" if ansi else ""

    total_ms = f.read_ms + f.gen_ms
    total_str = f"{total_ms / 1000:.2f}s" if total_ms >= 1000 else f"{total_ms:.0f}ms"
    lines: list[str] = []

    if f.status == "conflict":
        badge = f"{red_bg} CONFLICT {reset}" if ansi else "CONFLICT"
        lines.append(f"A> {badge} {purple}conf {f.confidence * 100:.0f}% · {total_str}{reset}")
        if f.reason:
            lines.append(f"   {f.reason}")
        for idx, opt in enumerate(f.options, 1):
            lines.append("")
            lines.append(
                f"   {cyan}[{idx}] {opt.citation}{reset} → {bold}{opt.raw_text}{reset} "
                f"{dim}(conf {opt.read_prob * 100:.0f}%){reset}"
            )
            if opt.excerpt:
                rendered = format_highlighted_excerpt(opt.excerpt, opt.raw_text, ansi=ansi)
                for line in rendered.splitlines():
                    lines.append(f"   {dim}|{reset} {line}")
        return "\n".join(lines)

    if f.status == "not_found":
        ans_display = f"{red}NOT FOUND{reset}" if compact else (f.raw_text or "Not found.")
    else:
        ans_display = f.raw_text
    lines.append(f"A> {ans_display}")

    if compact:
        lines.append(f"   {purple}conf {f.confidence * 100:.0f}% · {total_str}{reset}")
    else:
        lines.append(
            f"   (status={f.status}, conf={f.confidence:.2f}, rel={f.bm25_score:.2f}, "
            f"search+rerank={f.read_ms:.1f}ms, mlx={f.gen_ms:.0f}ms, ctx={f.ctx_tokens} toks)"
        )

    if not f.options:
        return "\n".join(lines)

    primary_cite = f.citations[0] if f.citations else f.options[0].citation
    primary = next((o for o in f.options if o.citation == primary_cite), f.options[0])
    primary_norm = _norm_compare(primary.raw_text)

    if primary.excerpt:
        rendered = format_highlighted_excerpt(primary.excerpt, primary.raw_text, ansi=ansi)
        lines.append(f"   {dim}--- {primary.citation} ---{reset}")
        for line in rendered.splitlines():
            lines.append(f"   {dim}|{reset} {line}")

    corroborating: list[str] = []
    differing: list[ExtractionOption] = []
    seen_cites = {primary.citation}
    for opt in f.options:
        if opt.citation in seen_cites:
            continue
        seen_cites.add(opt.citation)
        if _norm_compare(opt.raw_text) == primary_norm:
            corroborating.append(opt.citation)
        elif opt.read_prob >= 0.50:
            differing.append(opt)

    if corroborating:
        lines.append(f"   {dim}Corroborated by {', '.join(corroborating)}{reset}")

    if differing:
        tag_text = (
            f" ALSO CITED · conflict {f.conflict_prob * 100:.0f}% "
            if f.conflict_prob >= 0.15
            else " ALSO CITED "
        )
        badge = f"{yellow_bg}{tag_text}{reset}" if ansi else f"[{tag_text.strip()}]"
        for opt in differing:
            lines.append("")
            lines.append(
                f"   {badge} {yellow}{opt.citation}{reset} → {bold}{opt.raw_text}{reset} "
                f"{dim}(conf {opt.read_prob * 100:.0f}%){reset}"
            )
            if opt.excerpt:
                rendered = format_highlighted_excerpt(opt.excerpt, opt.raw_text, ansi=ansi)
                for line in rendered.splitlines():
                    lines.append(f"   {dim}|{reset} {line}")

    return "\n".join(lines)


def parse_value(
    raw_text: str,
    citations: Sequence[str],
    field_type: FieldType,
    *,
    default: Any = None,
) -> tuple[Any, ExtractionStatus]:
    """Deterministically parse a grounded model output into the requested typed value."""
    cleaned = strip_citations(raw_text, citations)
    if not citations or not cleaned or cleaned.lower().startswith("not found"):
        return default, "not_found"

    if field_type == "str":
        return cleaned.strip("`\"' "), "ok"

    if field_type == "int":
        m = _INT_RE.search(cleaned)
        if not m:
            return default, "parse_error"
        return int(m.group(1).replace(",", "")), "ok"

    if field_type == "float":
        m = _FLOAT_RE.search(cleaned)
        if not m:
            return default, "parse_error"
        return float(m.group(1).replace(",", "")), "ok"

    if field_type == "bool":
        tokens = re.findall(r"[a-z0-9]+", cleaned.lower())
        if tokens == ["on"]:
            return True, "ok"
        if tokens == ["off"]:
            return False, "ok"
        has_true = any(t in _TRUTHY for t in tokens)
        has_false = any(t in _FALSY for t in tokens)
        if has_true and not has_false:
            return True, "ok"
        if has_false and not has_true:
            return False, "ok"
        return default, "parse_error"

    if field_type == "list[str]":
        parts = _LIST_SPLIT_RE.split(cleaned)
        items: list[str] = []
        seen: set[str] = set()
        for part in parts:
            item = part.strip(" \t\r\n`\"'•-*.")
            if item and item not in seen:
                seen.add(item)
                items.append(item)
        if not items:
            return default, "parse_error"
        return items, "ok"

    raise ValueError(f"Unsupported field type: {field_type!r}")


def schema_from_raw(raw: Any) -> tuple[FieldSpec, ...]:
    items = raw["fields"] if isinstance(raw, dict) and "fields" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError("Schema must be a non-empty list of fields or {'fields': [...]}")
    return tuple(
        FieldSpec(
            name=item["name"],
            query=item["query"],
            type=item.get("type", "str"),
            required=bool(item.get("required", False)),
            default=item.get("default"),
            min_score=float(item.get("min_score", 0.0)),
            min_coverage=float(item.get("min_coverage", 0.0)),
        )
        for item in items
    )


def load_schema(path: Path) -> tuple[FieldSpec, ...]:
    return schema_from_raw(json.loads(path.read_text(encoding="utf-8")))


def extract(
    model: QwenPointerLM,
    tokenizer,
    index: ChunkIndex,
    schema: Sequence[FieldSpec],
    *,
    mode: DecodeMode = "exact",
    top_k: int = 3,
    check_conflicts: bool = True,
    conflict_threshold: float = 0.5,
    max_new_tokens: int = 64,
    min_score: float = 0.0,
    min_coverage: float = 0.0,
    corpus_files: int = 0,
    corpus_bytes: int = 0,
) -> ExtractionResult:
    """Run deterministic typed extraction: each field query -> BM25 -> pointer decode -> parser."""
    from graft.model import generate_graft, generate_joint_read

    results: list[FieldExtraction] = []

    for spec in schema:
        t0 = time.perf_counter()
        scored = retrieve_scored_chunks(index, spec.query, k=model.cfg.k_slots)
        read_ms = (time.perf_counter() - t0) * 1000
        slots = tuple(chunk for chunk, _ in scored)
        top_score = scored[0][1] if scored else 0.0
        coverage = compute_term_coverage(spec.query, slots)
        score_floor = max(min_score, spec.min_score)
        cov_floor = max(min_coverage, spec.min_coverage)

        if not scored or top_score < score_floor or coverage < cov_floor:
            results.append(
                FieldExtraction(
                    name=spec.name,
                    value=spec.default,
                    raw_text="",
                    citations=(),
                    status="not_found",
                    bm25_score=top_score,
                    term_coverage=coverage,
                    read_ms=read_ms,
                    gen_ms=0.0,
                    ctx_tokens=0,
                    confidence=1.0,
                )
            )
            continue

        t0 = time.perf_counter()
        if mode == "exact":
            jr, _ = generate_joint_read(
                model,
                tokenizer,
                index,
                spec.query,
                top_k=top_k,
                check_conflicts=check_conflicts,
                conflict_threshold=conflict_threshold,
                max_new_tokens=max_new_tokens,
                slots_override=slots,
            )
            gen_ms = (time.perf_counter() - t0) * 1000
            parsed_opts = tuple(
                ExtractionOption(
                    value=pv,
                    raw_text=o.raw_answer,
                    citation=o.citation,
                    status=ps,
                    pointer_prob=o.pointer_prob,
                    read_prob=o.read_prob,
                    min_token_prob=o.min_token_prob,
                    excerpt=o.excerpt,
                )
                for o in jr.options
                for pv, ps in (parse_value(f"{o.citation} {o.raw_answer}", (o.citation,), spec.type, default=spec.default),)
            )
            if jr.status == "conflict":
                value: Any = spec.default
                status: ExtractionStatus = "conflict"
            elif jr.status == "not_found":
                value = spec.default
                status = "not_found"
            else:
                value, status = parse_value(jr.answer.text, jr.answer.citations, spec.type, default=spec.default)
            results.append(
                FieldExtraction(
                    name=spec.name,
                    value=value,
                    raw_text=jr.answer.text,
                    citations=jr.answer.citations,
                    status=status,
                    bm25_score=top_score,
                    term_coverage=coverage,
                    read_ms=read_ms,
                    gen_ms=gen_ms,
                    ctx_tokens=jr.answer.prompt_tokens + jr.answer.generated_tokens,
                    confidence=jr.confidence,
                    conflict_prob=jr.conflict_prob,
                    options=parsed_opts,
                    reason=jr.reason,
                )
            )
        else:
            ans, _ = generate_graft(
                model,
                tokenizer,
                index,
                spec.query,
                max_new_tokens=max_new_tokens,
                slots_override=slots,
            )
            gen_ms = (time.perf_counter() - t0) * 1000
            value, status = parse_value(ans.text, ans.citations, spec.type, default=spec.default)
            results.append(
                FieldExtraction(
                    name=spec.name,
                    value=value,
                    raw_text=ans.text,
                    citations=ans.citations,
                    status=status,
                    bm25_score=top_score,
                    term_coverage=coverage,
                    read_ms=read_ms,
                    gen_ms=gen_ms,
                    ctx_tokens=ans.prompt_tokens + ans.generated_tokens,
                )
            )

    return ExtractionResult(
        fields=tuple(results),
        corpus_files=corpus_files,
        corpus_bytes=corpus_bytes,
    )


def _pick_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    import torch
    from transformers import AutoTokenizer

    from graft.model import GraftConfig, QwenPointerLM, config_from_adapter

    parser = argparse.ArgumentParser(description="Deterministic typed JSON extraction via QwenPointerLM")
    parser.add_argument("--dir", type=Path, required=True, help="Folder of code/markdown/text files")
    parser.add_argument("--schema", type=Path, required=True, help="JSON schema file defining typed field queries")
    parser.add_argument("--adapter", type=Path, default=Path("qwen_pointer_adapter.safetensors"))
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--lines-per-chunk", type=int, default=8)
    parser.add_argument("--stride", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--mode",
        choices=("exact", "direct"),
        default="exact",
        help="exact: 2-stage joint Locate-then-Read with confidences (default); direct: pure cross-attention decode",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of pointer-located snippets passed to Stage 2")
    parser.add_argument("--no-check-conflicts", action="store_true", help="Disable cross-file conflict detection probe")
    parser.add_argument("--conflict-threshold", type=float, default=0.5, help="P(conflict) threshold to flag a conflict")
    parser.add_argument("--min-score", type=float, default=0.0, help="Global minimum BM25 score to attempt extraction")
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.0,
        help="Global minimum fraction of query content terms required in retrieved slots (0.0-1.0)",
    )
    parser.add_argument("--data-only", action="store_true", help="Emit only the typed JSON data object")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any required/parse check fails")
    args = parser.parse_args()

    schema = load_schema(args.schema)
    device = _pick_device()
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    cfg = config_from_adapter(args.adapter, GraftConfig(model_id=args.model_id))
    print(f"Loading {cfg.model_id} + {args.adapter} on {device}...", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    model = QwenPointerLM(cfg).to(device=device, dtype=dtype)
    model.load_adapter(args.adapter)
    model.eval()

    t0 = time.perf_counter()
    chunks, n_files, total_bytes = load_directory_chunks(
        args.dir, lines_per_chunk=args.lines_per_chunk, stride=args.stride
    )
    index = build_chunk_index(chunks)
    print(
        f"Indexed {n_files} files | {len(index.chunks)} chunks | "
        f"{total_bytes:,}B in {(time.perf_counter() - t0) * 1000:.1f}ms",
        file=sys.stderr,
    )

    result = extract(
        model,
        tokenizer,
        index,
        schema,
        mode=args.mode,
        top_k=args.top_k,
        check_conflicts=not args.no_check_conflicts,
        conflict_threshold=args.conflict_threshold,
        max_new_tokens=args.max_new_tokens,
        min_score=args.min_score,
        min_coverage=args.min_coverage,
        corpus_files=n_files,
        corpus_bytes=total_bytes,
    )
    print(result.to_json(include_provenance=not args.data_only))

    if args.strict:
        failures = result.failures(schema)
        if failures:
            for msg in failures:
                print(f"STRICT FAILURE: {msg}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
