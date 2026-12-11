from __future__ import annotations

import random
from dataclasses import dataclass

# Eval uses clean English-like names; train uses random strings so zero names can be memorized.
_EVAL_PREFIXES = (
    "cobalt", "zephyr", "kestrel", "aurora", "basalt", "cipher", "draco", "fable",
    "garnet", "helios", "indigo", "jasper", "kronos", "lynx", "mirage", "nimbus",
    "onyx", "polaris", "quasar", "raven", "solstice", "titan", "vortex", "wraith",
)
_EVAL_SUFFIXES = (
    "billing", "broker", "catalog", "daemon", "engine", "finder", "guard", "ingest",
    "ledger", "mapper", "notify", "oracle", "proxy", "router", "search", "worker",
)
_EVAL_OWNERS = (
    "nadia", "oscar", "priya", "quinn", "rafael", "soren", "tessa", "uma",
    "viktor", "wendy", "xavier", "yara", "zander", "freya", "mateo", "leila",
)
_EVAL_REGIONS = ("ca-west-1", "eu-north-1", "sa-east-1", "ap-south-2", "me-west-1")


@dataclass(frozen=True, slots=True)
class Cite:
    file: str
    line: int


@dataclass(frozen=True, slots=True)
class Episode:
    question: str
    parts: tuple[str | Cite, ...]
    kind: str  # "single" | "compare" | "abstain"


@dataclass(frozen=True, slots=True)
class ServiceRecord:
    name: str
    file: str
    port: int
    timeout: int
    memory: int
    retries: int
    owner: str
    region: str
    lines: dict[str, int]  # field -> 1-based line number


@dataclass(frozen=True, slots=True)
class World:
    files: dict[str, str]
    services: tuple[ServiceRecord, ...]
    split: str


_ALPHA = "abcdefghijklmnopqrstuvwxyz"


def _rand_word(rng: random.Random, lo: int, hi: int) -> str:
    return "".join(rng.choice(_ALPHA) for _ in range(rng.randint(lo, hi)))


def _rand_train_service(rng: random.Random, use_tag: bool) -> str:
    tag = f"-{rng.randint(2, 99)}" if use_tag else ""
    return f"{_rand_word(rng, 3, 7)}-{_rand_word(rng, 3, 7)}{tag}"


def _rand_train_region(rng: random.Random) -> str:
    return f"{_rand_word(rng, 2, 2)}-{_rand_word(rng, 4, 6)}-{rng.randint(1, 9)}"


def make_world(rng: random.Random, n_files: int = 40, split: str = "train") -> World:
    used_names: set[str] = set()
    files: dict[str, str] = {}
    services: list[ServiceRecord] = []

    while len(services) < n_files:
        use_tag = len(used_names) >= 120
        if split == "train":
            name = _rand_train_service(rng, use_tag or rng.random() < 0.2)
            owner = _rand_word(rng, 4, 8)
            region = _rand_train_region(rng)
        else:
            tag = f"-{rng.randint(2, 99)}" if use_tag else ""
            name = f"{rng.choice(_EVAL_PREFIXES)}-{rng.choice(_EVAL_SUFFIXES)}{tag}"
            owner = rng.choice(_EVAL_OWNERS)
            region = rng.choice(_EVAL_REGIONS)
        if name in used_names:
            continue
        used_names.add(name)

        path = f"services/{name}.md"
        port = rng.randint(1000, 9999)
        timeout = rng.randint(5, 300)
        memory = rng.choice((128, 256, 512, 768, 1024, 1536, 2048, 4096, 8192))
        retries = rng.randint(1, 9)

        fact_rows = [
            ("port", f"service {name} port is {port}"),
            ("timeout", f"service {name} timeout is {timeout}s"),
            ("memory", f"service {name} memory is {memory}MB"),
            ("retries", f"service {name} retries is {retries}"),
            ("owner", f"service {name} owner is {owner}"),
            ("region", f"service {name} region is {region}"),
        ]
        rng.shuffle(fact_rows)

        raw_lines = [f"# {name}", f"notes for {name}: deployed via automated pipeline"]
        field_lines: dict[str, int] = {}
        for field, text in fact_rows:
            raw_lines.append(text)
            field_lines[field] = len(raw_lines)
        raw_lines.append(f"audit for {name}: health checks enabled")

        files[path] = "\n".join(raw_lines) + "\n"
        services.append(
            ServiceRecord(
                name=name,
                file=path,
                port=port,
                timeout=timeout,
                memory=memory,
                retries=retries,
                owner=owner,
                region=region,
                lines=field_lines,
            )
        )

    return World(files=files, services=tuple(services), split=split)


def _sample_single(rng: random.Random, world: World) -> Episode:
    svc = rng.choice(world.services)
    field = rng.choice(("port", "timeout", "memory", "retries", "owner", "region"))
    cite = Cite(svc.file, svc.lines[field])
    match field:
        case "port":
            q = f"What port does {svc.name} use?"
            parts = (cite, f" {svc.name} uses port {svc.port}.")
        case "timeout":
            q = f"What is the timeout of {svc.name}?"
            parts = (cite, f" {svc.name} has timeout {svc.timeout}s.")
        case "memory":
            q = f"How much memory does {svc.name} use?"
            parts = (cite, f" {svc.name} uses {svc.memory}MB.")
        case "retries":
            q = f"How many retries does {svc.name} allow?"
            parts = (cite, f" {svc.name} allows {svc.retries} retries.")
        case "owner":
            q = f"Who owns {svc.name}?"
            parts = (cite, f" {svc.name} is owned by {svc.owner}.")
        case "region":
            q = f"Which region runs {svc.name}?"
            parts = (cite, f" {svc.name} runs in {svc.region}.")
    return Episode(question=q, parts=parts, kind="single")


def _sample_compare(rng: random.Random, world: World) -> Episode:
    svc_a, svc_b = rng.sample(world.services, 2)
    field, unit = rng.choice((("timeout", "s"), ("memory", "MB"), ("retries", "")))
    val_a = getattr(svc_a, field)
    val_b = getattr(svc_b, field)
    cite_a = Cite(svc_a.file, svc_a.lines[field])
    cite_b = Cite(svc_b.file, svc_b.lines[field])
    q = f"Which has higher {field}, {svc_a.name} or {svc_b.name}?"

    if val_a > val_b:
        verdict = f"{svc_a.name} is higher."
    elif val_b > val_a:
        verdict = f"{svc_b.name} is higher."
    else:
        verdict = "Both are equal."

    parts = (
        cite_a,
        f" {svc_a.name}: {val_a}{unit}; ",
        cite_b,
        f" {svc_b.name}: {val_b}{unit} -> {verdict}",
    )
    return Episode(question=q, parts=parts, kind="compare")


def _sample_abstain(rng: random.Random, world: World) -> Episode:
    existing = {s.name for s in world.services}
    use_tag = len(existing) >= 120
    while True:
        if world.split == "train":
            if rng.random() < 0.5:
                base = rng.choice(world.services).name.split("-")[0]
                missing = f"{base}-{_rand_word(rng, 3, 7)}"
            else:
                missing = _rand_train_service(rng, use_tag or rng.random() < 0.2)
        else:
            tag = f"-{rng.randint(2, 99)}" if use_tag else ""
            missing = f"{rng.choice(_EVAL_PREFIXES)}-{rng.choice(_EVAL_SUFFIXES)}{tag}"
        if missing not in existing:
            break
    field = rng.choice(("port", "timeout", "memory", "owner", "region"))
    q = {
        "port": f"What port does {missing} use?",
        "timeout": f"What is the timeout of {missing}?",
        "memory": f"How much memory does {missing} use?",
        "owner": f"Who owns {missing}?",
        "region": f"Which region runs {missing}?",
    }[field]
    return Episode(question=q, parts=("Not found in files.",), kind="abstain")


def sample_episode(rng: random.Random, world: World) -> Episode:
    r = rng.random()
    if r < 0.45:
        return _sample_single(rng, world)
    if r < 0.80:
        return _sample_compare(rng, world)
    return _sample_abstain(rng, world)
