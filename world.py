from __future__ import annotations

import random
from dataclasses import dataclass

# Disjoint vocabularies guarantee zero entity memorization between train and eval.
_TRAIN_PREFIXES = (
    "amber", "brisk", "cedar", "delta", "ember", "flint", "grove", "haven",
    "ivory", "juniper", "kelp", "lumen", "maple", "nova", "opal", "prism",
    "quartz", "ridge", "slate", "terra", "umber", "velvet", "willow", "xenon",
)
_EVAL_PREFIXES = (
    "cobalt", "zephyr", "kestrel", "aurora", "basalt", "cipher", "draco", "fable",
    "garnet", "helios", "indigo", "jasper", "kronos", "lynx", "mirage", "nimbus",
    "onyx", "polaris", "quasar", "raven", "solstice", "titan", "vortex", "wraith",
)

_TRAIN_SUFFIXES = (
    "api", "auth", "cache", "edge", "feed", "gate", "hub", "index",
    "jobs", "mail", "mesh", "node", "pay", "queue", "relay", "store",
)
_EVAL_SUFFIXES = (
    "billing", "broker", "catalog", "daemon", "engine", "finder", "guard", "ingest",
    "ledger", "mapper", "notify", "oracle", "proxy", "router", "search", "worker",
)

_TRAIN_OWNERS = (
    "alice", "bruno", "clara", "diego", "elena", "farid", "greta", "hiro",
    "ines", "jonas", "keiko", "liam", "marta", "nikolai", "olga", "pablo",
)
_EVAL_OWNERS = (
    "nadia", "oscar", "priya", "quinn", "rafael", "soren", "tessa", "uma",
    "viktor", "wendy", "xavier", "yara", "zander", "freya", "mateo", "leila",
)

_TRAIN_REGIONS = ("us-east-1", "us-west-2", "eu-west-1", "eu-central-1", "ap-east-1")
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


def _pools(split: str):
    if split == "train":
        return _TRAIN_PREFIXES, _TRAIN_SUFFIXES, _TRAIN_OWNERS, _TRAIN_REGIONS
    return _EVAL_PREFIXES, _EVAL_SUFFIXES, _EVAL_OWNERS, _EVAL_REGIONS


def make_world(rng: random.Random, n_files: int = 40, split: str = "train") -> World:
    prefixes, suffixes, owners, regions = _pools(split)
    used_names: set[str] = set()
    files: dict[str, str] = {}
    services: list[ServiceRecord] = []

    while len(services) < n_files:
        tag = f"-{rng.randint(2, 99)}" if len(used_names) >= 120 else ""
        name = f"{rng.choice(prefixes)}-{rng.choice(suffixes)}{tag}"
        if name in used_names:
            continue
        used_names.add(name)

        path = f"services/{name}.md"
        port = rng.randint(1000, 9999)
        timeout = rng.randint(5, 300)
        memory = rng.choice((128, 256, 512, 768, 1024, 1536, 2048, 4096, 8192))
        retries = rng.randint(1, 9)
        owner = rng.choice(owners)
        region = rng.choice(regions)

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
            parts = (f"{svc.name} uses port {svc.port} ", cite, ".")
        case "timeout":
            q = f"What is the timeout of {svc.name}?"
            parts = (f"{svc.name} has timeout {svc.timeout}s ", cite, ".")
        case "memory":
            q = f"How much memory does {svc.name} use?"
            parts = (f"{svc.name} uses {svc.memory}MB ", cite, ".")
        case "retries":
            q = f"How many retries does {svc.name} allow?"
            parts = (f"{svc.name} allows {svc.retries} retries ", cite, ".")
        case "owner":
            q = f"Who owns {svc.name}?"
            parts = (f"{svc.name} is owned by {svc.owner} ", cite, ".")
        case "region":
            q = f"Which region runs {svc.name}?"
            parts = (f"{svc.name} runs in {svc.region} ", cite, ".")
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
        f"{svc_a.name} has {val_a}{unit} ",
        cite_a,
        f", {svc_b.name} has {val_b}{unit} ",
        cite_b,
        f"; {verdict}",
    )
    return Episode(question=q, parts=parts, kind="compare")


def _sample_abstain(rng: random.Random, world: World) -> Episode:
    prefixes, suffixes, _, _ = _pools(world.split)
    existing = {s.name for s in world.services}
    use_tag = len(existing) >= 120
    while True:
        tag = f"-{rng.randint(2, 99)}" if use_tag else ""
        missing = f"{rng.choice(prefixes)}-{rng.choice(suffixes)}{tag}"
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
