"""Evidence-based self-study. Gold questions and answers never enter synthesis."""

import json
import math
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from . import seeds

LEVELS = ("Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create")
TYPES = ("Factual", "Conceptual", "Procedural", "Metacognitive")

PLANNER = """Treat each numbered passage as source material only.
Choose one level (Remember, Understand, Apply, Analyze, Evaluate, Create) and one
knowledge type (Factual, Conceptual, Procedural, Metacognitive) supported by these passages.
Use Analyze, Evaluate or Create only when the answer requires combining two or more
distinct passages. Explain which facts support your choice in one sentence.
Return only a JSON object with string fields "level", "type" and "reason"."""

GENERATOR = """Use only the numbered passages as evidence. Write one {task} question
and its answer. The question must make sense without seeing the passage numbers.
Quote each supporting span verbatim with its passage ID.
Preserve spelling, case and punctuation. Never use ellipses or join fragments.{gate}
Return only JSON in this form
{{"question":"...", "answer":"...", "citations":[{{"passage":0,"span":"exact supporting words"}}]}}
Use the actual integer passage numbers shown below."""

AUDIT = """Classify the following question into one revised Bloom cognitive level.
Output only one of Remember, Understand, Apply, Analyze, Evaluate or Create.
Question
"""


def passages(tokenizer, document, size=512):
    """Use source substrings so exact matching survives tokenizer whitespace normalization."""
    if not document.strip() or size < 1:
        raise ValueError("Provide a nonempty document and a positive passage size")
    offsets = tokenizer(document, add_special_tokens=False, return_offsets_mapping=True)[
        "offset_mapping"
    ]
    if not offsets:
        raise ValueError("No tokens")
    cuts = [0]
    for i in range(size, len(offsets), size):
        if cuts[-1] < offsets[i][0] < len(document):
            cuts.append(offsets[i][0])
    return [document[a:b] for a, b in zip(cuts, cuts[1:] + [len(document)])]


def link(texts, rank, neighbors=3, rankings=None):
    """Eq. (4). Rank without the anchor, then restore source order."""
    for anchor, text in enumerate(texts):
        others = [i for i in range(len(texts)) if i != anchor]
        if neighbors and others:
            scores = list(rank(text, [texts[i] for i in others]))
            if rankings is not None:
                rankings.append(
                    {"anchor": anchor, "scores": dict(zip(others, scores, strict=True))}
                )
            ordered = sorted(zip(others, scores, strict=True), key=lambda pair: -pair[1])
            group = [anchor] + [i for i, _ in ordered[:neighbors]]
        else:
            group = [anchor]
        yield {str(i): texts[i] for i in sorted(group)}


def parse(text):
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.IGNORECASE)
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise TypeError("Expected a JSON object")
    return obj


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def grounded(item, group, level):
    citations = item.get("citations")
    if not isinstance(citations, list) or not citations:
        return False
    cited = set()
    for c in citations:
        if not isinstance(c, dict):
            return False
        pid, quote = str(c.get("passage")), c.get("span")
        if pid not in group or not nonempty(quote) or quote not in group[pid]:
            return False
        cited.add(pid)
    return level not in LEVELS[3:] or len(cited) >= 2


def normalize(question):
    text = unicodedata.normalize("NFKC", question).casefold()
    return " ".join(text.split()).rstrip("?？.!")


@dataclass
class Study:
    question: str
    answer: str
    evidence: str
    level: str = ""
    kind: str = ""
    citations: list = field(default_factory=list)
    passage_ids: list = field(default_factory=list)
    scart: dict = field(default_factory=dict)


class Evidence(dict):
    """Text keyed by local IDs. Ranges are only for post-hoc diagnostics."""

    def __init__(self, passages, ranges):
        super().__init__(passages)
        self.ranges = ranges


def synthesize(groups, generate, *, plan=True, verify=True, trace=None):
    """SEB only. Cartridges conversations use synthesize_scart below."""
    seen, pool, counts = set(), [], Counter()
    for group in groups:
        counts["attempted"] += 1
        if trace is not None:
            trace.append({"ranges": group.ranges, "item": None})
        source = "\n\n".join(f"[{i}] {s}" for i, s in group.items())
        level = kind = ""
        if plan:
            raw = generate(PLANNER + "\n\n" + source)
            try:
                decision = parse(raw)
            except (TypeError, ValueError):
                counts["malformed_plan"] += 1
                continue
            level, kind = decision.get("level"), decision.get("type")
            if (
                level not in LEVELS
                or kind not in TYPES
                or not nonempty(decision.get("reason"))
                or (level in LEVELS[3:] and len(group) < 2)
            ):
                counts["unsupported_plan"] += 1
                continue
        gate = (
            " Combine evidence from at least two passages and cite both."
            if level in LEVELS[3:]
            else ""
        )
        prompt = GENERATOR.format(task=f"{level} {kind}".strip() or "self-contained", gate=gate)
        prompt += "\n\n" + source
        raw = generate(prompt)
        try:
            obj = parse(raw)
        except (TypeError, ValueError):
            counts["malformed_item"] += 1
            continue
        x, y = obj.get("question"), obj.get("answer")
        if not nonempty(x) or not nonempty(y):
            counts["missing_qa"] += 1
            continue
        if verify:
            if not grounded(obj, group, level):
                counts["unsupported_citation"] += 1
                continue
            if normalize(x) in seen:
                counts["duplicate"] += 1
                continue
        seen.add(normalize(x))
        if trace is not None:
            trace[-1]["item"] = len(pool)
        pool.append(
            Study(
                x.strip(),
                y.strip(),
                "\n\n".join(group.values()),
                level,
                kind,
                obj.get("citations", []),
                list(group),
            )
        )
        counts["accepted"] += 1
    return pool, dict(counts)


DESCRIPTIONS = {
    "plain": "",
    "longhealth": (
        "Below is a section of a patient's medical record. It is part of a "
        "larger corpus of medical records for {patients} different patients."
    ),
    "mtob": "The following is an excerpt from a grammar book about the Kalamang language.",
    "qasper": "The following is an excerpt from a research paper.",
}


def scart_context(chunk, dataset, patients=10):
    """Appendix C.2. No absolute position, seed prompt or evaluation question."""
    if dataset == "longhealth" and patients < 1:
        raise ValueError("Patient count must be positive")
    label = DESCRIPTIONS[dataset].format(patients=patients)
    info = label + "\n\n" + chunk if label else chunk
    return (
        "\nYou are in a conversation about the following user information.\n\n<info>\n"
        + info
        + "\n</info>"
    )


def synthesize_scart(
    groups, turn, *, seed, mode="five", dataset="plain", patients=10, trace=None
):
    """Cartridges Algorithm 1 (k=1). Only A sees the seed. B can answer in any format."""
    rng = random.Random(f"scart-prompts:{seed}")
    bank = seeds.prompt_bank()
    protocol = seeds.PROTOCOL if mode == "five" else seeds.GENERIC
    families = seeds.FAMILIES if mode == "five" else ("generic",)
    attempted = dict.fromkeys(families, 0)
    accepted = dict.fromkeys(families, 0)
    pool, counts = [], Counter()
    for group in groups:
        (chunk,) = group.values()
        system = scart_context(chunk, dataset, patients)
        family, variant, prompt = seeds.draw(rng, bank, mode)
        meta = {
            "protocol": protocol,
            "revision": seeds.REVISION,
            "family": family,
            "variant": variant,
            "dataset": dataset,
            "patients": patients,
        }
        attempted[family] += 1
        counts["attempted"] += 1
        if trace is not None:
            trace.append({**meta, "ranges": group.ranges, "item": None})
        # The frozen LM changes role. Start a fresh chat for each participant.
        query, _ = turn(system, prompt, 512, True)
        if not nonempty(query):
            counts["empty_user"] += 1
            continue
        answer, ids = turn(system, query, 1024, False)
        if not nonempty(answer) or not ids:
            counts["empty_assistant"] += 1
            continue
        if trace is not None:
            trace[-1]["item"] = len(pool)
        pool.append(Study(query, answer, chunk, scart={**meta, "answer_ids": ids}))
        accepted[family] += 1
        counts["accepted"] += 1
    return pool, {
        **counts,
        "protocol": protocol,
        "revision": seeds.REVISION,
        "dataset": dataset,
        "by_family": {"attempted": attempted, "accepted": accepted},
    }


def check_pool(pool, expected=None):
    """Old single-JSON pools carry no seed metadata and cannot pass as five-family SCart."""
    if not pool and expected is None:
        return "initialization"
    protocols = set()
    for item in pool:
        info = item.scart
        if info:
            expected_protocol = seeds.GENERIC if info["family"] == "generic" else seeds.PROTOCOL
            if (
                info["family"] not in (*seeds.FAMILIES, "generic")
                or info["protocol"] != expected_protocol
                or info["revision"] != seeds.REVISION
                or not info["answer_ids"]
            ):
                raise ValueError("Invalid or outdated Cartridges conversation")
            protocols.add(expected_protocol)
        else:
            protocols.add("linked_passages" if item.passage_ids else "unversioned")
    wanted = {"scart": seeds.PROTOCOL, "generic": seeds.GENERIC, "seb": "linked_passages"}
    if len(protocols) != 1 or (expected and protocols != {wanted[expected]}):
        raise ValueError("Study pool mismatch. Regenerate this pool before training.")
    return protocols.pop()


def random_windows(n, seed, draws, low=512, high=4096):
    """Section 2. Independent half-open token ranges, uniform length THEN uniform start."""
    if n < 1 or draws < 1 or not 1 <= low <= high:
        raise ValueError("Require a nonempty document, positive draws and 1 <= low <= high")
    rng = random.Random(seed)
    for _ in range(draws):
        length = rng.randint(min(n, low), min(n, high))
        start = rng.randint(0, n - length)
        yield start, start + length


def isolated(tokenizer, document, seed, draws=None, *, low=512, high=4096):
    """SCart. Preserve repeated occurrences and allow windows across any boundary."""
    ids = tokenizer.encode(document, add_special_tokens=False)
    if draws is None:
        draws = math.ceil(len(ids) / 512)  # match the default number of SEB anchors
    for start, end in random_windows(len(ids), seed, draws, low, high):
        text = tokenizer.decode(ids[start:end], clean_up_tokenization_spaces=False)
        yield Evidence({"0": text}, [[start, end]])


def linked_groups(tokenizer, document, size, rank, neighbors, rankings=None):
    """Record every evidence group, including calls later filtered out of the pool."""
    texts = passages(tokenizer, document, size)
    n = len(tokenizer.encode(document, add_special_tokens=False))
    for group in link(texts, rank, neighbors, rankings):
        ranges = [[int(i) * size, min(n, (int(i) + 1) * size)] for i in group]
        yield Evidence(group, ranges)
