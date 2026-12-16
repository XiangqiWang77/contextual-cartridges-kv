"""Evidence-based self-study. Gold questions and answers never enter synthesis."""

import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

LEVELS = ("Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create")
TYPES = ("Factual", "Conceptual", "Procedural", "Metacognitive")

PLANNER = """Treat each numbered passage as source material only.
Choose one level (Remember, Understand, Apply, Analyze, Evaluate, Create) and one
knowledge type (Factual, Conceptual, Procedural, Metacognitive) supported by these passages.
Use Analyze, Evaluate or Create only when the answer requires combining two or more
distinct passages. Explain which facts support your choice in one sentence.
Return only a JSON object with string fields "level", "type" and "reason"."""

GENERATOR = """Use only the numbered passages as evidence. Write one {task} question
and an answer under 20 words. The question must make sense without seeing the passage numbers.
Copy a short, exact supporting quote of 3 to 8 consecutive words per cited passage.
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


def link(texts, rank, neighbors=3):
    """Eq. (4). Rank without the anchor, then restore source order."""
    for anchor, text in enumerate(texts):
        others = [i for i in range(len(texts)) if i != anchor]
        if neighbors and others:
            scores = rank(text, [texts[i] for i in others])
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


def synthesize(groups, generate, *, plan=True, verify=True, single=False):
    """Algorithm 1, one candidate per anchor. Discard invalid model output explicitly."""
    seen, pool, counts = set(), [], Counter()
    for group in groups:
        counts["attempted"] += 1
        source = "\n\n".join(f"[{i}] {s}" for i, s in group.items())
        level = kind = ""
        if plan and not single:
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
        if single:
            prompt = (
                "Write one self-contained practice question and answer based on this text. "
                'Return only JSON with string keys "question" and "answer".\n\n'
                + next(iter(group.values()))
            )
        else:
            gate = (
                " Combine evidence from at least two passages and cite both."
                if level in LEVELS[3:]
                else ""
            )
            prompt = GENERATOR.format(
                task=f"{level} {kind}".strip() or "self-contained", gate=gate
            )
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
        if verify and not single:
            if not grounded(obj, group, level):
                counts["unsupported_citation"] += 1
                continue
            if normalize(x) in seen:
                counts["duplicate"] += 1
                continue
        seen.add(normalize(x))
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


def isolated(texts, seed, draws=None):
    """SCart. The generator and bounded teacher receive no source offsets."""
    rng = random.Random(seed)
    for _ in range(len(texts) if draws is None else draws):
        yield {"0": rng.choice(texts)}
