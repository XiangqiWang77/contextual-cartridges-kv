"""Evaluation is deliberately separate from the unlabeled document pipeline."""

import json
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path
from statistics import mean

from sacrebleu.metrics import CHRF


def read_lines(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_lines(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as dest:
        for row in records:
            print(json.dumps(row, ensure_ascii=False), file=dest)


def extract(text):
    values = re.findall(r"<answer>(.*?)</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if len(values) > 1:
        return ""
    return (values[0] if values else text).strip()


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def token_f1(prediction, reference):
    def tokens(text):
        words = canonical(text).translate(str.maketrans("", "", string.punctuation)).split()
        return Counter(w for w in words if w not in {"a", "an", "the"})

    pred, gold = tokens(prediction), tokens(reference)
    if not pred or not gold:
        return float(bool(reference.strip()) and canonical(prediction) == canonical(reference))
    return 2 * (pred & gold).total() / (pred.total() + gold.total())


def option_accuracy(prediction, options, references):
    def clean(s):
        return canonical(re.sub(r"\*\*|__|`", "", s)).rstrip(".!?;:")

    text = clean(prediction)
    opts = [clean(x) for x in options]
    exact = [x for x in opts if x and x == text]
    matches = exact or [
        x for x in opts if x and re.search(r"(?<!\w)" + re.escape(x) + r"(?!\w)", text)
    ]
    return float(len(matches) == 1 and matches[0] in {clean(x) for x in references})


def score(rows, metric):
    if not rows:
        raise ValueError("No evaluation records")
    predictions = [extract(r["prediction"]) for r in rows]
    refs = [r["references"] for r in rows]
    if any(not isinstance(r, list) or not r for r in refs):
        raise ValueError("Each item needs references as a nonempty list")
    if metric == "chrf":
        if any(len(r) != 1 for r in refs):
            raise ValueError("Provide one English reference per sentence")
        return CHRF().corpus_score(predictions, [[r[0] for r in refs]]).score
    if metric == "accuracy":
        return 100 * mean(
            option_accuracy(p, row["options"], r) for p, r, row in zip(predictions, refs, rows)
        )
    if metric == "f1":
        return 100 * mean(max(token_f1(p, ref) for ref in r) for p, r in zip(predictions, refs))
    raise ValueError("Unknown metric")
