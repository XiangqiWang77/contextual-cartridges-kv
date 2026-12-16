import json

import pytest

from cckv.demo import ByteTokenizer
from cckv.study import grounded, isolated, link, passages, synthesize

GROUP = {"0": "Oak grew 3 cm.", "2": "Birch grew 8 cm."}
PLAN = {"level": "Analyze", "type": "Factual", "reason": "Compare the growth measurements."}
QA = {
    "question": "Which tree grew more?",
    "answer": "Birch",
    "citations": [
        {"passage": 0, "span": "Oak grew 3 cm."},
        {"passage": 2, "span": "Birch grew 8 cm."},
    ],
}


def test_link_scores_every_other_passage_and_sorts():
    texts = list("abcde")

    def rank(q, options):
        assert q not in options and len(options) == 4
        return [1, 3, 0, 2]

    out = list(link(texts, rank))
    assert len(out) == 5
    assert list(out[2]) == ["0", "1", "2", "4"]
    assert list(out[4].values()) == list("abde")


def test_quote_and_support_gate():
    assert grounded(QA, GROUP, "Analyze")
    assert not grounded(QA, {"0": GROUP["2"], "2": GROUP["0"]}, "Analyze")
    one = dict(QA, citations=QA["citations"][:1])
    assert grounded(one, GROUP, "Remember")
    assert not grounded(one, GROUP, "Create")


@pytest.mark.parametrize(
    "bad",
    [
        [],
        None,
        "garbage",
        [{}],
        [{"passage": 0, "span": " "}],
        [{"passage": 0, "span": "oak grew"}],
        [{"passage": 7, "span": "Oak"}],
    ],
)
def test_malformed_or_unmatched_citations(bad):
    assert not grounded(dict(QA, citations=bad), GROUP, "Remember")


def test_filtering_and_dedup_across_anchors():
    replies = iter(
        [
            PLAN,
            QA,
            PLAN,
            dict(QA, question="WHICH tree  grew MORE"),
            PLAN,
            dict(QA, citations=[]),
        ]
    )
    pool, counts = synthesize([GROUP] * 3, lambda _: json.dumps(next(replies)))
    assert len(pool) == 1 and pool[0].evidence == "\n\n".join(GROUP.values())
    assert counts == {"attempted": 3, "accepted": 1, "duplicate": 1, "unsupported_citation": 1}


def test_ablation_switches_and_bad_plans():
    prompts = []

    def generator(prompt):
        prompts.append(prompt)
        return json.dumps(dict(QA, citations=[]))

    pool, _ = synthesize([GROUP] * 2, generator, plan=False, verify=False)
    assert len(pool) == 2 and len(prompts) == 2
    assert "Analyze" not in prompts[0] and "citations" in prompts[0]
    assert synthesize([{"0": "x"}], lambda _: json.dumps(PLAN))[1]["unsupported_plan"] == 1
    assert synthesize([GROUP], lambda _: "bad json")[1]["malformed_plan"] == 1


def test_position_free_single_chunk_and_exact_source_substrings():
    raw = "a  b\nc"

    def tokenizer(text, **kwargs):
        return {"offset_mapping": [(0, 1), (3, 4), (5, 6)]}

    texts = passages(tokenizer, raw, 2)
    assert "".join(texts) == raw
    draws = list(isolated(ByteTokenizer(), raw, 42, 8))
    assert len(draws) == 8 and all(list(x) == ["0"] for x in draws)
