import json

import pytest
import torch

from cckv import cli, compare
from cckv import diagnostics as d
from cckv.am import initialize
from cckv.demo import ByteTokenizer, tiny
from cckv.distill import train
from cckv.evaluate import read_lines
from cckv.study import Study, link

QUESTIONS = [
    {
        "question": "First?",
        "n_tokens": 1200,
        "gold_passages": [0, 2],
        "references": ["red"],
        "prediction": "red",
    },
    {
        "question": "Last?",
        "n_tokens": 1200,
        "gold_passages": [2],
        "references": ["blue"],
        "prediction": "green",
    },
]
CALLS = [{"ranges": [[0, 512]], "item": 0}, {"ranges": [[1024, 1200]], "item": 1}]
POOL = [{"question": "First?", "answer": "red"}, {"question": "Last?", "answer": "blue"}]


def test_character_spans_paragraphs_and_unknown_offsets():
    doc = "x" * 511 + "Rose" + "x" * 600
    offsets = [(i, i + 1) for i in range(len(doc))]
    assert d.annotate(doc, offsets, {"gold_paragraphs": ["Rose"]})["gold_passages"] == [0, 1]
    assert d.annotate(doc, offsets, {"gold_spans": [[0, 512]]})["gold_passages"] == [0]
    for row in [
        {"gold_paragraphs": ["x"]},
        {"gold_spans": [[0, 3000]]},
        {"gold_passages": [4]},
        {},
    ]:
        with pytest.raises(ValueError):
            d.annotate(doc, offsets, row)


def test_never_together_is_different_from_invisible():
    r = d.split_report(QUESTIONS, CALLS, 0.15, "f1")
    assert r["outside_pct"] == 50 and r["view"] == 1
    assert r["splits"]["never"] == {"n": 1, "f1": 100}
    assert r["splits"]["seen"] == {"n": 1, "f1": 0}
    assert d.visible({"ranges": [[1, 1025]]}, 1200) == {1}
    extra = CALLS + [{"ranges": [[0, 512], [1024, 1200]], "item": None}]
    assert d.split_report(QUESTIONS, extra, 0.1)["splits"]["seen"]["n"] == 2


def test_audit_scores_use_different_pool_samples():
    sample = POOL + [{"question": "Other", "answer": "green"}] * 3
    assert d.utility(QUESTIONS, sample, "f1", sample=5)["top5_utility"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        d.utility(QUESTIONS, sample, "f1", sample=6)
    r = d.coverage(QUESTIONS, POOL, CALLS, [5, 5], "f1", budget=10)
    assert r["tokens_used"] == [10] * 5
    assert r["multiple"] == r["single"] == {"view": 1, "gold": 1}
    with pytest.raises(ValueError):
        d.coverage(QUESTIONS, POOL, CALLS, [5, 5], "f1", budget=20)
    with pytest.raises(ValueError):
        d.coverage(QUESTIONS, POOL, CALLS[::-1], [5, 5], "f1", budget=10)


def test_link_metrics_and_bloom_percentage_points():
    ranks = []
    list(
        link(
            ["one", "two", "three"],
            lambda s, _: [0, 1] if s == "one" else [1, 0],
            rankings=ranks,
        )
    )
    r = d.retrieval(QUESTIONS, json.loads(json.dumps(ranks)))
    assert r == {"anchor_questions": 2, "ndcg_at_10": 1, "recall_at_5": 1, "link_auroc": 1}
    assert d.auc([(1, True), (1, False)]) == 0.5
    ranks[0]["scores"][2] = -1
    assert 0 < d.retrieval(QUESTIONS, ranks)["ndcg_at_10"] < 1
    result = d.bloom_profile({"Remember": 2, "Analyze": 2}, {"Remember": 3, "Analyze": 1})
    assert result["tv_pp"] == 25


def test_scart_cli_uses_random_windows_and_separate_trace(tmp_path, monkeypatch, fake_bank):
    src, pool, log = [tmp_path / x for x in ("src", "qa", "trace")]
    src.write_text("abcde" * 1000)
    monkeypatch.setattr(cli.lm, "load", lambda *_: (None, ByteTokenizer()))
    monkeypatch.setattr(cli.lm, "generate_turn", lambda *a: ("ok", [111, 107]))
    for name in ("single", "scart"):
        cli.main(["study", str(src), "--pool", name, "--trace", str(log), "--out", str(pool)])
        rows, ranges = read_lines(pool), read_lines(log)
        assert len(rows) == len(ranges) == 250
        assert len({len(r["evidence"]) for r in rows}) > 1
        for i, row in enumerate(rows):
            a, b = ranges[i]["ranges"][0]
            assert row["evidence"] == src.read_text()[a:b]
            assert not row["passage_ids"] and "ranges" not in row
            assert row["scart"]["protocol"] == "scart-five-v1"


def test_measurements_preserve_training_and_use_completed_steps():
    torch.manual_seed(13)
    model, tok = tiny("qwen3"), ByteTokenizer()
    pool = [Study("A", "yes", "red"), Study("B", "no", "blue")]
    caches = [initialize(model, tok, "test text", 0.3, method="first") for _ in range(2)]
    log = []
    a = train(model, tok, caches[0], pool, steps=3, pack=15)
    b = train(model, tok, caches[1], pool, steps=3, pack=15, measure_every=2, log=log.append)
    assert a == b and [r["updates"] for r in log if "updates" in r] == [0, 2, 3]
    assert log[0]["probe_kd"] == pytest.approx(a[0])
    for x, y in zip(caches[0].parameters(), caches[1].parameters()):
        assert torch.equal(x, y)


def test_matched_thresholds_and_mismatched_streams():
    def run(init, values):
        return [{"init": init, "stream": "shared"}] + [
            {"updates": i, "probe_kd": v} for i, v in enumerate(values)
        ]

    first = run("first", [9, 7, 5, 4, 3])
    am = run("am", [6, 5, 3, 2, 1])
    result = compare.convergence(first, am, horizons=[1, 2, 4], final=4)
    assert result["speedup_1"] is None and result["hit_1"] == 0
    assert result["speedup_2"] == 2 and result["speedup_4"] == 2
    am[0]["stream"] = "changed"
    with pytest.raises(ValueError):
        compare.convergence(first, am, horizons=[1], final=4)


def test_best_single_selected_before_averaging_over_settings():
    def report(scores):
        return [
            {
                "metric": "f1",
                "questions": 10,
                "pool": p,
                "protocol": "scart-five-v1" if p == "single" else "linked_passages",
                "init": i,
                "by_budget": dict.fromkeys(compare.BUDGETS, s),
                "seeds_at_10pct": [s - 1, s, s + 1],
            }
            for (p, i), s in zip(compare.VARIANTS, scores)
        ]

    r = compare.across_settings([report([1, 3, 5, 7]), report([1, 5, 3, 7])])
    assert r["by_budget"]["0.10"]["best_single"] == 5
    assert r["by_budget"]["0.10"]["lead"] == 2
    assert 0 < r["welch_p"]["cartridges"] < 0.01
