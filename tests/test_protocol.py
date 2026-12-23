"""Small, deterministic checks for the paper's synthesis and evaluation budgets."""

import hashlib
import json
import random

import pytest

from cckv import cli, diagnostics, study
from cckv.demo import ByteTokenizer
from cckv.evaluate import read_lines


class Tokenizer(ByteTokenizer):
    def __call__(self, s, **kwargs):
        return {"offset_mapping": [(i, i + 1) for i in range(len(s))]}


@pytest.mark.parametrize("n", [1, 4800, 10000, 490000])
def test_sampling_budget_is_independent_of_document_length(n):
    tok, text = Tokenizer(), "a" * n
    assert sum(1 for _ in study.isolated(tok, text, 42)) == 250
    anchors = [g.anchor for g in study.linked_groups(tok, text, 512, None, 0, seed=44)]
    rng = random.Random(44)
    assert anchors == [rng.randrange((n + 511) // 512) for _ in range(250)]


@pytest.mark.parametrize("dataset,k", [("longhealth", 4), ("qasper", 3), ("mtob", 3)])
def test_paper_run_draws_before_filtering(tmp_path, monkeypatch, capsys, dataset, k):
    src, out, trace = [tmp_path / name for name in ("doc", "pool", "trace")]
    src.write_text("a" * 512 * 6)
    (tmp_path / "dataset.json").write_text(json.dumps({"dataset": dataset}))
    monkeypatch.setattr(cli.lm, "load", lambda *_: (None, Tokenizer()))
    ranked = []

    def rank(q, candidates):
        ranked.append(q)
        return list(range(len(candidates)))

    monkeypatch.setattr(cli.lm, "Reranker", lambda *_: rank)
    prompts = []

    def generate(model, tok, prompt):
        prompts.append(prompt)
        if len(prompts) % 2:
            return json.dumps({"level": "Remember", "type": "Factual", "reason": "fact"})
        return json.dumps(
            {
                "question": "Letter?",
                "answer": "a",
                "citations": [{"passage": 5, "span": "a"}],
            }
        )

    monkeypatch.setattr(cli.lm, "complete", generate)
    cli.main(["study", str(src), "--trace", str(trace), "--out", str(out)])
    counts = json.loads(capsys.readouterr().out)
    calls = read_lines(trace)
    assert counts["draws"] == counts["attempted"] == len(calls) == 250
    assert len(prompts) == 500 and len(ranked) == 6
    assert counts["accepted"] == len(read_lines(out)) == 1
    assert counts["rejected"] == counts["duplicate"] == 249
    assert counts["neighbors"] == k and counts["dataset"] == dataset
    assert hashlib.sha256(out.read_bytes()).hexdigest() == counts["pool_sha256"]
    rng = random.Random(42)
    assert [r["anchor"] for r in calls] == [rng.randrange(6) for _ in range(250)]
    assert [r["item"] for r in calls] == [0] + [None] * 249
    for row in calls:
        assert len(row["ranges"]) == k + 1
        assert row["ranges"] == sorted(row["ranges"])
        assert row["anchor"] * 512 in {i for i, _ in row["ranges"]}


def test_draw_override_and_rankings_do_not_change_samples():
    ranks = []

    def draw(seed, rankings=None):
        return list(
            study.linked_groups(
                Tokenizer(),
                "abcdefgh",
                1,
                lambda a, others: range(len(others)),
                3,
                rankings,
                seed=seed,
                draws=2,
            )
        )

    groups = draw(1, ranks)
    assert groups == draw(1) and groups != draw(3)
    assert len(groups) == 2 and [r["anchor"] for r in ranks] == list(range(8))
    with pytest.raises(ValueError):
        list(study.linked_groups(Tokenizer(), "x", 1, None, 0, draws=0))


def test_mtob_best_vs_average_and_question_only_ranking():
    sample = [{"question": "target", "answer": "abcdef"}]
    sample += [{"question": "target", "answer": "xyz"} for _ in range(4)]
    sample += [{"question": "prompt", "answer": "abcdef"} for _ in range(245)]
    rows = [{"question": "prompt", "audit_question": "target", "references": ["abcdef"]}]
    result = diagnostics.answer_match(rows, sample)
    assert result["sample"] == 250 and result["draws"] == 5
    assert result["mean_chrf"] == pytest.approx(100)
    assert diagnostics.utility(rows, sample, "chrf")["top5_utility"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        diagnostics.answer_match(rows, sample[:-1])
