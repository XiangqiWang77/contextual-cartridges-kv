import pytest

from cckv.evaluate import score, token_f1


def test_question_metrics():
    row = {"options": ["10 kg", "20 kg"], "references": ["10 kg"]}
    assert score([dict(row, prediction="<answer>10 kg</answer>")], "accuracy") == 100
    assert score([dict(row, prediction="10 kg or 20 kg")], "accuracy") == 0
    assert token_f1("the tree tree", "tree") == pytest.approx(2 / 3)
    assert score([{"references": ["yes", "true"], "prediction": "YES"}], "f1") == 100
    assert score([dict(row, prediction="10 kg")], "chrf") == pytest.approx(100)


def test_seed_summary_and_question_alignment(tmp_path):
    from cckv.evaluate import write_lines
    from cckv.report import BUDGETS, summarize

    def write(s, r, q, p):
        write_lines(
            tmp_path / str(s) / "seb" / r / "am" / "predictions.jsonl",
            [{"question": q, "references": ["yes"], "prediction": p}],
        )

    for budget in BUDGETS:
        write(42, budget, "Q", "yes")
    write(43, "0.10", "Q", "no")
    write(44, "0.10", "Q", "yes")
    result = summarize([tmp_path], "f1", "seb", "am", draws=5)
    assert result["mean_at_10pct"] == pytest.approx(200 / 3)
    assert result["budget_mean"] == 100 and result["bootstrap_se"] == 0
    write(44, "0.10", "other", "yes")
    with pytest.raises(ValueError):
        summarize([tmp_path], "f1", "seb", "am", draws=5)
