import json
from pathlib import Path

import pytest
import torch

from cckv import cli, lm, swap
from cckv.am import initialize
from cckv.demo import ByteTokenizer, tiny
from cckv.evaluate import read_lines

DOC = "fixed prefix words\n\nAlpha one\n\nBeta two\n\nGamma three\n\nDelta four\n"


def test_cues_follow_the_same_anchor_and_keep_options_fixed():
    dst, probes = swap.make_pair(DOC, 1, 3, words=1)
    assert dst == "fixed prefix words\n\nGamma three\n\nBeta two\n\nAlpha one\n\nDelta four\n"
    by_id = {(p["anchor"], p["direction"]): p for p in probes}
    after, before = by_id[2, "after"], by_id[2, "before"]
    assert '"two"' in after["question"] and (after["old"], after["new"]) == ("Gamma", "Alpha")
    assert '"Beta"' in before["question"] and (before["old"], before["new"]) == ("one", "three")
    assert len(probes) == 8
    first, second = swap.presentations(after)
    assert "A. Gamma\nB. Alpha" in first and "A. Alpha\nB. Gamma" in second
    with pytest.raises(ValueError):
        swap.make_pair("A\n\nB", 0, 1)
    with pytest.raises(ValueError):
        swap.make_pair("A\n\nB\n\nB\n\nD", 1, 2)


def test_preference_change_even_without_top_choice_flip():
    # Positive preference for y on both caches. The shift to y' counts as a win.
    result = swap.paired_score(4, -2, 3, -1)
    assert result == {"s_D": 6, "s_pi": 4, "d": 2, "score": 1}
    assert swap.paired_score(14, 8, -1, -5) == result  # independent fixed label biases
    assert swap.paired_score(1, 0, 4, 0)["score"] == 0
    assert swap.paired_score(3, 1, -2, -4)["score"] == 0.5
    with pytest.raises(ValueError):
        swap.paired_score(0, 1, float("nan"), 0)
    with pytest.raises(ValueError):
        swap.summarize([])


def test_recompute_rate_from_four_raw_gaps(capsys):
    f = Path(__file__).resolve().parents[1] / "examples" / "gaps.jsonl"
    cli.main(["swap-rate", str(f)])
    assert json.loads(capsys.readouterr().out) == {
        "questions": 3,
        "toward_new": 1,
        "toward_old": 1,
        "ties": 1,
        "swap_follow_pct": 50,
    }
    rows = read_lines(f)
    rows[0]["score"] = 0
    assert swap.summarize(rows[:2])["swap_follow_pct"] == 75
    assert lm.head_tail(list(range(10)), 5) == [0, 1, 2, 8, 9]


@pytest.mark.parametrize("family", ["qwen3", "olmo3"])
def test_swap_cli_on_native_kv_and_whole(tmp_path, monkeypatch, capsys, family):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model, tok = tiny(family), ByteTokenizer()
    monkeypatch.setattr(cli.lm, "load", lambda *_: (model, tok))
    src, pair, out = tmp_path / "source", tmp_path / "pair", tmp_path / "scores.jsonl"
    src.write_text(DOC)
    cli.main(["swap-prepare", str(src), "--left", "1", "--right", "3", "--out", str(pair)])
    args = ["swap", str(pair), "--require-prefix", "--out", str(out)]
    paths = []
    for side in ("original", "swapped"):
        z = initialize(model, tok, (pair / f"{side}.txt").read_text(), 0.15, method="first")
        path = tmp_path / f"{side}.safetensors"
        z.save(path)
        paths.append(str(path))
    cli.main([*args, "--cache", *paths])
    rows = read_lines(out)
    assert len(rows) == 8 and all(r["d"] == 0 for r in rows)
    assert swap.summarize(rows)["swap_follow_pct"] == 50
    cli.main([*args, "--whole"])
    rows = read_lines(out)
    assert any(r["d"] != 0 for r in rows)
    # Check the four logit differences against ordinary full-text prefill on Qwen.
    if family == "qwen3":
        direct = []
        for side in ("original", "swapped"):
            ids = tok.encode((pair / f"{side}.txt").read_text())
            for prompt in swap.presentations(rows[0]):
                logits = model(
                    input_ids=torch.tensor([ids + swap.prompt_ids(tok, prompt)])
                ).logits
                direct.append(float(logits[0, -1, 65] - logits[0, -1, 66]))
        assert [rows[0][key] for key in swap.GAP_KEYS] == pytest.approx(direct, abs=1e-6)
    with pytest.raises(ValueError, match="First-k differs"):
        cli.main([*args, "--rho", "0.9", "--whole"])
