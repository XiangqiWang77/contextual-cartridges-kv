import random
from collections import Counter

import pytest

from cckv.demo import ByteTokenizer
from cckv.study import isolated, random_windows, synthesize_scart


def test_two_uniform_draws_in_order_and_cross_boundaries():
    n = 8013
    rng = random.Random(44)
    expected = []
    for _ in range(400):
        length = rng.randint(512, 4096)
        start = rng.randint(0, n - length)
        expected.append((start, start + length))
    actual = list(random_windows(n, 44, 400))
    assert actual == expected
    assert any(i < 2048 < j for i, j in actual)
    assert any(j - i > 2048 for i, j in actual)
    assert set(random_windows(5, 42, 500, 3, 5)) == {
        (0, 3),
        (1, 4),
        (2, 5),
        (0, 4),
        (1, 5),
        (0, 5),
    }


def test_short_documents_bounds_and_seed():
    assert list(random_windows(13, 1, 2)) == [(0, 13)] * 2
    assert all(512 <= end - start <= 900 for start, end in random_windows(900, 1, 30))
    for args in [(0, 1, 2), (5000, 1, 0), (5, 1, 1, 20, 1)]:
        with pytest.raises(ValueError):
            list(random_windows(*args))


def test_no_position_label_in_generator_or_teacher(fake_bank):
    doc, trace, prompts = "aabbccddeeff", [], []
    groups = isolated(ByteTokenizer(), doc, 42, 3, low=3, high=6)

    def turn(system, user, limit, sample):
        if sample:
            prompts.append(system)
            if len(prompts) == 2:
                return "", []
            return "Name?", [78]
        return "yes", [121, 101, 115]

    pool, counts = synthesize_scart(groups, turn, seed=42, trace=trace)
    assert counts["accepted"] == 2  # SCart preserves repeated questions.
    assert [s["item"] for s in trace] == [0, None, 1]
    for i, entry in enumerate(trace):
        ((start, end),) = entry["ranges"]
        assert prompts[i].split("<info>\n")[1].split("\n</info>")[0] == doc[start:end]
        if entry["item"] is not None:
            item = pool[entry["item"]]
            assert item.evidence == doc[start:end] and not item.passage_ids


def test_order_blindness_is_conditional_on_window_multiplicities():
    # P G U G V G and P G V G U G. G is as long as the largest allowed window.
    a, b = "PgggUgggVggg", "PgggVgggUggg"

    def counts(text, length):
        return Counter(text[i : i + length] for i in range(len(text) - length + 1))

    for n in (1, 2, 3):
        assert counts(a, n) == counts(b, n)
    assert counts("Puv", 2) != counts("Pvu", 2)
