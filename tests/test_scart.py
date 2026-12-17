import hashlib
import json
import os
import random

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from cckv import lm, seeds, study
from cckv.am import initialize
from cckv.demo import ByteTokenizer, tiny
from cckv.distill import batches, teacher_target, train
from cckv.report import validate_scart


def test_official_bank_when_preloaded(monkeypatch):
    """No implicit network access in tests. See the reproduction guide to enable this check."""
    monkeypatch.setenv("CCKV_OFFLINE", "1")
    try:
        bank = seeds.prompt_bank()
    except FileNotFoundError:
        if os.getenv("CCKV_SEED_SOURCE"):
            raise
        pytest.skip(
            "Run python -m cckv.seeds before the suite to check the original prompt bank"
        )
    assert [len(bank[f]) for f in seeds.FAMILIES] == [12, 2, 3, 1, 1]
    # Digest includes the generic ablation, whitespace, punctuation and variant order.
    assert hashlib.sha256(json.dumps(bank, sort_keys=True).encode()).hexdigest() == (
        "6fa391ea06897b841bdca3a33312849792e1d50c2d548ed686690778efb3c15b"
    )


def test_bad_source_never_falls_back(tmp_path, monkeypatch):
    source = tmp_path / "resource"
    source.write_text("unverified")
    monkeypatch.setenv("CCKV_SEED_SOURCE", str(source))
    with pytest.raises(ValueError, match="revision"):
        seeds.prompt_bank()


def test_draw_family_before_variants(fake_bank):
    ref, gen = random.Random(80), random.Random(80)
    for _ in range(10000):
        family = ref.choices(
            ("structuring", "summarization", "question", "use_case", "creative"), k=1
        )[0]
        if family == "structuring":
            index = ref.choice(range(6)) * 2 + ref.choice(range(2))
        elif family == "use_case":
            index = 0
        else:
            index = ref.choice(range(len(fake_bank[family])))
        assert seeds.draw(gen, fake_bank) == (family, index, fake_bank[family][index])
    assert seeds.draw(gen, fake_bank, "generic") == ("generic", 0, "generic-0")


def test_two_chats_isolate_seed_and_keep_raw_answers(fake_bank):
    calls = []

    def turn(system, user, limit, sample):
        calls.append((system, user, limit, sample))
        text = "Give a list." if sample else "<section>42</section>\n"
        return text, ByteTokenizer().encode(text)

    traces = []
    pools = []
    for mode in ("five", "generic"):
        trace = []
        chunks = study.isolated(ByteTokenizer(), "abcdefg" * 1000, 1, 5)
        pool, counts = study.synthesize_scart(
            chunks, turn, seed=1, mode=mode, dataset="mtob", trace=trace
        )
        assert len(pool) == counts["accepted"] == 5
        assert all(r.answer == "<section>42</section>\n" and not r.passage_ids for r in pool)
        assert all(r.question == "Give a list." for r in pool)
        if mode == "five":
            assert set(counts["by_family"]["accepted"].values()) == {1}
        traces.append(trace)
        pools.append(pool)
    assert [r["ranges"] for r in traces[0]] == [r["ranges"] for r in traces[1]]
    for i in range(0, len(calls), 2):
        (sys_a, user_a, max_a, sample_a), (sys_b, user_b, max_b, sample_b) = calls[i : i + 2]
        assert sys_a == sys_b and "Kalamang" in sys_a and user_a not in sys_b
        assert user_b == "Give a list." and (max_a, max_b) == (512, 1024)
        assert sample_a and not sample_b
        assert (user_a == "generic-0") == (i >= 10)
    assert study.check_pool(pools[0], "scart") == seeds.PROTOCOL
    assert study.check_pool(pools[1], "generic") == seeds.GENERIC
    for pool in (pools[1], pools[0] + pools[1], [study.Study("q", "a", "e")]):
        with pytest.raises(ValueError):
            study.check_pool(pool, "scart")


@pytest.mark.parametrize(
    "dataset,label",
    [
        ("longhealth", "10 different patients"),
        ("mtob", "Kalamang"),
        ("qasper", "research paper"),
        ("plain", "<info>\nchunk"),
    ],
)
def test_description_only_in_context(dataset, label):
    assert label in study.scart_context("chunk", dataset)


@pytest.mark.parametrize("family", ["qwen3", "olmo3"])
def test_teacher_replays_b_and_student_never_sees_seed_or_evidence(fake_bank, family):
    class Chat(ByteTokenizer):
        chat_template = "test"

        def apply_chat_template(self, messages, **kwargs):
            return self.encode(
                "|".join(m["role"] + "=" + m["content"] for m in messages) + "|assistant="
            )

    tok, model = Chat(), tiny(family)

    def turn(system, user, limit, sample):
        text = "What?" if sample else "OK"
        return text, tok.encode(text)

    items, _ = study.synthesize_scart(study.isolated(tok, "secret", 0), turn, seed=0)
    item = items[0]
    target = teacher_target(model, tok, item, 5)
    assert tok.decode(target.inputs) == "user=What?|assistant=O"
    context = study.scart_context("secret", "plain")
    replay = lm.prompt_ids(tok, "What?", system=context) + [ord("O")]
    output = model(input_ids=torch.tensor([replay])).logits[0, -2:]
    lp, ids = output.log_softmax(-1).topk(5)
    assert torch.equal(ids, target.indices)
    torch.testing.assert_close(lp, target.log_probs)
    item.answer = "changed"
    with pytest.raises(ValueError, match="token mismatch"):
        teacher_target(model, tok, item, 5)


def test_single_epoch_fixed_slots_and_accumulation():
    torch.set_num_threads(1)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=256,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
            num_hidden_layers=2,
        )
    )
    tok = ByteTokenizer()
    z = initialize(model, tok, "document", method="first", slots=3)
    assert z.slots == 3
    pool = [study.Study("a", "ok", "ctx"), study.Study("b", "no", "ctx")]
    targets = [teacher_target(model, tok, i) for i in pool]
    paired = list(batches(targets, 64, 3, reuse=False))
    assert len(paired) == 1 and len(paired[0]) == 2
    log = []
    train(model, tok, z, pool, steps=1, pack=11, packs_per_step=2, reuse=False, log=log.append)
    assert log[0]["packs"] == 2 and log[0]["answers"] == 2
    with pytest.raises(ValueError, match="Single pass"):
        train(model, tok, z, pool, steps=2, pack=11, packs_per_step=2, reuse=False)
    with pytest.raises(ValueError, match="at least"):
        initialize(model, tok, "doc", method="first", slots=5)


def test_reports_reject_legacy_and_unrelated_pools(tmp_path):
    base = tmp_path / "42" / "single"
    folder = base / "0.10" / "first"
    folder.mkdir(parents=True)
    (base / "pool.jsonl").write_bytes(b"abc")
    (base / "counts.json").write_text(
        json.dumps({"protocol": seeds.PROTOCOL, "revision": seeds.REVISION})
    )
    (folder / "train.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="Regenerate"):
        validate_scart(folder)
    (folder / "train.jsonl").write_text(
        json.dumps(
            {
                "init": "first",
                "seed": 42,
                "rho": 0.1,
                "pool_protocol": seeds.PROTOCOL,
                "pool_sha256": hashlib.sha256(b"abc").hexdigest(),
            }
        )
    )
    validate_scart(folder)
    (base / "pool.jsonl").write_bytes(b"def")
    with pytest.raises(ValueError):
        validate_scart(folder)
