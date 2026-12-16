import pytest
import torch

from cckv.am import initialize
from cckv.demo import ByteTokenizer, tiny
from cckv.distill import batches, forward_kl, student_logits, teacher_target, train
from cckv.lm import answer
from cckv.study import Study


def test_topk_gradient_and_dense_limit():
    student = torch.randn(4, 13, requires_grad=True)
    lp = torch.randn(4, 13).log_softmax(-1)
    values, indices = lp.topk(5)
    cost = forward_kl(student, indices, values)
    ce = -(values.exp() * student.log_softmax(-1).gather(-1, indices)).sum()
    torch.testing.assert_close(
        torch.autograd.grad(cost.sum(), student)[0], torch.autograd.grad(ce, student)[0]
    )
    values, indices = lp.topk(13)
    torch.testing.assert_close(
        forward_kl(student, indices, values),
        (lp.exp() * (lp - student.log_softmax(-1))).sum(-1),
    )


@pytest.mark.parametrize("family", ["qwen3", "olmo3"])
def test_packed_equals_independent_native_calls_and_frozen_backbone(family):
    torch.manual_seed(31)
    lm, tok = tiny(family), ByteTokenizer()
    z = initialize(lm, tok, "Before " * 8 + "After " * 8, 0.35, 25)
    questions = [
        Study("When?", "June", "First secret"),
        Study("How many?", "75", "Second secret"),
    ]
    pool = [teacher_target(lm, tok, x, 7) for x in questions]
    assert tok.decode(pool[0].inputs) == "When?\nAnswer:Jun"
    assert len(pool[0].indices) == len("June")
    # Compare all answer logits, including the first one and sliding attention layers.
    packed = student_logits(lm, z, pool)
    independent = []
    for p in pool:
        pos = torch.arange(len(p.inputs)) + z.next_position
        out = lm(
            input_ids=torch.tensor([p.inputs]),
            position_ids=pos[None],
            past_key_values=z.as_cache(lm),
            use_cache=True,
        )
        independent.append(out.logits[0, p.start :])
    torch.testing.assert_close(packed, torch.cat(independent), atol=1e-5, rtol=1e-4)
    before = [p.detach().clone() for p in lm.parameters()]
    original = [p.detach().clone() for p in z.parameters()]
    train(lm, tok, z, questions, steps=2, top_k=7, pack=64)
    assert all(
        p.grad is None and not p.requires_grad and torch.equal(p, t)
        for p, t in zip(lm.parameters(), before)
    )
    assert all(not torch.equal(p, t) for p, t in zip(z.parameters(), original))
    assert answer(lm, tok, z, "Q", 5) == answer(lm, tok, z, "Q", 5)
    assert z.slots == original[0].size(2)


def test_oversized_example_is_never_silently_truncated():
    item = teacher_target(tiny("qwen3"), ByteTokenizer(), Study("hi", "ok", "context"))
    with pytest.raises(ValueError):
        next(batches([item], 1, 42))
