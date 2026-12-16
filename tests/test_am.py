import math

import pytest
import torch
from transformers import DynamicCache

from cckv.am import chunk_ranges, fit_head, initialize, prefill_chunk
from cckv.cache import Cartridge, compose
from cckv.demo import ByteTokenizer, tiny

torch.set_num_threads(1)


def test_head_matches_direct_projection_and_normal_equations():
    torch.manual_seed(7)
    q, k, v = torch.randn(3, 11, 8), torch.randn(11, 8), torch.randn(11, 8)
    kept, fitted, ids = fit_head(q, k, v, 4, block=5)
    flat = q.flatten(0, 1) / math.sqrt(8)
    w = (flat @ k.T).softmax(-1)
    a = (flat @ kept.T).softmax(-1)
    assert ids.tolist() == sorted(w.sum(0).topk(4).indices.tolist())
    assert torch.equal(k[ids], kept)
    torch.testing.assert_close(fitted, torch.linalg.pinv(a) @ (w @ v), atol=2e-5, rtol=2e-5)
    assert (a.T @ (a @ fitted - w @ v)).norm() < 2e-5


def test_duplicate_keys_minimum_norm_and_full_budget():
    q, k, v = torch.randn(1, 6, 4), torch.ones(6, 4), torch.randn(6, 4)
    _, fitted, _ = fit_head(q, k, v, 2)
    torch.testing.assert_close(fitted, v.mean(0).expand(2, 4))
    assert torch.equal(fit_head(q, k, v, 6)[1], v)


def test_chunk_boundaries_cover_input_once():
    tok = ByteTokenizer()
    ids = tok.encode("1234567. 012345678901234")
    chunks = list(chunk_ranges(tok, ids, 10))
    assert chunks[0] == (0, 8)
    assert max(j - i for i, j in chunks) <= 10
    assert [x for i, j in chunks for x in ids[i:j]] == ids


@pytest.mark.parametrize("family", ["qwen3", "olmo3"])
def test_rotary_positions_and_native_cache(family):
    model = tiny(family)
    ids = list(range(1, 10))
    actual = prefill_chunk(model, ids, start=13, keep=9)
    expected = DynamicCache()
    model.model(
        input_ids=torch.tensor([ids]),
        position_ids=torch.arange(13, 22)[None],
        past_key_values=expected,
        use_cache=True,
    )
    for (k, v), layer in zip(actual, expected.layers):
        torch.testing.assert_close(k, layer.keys)
        torch.testing.assert_close(v, layer.values)
    moved = prefill_chunk(model, ids, start=0, keep=9)
    assert not torch.allclose(moved[0][0], actual[0][0])


@pytest.mark.parametrize("family", ["qwen3", "olmo3"])
def test_per_chunk_budget_and_roundtrip(family, tmp_path):
    model, tok = tiny(family), ByteTokenizer()
    doc = "abcde" * 9
    z = initialize(model, tok, doc, rho=0.3, chunk_size=16)
    first = initialize(model, tok, doc, rho=0.3, method="first")
    assert z.slots == 5 + 5 + 4 and z.next_position == 45
    assert first.slots == first.next_position == 14
    file = tmp_path / "z.safetensors"
    z.save(file)
    cache = Cartridge.load(file)
    assert cache.family == family
    combined = compose([cache, first])
    assert combined.slots == 28
    assert torch.equal(combined.keys[1][:, :, :14], z.keys[1])
    assert torch.equal(combined.keys[1][:, :, 14:], first.keys[1])
    assert combined.as_cache(model).get_seq_length() == 28


def test_invalid_inputs():
    with pytest.raises(ValueError):
        initialize(tiny("qwen3"), ByteTokenizer(), "x", rho=0)
    with pytest.raises(ValueError):
        compose([])
    with pytest.raises(ValueError):
        compose([initialize(tiny(name), ByteTokenizer(), "abc") for name in ("qwen3", "olmo3")])
