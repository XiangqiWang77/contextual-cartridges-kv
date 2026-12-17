import pytest

from cckv import seeds


@pytest.fixture
def fake_bank(monkeypatch):
    """Offline fixtures only. Production has no fallback prompt bank."""
    bank = {
        f: [f"{f}-{j}" for j in range(n)]
        for f, n in zip((*seeds.FAMILIES, "generic"), (12, 2, 3, 1, 1, 1), strict=True)
    }
    monkeypatch.setattr(seeds, "prompt_bank", lambda: bank)
    return bank
