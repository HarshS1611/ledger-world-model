import numpy as np
import pytest
import torch

from ledgergpt import masking as mk
from ledgergpt.model import build_model

MODEL = dict(n_layer=3, n_head=2, n_embd=16, dropout=0.0, block_size=32)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return build_model(MODEL, 17).eval()


def batch():
    return torch.randint(0, 17, (4, 32), generator=torch.Generator().manual_seed(1))


def test_masking_equals_zeroing_the_value_weights(model):
    x = batch()
    with torch.no_grad(), mk.mask_heads(model, [(1, 0)]):
        masked, _ = model(x)
    with torch.no_grad():
        model.blocks[1].sa.heads[0].value.weight.zero_()
        zeroed, _ = model(x)
    assert torch.allclose(masked, zeroed, atol=1e-6)


def test_only_later_hidden_states_change(model):
    x = batch()
    with torch.no_grad():
        _, _, clean = model(x, return_hidden=True)
        with mk.mask_heads(model, [(1, 1)]):
            _, _, masked = model(x, return_hidden=True)
    for layer in range(len(clean)):
        same = torch.equal(clean[layer], masked[layer])
        assert same == (layer <= 1), layer


def test_hooks_are_removed_even_after_an_error(model):
    with pytest.raises(RuntimeError):
        with mk.mask_heads(model, [(0, 0), (2, 1)]):
            raise RuntimeError
    assert all(not h._forward_hooks for b in model.blocks for h in b.sa.heads)


def test_parse_head():
    assert mk.parse_head("L2H0") == (2, 0) and mk.parse_head("L10H3") == (10, 3)


def test_old_and_refit_agree_without_masking():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 8))
    y = X @ rng.normal(size=8) + rng.normal(scale=0.1, size=400)
    fit = np.arange(400) < 300
    old, refit = mk.old_and_refit(X, X, y, fit)
    assert old == pytest.approx(refit) and old > 0.95
    shifted_old, shifted_refit = mk.old_and_refit(X, X + 3.0, y, fit)
    assert shifted_old < 0.5 and shifted_refit == pytest.approx(refit)
