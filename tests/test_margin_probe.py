import numpy as np
import pytest
import torch

from ledgergpt import margin_probe as mp
from ledgergpt.model import build_model

MODEL = dict(n_layer=3, n_head=2, n_embd=16, dropout=0.0, block_size=32)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return build_model(MODEL, 17).eval()


def test_scores_match_a_prefix_only_forward(model):
    tokens = torch.randint(1, 17, (5, 32), generator=torch.Generator().manual_seed(1)).numpy()
    positions = np.array([3, 10, 17, 25, 31])
    scores, states = mp.scores_and_states(model, tokens, positions, [], batch_size=2)
    plus, x = mp.TOK.stoi["+"], mp.TOK.stoi["x"]
    for i, t in enumerate(positions):
        with torch.no_grad():
            logits, _, hidden = model(torch.as_tensor(tokens[i:i + 1, :t + 1]), return_hidden=True)
        assert abs(scores[i] - (logits[0, -1, plus] - logits[0, -1, x]).item()) < 1e-5
        assert np.allclose(states[:, i], np.stack([h[0, -1].numpy() for h in hidden]), atol=1e-5)


def test_masking_changes_scores_and_only_later_states(model):
    tokens = torch.randint(1, 17, (3, 32), generator=torch.Generator().manual_seed(2)).numpy()
    positions = np.array([5, 12, 30])
    s0, h0 = mp.scores_and_states(model, tokens, positions, [])
    s1, h1 = mp.scores_and_states(model, tokens, positions, [(1, 0)])
    assert not np.allclose(s0, s1)
    assert np.array_equal(h0[:2], h1[:2]) and not np.allclose(h0[2:], h1[2:])


def test_history_index_pairs_plus_and_minus_margins():
    examples = [dict(block_id=b, balance_margin=s * m) for b in (4, 9) for m in mp.MARGINS for s in (1, -1)]
    idx = mp.history_index(examples[::-1])
    flipped = examples[::-1]
    for i, b in enumerate((4, 9)):
        for j, m in enumerate(mp.MARGINS):
            assert flipped[idx[i, j, 0]] == dict(block_id=b, balance_margin=m)
            assert flipped[idx[i, j, 1]] == dict(block_id=b, balance_margin=-m)


def test_pearson_and_slope_recover_known_values():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    assert mp.pearson(a, 3 * a + 1) == pytest.approx(1.0)
    assert mp.pearson(a, -a) == pytest.approx(-1.0)
    assert abs(mp.pearson(a, rng.normal(size=500))) < 0.15
    assert mp.slope(a, 2.5 * a - 4) == pytest.approx(2.5)


def test_noisy_regressor_flattens_the_slope():
    rng = np.random.default_rng(1)
    m = rng.uniform(-5, 5, 5000)
    y = 0.8 * m
    assert mp.slope(m, y) == pytest.approx(0.8)
    assert mp.slope(m + rng.normal(0, 3, m.shape), y) < 0.6


def test_verdict_bands_and_control_rule():
    assert mp.verdict(0.7, [0.1, 0.2]) == "balance"
    assert mp.verdict(0.7, [0.1, 0.8]) == "not distinguishable from a general perturbation"
    assert mp.verdict(0.4, [0.0]) == "mixed"
    assert mp.verdict(0.29, [0.0]) == "decision step"
    assert mp.verdict(-0.6, [0.0]) == "decision step"
