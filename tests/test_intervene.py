import numpy as np
import pytest
import torch

from ledgergpt import intervene as iv
from ledgergpt.model import build_model

from test_probes import fake_acts

MODEL = dict(n_layer=3, n_head=2, n_embd=16, dropout=0.0, block_size=64)


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = build_model(MODEL, iv.TOK.vocab_size).eval()
    with torch.no_grad():  # larger weights than the 0.02 init, so positions influence each other strongly
        for w in m.parameters():
            if w.dim() > 1:
                w.normal_(0, 0.3)
    return m


def brute_force_gap(model, idx, layer, pos, delta):
    # independent reference: rerun the whole model with the shift added at one position
    B, T = idx.shape
    x = model.token_embedding_table(idx) + model.position_embedding_table(torch.arange(T))
    for i, block in enumerate([None] + list(model.blocks)):
        if i > 0:
            x = block(x)
        if i == layer:
            x = x.clone()
            x[0, pos] += delta
    logits = model.lm_head(model.ln_f(x))[0, pos]
    return (logits[iv.PLUS] - logits[iv.CROSS]).item()


@pytest.mark.parametrize("layer", [0, 1, 2, 3])
def test_patched_pass_matches_a_full_rerun(model, layer):
    torch.manual_seed(1)
    idx = torch.randint(0, iv.TOK.vocab_size, (1, 40))
    with torch.no_grad():
        _, _, hidden = model(idx, return_hidden=True)
        positions = torch.tensor([5, 17, 30, 39])
        deltas = torch.randn(4, MODEL["n_embd"]) * 3
        gaps = iv.shifted_gaps(model, hidden[layer][0], layer, positions, deltas)
        for j in range(4):
            assert gaps[j] == pytest.approx(brute_force_gap(model, idx, layer, positions[j].item(), deltas[j]), abs=1e-4)


def test_zero_shift_gives_the_clean_logits(model):
    idx = torch.randint(0, iv.TOK.vocab_size, (1, 30))
    with torch.no_grad():
        logits, _, hidden = model(idx, return_hidden=True)
        gaps = iv.shifted_gaps(model, hidden[2][0], 2, torch.arange(30), torch.zeros(30, MODEL["n_embd"]))
    np.testing.assert_allclose(gaps, (logits[0, :, iv.PLUS] - logits[0, :, iv.CROSS]).numpy(), atol=1e-5)


def test_direction_moves_the_probe_reading_by_exactly_the_shift():
    acts = fake_acts()
    d, probe, scaler = iv.balance_direction(acts, layer=1)
    h = acts["h_pre_marker"][1][:50].astype(np.float32)
    before = probe.predict(scaler.transform(h))
    after = probe.predict(scaler.transform(h + iv.SHIFT * d))
    np.testing.assert_allclose(after - before, iv.SHIFT, atol=1e-3)


def test_random_directions_match_the_norm_and_are_fixed():
    like = np.arange(1.0, 17.0)
    r = iv.random_directions(like)
    np.testing.assert_allclose(np.linalg.norm(r, axis=1), np.linalg.norm(like))
    np.testing.assert_array_equal(r, iv.random_directions(like))


def test_groups_split_every_transfer_exactly_once():
    rng = np.random.default_rng(0)
    balance = rng.integers(0, 200, 1000)
    amount = rng.integers(1, 100, 1000)
    g = iv.groups(amount, balance, amount <= balance)
    assert (np.sum(list(g.values()), axis=0) == 1).all()
