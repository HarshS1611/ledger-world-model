import numpy as np
import pytest

from ledgergpt import probes


def fake_acts(n_seq=200, per_seq=20, width=16, seed=0):
    # layer 1 holds sent and received linearly (so also the balance); layers 0 and 2 are noise
    rng = np.random.default_rng(seed)
    n = n_seq * per_seq
    seq = np.repeat(np.arange(n_seq), per_seq)
    sent, recv = rng.integers(0, 80, n), rng.integers(0, 80, n)
    balance = 50 + recv - sent
    amount = rng.integers(1, 100, n)
    h = rng.normal(size=(3, n, width))
    h[1, :, 0], h[1, :, 1] = sent / 40, recv / 40
    fit_seq = rng.permutation(n_seq) < int(0.8 * n_seq)
    return dict(
        h_pre_marker=h.astype(np.float16), h_semicolon=h.astype(np.float16), seq=seq,
        k=np.tile(np.arange(per_seq), n_seq), sender=rng.integers(0, 8, n), amount=amount,
        balance_before=balance, sent_so_far=sent, received_so_far=recv, valid=amount <= balance,
        balances_after=np.repeat(balance[:, None], 8, axis=1), fit=fit_seq[seq],
    )


def get(rows, layer, probe, metric):
    return next(r["value"] for r in rows if r["layer"] == layer and r["probe"] == probe and r["metric"] == metric)


def test_planted_signal_is_found_only_in_its_layer():
    rows = probes.run_layers(fake_acts())
    assert get(rows, 1, "sender_balance", "r2") > 0.95 and get(rows, 1, "sender_balance", "mae") < 3
    assert get(rows, 0, "sender_balance", "r2") < 0.05 and get(rows, 2, "sender_balance", "r2") < 0.05
    assert get(rows, 1, "affordability", "balanced") > get(rows, 0, "affordability", "balanced") + 0.2
    assert get(rows, 1, "all_balances", "r2_account_3") > 0.95


def test_control_task_stays_low_and_selectivity_is_high():
    rows = probes.run_layers(fake_acts())
    assert get(rows, 1, "control_sender", "r2") < 0.1
    assert get(rows, 1, "selectivity_sender", "r2") > 0.85


def test_control_labels_are_fixed_per_input_and_across_runs():
    acts = fake_acts()
    sender, every = probes.control_targets(acts)
    key = acts["sender"] * 10 + acts["amount"] % 10
    assert all(len(set(sender[key == v])) == 1 for v in np.unique(key))
    assert all(len({tuple(r) for r in every[acts["k"] == k]}) == 1 for k in np.unique(acts["k"]))
    again, again_every = probes.control_targets(acts)
    assert (sender == again).all() and (every == again_every).all()


def test_held_out_rows_never_touch_the_fit():
    acts = fake_acts()
    X, y, fit = acts["h_pre_marker"][1], acts["balance_before"].astype(float), acts["fit"]
    _, model = probes.regression_probe(X, y, fit)
    X2, y2 = X.copy(), y.copy()
    X2[~fit] = 1000.0  # garbage in held-out rows: changes the result only if they leak into the scaler or the fit
    y2[~fit] = -1e6
    _, model2 = probes.regression_probe(X2, y2, fit)
    np.testing.assert_allclose(model.coef_, model2.coef_)
    assert model.alpha_ == model2.alpha_


def test_decompose_recovers_minus_one_and_plus_one():
    parts = probes.decompose(fake_acts(), layer=1)
    assert parts["coef_sent"] == pytest.approx(-1, abs=0.05)
    assert parts["coef_received"] == pytest.approx(1, abs=0.05)
    assert parts["intercept"] == pytest.approx(50, abs=2)
