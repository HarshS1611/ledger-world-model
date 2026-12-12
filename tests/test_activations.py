import numpy as np
import pytest
import torch

from ledgergpt import activations as act
from ledgergpt.data import generate_data, load_split
from ledgergpt.ledger import LedgerConfig, replay
from ledgergpt.model import build_model
from ledgergpt.tokenizer import Tokenizer

TOK = Tokenizer()
MODEL = dict(n_layer=2, n_head=2, n_embd=16, dropout=0.0, block_size=128)


@pytest.fixture
def cfg(data_cfg):
    generate_data(data_cfg)
    return dict(data=data_cfg, model=MODEL, train=dict(device="cpu"))


def test_labels_match_an_independent_replay(cfg):
    d = cfg["data"]
    tokens, labels = load_split(d["out_dir"], "test", d["seq_len"])
    t = act.transfer_labels(tokens, labels, TOK, d["start_balance"])
    lcfg = LedgerConfig(n_accounts=d["n_accounts"], start_balance=d["start_balance"], max_amount=d["max_amount"],
                        seq_len=d["seq_len"])
    for i in range(len(tokens)):
        after, valid = replay(TOK.decode(tokens[i]), lcfg)
        rows = np.flatnonzero(t["seq"] == i)
        before = np.vstack([np.full(d["n_accounts"], d["start_balance"]), after[:-1]])
        assert (t["valid"][rows] == valid).all()
        assert (t["balance_before"][rows] == before[np.arange(len(rows)), t["sender"][rows]]).all()


def test_balance_is_start_plus_received_minus_sent(cfg):
    d = cfg["data"]
    tokens, labels = load_split(d["out_dir"], "test", d["seq_len"])
    t = act.transfer_labels(tokens, labels, TOK, d["start_balance"])
    assert (t["balance_before"] == d["start_balance"] + t["received_so_far"] - t["sent_so_far"]).all()
    assert (t["valid"] == (t["amount"] <= t["balance_before"])).all()


def test_split_is_by_sequence_and_fixed():
    fit = act.probe_split(2000)
    assert fit.sum() == 1600 and (~fit).sum() == 400
    assert (fit == act.probe_split(2000)).all()


def test_hidden_states_are_taken_at_the_right_positions(cfg):
    d = cfg["data"]
    acts = act.extract(cfg)
    tokens, labels = load_split(d["out_dir"], "test", d["seq_len"])
    torch.manual_seed(0)
    model = build_model(MODEL, TOK.vocab_size).eval()
    with torch.no_grad():
        _, _, hidden = model(torch.as_tensor(tokens, dtype=torch.long), return_hidden=True)
    n = len(acts["seq"])
    assert acts["h_pre_marker"].shape == (MODEL["n_layer"] + 1, n, MODEL["n_embd"])
    for j in (0, n // 2, n - 1):
        s, k = acts["seq"][j], acts["k"][j]
        m, c = labels["marker_idx"][s, k], labels["semicolon_idx"][s, k]
        assert TOK.decode(tokens[s, c:c + 1]) == ";" and TOK.decode(tokens[s, m:m + 1]) in "+x"
        for layer in range(MODEL["n_layer"] + 1):
            np.testing.assert_allclose(acts["h_pre_marker"][layer, j], hidden[layer][s, m - 1].numpy(), atol=2e-2)
            np.testing.assert_allclose(acts["h_semicolon"][layer, j], hidden[layer][s, c].numpy(), atol=2e-2)
    # every sequence's transfers are all on one side of the split
    for s in np.unique(acts["seq"]):
        assert len(set(acts["fit"][acts["seq"] == s])) == 1


def test_save_and_load_round_trip(cfg, tmp_path):
    acts = act.extract(cfg)
    act.save(tmp_path / "a.npz", acts)
    back = act.load(tmp_path / "a.npz")
    assert set(back) == set(acts)
    assert all((back[k] == acts[k]).all() for k in acts)
