import numpy as np
import pytest
import torch

from ledgergpt import patching as pt
from ledgergpt.data import generate_data, load_split
from ledgergpt.ledger import LedgerConfig, replay
from ledgergpt.model import build_model

MODEL = dict(n_layer=3, n_head=2, n_embd=16, dropout=0.0, block_size=128)


@pytest.fixture
def setup(data_cfg):
    generate_data(data_cfg)
    tokens, labels = load_split(data_cfg["out_dir"], "test", data_cfg["seq_len"])
    lcfg = LedgerConfig(n_accounts=data_cfg["n_accounts"], start_balance=data_cfg["start_balance"],
                        max_amount=data_cfg["max_amount"], seq_len=data_cfg["seq_len"])
    pairs = pt.build_pairs(tokens, labels, lcfg, np.arange(len(tokens)), max_pairs=40)
    return tokens, labels, lcfg, pairs


def test_counterfactuals_flip_only_the_current_marker(setup):
    tokens, labels, lcfg, pairs = setup
    assert len(pairs) >= 20
    for p in pairs:
        orig, cf = pt.TOK.decode(tokens[p["seq"]]), pt.TOK.decode(p["cf_tokens"])
        assert len(orig) == len(cf)
        o, c = pt.parse(orig), pt.parse(cf)
        changed = [k for k in range(len(o)) if o[k]["amount"] != c[k]["amount"]]
        assert changed == [p["j"]] and p["j"] < p["t"]
        assert c[p["j"]]["receiver"] == c[p["t"]]["sender"]
        assert orig[:o[p["j"]]["amount_span"][0]] == cf[:c[p["j"]]["amount_span"][0]]
        after, _ = replay(cf[:c[p["t"] - 1]["end"]], lcfg)  # every earlier marker still correct
        assert (c[p["t"]]["amount"] <= after[-1][c[p["t"]]["sender"]]) != p["valid"]
        assert cf[p["decision"] + 1] == orig[p["decision"] + 1] and orig[p["decision"] + 1] in "+x"


def test_patch_is_nothing_at_layer_0_and_everything_at_the_last(setup):
    tokens, _, _, pairs = setup
    torch.manual_seed(0)
    model = build_model(MODEL, pt.TOK.vocab_size).eval()
    with torch.no_grad():
        for w in model.parameters():
            if w.dim() > 1:
                w.normal_(0, 0.3)
    for p in pairs[:10]:
        clean, cf, patched = pt.patch_pair(model, tokens[p["seq"]], p["cf_tokens"], p["decision"], "cpu")
        assert patched[0] == pytest.approx(clean, abs=1e-4)
        assert patched[-1] == pytest.approx(cf, abs=1e-4)


def test_transfer_rate_counts_switches_to_the_counterfactual_answer():
    rows = [dict(valid=True, clean=2.0, cf=-2.0, patched=np.array([2.0, -1.0]), both_right=True),
            dict(valid=False, clean=-2.0, cf=2.0, patched=np.array([-2.0, -1.0]), both_right=True),
            dict(valid=True, clean=-2.0, cf=-2.0, patched=np.array([0.0, 0.0]), both_right=False)]
    r = pt.transfer_rates(rows)
    assert r["n"] == 2
    np.testing.assert_allclose(r["rate"], [0.0, 0.5])
