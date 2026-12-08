import numpy as np
import pytest
import torch
import torch.nn as nn

from ledgergpt import evaluate as eval_mod
from ledgergpt import train as train_mod
from ledgergpt.data import generate_data, load_split
from ledgergpt.evaluate import evaluate_checkpoint, marker_accuracy
from ledgergpt.tokenizer import Tokenizer

from test_train import StubModel

TOK = Tokenizer()


class Oracle(nn.Module):
    """Predicts the true next token by reading it from the input, so it is right at every marker
    if and only if evaluate.py looks at the right logits position."""

    def forward(self, idx, targets=None):
        logits = torch.zeros(*idx.shape, TOK.vocab_size)
        logits[:, :-1].scatter_(2, idx[:, 1:].unsqueeze(-1), 10.0)
        return logits, None


class Constant(nn.Module):
    def __init__(self, char):
        super().__init__()
        self.char = char

    def forward(self, idx, targets=None):
        logits = torch.zeros(*idx.shape, TOK.vocab_size)
        logits[..., TOK.stoi[self.char]] = 5.0
        return logits, None


@pytest.fixture
def test_split(data_cfg):
    generate_data(data_cfg)
    return load_split(data_cfg["out_dir"], "test", data_cfg["seq_len"])


def test_the_oracle_gets_every_marker_right(test_split):
    tokens, labels = test_split
    r = marker_accuracy(Oracle(), tokens, labels, TOK)
    assert r["valid_acc"] == 1.0 and r["invalid_acc"] == 1.0 and r["overall_acc"] == 1.0
    assert r["n_valid"] + r["n_invalid"] == labels["n_transfers"].sum()


def test_always_plus_is_right_on_valid_transfers_only(test_split):
    r = marker_accuracy(Constant("+"), *test_split, TOK)
    assert r["valid_acc"] == 1.0 and r["invalid_acc"] == 0.0


def test_always_x_is_right_on_invalid_transfers_only(test_split):
    r = marker_accuracy(Constant("x"), *test_split, TOK)
    assert r["valid_acc"] == 0.0 and r["invalid_acc"] == 1.0


def test_the_counts_match_the_labels(test_split):
    tokens, labels = test_split
    r = marker_accuracy(Constant("+"), tokens, labels, TOK)
    assert r["n_valid"] == (labels["valid"] == 1).sum() and r["n_invalid"] == (labels["valid"] == 0).sum()


def test_the_result_does_not_depend_on_the_batch_size(test_split):
    a = marker_accuracy(Oracle(), *test_split, TOK, batch_size=5)
    b = marker_accuracy(Oracle(), *test_split, TOK, batch_size=1000)
    assert a == b


def test_unrestricted_argmax_is_right_for_the_oracle_and_wrong_for_a_model_that_never_says_plus_or_x(test_split):
    assert marker_accuracy(Oracle(), *test_split, TOK, restrict_to_markers=False)["overall_acc"] == 1.0
    assert marker_accuracy(Constant(";"), *test_split, TOK, restrict_to_markers=False)["overall_acc"] == 0.0


def test_accuracy_is_nan_when_a_kind_of_transfer_is_missing(data_cfg):
    generate_data(dict(data_cfg, invalid_fraction=0.0))
    r = marker_accuracy(Oracle(), *load_split(data_cfg["out_dir"], "test", data_cfg["seq_len"]), TOK)
    assert r["n_invalid"] == 0 and np.isnan(r["invalid_acc"]) and r["valid_acc"] == 1.0


def test_a_trained_checkpoint_can_be_evaluated(data_cfg, tmp_path, monkeypatch):
    generate_data(data_cfg)
    monkeypatch.setattr(train_mod, "build_model", StubModel)
    monkeypatch.setattr(eval_mod, "build_model", StubModel)
    cfg = dict(data=data_cfg, model=dict(n_layer=1, n_head=1, n_embd=16, dropout=0.0, block_size=128),
               train=dict(seed=0, device="cpu", batch_size=8, lr=0.01, max_steps=5, eval_interval=5, eval_iters=1,
                          log_interval=5, ckpt_interval=5, out_dir=str(tmp_path / "run")))
    train_mod.train(cfg)
    r = evaluate_checkpoint(cfg, tmp_path / "run" / "ckpt.pt")
    assert set(r) == {"valid_acc", "invalid_acc", "overall_acc", "n_valid", "n_invalid"}
    assert 0.0 <= r["overall_acc"] <= 1.0
