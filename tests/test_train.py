import csv

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ledgergpt import train as train_mod
from ledgergpt.config import load_config
from ledgergpt.data import generate_data, load_split
from ledgergpt.model import build_model
from ledgergpt.tokenizer import Tokenizer

from conftest import ROOT

# the smoke test passes if the loss on one fixed batch falls below this share of its starting value.
# nobody has run it against a real model yet, so treat both numbers as untested
OVERFIT_STEPS = 300
OVERFIT_RATIO = 0.25


class StubModel(nn.Module):
    """A stand-in for the real model, so train.py can be tested while model.py is a stub."""

    def __init__(self, model_cfg, vocab_size):
        super().__init__()
        self.block_size = model_cfg["block_size"]
        self.emb = nn.Embedding(vocab_size, model_cfg["n_embd"])
        self.out = nn.Linear(model_cfg["n_embd"], vocab_size)

    def forward(self, idx, targets=None):
        logits = self.out(self.emb(idx))
        loss = None if targets is None else F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


@pytest.fixture
def cfg(tmp_path, data_cfg, monkeypatch):
    generate_data(data_cfg)
    monkeypatch.setattr(train_mod, "build_model", StubModel)
    return dict(
        data=data_cfg,
        model=dict(n_layer=1, n_head=1, n_embd=16, dropout=0.0, block_size=data_cfg["seq_len"]),
        train=dict(seed=0, device="cpu", batch_size=8, lr=0.01, weight_decay=0.0, max_steps=20, eval_interval=5,
                   eval_iters=2, log_interval=5, ckpt_interval=10, out_dir=str(tmp_path / "run")),
    )


def read_log(run_dir):
    with open(run_dir / "log.csv", newline="") as f:
        return list(csv.DictReader(f))


def state_equal(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def with_run(cfg, out_dir, **train_overrides):
    return {**cfg, "train": {**cfg["train"], "out_dir": str(out_dir), **train_overrides}}


def test_training_writes_a_checkpoint_and_a_csv_log(cfg, tmp_path):
    train_mod.train(cfg)
    run = tmp_path / "run"
    assert (run / "ckpt.pt").exists() and not list(run.glob("*.tmp"))
    rows = read_log(run)
    assert [int(r["step"]) for r in rows] == [5, 10, 15, 20]
    assert all(np.isfinite(float(r["train_loss"])) and np.isfinite(float(r["val_loss"])) for r in rows)


def test_val_loss_is_only_logged_at_eval_steps(cfg, tmp_path):
    train_mod.train(with_run(cfg, tmp_path / "run", log_interval=2, eval_interval=10))
    rows = read_log(tmp_path / "run")
    assert [int(r["step"]) for r in rows if r["val_loss"] != ""] == [10, 20]
    assert len(rows) > 2


def test_resuming_matches_an_uninterrupted_run(cfg, tmp_path):
    full = train_mod.train(with_run(cfg, tmp_path / "full"))
    train_mod.train(with_run(cfg, tmp_path / "split"), stop_at=10)  # max_steps stays the same, so the lr schedule does too
    resumed = train_mod.train(with_run(cfg, tmp_path / "split"))
    assert state_equal(full.state_dict(), resumed.state_dict())
    keep = lambda d: [(r["step"], r["train_loss"], r["val_loss"]) for r in read_log(d)]
    assert keep(tmp_path / "full") == keep(tmp_path / "split")


def test_lr_warms_up_then_decays_to_min_lr():
    tcfg = dict(lr=1e-3, warmup_steps=10, min_lr=1e-4, max_steps=110)
    assert train_mod.lr_at(5, tcfg) == pytest.approx(5e-4)
    assert train_mod.lr_at(10, tcfg) == pytest.approx(1e-3)
    assert train_mod.lr_at(60, tcfg) == pytest.approx(5.5e-4)
    assert train_mod.lr_at(110, tcfg) == pytest.approx(1e-4)


def test_resuming_drops_log_rows_written_after_the_checkpoint(cfg, tmp_path):
    train_mod.train(with_run(cfg, tmp_path / "run", max_steps=10))
    with open(tmp_path / "run" / "log.csv", "a", newline="") as f:  # a crash after the checkpoint left these behind
        f.write("12,9.9,,0.01,1.0\n14,9.9,,0.01,1.0\n")
    train_mod.train(with_run(cfg, tmp_path / "run"))
    steps = [int(r["step"]) for r in read_log(tmp_path / "run")]
    assert steps == sorted(set(steps)) and 9.9 not in [float(r["train_loss"]) for r in read_log(tmp_path / "run")]


def test_training_in_chunks_matches_one_long_run(cfg, tmp_path):
    full = train_mod.train(with_run(cfg, tmp_path / "full"))
    for stop in (5, 10, 15, 20):
        chunked = train_mod.train(with_run(cfg, tmp_path / "chunks"), stop_at=stop)
        assert torch.load(tmp_path / "chunks" / "ckpt.pt", weights_only=True)["step"] == stop
    assert state_equal(full.state_dict(), chunked.state_dict())
    keep = lambda d: [(r["step"], r["train_loss"], r["val_loss"]) for r in read_log(d)]
    assert keep(tmp_path / "full") == keep(tmp_path / "chunks")


def test_stop_at_beyond_max_steps_is_capped(cfg, tmp_path):
    train_mod.train(cfg, stop_at=500)
    assert torch.load(tmp_path / "run" / "ckpt.pt", weights_only=True)["step"] == 20


def test_running_a_finished_run_again_changes_nothing(cfg, tmp_path):
    first = train_mod.train(cfg)
    log = (tmp_path / "run" / "log.csv").read_text()
    again = train_mod.train(cfg)
    assert state_equal(first.state_dict(), again.state_dict())
    assert (tmp_path / "run" / "log.csv").read_text() == log


def test_no_resume_starts_again_from_step_zero(cfg, tmp_path):
    train_mod.train(cfg)
    train_mod.train(cfg, resume=False)
    assert [int(r["step"]) for r in read_log(tmp_path / "run")] == [5, 10, 15, 20]


def test_the_same_seed_gives_identical_weights_and_a_different_seed_does_not(cfg, tmp_path):
    a = train_mod.train(with_run(cfg, tmp_path / "a"))
    b = train_mod.train(with_run(cfg, tmp_path / "b"))
    c = train_mod.train(with_run(cfg, tmp_path / "c", seed=1))
    assert state_equal(a.state_dict(), b.state_dict())
    assert not state_equal(a.state_dict(), c.state_dict())


def test_a_checkpoint_stores_the_step_and_the_config(cfg, tmp_path):
    train_mod.train(cfg)
    state = torch.load(tmp_path / "run" / "ckpt.pt", weights_only=True)
    assert state["step"] == 20 and state["config"]["train"]["max_steps"] == 20


def test_padding_targets_are_ignored_by_the_loss():
    tok = Tokenizer()
    tokens = np.array([tok.encode("A1>A2:5+;___")])
    x, y = train_mod.make_xy(tokens, tok.pad_id, "cpu")
    assert x.shape == y.shape == (1, 11)
    assert (y[0, -3:] == train_mod.IGNORE).all() and (y[0, :-3] != train_mod.IGNORE).all()


def test_a_block_size_smaller_than_the_input_is_rejected(cfg):
    cfg["model"]["block_size"] = 10
    with pytest.raises(ValueError, match="block_size"):
        train_mod.train(cfg)


def _model_is_a_stub():
    try:
        build_model(dict(n_layer=1, n_head=1, n_embd=16, dropout=0.0, block_size=16), Tokenizer().vocab_size)
    except NotImplementedError:
        return True
    return False


def test_main_explains_that_the_model_is_still_a_stub(tmp_path, data_cfg, monkeypatch):
    if not _model_is_a_stub():
        pytest.skip("model.py has been ported, so there is no stub message to check")
    import yaml
    generate_data(data_cfg)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(dict(
        data=data_cfg, model=dict(n_layer=1, n_head=1, n_embd=16, dropout=0.0, block_size=128),
        train=dict(seed=0, device="cpu", batch_size=4, lr=0.01, max_steps=2, eval_interval=1, eval_iters=1,
                   log_interval=1, ckpt_interval=1, out_dir=str(tmp_path / "run")))))
    monkeypatch.setattr("sys.argv", ["train", "--config", str(path)])
    with pytest.raises(SystemExit, match="cannot train yet"):
        train_mod.main()


def test_tiny_config_overfits_one_batch(tmp_path):
    cfg = load_config(ROOT / "configs" / "tiny.yaml")
    tok = Tokenizer()
    torch.manual_seed(cfg["train"]["seed"])
    try:
        model = build_model(cfg["model"], tok.vocab_size)
    except NotImplementedError:
        pytest.skip("model.py is still a stub: port the model to enable the overfit-one-batch test")

    data = dict(cfg["data"], out_dir=str(tmp_path / "data"), n_train=64, n_val=8, n_test=8)
    generate_data(data)
    tokens, _ = load_split(data["out_dir"], "train", data["seq_len"])
    batch = tokens[: cfg["train"]["batch_size"]]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    losses = []
    for _ in range(OVERFIT_STEPS):
        loss = train_mod.loss_on_batch(model, batch, tok.pad_id, "cpu")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert np.isfinite(losses).all()
    assert losses[-1] < OVERFIT_RATIO * losses[0], f"loss went from {losses[0]:.3f} to {losses[-1]:.3f} in {OVERFIT_STEPS} steps"
