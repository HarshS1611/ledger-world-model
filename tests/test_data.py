import json

import numpy as np
import pytest

from ledgergpt.config import load_config
from ledgergpt.data import SPLITS, generate_data, ledger_config, load_split
from ledgergpt.ledger import replay
from ledgergpt.tokenizer import Tokenizer

from conftest import ROOT


def test_generate_data_writes_every_file(data_cfg):
    out = generate_data(data_cfg)
    for split in SPLITS:
        assert (out / f"{split}.bin").exists() and (out / f"{split}_labels.npz").exists()
    assert json.loads((out / "meta.json").read_text())["n_sequences"] == {"train": 64, "val": 16, "test": 24}


def test_token_files_have_the_expected_shape_and_dtype(data_cfg):
    generate_data(data_cfg)
    tokens, labels = load_split(data_cfg["out_dir"], "test", data_cfg["seq_len"])
    assert tokens.shape == (24, 128) and tokens.dtype == np.uint8
    assert labels["balances"].shape[0] == labels["marker_idx"].shape[0] == 24


def test_saved_labels_agree_with_replaying_the_saved_tokens(data_cfg):
    generate_data(data_cfg)
    tok, cfg = Tokenizer(), ledger_config(data_cfg)
    for split in SPLITS:
        tokens, labels = load_split(data_cfg["out_dir"], split, data_cfg["seq_len"])
        for i in range(len(tokens)):
            text = tok.decode(tokens[i])
            balances, valid = replay(text, cfg)
            k = labels["n_transfers"][i]
            assert len(valid) == k
            assert np.array_equal(labels["balances"][i, :k], balances)
            assert np.array_equal(labels["valid"][i, :k], valid.astype(np.int8))
            assert all(text[j] == ";" for j in labels["semicolon_idx"][i, :k])
            assert all(text[j] in "+x" for j in labels["marker_idx"][i, :k])


def test_padding_in_the_label_arrays_is_minus_one(data_cfg):
    generate_data(data_cfg)
    _, labels = load_split(data_cfg["out_dir"], "train", data_cfg["seq_len"])
    for i, k in enumerate(labels["n_transfers"]):
        assert (labels["balances"][i, k:] == -1).all()
        assert (labels["semicolon_idx"][i, k:] == -1).all() and (labels["valid"][i, k:] == -1).all()
        assert (labels["valid"][i, :k] >= 0).all()


def test_the_same_config_generates_byte_identical_data(data_cfg, tmp_path):
    generate_data(data_cfg)
    other = dict(data_cfg, out_dir=str(tmp_path / "other"))
    generate_data(other)
    for split in SPLITS:
        assert (tmp_path / "data" / f"{split}.bin").read_bytes() == (tmp_path / "other" / f"{split}.bin").read_bytes()


def test_a_different_seed_changes_the_data(data_cfg, tmp_path):
    generate_data(data_cfg)
    generate_data(dict(data_cfg, seed=4, out_dir=str(tmp_path / "other")))
    assert (tmp_path / "data" / "train.bin").read_bytes() != (tmp_path / "other" / "train.bin").read_bytes()


def test_train_val_and_test_are_different_sequences(data_cfg):
    generate_data(data_cfg)
    rows = {s: {r.tobytes() for r in load_split(data_cfg["out_dir"], s, data_cfg["seq_len"])[0]} for s in SPLITS}
    assert not rows["train"] & rows["val"] and not rows["train"] & rows["test"] and not rows["val"] & rows["test"]


CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))


def test_the_expected_configs_exist():
    assert [p.stem for p in CONFIGS] == ["s10m", "s1m", "s1m_seed1", "s1m_seed2", "s3m", "s3m_seed1", "s3m_seed2", "tiny"]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_config_is_valid(path):
    cfg = load_config(path)
    ledger_config(cfg["data"])  # raises if the ledger settings are invalid
    assert cfg["model"]["block_size"] >= cfg["data"]["seq_len"] - 1
    assert cfg["model"]["n_embd"] % cfg["model"]["n_head"] == 0
    for key in ("seed", "batch_size", "lr", "max_steps", "eval_interval", "eval_iters", "log_interval", "ckpt_interval", "out_dir"):
        assert key in cfg["train"], key


def test_the_three_model_sizes_train_on_identical_data():
    data = [load_config(ROOT / "configs" / f"{n}.yaml")["data"] for n in ("s1m", "s3m", "s10m")]
    assert data[0] == data[1] == data[2]
