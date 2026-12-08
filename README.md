# Do Small Transformers Track Balances? Probing the World Model of a Ledger

Repository: `ledger-world-model`. The Python package is `ledgergpt`.

Train small character-level GPTs on synthetic token-transfer ledgers, then use linear probes and interventions to test whether the model tracks account balances internally.

A ledger is a string of transfers such as `A3>A7:15+;` (account 3 sends 15 to account 7). The `+` means the transfer was valid. If the amount is more than the sender's balance, the marker is `x` and no balance changes. Every sequence starts from the same balances.

This repository holds the data simulator, tokenizer, training and evaluation code, and the tests. The model and the probing and intervention experiments (`model.py`, `activations.py`, `probes.py`, `intervene.py`) are not in the repository yet; they will be added once they are written.

## Install

```bash
make install PYTHON=python3.11     # creates .venv and installs the package (Python 3.11 or newer)
make test
```

On Kaggle or Colab, `pip install -e .` is enough; see `notebooks/kaggle_train.ipynb`. The optional GPT-2 tools: `pip install -e ".[gpt2]"`.

## Reproduce

```bash
make data CONFIG=configs/tiny.yaml                     # generate train/val/test data
python -m ledgergpt.train --config configs/tiny.yaml   # needs model.py (see below)
python -m ledgergpt.evaluate --config configs/tiny.yaml --ckpt runs/tiny/ckpt.pt
```

Everything comes from the config file: data settings, model size, training settings, output folders and Hugging Face repo ids. The device is picked automatically (CUDA, then Apple GPU, then CPU). Training writes `ckpt.pt` and `log.csv` to the run folder and resumes from `ckpt.pt` if it is there; pass `--no-resume` to start again, or `--stop-at STEP` to stop early and continue later.

## Kaggle and Hugging Face

Training is meant to run on Kaggle, with Hugging Face holding the data and the checkpoints, so a run can continue after a session ends.

1. Fill in the `hub:` section of the config: `data_repo` (a Hugging Face dataset repo) and `model_repo` (a model repo), each as `your-username/name`. Repos that `hub.py` creates are private unless you set `private: false`.
2. Put a Hugging Face token with write access in the `HF_TOKEN` environment variable, or as a secret called `HF_TOKEN` in Kaggle or Colab. The token is never stored in the repository.
3. On your machine: `python -m ledgergpt.data --config ...` then `python -m ledgergpt.hub push-data --config ...`.
4. On Kaggle, open `notebooks/kaggle_train.ipynb`, set `CONFIG`, and run all cells. It pulls the data, pulls the last checkpoint if there is one, trains in chunks of `CHUNK_STEPS`, and pushes the checkpoint after each chunk. If the session ends, run it again.

`hub.py` also has `pull-data`, `push-run` and `pull-run`. One run is one folder in the model repo (`ckpt.pt`, `log.csv`, `config.yaml`), one dataset is one folder in the dataset repo.

## Layout

```
configs/        tiny (CPU debug), s1m, s3m, s10m
ledgergpt/      ledger, tokenizer, data, train, evaluate, hub, plots
notebooks/      kaggle_train.ipynb
tests/
SPEC.md         the plan, to be filled in
LOG.md          research log template
UNCERTAINTIES.md  open questions and assumptions
```

## Model contract

`model.py` must expose `build_model(model_cfg, vocab_size)` returning a module with `forward(idx, targets=None) -> (logits, loss)` and a `block_size` attribute. The loss must be the default `F.cross_entropy`, because padding targets are marked `-100`. Until it exists, the training smoke test is skipped and `make train-tiny` stops with a message.
