# Do Small Transformers Track Balances? Probing the World Model of a Ledger

**Finding:** small transformers trained on money-transfer ledgers compute the sender's balance, and a linear probe can read it almost perfectly, but the balance only decides the outcome in the last layer or two. In the 3M model it sits readable but not yet decisive for about two layers.

**Write-up:** https://harshs1611.github.io/ledger-world-model/

![Probe R² and patching transfer by layer for the 1M and 3M models, three seeds each](posts/fig_readable_vs_decisive.png)

*Blue: how well a linear probe reads the sender's balance at the position before the `+`/`x` marker (R²). Orange: share of decisions that switch when that one position's hidden state is swapped in from a counterfactual ledger. Lines are means over 3 seeds, and bars show the range. The hollow points at layer 0 and the last layer are 0 and 1 by construction.*

A ledger is a string of transfers such as `A3>A7:15+;`: account 3 sends 15 to account 7, and `+` means the transfer went through. If the amount is more than the sender's balance, the marker is `x` and no money moves. The models see only these characters. To predict the marker, they have to work out the sender's balance from the history.

## Key results

Numbers are for 1M and 3M models, 3 training seeds each, on 2,000 test sequences (51,973 transfers). Details are in [LOG.md](LOG.md).

- **Behaviour.** Invalid-transfer recall is 0.787 ± 0.057 for 1M and 0.917 ± 0.003 for 3M, with valid recall about 0.999. Balanced accuracy is 0.892 ± 0.029 (1M) and 0.958 ± 0.002 (3M), against 0.8386 for the best amount-only rule and 0.8864 for the "ignores x" shortcut. Every 3M seed beats every 1M seed. 1M seed 0 was the best of three, and 1M seed 1 (0.863) falls below the shortcut.
- **Probes.** Peak sender-balance R² is 0.895 ± 0.045 (1M) and 0.978 ± 0.002 (3M), against at most 0.031 for an untrained model of the same architecture. Selectivity over a control task is 0.73 to 0.84 at the peak. Where the balance appears varies by seed: at layer 3, R² ranges from 0.350 to 0.793 (1M) and 0.316 to 0.682 (3M).
- **Patching gap.** Swapping in the decision-position state from a counterfactual ledger transfers at most 0.4% of decisions at layers 0 to 2. At layer 3 it transfers 0.8% to 17% (1M) and at most 1.2% (3M). About half switch only at the second-to-last layer. At layer 4 of 3M, the probe reads R² 0.84 to 0.91, but patching moves only 2% to 8% of decisions. The pre-registered H7, over 50% from layer 3, failed in all six models.
- **Steering is a negative result.** Pushing the hidden state along the probe's direction, enough to raise its reading by 20, flipped zero markers in both models, and random directions flipped zero too. A push of 400 moved the logit gap by at most 0.305. The direction a probe reads from is not the direction the model acts on.
- **Masked heads.** These follow up head ablations from [chaewon-research/ledgergpt-pruning](https://github.com/chaewon-research/ledgergpt-pruning). Zeroing L2H0 in 3M seed 1 drops the original probe's R² by 0.105, but a refitted probe recovers it (−0.007). The head moves the balance in activation space and doesn't remove it. Four of the five flagged heads behave this way (refitted drop at most 0.045). The exception is L0H3 in 1M seed 1 (−0.106).

All hypotheses were written in [SPEC.md](SPEC.md) and committed before each experiment ran. The failed ones are reported as failed.

## Reproduce

```bash
make install PYTHON=python3.11 && make test

C=configs/s1m.yaml R=runs/s1m-v2                      # or configs/s3m.yaml, runs/s3m-v2

python -m ledgergpt.data --config $C                  # 100k train, 2k val, 2k test ledgers
python -m ledgergpt.train --config $C                 # 20k steps; or pull the checkpoint:
python -m ledgergpt.hub pull-run --config $C          #   from Boogeymann/ledger-world-model-runs
python -m ledgergpt.evaluate --config $C --ckpt $R/ckpt.pt

python -m ledgergpt.activations --config $C --ckpt $R/ckpt.pt --out $R/acts_trained.npz
python -m ledgergpt.activations --config $C --out $R/acts_untrained.npz
python -m ledgergpt.probes --run 1M $R --out results/probes

python -m ledgergpt.patching --config $C --ckpt $R/ckpt.pt --name 1M --out results/patching
python scripts/fig_readable_vs_decisive.py            # the figure above, from results/
```

For the other seeds, use `configs/s1m_seed{1,2}.yaml` and `configs/s3m_seed{1,2}.yaml`. Steering is `ledgergpt.intervene`, and masked-head probes are `ledgergpt.masking`.

## Repo map

```
SPEC.md         predictions, written and committed before each experiment (H1 to H8)
LOG.md          research log, newest first: tried, expected, happened, next
results/        probes/, intervene/, patching/, seeds/, masking/, pairs/ (counterfactual pairs, with README)
ledgergpt/      simulator, tokenizer, model, training, evaluation, activations, probes, steering, patching, masking
configs/        tiny (CPU debug), s1m, s3m and their seed variants
scripts/        baselines, data check, figure, pair export
posts/          the figure
tests/          checks for every step, including deliberate-break tests
```

## Install

```bash
make install PYTHON=python3.11     # creates .venv and installs the package (Python 3.11 or newer)
make test
```

On Kaggle or Colab, `pip install -e .` is enough; see `notebooks/kaggle_train.ipynb`. The optional GPT-2 tools: `pip install -e ".[gpt2]"`.

Everything comes from the config file: data settings, model size, training settings, output folders and Hugging Face repo ids. The device is picked automatically (CUDA, then Apple GPU, then CPU). Training writes `ckpt.pt` and `log.csv` to the run folder and resumes from `ckpt.pt` if it is there. Pass `--no-resume` to start again, or `--stop-at STEP` to stop early and continue later.

## Kaggle and Hugging Face

Training is meant to run on Kaggle, with Hugging Face holding the data and the checkpoints, so a run can continue after a session ends.

1. Fill in the `hub:` section of the config: `data_repo` (a Hugging Face dataset repo) and `model_repo` (a model repo), each as `your-username/name`. Repos that `hub.py` creates are private unless you set `private: false`.
2. Put a Hugging Face token with write access in the `HF_TOKEN` environment variable, or as a secret called `HF_TOKEN` in Kaggle or Colab. The token is never stored in the repository.
3. On your machine: `python -m ledgergpt.data --config ...` then `python -m ledgergpt.hub push-data --config ...`.
4. On Kaggle, open `notebooks/kaggle_train.ipynb`, set `CONFIG`, and run all cells. It pulls the data, pulls the last checkpoint if there is one, trains in chunks of `CHUNK_STEPS`, and pushes the checkpoint after each chunk. If the session ends, run it again.

`hub.py` also has `pull-data`, `push-run` and `pull-run`. One run is one folder in the model repo (`ckpt.pt`, `log.csv`, `config.yaml`), and one dataset is one folder in the dataset repo.
