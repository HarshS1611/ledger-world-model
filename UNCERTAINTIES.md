# Uncertainties and open questions

Nothing in this repository has been trained, and no experiment has been run. The only numbers below are parameter counts computed from elementaryGPT's `GPTLanguageModel`, and test tolerances.

## Decisions you made (asked before building)

- A sequence holds whole transfers only and is right-padded with a PAD token (id 0, character `_`) to exactly `seq_len`.
- Accounts are zero-based: `A0` to `A{n_accounts-1}`, and the number in the text is the column in the balance array.
- `model.py` exposes `build_model(model_cfg, vocab_size)`; the module's `forward(idx, targets=None)` returns `(logits, loss)`, as in elementaryGPT.

## Decisions I made that your spec did not cover

**Simulator**
- Amounts run from 1 to `max_amount`. Amount 0 never occurs.
- Valid transfers: the sender is uniform among accounts with balance at least 1, and the amount is uniform from 1 to `min(balance, max_amount)`. Receivers are uniform among the other accounts. I did not shape this distribution, and it matters: in 2,000 generated sequences (default config, seed 11, `seq_len` 256) the richest account ended with 146 on average and the poorest with 2, starting from 50 each, and 4.3% of all balance values were exactly 0. Balances spread out a lot. Whether that is the ledger you want for the probing questions is yours to decide.
- Invalid transfers: the sender is uniform among accounts with balance below `max_amount`, and the amount is uniform from `balance + 1` to `max_amount`. So invalid transfers lean towards poorer senders.
- `invalid_fraction` is applied per transfer as a coin flip. When no account can be asked for too much (every balance is at least `max_amount`, for example with `start_balance` above `max_amount`), the transfer falls back to valid, so the real fraction can be slightly lower. The test only checks that the fraction is within 0.02 of the setting. Measured on those 2,000 sequences: 0.101 invalid at `seq_len` 256 and 0.099 at 128, with a setting of 0.1.
- Each sequence restarts from `start_balance`; no state carries over between sequences.
- The number of transfers per sequence varies, because transfers differ in length. The generator stops at the first transfer that does not fit. Measured with the same 2,000 sequences: 26.0 transfers on average at `seq_len` 256 (between 25 and 27), and 12.9 at `seq_len` 128 (between 12 and 13).
- Train, val and test come from independent seeds (`SeedSequence`). I did not check for duplicate sequences across splits beyond a test on small splits.

**Data**
- Tokens: flat `uint8` `.bin`, reshape to `(n, seq_len)`. Labels: one `.npz` per split, padded with `-1`; `valid` is `int8` (1 valid, 0 invalid, -1 no transfer). Balances are `int16` unless `n_accounts * start_balance` is 32768 or more.
- I have not generated the `s*` datasets, so their size on disk and generation time are unmeasured.

**Training**
- Constant learning rate: no warmup, no schedule, no gradient clipping. AdamW.
- One `ckpt.pt`, overwritten at each checkpoint. There is no per-step history, which you would need for probing across training.
- Training batches are sampled with replacement from the training sequences. `train_loss` in `log.csv` is the loss of that single step's batch, so it is noisy. `val_loss` uses the same fixed set of validation batches at every evaluation.
- Padding is excluded from the loss by setting those targets to `-100`. This only works if your model's loss is `F.cross_entropy` with its default `ignore_index`. If it is not, padding will be trained on, and nothing will warn you. This is stated in `model.py`.
- Resume restores the batch RNG, torch's RNG and the optimizer, and is tested to match an uninterrupted run, but only on CPU with a stand-in model that has no dropout. GPU runs are seeded but not made bit-reproducible (`use_deterministic_algorithms` is not set).

**Evaluation**
- Marker accuracy is teacher-forced and by default chooses between `+` and `x` only, so chance is 50%. `restrict_to_markers=False` uses the argmax over the whole vocabulary.
- About 10% of transfers are invalid with the default config, so a model that always says `+` scores high overall. That is why valid and invalid are reported separately, and why `overall_acc` should be read with care.
- Free-running generation (the model writing its own markers) is not evaluated.

**Other**
- `ledgergpt/config.py` (load config, seed, pick device) is not in your layout; I added it so `data.py` and `train.py` share it.
- Device auto-detect is CUDA, then Apple GPU (MPS), then CPU. MPS is beyond your spec.
- `requires-python` is `>=3.11`. Kaggle and Colab images may run an older Python; I have not checked.
- `pytest` is a runtime dependency, as your list says. `huggingface_hub` is a runtime dependency too, added because you plan to keep data and models on Hugging Face (it was not in your list).
- The folder is now `ledger-world-model`, matching the repository name. The Python package is still `ledgergpt`; the distribution name in `pyproject.toml` is `ledger-world-model`. The venv was rebuilt after the rename. There is no git repository yet and nothing has been pushed.

**Kaggle and Hugging Face (added after your last message)**
- Layout on Hugging Face: one dataset repo, with one folder per dataset (`train.bin`, `*_labels.npz`, `meta.json`), and one model repo, with one folder per run (`ckpt.pt`, `log.csv`, `config.yaml`). That layout is my choice.
- `ckpt.pt` is the full checkpoint (weights, optimizer state, RNG states), because resuming needs all of it. That is larger than weights alone. I have not measured the size, and there is no weights-only upload and no model card or dataset card.
- Repo ids are not set: `hub.data_repo` and `hub.model_repo` are `null` in every config, and `hub.py` refuses to run until you fill them in. Repos it creates are private unless `hub.private` is `false`. The token only comes from `HF_TOKEN`.
- `train.py` got a `--stop-at STEP` option, which your spec did not ask for. The notebook uses it to train in chunks (`CHUNK_STEPS = 2000`, a placeholder) and push after each chunk, so a Kaggle session that ends loses at most one chunk. Every push uploads the whole `ckpt.pt` again; I do not know how much storage that adds up to on Hugging Face, or what the limits on private repos are.
- Resuming does not compare the pulled `config.yaml` with the config you are running. If you change a setting between sessions, the run will resume without warning.

## Things I could not verify

- **The overfit-one-batch test is skipped** until `model.py` exists. Its threshold (final loss under 0.25 times the first loss, in 300 steps, at the learning rate in `tiny.yaml`) is a guess and has never run. It may be too strict or too loose.
- **Config values are placeholders:** learning rates, steps, batch sizes, `seq_len` (128 for tiny, 256 for the rest) and dataset sizes have not been tuned or run.
- **Model sizes.** `s1m`, `s3m` and `s10m` were picked by counting trainable parameters of elementaryGPT's `GPTLanguageModel` (vocab 17, block size 256): 1,026,833 (128 dims, 5 layers), 3,166,097 (192 dims, 7 layers), 9,949,457 (320 dims, 8 layers). `tiny` is 110,097 (64 dims, 2 layers, block size 128). The count changes if your ported model differs, so check it after porting.
- **The notebook has never been run** on Kaggle or Colab. I ran its Python cells locally, with Hugging Face switched off: data is generated, and training stops at the `model.py` stub with its message. The Kaggle parts are untested: the `kaggle_secrets` API, the Internet and GPU settings, and whether `/kaggle/working` keeps the files. The same goes for Colab's `userdata`. `REPO_URL` is my guess (`https://github.com/HarshS1611/ledger-world-model.git`); the repository does not exist yet, and a private one needs a token. I do not know Kaggle's GPU time limits.
- **`hub.py` has never talked to the real Hugging Face service**, since that would create repos on your account. It is tested against a local stand-in that copies files the way `upload_folder` and `snapshot_download` are documented to, and against the real library's parameter names (installed `huggingface_hub` 2.4.0). How the real service handles `allow_patterns` together with `path_in_repo`, or the first pull when the repo does not exist yet, is unchecked. The error handling for a missing repo is tested with a synthetic `RepositoryNotFoundError`.
- **One test imports `httpx2`**, which `huggingface_hub` 2.4.0 brings in. It may break with a different version of that library.
- **The `gpt2` extra** (`transformer_lens`, `transformers`, `peft`) was never installed here, so version conflicts with torch are unchecked.
- **Training code is tested with a stand-in model**, not yours. How it behaves with your real model is untested.

## Open questions for you

1. **Probe target.** A regression on each account's balance, balances binned into classes, or something else? One probe per account or a joint one?
2. **Residual stream access.** Forward hooks on your blocks, or a method on the model that returns every layer's output? Should the embedding output count as layer 0?
3. **Checkpoint history.** Do you need checkpoints at several points in training (to probe how the representation develops), or only the final one?
4. **Hugging Face repo ids.** What should `data_repo` and `model_repo` be, and under which Hugging Face account? Should the data repo be public once the experiments are done, and do you want model and dataset cards written?
5. **Sequence length for the real runs.** 256 characters is about 26 transfers, so each account is touched only a few times per sequence. Is that enough history to make balance tracking hard, or should the `s*` configs use longer sequences?
