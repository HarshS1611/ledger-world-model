# Counterfactual ledger pairs

These are the pairs used in the activation patching experiment (H7 in `SPEC.md`), one file per model and seed. All six files hold the same 2000 pairs. Only `model_right_in_both` differs, because each model gets different pairs right.

## How a pair is built

1. Take a held-out test sequence (the 400 sequences not used to fit the probes) and a transfer `t` in it, the "current" transfer.
2. Pick an earlier valid transfer `j` that sends money into the current transfer's sender.
3. Change `j`'s amount to another amount with the same number of digits, so every later character keeps its position.
4. Keep the pair only if every marker before `t` is still correct in the new ledger (checked by replaying it), and the correct marker for `t` flips: `+` becomes `x`, or `x` becomes `+`.

So the two ledgers differ in exactly one earlier amount, and in the current marker. The sender's balance has moved to the other side of the current amount. Sequences and candidates are drawn in a fixed random order (seed 0) until there are 2000 pairs.

Both ledgers are cut right after transfer `t`, because transfers after `t` are not consistent in the counterfactual. Every marker in both strings is correct, and you can check it with `ledgergpt.ledger.replay`.

## Columns

| column | meaning |
|---|---|
| `pair` | row number, 0 to 1999 |
| `test_sequence` | index of the sequence in the test split (`data/main`, data seed 0) |
| `transfer` | index of the current transfer `t` in that sequence, counting from 0 |
| `changed_transfer` | index of the earlier transfer `j` whose amount was changed |
| `old_amount`, `new_amount` | `j`'s amount in the original and the counterfactual ledger |
| `original_marker`, `counterfactual_marker` | correct marker for `t` in each ledger (always different) |
| `decision_position` | character index of the last digit of `t`'s amount, where the model predicts the marker and where we patch |
| `model_right_in_both` | 1 if this model predicts the correct marker in both ledgers. Patching rates use only these pairs |
| `original_ledger`, `counterfactual_ledger` | the two ledgers, from the start of the sequence up to and including transfer `t` |

Pairs right in both ledgers: 1M seeds 0, 1, 2: 369, 191, 256. 3M seeds 0, 1, 2: 604, 611, 623.

The counterfactuals sit near the affordability boundary on purpose, which is where the models make most of their mistakes. That's why so few pairs are right in both ledgers.

Made by `scripts/export_pairs.py` from the `*_pairs.csv` index files that `ledgergpt.patching` writes.
