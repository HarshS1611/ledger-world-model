# SPEC

Written 2026-12-12, after training and the behaviour table, before any probe or intervention was run. The predictions below are fixed here so the results can prove them wrong.

## Question

Do small transformers trained on ledger text track account balances in their activations, and do they use them to decide whether a transfer is valid (`+`) or invalid (`x`)?

## Hypotheses

**H1. Where the sender's balance becomes readable.** At the position just before the marker (the last digit of the amount), a linear probe for the sender's balance before the transfer:
- 1M (5 blocks, hidden states 0 to 5): R² above 0.5 from layer 4, peak about 0.7 at layer 4 or 5.
- 3M (7 blocks, hidden states 0 to 7): R² above 0.5 from layer 3, peak about 0.85 at layer 5 or 6.

R² is reported together with mean absolute error (MAE), because balances run up to 351 with a long tail and a few extreme values can move R² a lot.

Reason: a balance is 50 plus the valid amounts received minus the valid amounts sent, so the model has to find the account's earlier transfers, read multi-digit amounts and check each earlier marker. That takes several layers of attention.

**H2. 3M's probes are stronger than 1M's.** Peak balance R² at least 0.1 higher for 3M, with lower MAE. Reason: 3M catches 91.7% of invalid transfers against 84.5% for 1M, and its loss drop started about 5000 steps earlier. A caveat: better behaviour does not guarantee a linear representation, so H2 could fail even if H1 holds.

The affordability probe ("can the sender pay?") is close to a tautology at the last layer: the saved last hidden state is taken before the final LayerNorm, and the logits are a linear readout of its normalised version, so a linear probe there is close to a linear readout of the behaviour (before the final LayerNorm). The comparison only means something at earlier layers. The prediction is about the first layer where affordability becomes readable (balanced accuracy above the amount <= 50 rule's 0.8386): layer 3 for 1M and layer 3 for 3M.

**H3. Layer 0 (embedding output) is near zero.** Balance R² below 0.05 at layer 0. Reason: layer 0 is one token's embedding plus its position embedding, with no information from any earlier token. At a `;` the token is always `;`, so only the position varies, and the mean balance is 50 at every position (the 8 accounts always hold 400 between them). At the position before the marker the token is the amount's last digit, which says a little (a valid amount can't exceed the balance), so a small value above zero is possible there.

**H4. Exact balances, not the "sender has already sent a lot" shortcut.** Two shortcut rules were checked on the test split (51973 transfers) before writing this:

| rule | valid recall | invalid recall | balanced |
|------|--------------|----------------|----------|
| true balance (replay check) | 1.0000 | 1.0000 | 1.0000 |
| amount <= 50 | 0.8703 | 0.8070 | 0.8386 |
| sent only (ignores money received) | 0.5085 | 1.0000 | 0.7543 |
| ignores `x` (counts failed transfers as done) | 0.8841 | 0.8887 | 0.8864 |
| 1M model | 0.9985 | 0.8450 | 0.9218 |
| 3M model | 0.9988 | 0.9168 | 0.9578 |

Both models beat both shortcuts, so neither shortcut alone explains the behaviour. A mix of shortcuts still could. In the probes, the "sent a lot" shortcut would look like this: a probe for the amount sent so far is strong, a probe for the amount received so far is weak, and the balance probe's errors line up with the amount received. Prediction: both sent-so-far and received-so-far are readable at the best layer, and when the balance probe's predictions are regressed on the two, the coefficients come out close to -1 and +1.

**H5. The probes find real structure.** The untrained-model baseline stays below R² 0.2 at every layer. The control task gives clearly positive selectivity at the best layer.

Control task, adapted from Hewitt and Liang (who defined it for classification) to regression. The "input" is what the probed position can see directly:
- Sender-balance probe (position before the marker): each (sender, last digit of the amount) pair gets one fixed random balance, drawn from the real balances of the probe's training set. 8 senders x 10 digits = 80 control values.
- All-balance probe (at `;`): each (account, transfer index in the sequence) pair gets one fixed random balance, drawn the same way.

The control values are drawn once with a fixed seed. Selectivity = real R² minus control R², on the same held-out sequences.

**H6. The model uses the balance.** Steering uses the balance probe's direction, not the affordability direction: steering along the affordability direction at a late layer is nearly certain to move P(`x`), for the same reason as in H2.

At the best middle layer (the earliest layer within 0.05 of the peak balance R², excluding the last layer), add 20 * w / |w|² to the hidden state at the position before the marker, where w is the sender-balance probe's weight vector. This raises the probe's reading of the sender's balance by exactly 20. Predictions:
- Invalid transfers whose amount is above the real balance but at most real balance + 20 flip from `x` to `+`: at least half of them.
- Invalid transfers with amount above real balance + 20 mostly don't flip: under 10%.
- Subtracting 20 instead flips valid transfers whose amount is within 20 of the balance from `+` to `x`, at least half of them; valid transfers further below the balance stay `+`.
- A random direction with the same norm flips under 5% of transfers in every group.

## Data

`data/main` from `configs/s1m.yaml` (the same for s3m): 100000 train, 2000 val and 2000 test sequences of 256 characters. 8 accounts, each starting at 50, amounts 1 to 99, about 10% invalid (10.5% measured). On the test split, balances after each transfer have mean 50.0, sd 40.2, min 0 and max 351. Invalid transfers lean toward poorer senders (see UNCERTAINTIES.md).

## Models

| run | params | layers | width | heads | final val loss |
|-----|--------|--------|-------|-------|----------------|
| s1m-v2 | 1.03M | 5 | 128 | 4 | 0.8338 |
| s3m-v2 | 3.17M | 7 | 192 | 6 | 0.8275 |

One seed each so far. Both have the same lr schedule (warmup 500, cosine to 0.00006) and 20000 steps.

## Experiments

1. Activations: run the test split with `return_hidden=True`. Save every layer's hidden state at the position before each marker (with sender, amount, the sender's balance before the transfer, validity, sent-so-far and received-so-far), and at each `;` (with all 8 balances after the transfer).
2. Balance probes: linear regression, per layer and per model. Two targets: the sender's balance before the transfer (position before the marker), and every account's balance (at `;`).
3. Affordability probe: logistic regression for "amount <= sender's balance", per layer, at the position before the marker.
4. Shortcut probes (H4): sent-so-far and received-so-far, at the same positions.
5. Untrained-model baseline: the same probes on a freshly initialised model of each size.
6. Control task: random labels fixed per input, then selectivity.
7. Intervention: shift the sender-balance probe's reading by +20 and -20 at the best middle layer, against a random direction of the same norm (H6).

Probes use all 2000 test-split sequences, split by sequence into 1600 for fitting and 400 for scoring (fixed seed), so a probe never sees the sequence it is scored on. The activations and probe code must use this same split.

## Metrics

- Balance probes: R² and MAE (in balance units) on the held-out probe sequences.
- Affordability probe: valid recall, invalid recall, balanced accuracy.
- Control task: selectivity = real R² minus control R².
- Intervention: fraction of transfers whose marker flips, per group (inside or outside the 20-unit window, valid or invalid), for the probe direction and the random direction.

## Baselines and controls

Always `+`; amount <= 50; the two shortcut rules in H4; layer 0; the untrained model; the control task; a random intervention direction.

## Done means

Every probe runs for every layer of both models and of the untrained models. The control task and the intervention have run. Every hypothesis above is marked held or failed in LOG.md, with the numbers.

## Limits

- Linear probes only. A balance stored nonlinearly would be missed.
- One seed per size until the seed runs. No error bars yet.
- Teacher-forced: the model always sees the true text before the marker.
- Synthetic, fixed-format data, with 8 accounts and the generator's own biases.
- One final checkpoint per run, so this can't show when balance tracking appears during training.

## Addendum 2026-12-14: H7 (written after H6 failed, before any patching was run)

H6 failed: steering along the balance probe's direction flipped no markers. H7 tests whether the model uses the balance without relying on any probe direction.

**Counterfactual pairs.** For a held-out transfer the model gets right, change the amount of one earlier valid transfer into the sender, keeping the same number of digits so every position lines up. Keep the pair only if the changed ledger is still consistent (every earlier marker stays correct, checked with `replay`), the current transfer's correct marker flips, and the model gets both versions right.

**Patching.** Run the original ledger. At layer L, at the position before the current marker, replace the hidden state with the one from the counterfactual run, and rerun the layers after L. Transfer rate = share of pairs whose marker switches to the counterfactual answer. Done for every layer, both models.

**H7.** Patching at layers 0 to 2 transfers almost nothing (under 10% of pairs). Patching from layer 3 onward transfers most of them (over 50%). If it holds, the balance is computed at the decision position from layer 3 on and the model uses it. If patching this one position fails at every layer below the last, the model re-reads the earlier transfers after the patch instead, which is a finding too.

Layer 0 transfers nothing by construction: the token and position at the decision position are the same in both ledgers. At the last layer the patch replaces everything the logits read, so it transfers by construction too. The informative layers are those in between.

## Addendum 2026-12-23: H8, masked-head probes (written before any masked run)

Chaewon's head ablations (repo `chaewon-research/ledgergpt-pruning`, `results/cross_seed`, `results/individual_heads`) flag heads whose masking hurts marker accuracy. For some of them (L2H0 in 3M seed 1) accuracy at a fixed threshold drops a lot but recovers after refitting the threshold, and pair ordering barely changes. This tests whether such a head carries the balance or only shifts where it sits in activation space.

**Masking.** The same method as Chaewon's `pruning_pilot.gates`: a forward hook on `blocks[b].sa.heads[h]` multiplies that head's output by 0 at every position, before the heads are concatenated. Head indices are 0-based block numbers, as in Chaewon's repo, so masking block b changes hidden states b+1 onward.

**Two probe readings**, sender balance at the position before the marker, same 1600/400 split as the main probes:
- Old probe: the ridge probe fitted on the unmasked model's fit rows, applied to the masked model's held-out activations. A drop means the balance moved in activation space (the counterpart of Chaewon's fixed threshold).
- Refitted probe: a new ridge probe fitted and scored on the masked activations. If it stays high, the balance is still linearly there (the counterpart of the refitted threshold).

Reported at every hidden state after the masked block. The predictions use the last hidden state.

**Heads.** Flagged, then a control from the same layer (the head with the smallest effect in Chaewon's rankings for that checkpoint):

| checkpoint | flagged | control |
|---|---|---|
| 1M seed 0 | L3H3 | L3H2 |
| 1M seed 1 | L0H3 | L0H1 |
| 1M seed 2 | L2H2 | L2H3 |
| 3M seed 1 | L2H0 | L2H3 |
| 3M seed 2 | L2H2 | L2H5 |

**H8**, with "drop" meaning the R² falls by more than 0.05 from the unmasked model's:
- 3M seed 1 L2H0 (fixed accuracy -30.6, refitted -4.6, pair ordering -2.3 points): the old probe drops, the refitted probe does not. The head shifts the representation.
- 3M seed 2 L2H2 (fixed -22.7, refitted -17.5, ordering -11.8): both drop. The head carries balance information.
- 1M seed 1 L0H3 and 1M seed 2 L2H2 (fixed accuracy up, ordering down 10 to 12 points): the refitted probe drops.
- 1M seed 0 L3H3 (ordering -6.5 points, large threshold shift): the old probe drops; the refitted one drops less than the old one.
- All five controls: neither probe drops.

**Sanity check, before any masked result is read:** masking no head must reproduce the saved unmasked activations and probe R² exactly.

Limits: zero ablation can push activations off their usual range, so an old-probe drop may partly reflect that. One probe type (linear). Five checkpoints, one flagged head each.

## Addendum 2026-12-25: H9, balance estimate vs decision midpoint (written before any H9 run)

Chaewon's margin set for 3M seed 2 (her repo, `evaluation/margin_evaluation.json` and `results/single_head_margin/scores.json`, at commit 995435b): 300 histories, each a fixed run of 7 transfers followed by one transfer from the same sender at 10 margins (balance minus amount: ±1, ±2, ±5, ±10, ±20). Her scores are logit(`+`) minus logit(`x`) at the position before the marker, for the unmasked model and with each layer-2 head zeroed. Her files are private, so they are not copied here. The script takes their paths and checks their sha256.

**Already seen before writing this.** Chaewon's midpoint/gap decomposition. Masking L2H2 costs 24.18 points of AUROC at margin 2, of which the midpoint (the average score of the +2 and −2 versions of a history) accounts for 17.68 and the gap 6.50. The midpoint SD across histories rises from 1.26 to 3.28. So "L2H2 moves midpoints differently in each history" is not a prediction here.

**Score check, before anything else.** Our score at `marker_index - 1` (full padded text, same masking as H8) must match hers for all 3000 examples and all 7 configurations (unmasked, L2H0 to L2H5), max absolute difference under 1e-3, with examples matched by (block_id, margin). If any configuration fails, stop and report only that.

**Balance estimate.** The old probe from H8: ridge on the unmasked 3M seed 2 fit rows, sender balance at the position before the marker. Applied to unmasked and masked hidden states of the 3000 examples. Primary: last hidden state. Secondary, labelled as such: hidden state 3, right after the masked block.

**Per-history shifts**, for history i at margin m:
- balance shift: masked minus unmasked estimate, averaged over the +m and −m versions;
- midpoint shift: masked midpoint minus unmasked midpoint, midpoint being the mean score of the +m and −m versions.

**H9.** Pearson r between the two shifts across the 300 histories, at margin 2, for L2H2, last hidden state. Predicted: r ≥ 0.5. L2H2's midpoints move because its balance estimate moves.
- r ≥ 0.5: the midpoint shift comes from the balance estimate.
- r < 0.3 (including negative r): the balance estimate is not what moves; the step after it does.
- 0.3 ≤ r < 0.5: mixed.

At the last hidden state the score and the probe read the same vector, so any perturbation can move both together. The balance reading therefore also needs L2H2's r to be above the r of all five other layer-2 heads. If it isn't, the result is reported as "not distinguishable from a general perturbation". 95% intervals from 2000 bootstrap draws over histories.

**Descriptive, no predictions:**
- the unmasked probe's accuracy on these histories (MAE first, since balances only span 30 to 79; R² second), against its held-out MAE of 3.8 on the test split;
- probe error (estimate minus true balance) by margin, for each configuration;
- spread of the estimate within a history (SD over its 10 versions, whose true balance is the same), averaged over histories;
- slope of score against the true margin and against the estimated margin (estimate minus amount), pooled OLS over margins up to ±5, for each configuration. Errors in the estimate flatten the second slope, so the two are compared;
- the H9 correlation at the other margins.

Limits: these histories are short (8 transfers, marker at positions 72 to 78) next to the test split (about 26 transfers), so the probe sees a distribution shift. One checkpoint, one probe type, zero ablation only.
