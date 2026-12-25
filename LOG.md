# Research log

One entry per session, newest first. Copy the block below.

---

## 2026-12-25 (balance estimate vs decision midpoint: H9)

## Tried
`margin_probe.py`, as pre-registered in the SPEC.md H9 addendum (committed 3cc62b7 before any H9 run). Chaewon's margin set for 3M seed 2 (her repo, commit 995435b, read as data, her code not run): 300 histories x 10 margins. Same checkpoint as hers (sha256 checked). For the unmasked model and each layer-2 head zeroed, the score logit(`+`) - logit(`x`) at the position before the marker, and the H8 old probe (fitted on unmasked test-split activations) at hidden states 7 and 3. Her files are private, so only aggregates are committed (`results/h9/`, with the input sha256s). Tests check the score against a prefix-only forward, that masking changes only later states, the +m/-m pairing, and that a noisy regressor flattens a slope; breaking the pairing or reading one position early made a test fail.

## Expected
H9: across the 300 histories at margin 2, the L2H2 balance-estimate shift and midpoint shift correlate with r >= 0.5 at the last hidden state, and more than for the five other layer-2 heads. Chaewon's midpoint/gap split was already known, so not a prediction.

## Happened
Score check passed: max difference from her scores 1.8e-5 or less in all 7 configurations (cutoff 1e-3).

Dense probe on her short histories (8 transfers): last layer MAE 3.54 (test split 3.81), R² 0.91, mean error +0.09. So no distribution-shift penalty at the last layer. Layer 3 is poor here: MAE 15.4, R² -0.66, biased +13.6 (on the test split it was already only 0.32 R² for this seed).

Margin 2, last hidden state, per-history shifts (SD across histories) and their correlation:

| head | r [95%] | balance shift, mean (SD) | midpoint shift, mean (SD) |
|---|---|---|---|
| **L2H2** | 0.71 [0.65, 0.76] | -3.92 (7.22) | -3.86 (3.44) |
| L2H0 | 0.92 [0.90, 0.93] | -1.42 (3.42) | -0.70 (1.15) |
| L2H1 | 0.89 [0.87, 0.91] | -2.07 (3.52) | -0.82 (1.06) |
| L2H3 | 0.83 [0.79, 0.86] | +0.68 (0.99) | +0.13 (0.33) |
| L2H4 | 0.86 [0.83, 0.89] | +2.32 (2.56) | +0.59 (0.84) |
| L2H5 | 0.72 [0.66, 0.76] | -0.70 (1.69) | +0.20 (0.60) |

- **H9: r >= 0.5 held (0.71), "above all five controls" failed.** Every other head is as high or higher (0.72 to 0.92). As pre-registered, this counts as not distinguishable from a general perturbation. At the last layer the probe and the score read the same vector, so any head that moves the state moves both together.
- What does set L2H2 apart is size, not correlation: its balance shift varies about twice as much across histories (SD 7.2 against 3.5 or less) and its midpoint shift three times as much (3.4 against 1.15 or less).
- Layer 3 (secondary): L2H2's r is about 0 at every margin (0.02 at margin 2), while the controls range from -0.35 to +0.23. Right after the mask, the probe's balance shift is nearly constant across histories (+5.4, SD 1.4) and doesn't predict which histories' midpoints move. Weak evidence, since the layer-3 probe is poor on these histories.
- Other margins, last layer: L2H2's r rises with margin (0.70 at 1, 0.76 at 5, 0.85 at 10, 0.90 at 20).

Descriptive:
- Slope of score against margin (|margin| <= 5): unmasked 0.70 per balance unit; L2H2 0.46; other heads 0.68 to 0.71. Against the probe-estimated margin the slopes are flatter (0.31 unmasked, 0.33 L2H2), so Chaewon's point holds: probe error flattens the slope, and the true-margin slope is the one to quote.
- With L2H2 masked the probe reads the balance about 3 to 6 lower (more at negative margins) and its MAE doubles (6.7 to 8.9 against 3.2 to 4.2).
- The estimate varies within a history even though the true balance is fixed: SD 2.37 unmasked, 2.53 with L2H2.

Reading: masking L2H2 lowers the balance read at the last layer (-3.9 balance units on average) and lowers the midpoints (-3.9 logits; the two are in different units). Exploratory, not pre-registered: at the unmasked slope of 0.70 logits per balance unit, a -3.9 balance shift would predict about -2.7 logits, less than the -3.9 seen. And under L2H2 the slope against the true margin drops (0.70 to 0.46) while the slope against the estimated margin doesn't (0.31 to 0.33), as if the score still follows the model's own balance reading. But the per-history test can't tell this apart from the generic coupling that every head shows, so H9 doesn't show the midpoint shift comes from the balance estimate. L2H2 is the head that disturbs both the most and flattens the score-margin slope.

## Next
- A test that breaks the shared-vector coupling: read the balance at an earlier layer with a probe that works on these histories (layers 4 to 6), or refit the probe on short histories.
- Send Chaewon the aggregates; ask before publishing anything per example from her data.
- Mean ablation instead of zero ablation (still open from H8).

---

## 2026-12-23 (masked-head probes: H8)

## Tried
`masking.py`, as pre-registered in the SPEC.md H8 addendum (committed 83e244a before any masked run). Zero-ablate one attention head at every position, with the same method as Chaewon's `pruning_pilot.gates` (read from her repo, not run). Then read the sender's balance at the position before the marker in two ways: the old probe (fitted on the unmasked model) applied to the masked activations, and a probe refitted on the masked activations. Five flagged heads from Chaewon's ablations, each with an unflagged control from the same layer. Sanity check: masking nothing reproduced the saved activations exactly in all five checkpoints, and hidden states before the masked block are unchanged. Tests check that the hook equals zeroing the head's value weights, that only later hidden states change, and that hooks are removed after an error. Breaking the hook on purpose (halving instead of zeroing; masking the wrong block) made tests fail.

## Expected
See SPEC.md H8. "Drop" means R² falls by more than 0.05 from the unmasked model, at the last hidden state.

## Happened
Sender balance R² at the last hidden state (change from unmasked in brackets):

| checkpoint | head | unmasked | old probe | refitted probe |
|---|---|---|---|---|
| 3M seed 1 | **L2H0** | 0.980 | 0.875 (-0.105) | 0.973 (-0.007) |
| | L2H3 (control) | 0.980 | 0.960 (-0.020) | 0.978 (-0.002) |
| 3M seed 2 | **L2H2** | 0.977 | 0.923 (-0.054) | 0.964 (-0.013) |
| | L2H5 (control) | 0.977 | 0.972 (-0.005) | 0.974 (-0.003) |
| 1M seed 0 | **L3H3** | 0.945 | 0.843 (-0.102) | 0.914 (-0.031) |
| | L3H2 (control) | 0.945 | 0.921 (-0.024) | 0.945 (0.000) |
| 1M seed 1 | **L0H3** | 0.856 | 0.715 (-0.141) | 0.750 (-0.106) |
| | L0H1 (control) | 0.856 | 0.800 (-0.056) | 0.816 (-0.040) |
| 1M seed 2 | **L2H2** | 0.884 | 0.691 (-0.193) | 0.839 (-0.045) |
| | L2H3 (control) | 0.884 | 0.878 (-0.006) | 0.887 (+0.003) |

Every layer is in `results/masking/*_masking.csv`.

- **3M seed 1 L2H0, "old drops, refitted doesn't": held.** -0.105 against -0.007. The balance is all still there, it just moved. This matches Chaewon's result for the same head: accuracy at a fixed threshold falls a lot, but pair ordering barely changes. The control head in the same layer moves the old probe only -0.020.
- **3M seed 2 L2H2, "both drop": failed.** At the last layer only the old probe drops (-0.054); the refitted probe is within 0.013. In the middle the refitted probe does drop (layer 4: 0.912 to 0.838; layer 5: 0.955 to 0.876), and it recovers by layer 6. So this head slows the balance down rather than removing it, at least as far as a linear probe can tell. That doesn't explain Chaewon's large pair-ordering loss (-11.8 points) for this head, so the head may matter for something other than the balance.
- **1M seed 1 L0H3, "refitted drops": held.** -0.106. It's the only flagged head that removes balance information. Its effect starts right at layer 1 (0.290 to 0.217).
- **1M seed 2 L2H2, "refitted drops": failed, narrowly.** -0.045, just under the 0.05 line. The old probe drops the most of any head (-0.193).
- **1M seed 0 L3H3, "old drops, refitted drops less": held.** -0.102 against -0.031. One layer after the mask the refitted probe also drops (layer 4: 0.927 to 0.814), then recovers partly.
- **Controls, "neither drops": 4 of 5 held.** 1M seed 1 L0H1 fails: old -0.056, refitted -0.040. In that model, masking either layer-0 head hurts. With only 4 heads per layer in 1M, each layer-0 head may be needed.

Not predicted:
- Right after the masked block, the old probe can go far below zero (3M seed 1 layer 3: -1.19 for L2H0, -0.23 for its control). Zero ablation pushes the next hidden state away from where the probe was fitted, for flagged and control heads alike. So the size of the old-probe drop right after the mask says little; the comparison at later layers, against the control, is what counts.
- Overall picture: 4 of 5 flagged heads mainly shift where the balance sits and leave it readable by a new probe (refitted drop 0.045 or less at the last layer). Masking a head mostly changes the representation's position, not its content. This fits Chaewon's finding that refitting the threshold recovers most of the fixed-threshold losses.

## Next
- Mean ablation instead of zero ablation, to check the old-probe drops aren't caused by off-distribution activations.
- Ask Chaewon what 3M seed 2 L2H2 might carry besides the balance, given its large pair-ordering loss.
- Patching with the masked model: does masking L2H0 change where the decision is made?

---

## 2026-12-17 (3M seeds 1 and 2)

## Tried
Retrained 3M with `train.seed` 1 and 2 (`configs/s3m_seed1.yaml`, `s3m_seed2.yaml`), same data and schedule, 20000 steps. Evaluation, activations, probes and patching on each, as for the 1M seeds. Untrained baseline shared with seed 0.

## Expected
3M seed 0 is typical, as 1M seed 0 was not, and the 1M vs 3M gap is larger than the seed spread.

## Happened
| | seed 0 | seed 1 | seed 2 | mean ± sd |
|---|---|---|---|---|
| final val loss | 0.8275 | 0.8266 | 0.8266 | 0.8269 ± 0.0005 |
| valid recall | 0.9988 | 0.9990 | 0.9989 | 0.9989 |
| invalid recall | 0.9168 | 0.9132 | 0.9194 | 0.917 ± 0.003 |
| balanced accuracy | 0.9578 | 0.9561 | 0.9592 | 0.958 ± 0.002 |
| sender balance R², layer 3 | 0.682 | 0.335 | 0.316 | |
| sender balance R², layer 4 | 0.843 | 0.844 | 0.912 | |
| peak R² (layer 6 or 7) | 0.977 | 0.980 | 0.977 | 0.978 ± 0.002 |
| MAE at last layer | 3.9 | 3.6 | 3.8 | |
| selectivity at last layer | 0.831 | 0.839 | 0.829 | 0.833 ± 0.005 |
| untrained R², max | 0.031 | 0.031 | 0.031 | |
| affordability balanced, layer 3 | 0.906 | 0.848 | 0.843 | |
| patching pairs right in both ledgers | 604 | 611 | 623 | |
| patching transfer, layers 0 to 2 | 0 | at most 0.002 | 0 | |
| patching transfer, layer 3 | 0.012 | 0.003 | 0.000 | |
| patching transfer, layer 4 | 0.071 | 0.077 | 0.022 | |
| patching transfer, layer 5 | 0.202 | 0.188 | 0.225 | |
| patching transfer, layer 6 | 0.503 | 0.409 | 0.555 | |

- 3M is far more stable than 1M: val loss sd 0.0005 against 0.0056, invalid recall sd 0.003 against 0.057. 3M seed 0 is typical.
- Size matters, now with seeds: every 3M seed beats every 1M seed on val loss, invalid recall and peak R². Mean invalid recall 0.917 against 0.787; the val loss gap (0.013) is over twice the 1M sd. All three 3M seeds beat the "ignores x" shortcut (0.8864) by about 0.07.
- H2 (3M peak R² at least 0.1 higher): fails on seed means too, 0.978 against 0.895 (+0.083). Closer than seed 0 alone (+0.032), since 1M seed 0 was the best 1M seed.
- H1 for 3M ("above 0.5 from layer 3"): holds for seed 0 only. Seeds 1 and 2 cross at layer 4 (0.84 and 0.91). Seed 0's layer 3 is the odd one here, the opposite of 1M, where seed 2 was late. Peak is higher than predicted (0.98 against about 0.85). H3 and H5 hold in all six models.
- H7 fails in all three 3M seeds: layer 3 transfers at most 1%, and over 50% comes only at layer 6 (seeds 0 and 2) or not before the last layer (seed 1, 0.409 at layer 6).
- Readable is not enough. At layer 4 the probe gets R² 0.84 to 0.91 in all three 3M seeds, yet patching that one position transfers 2% to 8%. In 3M the balance becomes linearly readable at the decision position two layers before patching it there decides the marker. In 1M, patching at the first layer with R² above 0.84 (layer 4) already transfers 33% to 56%. Our reading: the bigger model keeps re-reading the earlier transfers in later layers, so one patched position gets outvoted. Not tested yet.

## Next
- Patch the earlier transfer positions too (where the changed amount is), to test the re-reading idea.
- Bootstrap intervals over the test set for each seed.

---

## 2026-12-15 (1M seeds 1 and 2)

## Tried
Retrained 1M with `train.seed` 1 and 2 (`configs/s1m_seed1.yaml`, `s1m_seed2.yaml`): same data (data seed 0), same schedule, 20000 steps. Then evaluation, activations, probes and patching on each, exactly as for seed 0. The untrained baseline is shared, since it doesn't depend on the train seed. Note: each seed's val loss uses slightly different fixed val batches (seed + 1), so compare seeds on the test-set numbers.

## Expected
Seed 0's results hold up across seeds.

## Happened
| | seed 0 | seed 1 | seed 2 | mean ± sd |
|---|---|---|---|---|
| final val loss | 0.8338 | 0.8448 | 0.8409 | 0.8398 ± 0.0056 |
| valid recall | 0.9985 | 0.9954 | 0.9955 | 0.9965 |
| invalid recall | 0.8450 | 0.7313 | 0.7853 | 0.787 ± 0.057 |
| balanced accuracy | 0.9218 | 0.8634 | 0.8904 | 0.892 ± 0.029 |
| sender balance R², layer 3 | 0.793 | 0.702 | 0.350 | |
| sender balance R², layer 4 | 0.927 | 0.848 | 0.841 | |
| peak R² (layer 5) | 0.945 | 0.856 | 0.884 | 0.895 ± 0.045 |
| MAE at peak | 6.0 | 9.8 | 8.7 | |
| selectivity at peak | 0.820 | 0.729 | 0.773 | 0.774 ± 0.046 |
| untrained R², max | 0.030 | 0.030 | 0.030 | |
| patching pairs right in both ledgers | 369 | 191 | 256 | |
| patching transfer, layers 0 to 2 | 0 | 0 | at most 0.004 | |
| patching transfer, layer 3 | 0.171 | 0.084 | 0.008 | |
| patching transfer, layer 4 | 0.556 | 0.330 | 0.488 | |

- The spread across seeds is large. Seed 0 was the best of three, not typical. The sd of val loss (0.0056) is as large as the 1M vs 3M seed-0 gap (0.0063), so no size comparison until the 3M seeds are done.
- Seeds 1 and 2 still beat every amount rule, but not the "ignores x" shortcut (balanced 0.8864) clearly: seed 1 is below it (0.863), seed 2 just above (0.890). The claim "1M beats every shortcut" holds for seed 0 only.
- The three seeds rank the same on val loss, invalid recall and peak probe R² (0 best, 2 middle, 1 worst). Three seeds, so a hint, not a result: a better balance representation goes with better behaviour.
- Stable across seeds: layer 0 and the untrained model near 0.03; selectivity clearly positive; patching transfers nothing at layers 0 to 2 and becomes decisive only late.
- Seed 2 computes the balance a layer later: R² 0.350 at layer 3 (0.793 and 0.702 in seeds 0 and 1), 0.841 at layer 4. Its patching moves later the same way (layer 3: 0.008; layer 4: 0.488). Probe and patching agree on where the computation happens in each seed.
- H1 for 1M ("above 0.5 from layer 4"): seeds 1 and 2 cross 0.5 at layer 3 and layer 4. H3 and H5 hold in all three seeds. H7 (over 50% from layer 3): fails in all three.

## Next
- 3M seeds 1 and 2.
- Bootstrap intervals over the test set for each seed.

---

## 2026-12-14 (activation patching: H7)

## Tried
`patching.py`, as pre-registered in the SPEC.md addendum (committed 9b34dd9 before this code was written). For held-out transfers, change the amount of one earlier valid transfer into the sender (same number of digits), keep the pair only if every earlier marker stays correct (checked with `replay`) and the current transfer's correct marker flips. 2000 pairs per model. Keep pairs the model gets right in both ledgers. At each layer, paste the counterfactual hidden state into the original run at the position before the marker and rerun the later layers. Tests check that each counterfactual changes exactly one earlier amount and flips only the current marker, and that patching does nothing at layer 0 and everything at the last layer; breaking the patch direction or the consistency check made tests fail.

## Expected
H7: layers 0 to 2 transfer under 10% of pairs; from layer 3 on, over 50%.

## Happened
Share of pairs whose marker switches to the counterfactual answer (median share of the logit gap moved in brackets):

| layer | 1M (369 pairs) | 3M (604 pairs) |
|-------|----------------|----------------|
| 0 | 0.000 | 0.000 |
| 1 | 0.000 | 0.000 |
| 2 | 0.000 | 0.000 |
| 3 | 0.171 (0.34) | 0.012 (0.03) |
| 4 | 0.556 (0.72) | 0.071 (0.20) |
| 5 | 1.000 (last layer) | 0.202 (0.38) |
| 6 | | 0.503 (0.69) |
| 7 | | 1.000 (last layer) |

Layer 0 and the last layer are fixed by construction (see the addendum).

- **H7, layers 0 to 2 under 10%: held.** Exactly 0 in both models.
- **H7, over 50% from layer 3 on: failed.** Layer 3 transfers 17% (1M) and 1% (3M). Over 50% only at the layer before the last: 1M layer 4 (56%), 3M layer 6 (50%).

Reading: the decision position carries the answer only late. At layer 3 the balance is already linearly decodable there (probe R² 0.79 in 1M, 0.68 in 3M), but replacing that state with the counterfactual one mostly does not change the decision: the later layers get the outcome from elsewhere, most likely by attending back to the earlier transfers. This fits H6 failing. "Decodable at the position" and "used from the position" come apart until the last one or two layers. In 3M the gap is wider: decodable at layer 3, decisive only at layer 6.

Pairs the model gets right in both ledgers are few: 369 of 2000 (18%) for 1M and 604 of 2000 (30%) for 3M, although the models get about 98% of all transfers right. The counterfactuals are built so the current amount lands on the other side of the sender's balance, so they sit near the boundary, where the models are often wrong (sender-balance probe MAE is 6.0 and 3.9). So the patching numbers describe the easier near-boundary cases, and the low share is itself a result: the models' sense of the balance is coarse near the edge, and 3M is better at it.

Mostly valid originals: 1822 of 2000 pairs flip a valid transfer to invalid. Kept: 280 valid + 89 invalid (1M), 494 + 110 (3M). Transfer is higher for invalid originals at every middle layer.

## Next
- Patch the earlier positions too (the changed transfer's amount, or all positions from the change on) to find where the balance is read from.
- The pairs in `results/patching/*_pairs.csv` are matched pairs for Chaewon (Q5).
- Seed runs.

---

## 2026-12-13 (intervention: H6)

## Tried
`intervene.py`, as pre-registered in SPEC.md. Direction: the sender-balance ridge probe's weight vector in raw activation space, scaled so adding it raises the probe's reading by exactly 20 (20 w / |w|²). Layer: the earliest within 0.05 of the peak R², not the last: 1M layer 4, 3M layer 5. The shift is added at the position before the marker only, and the rest of the model is rerun from that layer. Controls: 5 random directions with the same norm. Held-out sequences only. Flips counted among transfers the clean model got right. Tests check the patched pass against a full rerun at every layer, and that the direction moves the probe reading by exactly 20; breaking the code on purpose (shift leaking into other positions, off-by-one layer, wrong scale) made tests fail.

## Expected
+20 flips at least half of invalid transfers with amount <= balance + 20 from `x` to `+`, under 10% of those further out; -20 flips at least half of valid transfers with amount > balance - 20; random directions under 5% everywhere.

## Happened
**H6 failed.** Zero flips in every group, for the probe direction and the random directions alike, in both models (1M: 262 invalid inside the window, 621 outside, 4855 and 4490 valid; 3M: 326, 629, 4857, 4490). Results in `results/intervene/`.

Follow-up check (exploratory, not pre-registered): the mean change in the logit gap (logit of `+` minus logit of `x`) at the marker, on 40 held-out sequences, for pushes of +20, +100 and +400 in probe units:

| model, layer | shift norm for +20 | mean hidden norm | +20 | +100 | +400 |
|---|---|---|---|---|---|
| 1M, 3 | 0.28 | 12.1 | +0.014 | +0.073 | +0.305 |
| 1M, 4 | 0.56 | 18.7 | +0.013 | +0.070 | +0.169 |
| 3M, 4 | 0.44 | 36.3 | +0.002 | +0.009 | +0.042 |
| 3M, 5 | 0.69 | 51.5 | -0.006 | -0.027 | -0.091 |

Even a push 20 times larger (a "balance" change of 400) barely moves the gap, and in 3M layer 5 it moves the wrong way. Only layer 0 responds strongly (1M: -0.71 for +20), and in the wrong direction, so that is a side effect of the shift, not balance.

Reading: the direction a linear probe uses to read the balance is not the direction the model uses to act on it. A ridge probe can lean on directions with little variance, so its direction is short and may sit off the model's own pathway. So the probes show the balance is linearly decodable (H1 to H5), but this test does not show the model uses that direction. It does not show the model ignores balances either: behaviour beats every amount and shortcut rule.

## Next
- Activation patching instead of steering: copy the hidden state at the position before the marker from a matching transfer with a different sender balance, and check whether the marker follows the copied balance. This does not depend on the probe's direction.
- Steering along the mean difference between high- and low-balance states, or the affordability direction at the first layer where it is readable (layer 3), labelled exploratory.
- Seed runs (Phase 7).

---

## 2026-12-12 (probes: H1 to H5)

## Tried
`probes.py` on the saved activations of both models, trained and untrained. Every probe is fitted on the 1600 fit sequences and scored on the 400 held-out ones. Regression probes are ridge, with alpha chosen by leave-one-out CV on the fit rows only (alphas 0.01 to 10000); features standardised with fit-row statistics. Affordability is logistic regression with balanced class weights. Control task as defined in SPEC.md. Output: `results/probes/probes.csv` (model, trained, layer, probe, metric, value), `h4.json` and two plots.

## Expected
The predictions in SPEC.md (committed 8bd5ba6, before any probe ran).

## Happened
Sender balance at the position before the marker, R² on held-out sequences (MAE in balance units):

| layer | 1M | 3M | untrained 1M / 3M | control 1M / 3M |
|-------|----|----|-------------------|-----------------|
| 0 | 0.036 (27.8) | 0.036 (27.8) | 0.030 / 0.031 | 0.063 / 0.063 |
| 1 | 0.250 (23.4) | 0.270 (22.7) | 0.028 / 0.030 | 0.063 / 0.060 |
| 2 | 0.259 (23.2) | 0.273 (22.7) | 0.027 / 0.030 | 0.060 / 0.073 |
| 3 | 0.793 (12.2) | 0.682 (15.3) | 0.027 / 0.031 | 0.144 / 0.154 |
| 4 | 0.927 (7.1) | 0.843 (10.5) | 0.027 / 0.030 | 0.137 / 0.173 |
| 5 | 0.945 (6.0) | 0.945 (6.1) | 0.027 / 0.030 | 0.126 / 0.167 |
| 6 | | 0.975 (4.0) | 0.030 | 0.156 |
| 7 | | 0.977 (3.9) | 0.029 | 0.146 |

- **H1, 1M: failed.** Predicted R² above 0.5 from layer 4 and a peak near 0.7. Actual: above 0.5 from layer 3 (0.793), peak 0.945 at layer 5. Earlier and much stronger than predicted.
- **H1, 3M: partly held.** Above 0.5 from layer 3 held (0.682). Predicted peak about 0.85 at layer 5 or 6; actual 0.977 at layer 7 (0.975 at 6).
- **H2, peak R² at least 0.1 higher for 3M: failed.** 0.977 vs 0.945, +0.032. Lower MAE held: 3.9 vs 6.0. At layers 3 and 4, 3M is lower than 1M in absolute layer number.
- **H2, first layer where affordability beats the amount <= 50 rule (0.8386): held.** Layer 3 for both (1M 0.900, 3M 0.906; layer 2 was 0.812 and 0.825). At the last layer it reaches 0.971 and 0.984, which is near a readout of the behaviour and not counted.
- **H3, layer 0 below 0.05: held.** 0.036 for both.
- **H4, coefficients near -1 and +1: held, but the test is weak.** At the best layer, pred = 50.2 - 0.95 sent + 0.95 received (1M) and 49.9 - 0.98 sent + 0.98 received (3M). Balance is exactly 50 + received - sent, so any good balance probe gives these coefficients. The better evidence against the "sent a lot" shortcut: received-so-far is as readable as sent-so-far (1M 0.935 vs 0.938, 3M 0.976 vs 0.972 at the last layer); the shortcut would leave received weak.
- **H5, untrained below 0.2 at every layer: held.** At most 0.031.
- **H5, positive selectivity at the best layer: held.** 0.820 (1M), 0.831 (3M). The control task rises from about 0.06 to 0.13-0.17 from layer 3 on, still far below the real probe.

Not predicted:
- All 8 balances at `;` stay low: R² 0.29 to 0.41 at the best layers, against 0.95+ for the sender's balance before the marker. Per account it varies a lot (last layer, 1M: 0.13 to 0.47; 3M: 0.17 to 0.61). The models seem to work out the sender's balance where it is needed, not keep every account up to date at each `;`. One linear probe and one seed, so a lead, not a finding.
- Sent-so-far and received-so-far are partly readable at layer 0 (R² 0.34 and 0.29): both grow with position in the sequence. The sender's balance doesn't, since it averages 50 at every position.

SPEC change after the results, noted here because SPEC.md is frozen: the H2 caveat said a last-layer linear probe "matches the behaviour by construction". The saved last hidden state is before the final LayerNorm, which is not linear, so it now says "close to a linear readout (before the final LayerNorm)".

## Next
- H6: steer along the sender-balance direction at the earliest layer within 0.05 of the peak, excluding the last layer: 1M layer 4 (0.927), 3M layer 5 (0.945).
- Send `results/probes/balance_r2_by_layer.png` to Chaewon.

---

## 2026-12-12 (shortcut rules, activations)

## Tried
Two shortcut rules on the test split, before writing SPEC.md: "sent only" (flag if amount > 50 minus what the sender has sent, ignoring money received) and "ignores x" (track balances but count failed transfers as if they went through). Then wrote `activations.py` and saved hidden states for both trained models and both untrained baselines.

## Expected
Both shortcuts score below the models' balanced accuracy (1M 0.9218, 3M 0.9578).

## Happened
| rule | valid recall | invalid recall | balanced |
|------|--------------|----------------|----------|
| true balance (replay check) | 1.0000 | 1.0000 | 1.0000 |
| sent only | 0.5085 | 1.0000 | 0.7543 |
| ignores x | 0.8841 | 0.8887 | 0.8864 |

Neither shortcut alone explains either model. A mix of shortcuts still could, which is what the probes are for.

Activations: all 2000 test sequences, 51973 transfers, split by sequence 1600 fit / 400 held out (seed 0). Saved every layer at the position before each marker and at each `;`, with sender, amount, balance before, validity, sent-so-far, received-so-far and all 8 balances. Hidden states stored as float16. Tests check the labels against `replay()`, that balance = 50 + received - sent, the 1600/400 split, and that the saved states equal the model's own at the right positions. Breaking the code on purpose (state at the marker instead of before it; crediting received money to the sender) made a test fail each time.

## Next
Probes (experiments 2 to 6).

---

## 2026-12-08 (behaviour: s1m-v2 and s3m-v2 marker accuracy)

## Tried
Pulled both final checkpoints from Hugging Face and ran `ledgergpt.evaluate` on the test split. The marker is predicted teacher-forced from the logits one character before it, choosing between `+` and `x` only. Same 51973 transfers as the baselines (46710 valid, 5263 invalid).

## Expected
Both beat the best amount-only rule (amount <= 50) on invalid recall. 3M better than 1M.

## Happened
| rule / model   | valid recall | invalid recall | balanced |
|----------------|--------------|----------------|----------|
| always +       | 1.0000       | 0.0000         | 0.5000   |
| amount <= 50   | 0.8703       | 0.8070         | 0.8386   |
| 1M (s1m-v2)    | 0.9985       | 0.8450         | 0.9218   |
| 3M (s3m-v2)    | 0.9988       | 0.9168         | 0.9578   |

Overall accuracy: 1M 0.9830, 3M 0.9905.

At the models' valid recall (about 0.9985), the best amount rule is amount <= 98, which catches only 0.0325 of invalid transfers (balanced 0.5157). Both models catch far more while making almost no false alarms on valid transfers, so they use more than the amount. 3M is clearly better than 1M on invalid recall (0.917 vs 0.845), which fits its earlier, deeper loss drop.

This does not yet show the models track exact balances. A shortcut could explain part of it, for example "this sender has already sent a lot in this sequence". The probes and the intervention have to separate the two.

## Next
- Write the SPEC.md predictions before probing.
- Build the activations, probes and intervention.

---

## 2026-12-08 (s3m-v2 on Kaggle, baselines)

## Tried
s3m-v2 with the same schedule as s1m-v2: lr 0.0006, 500 warmup steps, cosine decay to 0.00006, grad_clip 1.0, 20000 steps. Ran `scripts/baselines.py` on the test split.

## Expected
Lower final val than 1M. Same plateau-then-drop shape.

## Happened
Final val at step 20000: 0.8275 (lowest 0.8266 at step 19500). No spikes.

|                | 1M                  | 3M                   |
|----------------|---------------------|----------------------|
| Final val loss | 0.8338              | 0.8275               |
| Plateau        | steps 2000 to 8000  | steps 2000 to 3000   |
| Main drop      | steps 8000 to 14000 | steps 3500 to 11000  |

3M val: 0.8807 (2000), 0.8799 (3000), 0.8761 (3500), 0.8703 (5000), 0.8517 (8000), 0.8390 (10000), 0.8349 (11000), 0.8327 (12000), then flat near 0.828.

The 3M drop starts about 5000 steps earlier than the 1M drop. Both runs had the same lr schedule, and at step 3500 the lr was still 0.00057, close to its peak. So lr decay can't be what starts the 3M drop, which makes the "lr alone" explanation for the 1M drop weaker too. If the drop is balance tracking appearing, the 3M model learns it sooner and better. That is a prediction for the probes: write it in SPEC.md before running them.

Baselines on the test split (51973 transfers, 46710 valid, 5263 invalid):

| rule          | valid recall | invalid recall | balanced |
|---------------|--------------|----------------|----------|
| always +      | 1.0000       | 0.0000         | 0.5000   |
| amount <= 30  | 0.6726       | 0.9234         | 0.7980   |
| amount <= 40  | 0.7788       | 0.8719         | 0.8254   |
| amount <= 50  | 0.8703       | 0.8070         | 0.8386   |
| amount <= 60  | 0.9129       | 0.6874         | 0.8002   |
| amount <= 70  | 0.9443       | 0.5523         | 0.7483   |

The best amount-only rule is amount <= 50, at 0.8386 balanced accuracy. That's a strong baseline: a model has to beat it to show it uses more than the amount.

## Next
- Evaluate both checkpoints with `ledgergpt.evaluate` and compare invalid recall and balanced accuracy with amount <= 50.
- Write the SPEC.md probe predictions, including "3M becomes readable earlier and better than 1M".

---

## 2026-12-08 (s1m-v2 on Kaggle)

## Tried
s1m-v2: lr 0.0006 with 500 warmup steps, cosine decay to 0.00006, grad_clip 1.0. Fresh start.

## Expected
lr rises for 500 steps, then falls. No spike near step 2400. Val loss at or below the first run's at every step.

## Happened
lr warmup and decay as expected (0.00012 at step 100, 0.0006 at 500, 0.00006 at 20000). No spike: passed step 2400 cleanly. v2 was a hair above run 1 at step 2000 (0.8810 vs 0.8807) and below it from 2500 on.

| step | run 1 val | v2 val |
|------|-----------|--------|
| 2000 | 0.8807    | 0.8810 |
| 2500 | 0.9078    | 0.8810 |
| 3000 | 0.9031    | 0.8808 |
| 4000 | 0.8907    | 0.8794 |

Final val at step 20000: 0.8338.

Plateau, then a drop. Val sat near 0.880 from step 1500 to 4000 and only drifted to 0.871 by 8000. Then it fell faster: 0.8670 (8500), 0.8584 (10000), 0.8528 (12000), 0.8417 (14000). After that it flattened: 0.8367 (16000), 0.8344 (18000), 0.8338 (20000). Train loss followed the same shape. A drop like this after a long plateau could be the model starting to use balances, but the lr was also falling through this stretch (0.00043 at 8000, 0.00018 at 14000), so lower lr alone could explain part of it. The marker accuracy and the probes have to tell these apart; the loss can't.

## Next
- Evaluate s1m-v2 marker accuracy on valid vs invalid, against "always +" and "amount > 50".
- Train s3m-v2.
- Later (seed runs): keep checkpoints at several steps, for example 5k, 8k, 11k and 14k, not only the last one. Probing each would show whether balance tracking appears at the same point the loss drops. A strong figure for post 2.

---

## 2026-12-08 (s1m on Kaggle, first attempt)

## Tried
s1m (`configs/s1m.yaml`) on Kaggle: constant lr 0.001, no warmup, no decay, no gradient clipping. Ran to step 4000.

## Expected
Loss falls and flattens. Most of each transfer (sender, receiver, amount) is random, so there is a floor the loss cannot go below. Only the `+`/`x` marker, the amount-vs-balance limit and the fixed format characters (`A > : ;`) are learnable. A rough estimate puts the random part near 0.8 nats per character (not measured yet).

## Happened
Loss fell fast, then flattened: val 0.895 at step 500, 0.881 at 1500. So the loss is close to its floor early, and the balance-dependent part only moves the second decimal place. The loss is not the metric to watch: the marker accuracy on invalid transfers is. A model that ignores balances and always says `+` would also sit near this loss.

At step 2400 the train loss jumped from about 0.878 to 0.934. Val went from 0.881 (step 2000) to 0.908 (step 2500) and was back only to 0.891 by step 4000. Step 2400 is not a chunk boundary (chunks end at 500, 1000, 2000), so this is training instability, not a resume bug. Likely cause: the constant lr with no warmup and no clipping, so one bad batch knocked the weights off course. That matters here because the signal I care about is in the second decimal place.

Fix in `train.py`: linear warmup, cosine decay to `min_lr`, and gradient clipping (`lr_at`, `grad_clip`). s1m and s3m now use lr 0.0006, warmup 500, min_lr 0.00006, grad_clip 1.0, and write to `runs/s1m-v2` and `runs/s3m-v2` so they start fresh. Two resume tests had to change: they simulated an interruption by shrinking `max_steps`, which now changes the schedule. They use `stop_at` instead, which is what the Kaggle notebook does. `make test`: 91 passed, 1 skipped. `make train-tiny`: lr decays 0.00094 to 0.0001 and val falls 1.146 to 0.925 (tiny has no warmup set).

## Next
Cancel the old s1m run, start s1m-v2 and s3m-v2 with Save Version. In the new log.csv the lr should rise for 500 steps, then fall. When a run finishes: `python -m ledgergpt.evaluate --config configs/s1m.yaml --ckpt runs/s1m-v2/ckpt.pt` and compare invalid-marker accuracy with the "amount > 50" rule.

---

## 2026-12-08 (model port)

## Tried
Ported elementaryGPT into `ledgergpt/model.py`. `forward` can return the residual stream after the embedding and after each block (n_layer + 1 states) for probing.

## Expected
Starting loss near ln(17) = 2.833. Overfit-one-batch test passes.

## Happened
Starting loss 2.871 on a real batch. Overfit test passes. Tiny run: val 1.137 to 0.904 in 300 steps.

## Next
Train s1m on Kaggle.

---

## 2026-12-08

## Tried
Ran `scripts/check_data.py`. It replays every transfer with its own balance tracker (not the generator's) and compares the `+` / `x` mark. Printed the first 20 transfers of one sequence, then checked 500 sequences. Then ran `make data CONFIG=configs/tiny.yaml`.

## Expected
Every mark matches the replay. About 10% invalid (`invalid_fraction: 0.1`).

## Happened
12,990 transfers, 0 mismatches, invalid share 0.105. Data files regenerated byte-identical (train.bin md5 unchanged). Sizes match 2000/200/200 sequences x 128 tokens: train.bin 256,000 bytes, val.bin and test.bin 25,600 bytes each.

Amount alone does not decide validity, so a "flag amounts over 50" rule fails both ways (examples from the first sequence):
- A7 has 100 and sends 95: valid. The over-50 rule says invalid.
- A0 has 6 and sends 18: invalid. The over-50 rule says valid.
- Amount equals balance (A3 sends 50 of 50, A0 sends 6 of 6): valid, so the boundary is `amount <= balance`.

Balances can exceed 99 (A4 reached 114), so a balance probe needs a wider target range than the amounts (max_amount is 99).

## Next
Decide the probe target and residual-stream access (see UNCERTAINTIES.md).

---

## Date

## Tried

## Expected

## Happened

## Next
