---
title: "Do Small Transformers Track Balances?"
---

# Do small transformers track balances?

## 1. What I found

I trained small character-level transformers (about 1M and 3M parameters) to continue ledgers of money transfers. A transfer fails if the sender can't afford it, so to predict whether a transfer goes through, a model has to know the sender's balance. Then I looked inside.

- Both models do much better than any rule that ignores balances, and the 3M model is better than the 1M model in all three training seeds.
- A linear probe can read the sender's balance from the models' hidden states almost perfectly (R² up to 0.98). An untrained model with the same architecture gives 0.03.
- Pushing the hidden state along the probe's direction changes nothing. Not one prediction flipped.
- Swapping in the hidden state from a ledger with a different balance changes the decision only late. In both models it moves about half the decisions at the second-to-last layer, and almost none before that.

What changes with size is when the balance becomes readable. In the 1M model that happens near the end (layer 4 of 5). In the 3M model it happens in the middle (layer 4 of 7). In both models the decision happens late, but in the bigger one the balance sits there readable, and not yet decisive, for longer. The figure in section 6 shows this gap.

The main predictions were written down and committed before each experiment ran, and I report the ones that failed. Anything I didn't predict is labelled as such.

## 2. The question

When a language model is trained only to predict the next token, does it build an internal model of the world the text describes, or does it get by on surface patterns? This question comes up a lot for large models, and it is hard to answer there because we rarely know what the "world" is.

A ledger is a world small enough to know exactly. Eight accounts start with 50 each and send money to each other. The state of this world at any point is just eight numbers. If a model tracks those numbers, we know precisely what to look for. If it uses a shortcut instead, we can write the shortcut down and test it.

The specific question: to decide whether a transfer is valid, does the model compute the sender's current balance, and does it use that number to make its decision?

This matters beyond ledgers. Many safety and interpretability methods assume that if a concept can be read out of a model's activations, the model is using it. This toy setup lets me check that assumption directly, and in this case it partly fails.

## 3. Setup

**The ledger.** Each transfer looks like `A3>A7:15+;`: account 3 sends 15 to account 7, and the `+` says it went through. If the amount is more than the sender's balance, the marker is `x` and no money moves. All 8 accounts start at 50, amounts run from 1 to 99, and about 1 transfer in 10 is one the sender can't afford. A sequence is 256 characters, about 26 transfers. The model sees only these characters, with a vocabulary of 17. It is never told the rules or the balances.

The amount alone doesn't decide validity. Account 7 with 100 can send 95, while account 0 with 6 can't send 18. So a model that gets the markers right has to know something about the sender's history.

**Checking the data.** Before training, a separate script replayed every transfer with its own balance tracker and compared each marker. Across 500 sequences (12,990 transfers) there were 0 mismatches. Balances can grow well past 99 (one account reached 114 in the first sequence I printed), so the probes later have to predict a wider range than the amounts.

**The models.** Both are small GPT-style transformers, ported from a character-level GPT I wrote earlier.

| | blocks | heads | width | parameters |
|---|---|---|---|---|
| 1M | 5 | 4 | 128 | 1,026,833 |
| 3M | 7 | 6 | 192 | 3,166,097 |

Both train on the same 100,000 sequences for 20,000 steps. All results are on 2,000 test sequences (51,973 transfers).

**Seeds.** Each size was trained three times with different random seeds (same data, same schedule). I started with seed 0 only and added seeds 1 and 2 later. This turned out to matter, as section 4 shows.

**The training spike.** The first 1M run used a constant learning rate of 0.001, with no warmup and no gradient clipping. At step 2,400 the training loss jumped from about 0.878 to 0.934, and the validation loss was still worse than before the jump 1,600 steps later. That's a problem here, because most of each transfer (sender, receiver, amount) is random, so the loss can't go much below where it ends up, about 0.83. The part that depends on balances only shows up in the second decimal place, and a spike of that size wipes it out. I added a 500-step warmup, cosine decay to 0.00006 and gradient clipping at 1.0, and retrained from scratch. Validation loss has had no spike like it in any of the six runs since.

## 4. Behaviour

The loss is a poor guide here, since a model that always predicts `+` gets close to the floor anyway. What matters is the marker: when a transfer is invalid, does the model predict `x`? I score each model on valid recall (valid transfers it marks `+`), invalid recall (invalid transfers it marks `x`) and balanced accuracy, the average of the two.

To beat, I used two kinds of baseline. The first ignores balances: always say `+`, or flag any amount over some threshold. The best threshold is 50, the starting balance. The second kind are shortcuts a model might plausibly learn instead of real balances. "Sent only" tracks what each account has sent but ignores what it received. "Ignores x" tracks balances but counts failed transfers as if they went through.

| rule or model | valid recall | invalid recall | balanced |
|---|---|---|---|
| always `+` | 1.000 | 0.000 | 0.500 |
| amount ≤ 50 | 0.870 | 0.807 | 0.839 |
| "sent only" shortcut | 0.509 | 1.000 | 0.754 |
| "ignores x" shortcut | 0.884 | 0.889 | 0.886 |
| 1M, seed 0 | 0.999 | 0.845 | 0.922 |
| 1M, 3 seeds (mean ± sd) | 0.997 | 0.787 ± 0.057 | 0.892 ± 0.029 |
| 3M, seed 0 | 0.999 | 0.917 | 0.958 |
| 3M, 3 seeds (mean ± sd) | 0.999 | 0.917 ± 0.003 | 0.958 ± 0.002 |

Both models almost never flag a valid transfer, and they catch most invalid ones. To get to the same valid recall, the amount rule has to allow amounts up to 98, and then it catches only 3% of invalid transfers. So the models are using more than the amount.

**Seed 0 was lucky for 1M.** With only seed 0, I would have said the 1M model beats every baseline, including both shortcuts. Its seeds 1 and 2 catch fewer invalid transfers (0.731 and 0.785), and seed 1's balanced accuracy (0.863) is below the "ignores x" shortcut. Seed 0 was the best of the three, not a typical run. The 3M model is the opposite: all three seeds land within 0.007 of each other on invalid recall and all beat both shortcuts. Every 3M seed beats every 1M seed.

This still doesn't show that the models track balances. A mix of shortcuts might explain the behaviour, which is what the probes are for.

## 5. Probes

A linear probe is a linear regression from a model's hidden state to some quantity, here the sender's balance just before the transfer. If a simple linear map can recover the balance from the hidden state, the model has that information in an easy-to-read form.

I read the hidden state at the last digit of the amount, one character before the model has to predict `+` or `x`. That's where the balance would be most useful. I recorded it after every layer: layer 0 is the token embedding, and each later layer is the output of one more transformer block. The probes are ridge regressions, fitted on 1,600 test sequences and scored on the other 400. They're split by sequence, so no transfer from a scoring sequence is seen during fitting.

Two checks keep the probes honest. The same probe on an untrained model shows how much a random network "encodes" by accident. A control task (fitting the probe to a scrambled but equally learnable target) shows how much the probe can learn by itself. Selectivity is the real R² minus the control R².

Sender's balance, R² on held-out sequences (mean of 3 seeds, range in brackets):

| layer | 1M | 3M |
|---|---|---|
| 0 | 0.04 | 0.04 |
| 1 | 0.26 (0.23–0.29) | 0.27 (0.26–0.29) |
| 2 | 0.26 (0.24–0.29) | 0.28 (0.27–0.29) |
| 3 | 0.62 (0.35–0.79) | 0.44 (0.32–0.68) |
| 4 | 0.87 (0.84–0.93) | 0.87 (0.84–0.91) |
| 5 | 0.90 (0.86–0.95) | 0.95 (0.95–0.96) |
| 6 | | 0.98 (0.975–0.980) |
| 7 | | 0.98 (0.977–0.980) |

The untrained model stays at about 0.03 at every layer, and selectivity at the best layer is 0.73 to 0.84 across all six models. At the last layer of 3M the typical error is under 4, against balances that range from 0 to well over 100.

Compared with what I predicted before running anything:

- **Better than predicted.** I expected peaks of about 0.7 (1M) and 0.85 (3M). The balance is far more readable than that.
- **Readable at about the predicted layer, but it depends on the seed.** I predicted R² would pass 0.5 at layer 4 for 1M and layer 3 for 3M. Across seeds, the crossing lands at layer 3 or 4 in both sizes. At layer 3 the seeds disagree a lot (0.32 to 0.79). Some seeds compute the balance a layer later than others.
- **Failed: 3M is not much more readable than 1M.** I predicted a peak at least 0.1 higher for 3M. Across seeds it's 0.08 higher. The bigger model behaves much better but is only a little more readable.
- **Layer 0 is near zero, as predicted.** This is expected, since a single character on its own says almost nothing about the balance.

The probes also rule out the "sent only" shortcut more directly. If a model tracked only what each account had sent, money received would be hard to read out. In fact both "sent so far" and "received so far" read out equally well (0.94 for 1M and 0.97 for 3M, seed 0).

**The surprise: the other 7 balances read poorly.** I also probed all 8 balances at every `;`, the end of each transfer. If the model kept a running table of all accounts, they should all be readable there. They aren't: R² is only 0.29 to 0.41 at the best layers, and for single accounts it ranges from 0.13 to 0.61. Compare that with 0.95 or more for the sender's balance at the moment it's needed. The models seem to work out the one balance they need, when they need it, rather than keep the whole ledger up to date. I measured this for seed 0 only, with one kind of probe, so it's a lead rather than a finding.

## 6. Steering and patching

The probes show the balance is there. They don't show that the model uses it. For that I need to change the hidden state and see whether the prediction changes.

**Steering failed completely.** I took the direction the probe uses to read the balance and pushed the hidden state along it, enough to raise the probe's reading by 20. I predicted this would flip at least half of the nearly affordable invalid transfers from `x` to `+`. It flipped none, in either model, and neither did random directions of the same size. Even a push 20 times larger (a "balance change" of 400) barely moved the model's preference for `+` over `x`. In one model it moved it the wrong way.

The direction a probe uses to read a quantity doesn't have to be a direction the model acts on. A ridge probe can lean on small, low-variance directions that the rest of the network ignores. So this test failed without showing that the model ignores the balance.

**Patching doesn't rely on the probe at all.** For a transfer in the test set, I built a second ledger that differs in exactly one place: the amount of one earlier transfer into the sender. Every earlier marker stays the same, but the sender's balance now lands on the other side of the current amount, so the correct marker flips. I ran the model on the counterfactual ledger, copied its hidden state at the decision position and one layer, and pasted it into the run on the original ledger. Then I checked whether the prediction switched to the counterfactual answer.

If the model reads the balance from the decision position at that layer, the patch should carry the new answer over. I predicted (and committed before running it) that patching would transfer under 10% at layers 0 to 2, and over 50% from layer 3 on.

![Probe R² and patching transfer by layer, 1M and 3M, three seeds each](fig_readable_vs_decisive.png)

Two points in each panel are fixed by construction, and the hollow squares mark them. Patching layer 0 always transfers nothing, because the patched position holds the same character in both ledgers. Patching the last layer always transfers everything, because it replaces the final state directly. They only confirm that the code works.

Patching uses a different number of pairs for each seed:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 1M | 369 | 191 | 256 |
| 3M | 604 | 611 | 623 |

These are the pairs, out of 2,000, that the model gets right in both ledgers. 1M has fewer, and seed 1 has only 191, so the 1M patching numbers are noisier than the 3M ones.

The first half of my prediction held: layers 0 to 2 transfer essentially nothing (at most 0.4% in any seed). The second half failed in all six models. At layer 3, patching transfers under 1% to 17% in 1M and at most 1% in 3M. The second-to-last layer is the first where it moves about half the decisions: 46% on average in 1M (layer 4) and 49% in 3M (layer 6). It passes 50% there in only three of the six models.

Count the layers from the end and the two models look alike: in both, the decision happens late. What differs is when the balance becomes readable. At layer 4 the probe reads 0.87 in both models. In 1M that is the second-to-last layer, where patching moves only 46% of decisions, so the gap is about one layer. In 3M, layer 4 is the middle of the network, and patching there moves 2% to 8% of decisions. The balance then stays readable but not decisive for about two more layers.

The seeds also disagree about where the balance appears. At layer 3, probe R² ranges from 0.35 to 0.79 across 1M seeds and from 0.32 to 0.68 across 3M seeds. Some seeds compute the balance a layer later than others. In 1M, the late seed (seed 2, R² 0.35 at layer 3) also has the lowest patching transfer at layer 3 (under 1%, against 8% and 17%).

My best guess is that the later layers keep looking back at the earlier transfers in the sequence, so a single patched position gets outvoted by the evidence elsewhere. I haven't tested this yet. The next experiment is to patch the earlier positions too.

One caveat. I only used pairs the model gets right in both ledgers, and there were fewer than expected: 10% to 31% of 2,000, although the models get about 98% of all transfers right. The counterfactuals are built to sit right at the edge of affordability, which is where the models make most of their mistakes. So the patching numbers describe the near-boundary cases the models can handle, not all transfers.

## 7. Limits

- **Linear probes only.** A balance stored in a nonlinear form would be missed, so "not readable" at early layers means "not linearly readable".
- **Teacher-forced.** The model always sees the true ledger up to the marker, so these results say nothing about what happens when it generates its own transfers.
- **Synthetic, fixed-format data.** There are 8 accounts, one format, and the generator's own patterns. Real text is messier.
- **Three seeds per size, two sizes.** That's enough to show that seed 0 of 1M was lucky, but not enough for a scaling claim.
- **Patching uses only the pairs the model gets right in both ledgers.** That's 10% to 31% of the pairs built, all near the affordability boundary.
- **One patched position.** Patching only the decision position can't show where the model reads the balance from. It can only show that this one position isn't enough until late.
- **One final checkpoint per run.** So this can't show when during training the balance tracking appears.

## 8. Next steps

- Patch the earlier transfer positions too, starting with the changed amount, to test whether the later layers re-read the history.
- Bootstrap intervals over the test set for every number, per seed.
- Probe checkpoints saved during training, to see whether balance tracking appears when the loss drops.
- Steering along the mean difference between high- and low-balance states, instead of the probe's own direction.
- Follow up the head-masking results with Chaewon Yoon: in 4 of 5 flagged heads, masking moves the balance in activation space without removing it.
