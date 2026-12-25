---
title: "Do Small Transformers Track Balances?"
---

# Do small transformers track balances?

## 1. What I found

I trained small character-level transformers, about 1M and 3M parameters, to continue ledgers of money transfers. In these ledgers a transfer fails if the sender can't afford it. So to guess whether a transfer goes through, a model needs to know the sender's balance. After training I opened the models up to see if that number was in there.

- Both models beat every rule that ignores balances, the 3M model by a wide margin. Every 3M seed also beat every 1M seed.
- I can read the sender's balance out of the hidden states with a linear probe, almost exactly (R² up to 0.98). On an untrained model with the same architecture the probe gets 0.03.
- When I pushed the hidden state along the probe's direction, nothing happened. Zero predictions flipped.
- When I swapped in the hidden state from a ledger with a different balance, the decision changed, but only late in the network. At the second-to-last layer the swap moves about half the decisions in both models. Before that it moves far fewer.

The balance becomes readable at about the same depth in both sizes. By layer 4 the probe reads it with R² 0.87. In the 1M model that's layer 4 of 5, right before the end. In the 3M model it's layer 4 of 7, and swapping the hidden state there moves only 2% to 8% of decisions. So the bigger model has a stretch in the middle where I can read the balance but changing that state does little. The figure in section 6 shows this gap.

I wrote down and committed my main predictions before running each experiment. Some of them failed, and those are in here too. If I didn't predict something, I say so.

## 2. The question

Say you train a language model only to predict the next token. Does it build some internal model of the world the text is about, or does it get by on surface patterns? People ask this about large models all the time. It's hard to answer there because we rarely know what the "world" is.

With a ledger we do know. Eight accounts start with 50 each and send money to each other, and at any point the whole state of this world is eight numbers. If a model tracks those numbers, I know what to look for. If it uses a shortcut, I can write that shortcut down and test it.

So my question has two parts. When the model decides whether a transfer is valid, does it compute the sender's current balance? And does it use that number to decide?

I care about the second part for a reason that has nothing to do with ledgers. Many safety and interpretability methods assume that if you can read a concept out of a model's activations, the model is using it. A toy setup like this lets me check that assumption directly. Here it partly fails.

## 3. Setup

### The ledger

A transfer looks like `A3>A7:15+;`. Account 3 sends 15 to account 7, and the `+` says it went through. If the amount is more than the sender has, the marker is `x` and no money moves. All 8 accounts start at 50, amounts run from 1 to 99, and about 1 transfer in 10 is one the sender can't afford. Each sequence is 256 characters, which is about 26 transfers. Those characters are all the model sees, from a vocabulary of 17. Nobody tells it the rules or the balances.

You can't tell validity from the amount alone. Account 7 with 100 can send 95, while account 0 with 6 can't send 18. To get the markers right, a model has to know something about the sender's history.

### Checking the data

Before training I had a separate script replay every transfer with its own balance tracker and compare each marker. It found 0 mismatches across 500 sequences (12,990 transfers). Balances can grow well past 99, and one account reached 114 in the first sequence I printed. That means the probes later on have to predict a wider range than the amounts cover.

### The models

Both are small GPT-style transformers, ported from a character-level GPT I wrote earlier.

| | blocks | heads | width | parameters |
|---|---|---|---|---|
| 1M | 5 | 4 | 128 | 1,026,833 |
| 3M | 7 | 6 | 192 | 3,166,097 |

They train on the same 100,000 sequences for 20,000 steps. All results are on 2,000 test sequences (51,973 transfers).

### Seeds

I trained each size three times with different random seeds, on the same data and schedule. At first I only had seed 0. I added seeds 1 and 2 later, and they changed what I could say about the 1M model (section 4).

### The training spike

My first 1M run used a constant learning rate of 0.001 with no warmup and no gradient clipping. At step 2,400 the training loss jumped from about 0.878 to 0.934. The validation loss was still worse than before the jump 1,600 steps later.

A spike that size is a problem for this task. Most of each transfer (sender, receiver, amount) is random, so the loss can't go much below where it ends up, about 0.83. The part that depends on balances only shows up in the second decimal place, and the spike wipes it out.

I added a 500-step warmup, cosine decay to 0.00006 and gradient clipping at 1.0, then retrained from scratch. None of the six runs since has had a validation loss spike like it.

## 4. Behaviour

Loss doesn't tell you much here, since a model that always predicts `+` gets close to the floor anyway. I look at the marker. When a transfer is invalid, does the model predict `x`? Each model gets three scores: valid recall (valid transfers it marks `+`), invalid recall (invalid transfers it marks `x`), and balanced accuracy, the average of the two.

I compared against two kinds of baseline. The first kind ignores balances: always say `+`, or flag any amount over some threshold. The best threshold turns out to be 50, the starting balance. The second kind are shortcuts a model could plausibly learn in place of real balances. "Sent only" tracks what each account has sent and ignores what it received. "Ignores x" tracks balances but counts failed transfers as if they went through.

| rule or model | valid recall | invalid recall | balanced |
|---|---|---|---|
| always `+` | 1.000 | 0.000 | 0.500 |
| amount ≤ 50 | 0.870 | 0.807 | 0.839 |
| "sent only" shortcut | 0.509 | 1.000 | 0.754 |
| "ignores x" shortcut | 0.884 | 0.889 | 0.886 |
| 1M, seed 0 | 0.999 | 0.845 | 0.922 |
| 1M, 3 seeds (mean ± sd) | 0.996 | 0.787 ± 0.057 | 0.892 ± 0.029 |
| 3M, seed 0 | 0.999 | 0.917 | 0.958 |
| 3M, 3 seeds (mean ± sd) | 0.999 | 0.917 ± 0.003 | 0.958 ± 0.002 |

Both models almost never flag a valid transfer, and they catch most of the invalid ones. For the amount rule to reach the same valid recall, it has to allow amounts up to 98, and then it catches only 3% of invalid transfers. So the models are using more than the amount.

### Seed 0 was lucky for 1M

If I had stopped at seed 0, I would have told you the 1M model beats every baseline, both shortcuts included. Seeds 1 and 2 catch fewer invalid transfers (0.731 and 0.785), and seed 1's balanced accuracy (0.863) is below the "ignores x" shortcut. I had happened to start with the best of the three.

The 3M model doesn't have this problem. Its three seeds land within 0.007 of each other on invalid recall, and all of them beat both shortcuts. Every 3M seed also beats every 1M seed.

None of this proves that the models track balances. Some mix of shortcuts might still explain the behaviour, so next I looked inside with probes.

## 5. Probes

A linear probe is a linear regression from a model's hidden state to some quantity. Here the quantity is the sender's balance just before the transfer. If a simple linear map can recover it, the model holds that information in a form that's easy to read.

I read the hidden state at the last digit of the amount, one character before the model has to predict `+` or `x`. That's where the balance would be most useful. I recorded it after every layer, where layer 0 is the token embedding and each later layer is the output of one more transformer block. The probes are ridge regressions, fitted on 1,600 test sequences and scored on the other 400. I split by sequence, so the probe never sees a transfer from a scoring sequence while fitting.

I ran two checks on the probes. Running the same probe on an untrained model shows how much a random network "encodes" by accident. A control task, where the probe is fitted to a scrambled but equally learnable target, shows how much the probe can learn by itself. Selectivity is the real R² minus the control R².

Sender's balance, R² on held-out sequences (mean of 3 seeds, range in brackets):

| layer | 1M | 3M |
|---|---|---|
| 0 | 0.04 | 0.04 |
| 1 | 0.26 (0.23 to 0.29) | 0.27 (0.26 to 0.29) |
| 2 | 0.26 (0.24 to 0.29) | 0.28 (0.27 to 0.29) |
| 3 | 0.62 (0.35 to 0.79) | 0.44 (0.32 to 0.68) |
| 4 | 0.87 (0.84 to 0.93) | 0.87 (0.84 to 0.91) |
| 5 | 0.90 (0.86 to 0.95) | 0.95 (0.95 to 0.96) |
| 6 | | 0.98 (0.975 to 0.980) |
| 7 | | 0.98 (0.977 to 0.980) |

The untrained model stays at about 0.03 at every layer. Selectivity at the best layer is 0.73 to 0.84 across all six models. At the last layer of 3M the typical error is under 4, on balances that range from 0 to well over 100.

### How my predictions did

I expected peaks of about 0.7 for 1M and 0.85 for 3M. Both came in well above that, so the balance is far more readable than I thought it would be.

I also predicted that R² would pass 0.5 at layer 4 for 1M and layer 3 for 3M. That was roughly right, but it depends on the seed. The crossing lands at layer 3 or 4 in both sizes. At layer 3 the seeds disagree a lot (0.32 to 0.79), because some of them compute the balance a layer later than others.

One prediction failed. I said the 3M peak would be at least 0.1 higher than the 1M peak, and across seeds it's 0.08 higher. The bigger model behaves much better, yet its balance is only a little more readable.

Layer 0 is near zero, as I predicted. A single character on its own says almost nothing about the balance.

### Sent and received

The probes also give a more direct way to rule out the "sent only" shortcut. If a model tracked only what each account had sent, money received would be hard to read out. Both "sent so far" and "received so far" read out equally well (0.94 for 1M and 0.97 to 0.98 for 3M, seed 0).

### The other 7 balances read poorly

I didn't expect this one. I probed all 8 balances at every `;`, the end of each transfer. A model that kept a running table of all accounts should have all of them readable there. R² is only 0.29 to 0.41 at the best layers, and for single accounts it ranges from 0.13 to 0.61. The sender's balance, at the moment it's needed, reads at 0.95 or more.

It looks like the models work out the one balance they need when they need it, and don't keep the whole ledger up to date. I only measured this on seed 0 with one kind of probe, so treat it as a lead and not a finding.

## 6. Steering and patching

The probes tell me the balance is in there. To find out if the model uses it, I have to change the hidden state and see whether the prediction changes.

### Steering failed completely

I took the direction the probe uses to read the balance and pushed the hidden state along it, far enough to raise the probe's reading by 20. My prediction was that this would flip at least half of the nearly affordable invalid transfers from `x` to `+`. It flipped none in either model, and neither did random directions of the same size. Then I tried a push 20 times larger, a "balance change" of 400. Even that barely moved the model's preference for `+` over `x`, and in one model it moved it the wrong way.

The direction a probe reads from doesn't have to be a direction the model acts on. A ridge probe can lean on small, low-variance directions that the rest of the network ignores. So the steering test failed, but it doesn't tell me that the model ignores the balance.

### Patching doesn't use the probe at all

For a transfer in the test set, I built a second ledger that differs in exactly one place: the amount of one earlier transfer into the sender. All the earlier markers stay the same, but the sender's balance now lands on the other side of the current amount, so the correct marker flips. I ran the model on this counterfactual ledger and copied its hidden state at the decision position, at one layer. I pasted that into the run on the original ledger and checked whether the prediction switched to the counterfactual answer.

If the model reads the balance from the decision position at that layer, the patch should carry the new answer over. I predicted, and committed before running it, that patching would transfer under 10% at layers 0 to 2 and over 50% from layer 3 on.

![Probe R² and patching transfer by layer, 1M and 3M, three seeds each](fig_readable_vs_decisive.png)

The hollow squares mark two points in each panel that are fixed by construction. Patching layer 0 always transfers nothing, because the patched position holds the same character in both ledgers. Patching the last layer always transfers everything, because it replaces the final state directly. All they confirm is that the code works.

The number of pairs is different for each seed:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 1M | 369 | 191 | 256 |
| 3M | 604 | 611 | 623 |

These are the pairs, out of 2,000, that the model gets right in both ledgers. 1M has fewer, and its seed 1 has only 191, so its patching numbers are noisier than the 3M ones.

The first half of my prediction held. Layers 0 to 2 transfer essentially nothing, at most 0.4% in any seed. The second half failed in all six models. At layer 3, patching transfers between under 1% and 17% in 1M, and at most 1.2% in 3M. You have to go to the second-to-last layer before it moves about half the decisions: 46% on average in 1M (layer 4) and 49% in 3M (layer 6). Only three of the six models pass 50% there.

If you count layers from the end, the two models look alike, and both decide late. If you count from the start, the balance becomes readable at about the same layer in both. What differs is how many layers are left after that. At layer 4 the probe reads 0.87 in both. For 1M that's the second-to-last layer, where patching moves only 46% of decisions, so the gap is about one layer. For 3M, layer 4 is the middle of the network, and patching there moves 2% to 8% of decisions. At layer 5 it moves about 20%, and at layer 6 about half.

The seeds also disagree about where the balance shows up. Layer 3 probe R² ranges from 0.35 to 0.79 across 1M seeds and from 0.32 to 0.68 across 3M seeds. In 1M, the late seed (seed 2, R² 0.35 at layer 3) also has the lowest patching transfer at that layer, under 1% against 8% and 17% for the other two.

My best guess is that the later layers keep looking back at earlier transfers in the sequence, so one patched position gets outvoted by the evidence elsewhere. I haven't tested this yet. The next experiment is to patch the earlier positions too.

There's a limit on what the patching numbers cover. I only used pairs the model gets right in both ledgers, and there were fewer than I expected: 10% to 31% of 2,000, even though the models get about 98% of all transfers right. The counterfactuals are built to sit right at the edge of affordability, which is where the models make most of their mistakes. So these numbers describe the near-boundary cases the models can handle, and I can't stretch them to all transfers.

## 7. Limits

I only used linear probes. A balance stored in some nonlinear form would be missed, so when I say "not readable" at the early layers, I mean "not linearly readable".

The model always sees the true ledger up to the marker (it's teacher-forced). These results say nothing about what happens when it generates its own transfers.

The data is synthetic, with 8 accounts, one format and whatever patterns my generator has. Real text is messier.

I have two sizes and three seeds per size. That was enough to show that seed 0 of 1M was lucky. It isn't enough for a claim about scaling.

Patching has two limits of its own. It uses only the 10% to 31% of pairs the model gets right in both ledgers, all near the affordability boundary. I also patched only the decision position, which can't show where the model reads the balance from. It can only show that this one position isn't enough until late.

I looked at one final checkpoint per run, so I can't say when during training the balance tracking appears.

## 8. Next steps

1. Patch the earlier transfer positions too, starting with the changed amount, to test whether the later layers re-read the history.
2. Compute bootstrap intervals over the test set for every number, per seed.
3. Probe checkpoints saved during training, to see whether balance tracking appears when the loss drops.
4. Steer along the mean difference between high-balance and low-balance states, in place of the probe's own direction.
5. Follow up the head-masking results with Chaewon Yoon. In 4 of 5 flagged heads, masking moves the balance in activation space without removing it.

---

*Edited with AI assistance. Experiments and results are mine.*
