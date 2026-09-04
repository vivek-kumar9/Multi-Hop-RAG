# Significance tests: baseline vs iterative (n=200)

Paired tests over the same 200 questions. Bootstrap: 10,000 resamples, 95% percentile intervals, seed 20260815. Sign test: exact two-sided binomial against p=0.5 over discordant pairs.

## 1. Sign test

Counts questions where iterative beat, lost to, or tied the baseline, and tests whether the win/loss split differs from a fair coin. Ties carry no directional information and are excluded, as in the standard sign test.

| metric | subset | n | improved | regressed | tied | p-value |
|---|---|---|---|---|---|---|
| answer F1 | all | 200 | 62 | 8 | 130 | < 0.0001 |
| answer F1 | bridge | 166 | 59 | 8 | 99 | < 0.0001 |
| answer F1 | comparison | 34 | 3 | 0 | 31 | 0.2500 |
| joint F1 | all | 200 | 91 | 18 | 91 | < 0.0001 |
| joint F1 | bridge | 166 | 79 | 16 | 71 | < 0.0001 |
| joint F1 | comparison | 34 | 12 | 2 | 20 | 0.0129 |
| both-gold recall | all | 200 | 92 | 0 | 108 | < 0.0001 |
| both-gold recall | bridge | 166 | 79 | 0 | 87 | < 0.0001 |
| both-gold recall | comparison | 34 | 13 | 0 | 21 | 0.0002 |

## 2. Paired bootstrap confidence intervals

Mean delta (iterative - baseline) with a 95% percentile interval.

| metric | subset | n | delta [95% CI] | bootstrap p |
|---|---|---|---|---|
| answer F1 | all | 200 | +0.247 [+0.190, +0.308] (excludes 0) | < 0.0001 |
| answer F1 | bridge | 166 | +0.284 [+0.215, +0.351] (excludes 0) | < 0.0001 |
| answer F1 | comparison | 34 | +0.069 [+0.000, +0.157] (**straddles 0**) | 0.0842 |
| joint F1 | all | 200 | +0.213 [+0.167, +0.262] (excludes 0) | < 0.0001 |
| joint F1 | bridge | 166 | +0.228 [+0.174, +0.281] (excludes 0) | < 0.0001 |
| joint F1 | comparison | 34 | +0.142 [+0.066, +0.227] (excludes 0) | < 0.0001 |
| both-gold recall | all | 200 | +0.460 [+0.390, +0.530] (excludes 0) | < 0.0001 |
| both-gold recall | bridge | 166 | +0.476 [+0.398, +0.554] (excludes 0) | < 0.0001 |
| both-gold recall | comparison | 34 | +0.382 [+0.235, +0.559] (excludes 0) | < 0.0001 |

## 3. Difference-in-differences: is the bridge gain bigger than the comparison gain?

Two separately significant deltas do not establish that one is larger than the other, so the gap itself is bootstrapped directly. Resampling is stratified within question type.

| metric | bridge delta | comparison delta | difference-in-differences [95% CI] | bootstrap p |
|---|---|---|---|---|
| answer F1 | +0.284 | +0.069 | +0.215 [+0.105, +0.315] (excludes 0) | 0.0010 |
| joint F1 | +0.228 | +0.142 | +0.086 [-0.015, +0.177] (**straddles 0**) | 0.0940 |
| both-gold recall | +0.476 | +0.382 | +0.094 [-0.089, +0.271] (**straddles 0**) | 0.3066 |

## 4. Iterative vs the top-6 control

The control for context volume, tested to the same standard as the main contrast. `unique paragraphs used` is included so the context-budget gap is a measured quantity with an interval rather than two rounded means.

Sign test (iterative vs top-6):

| metric | subset | improved | regressed | tied | p-value |
|---|---|---|---|---|---|
| answer F1 | all | 36 | 20 | 144 | 0.0440 |
| answer F1 | bridge | 34 | 19 | 113 | 0.0534 |
| answer F1 | comparison | 2 | 1 | 31 | 1.0000 |
| joint F1 | all | 65 | 46 | 89 | 0.0871 |
| joint F1 | bridge | 60 | 42 | 64 | 0.0918 |
| joint F1 | comparison | 5 | 4 | 25 | 1.0000 |
| both-gold recall | all | 37 | 28 | 135 | 0.3211 |
| both-gold recall | bridge | 36 | 24 | 106 | 0.1550 |
| both-gold recall | comparison | 1 | 4 | 29 | 0.3750 |

Paired bootstrap CIs on iterative minus top-6:

| metric | subset | n | delta [95% CI] | bootstrap p |
|---|---|---|---|---|
| answer F1 | all | 200 | +0.092 [+0.035, +0.151] (excludes 0) | 0.0020 |
| answer F1 | bridge | 166 | +0.105 [+0.038, +0.173] (excludes 0) | 0.0030 |
| answer F1 | comparison | 34 | +0.029 [-0.059, +0.118] (**straddles 0**) | 0.7816 |
| joint F1 | all | 200 | +0.072 [+0.018, +0.128] (excludes 0) | 0.0090 |
| joint F1 | bridge | 166 | +0.077 [+0.018, +0.137] (excludes 0) | 0.0118 |
| joint F1 | comparison | 34 | +0.051 [-0.063, +0.176] (**straddles 0**) | 0.4144 |
| both-gold recall | all | 200 | +0.045 [-0.035, +0.125] (**straddles 0**) | 0.3020 |
| both-gold recall | bridge | 166 | +0.072 [-0.012, +0.163] (**straddles 0**) | 0.1234 |
| both-gold recall | comparison | 34 | -0.088 [-0.206, +0.029] (**straddles 0**) | 0.2362 |
| unique paragraphs used | all | 200 | -2.570 [-2.760, -2.370] (excludes 0) | < 0.0001 |
| unique paragraphs used | bridge | 166 | -2.482 [-2.699, -2.277] (excludes 0) | < 0.0001 |
| unique paragraphs used | comparison | 34 | -3.000 [-3.412, -2.529] (excludes 0) | < 0.0001 |

Difference-in-differences: does the iterative advantage concentrate on bridge?

| metric | bridge delta | comparison delta | DiD [95% CI] | bootstrap p |
|---|---|---|---|---|
| answer F1 | +0.105 | +0.029 | +0.076 [-0.045, +0.194] (**straddles 0**) | 0.2202 |
| joint F1 | +0.077 | +0.051 | +0.026 [-0.115, +0.157] (**straddles 0**) | 0.6974 |
| both-gold recall | +0.072 | -0.088 | +0.161 [+0.011, +0.315] (excludes 0) | 0.0380 |
| unique paragraphs used | -2.482 | -3.000 | +0.518 [+0.011, +1.001] (excludes 0) | 0.0444 |

Reading: iterative uses -2.57 paragraphs per question relative to top-6 ([-2.76, -2.37]), while scoring +0.092 answer F1 ([+0.035, +0.151]). A smaller budget together with a higher score separates the effect of decomposition from the effect of context volume.

## 5. Concentration ratio, and the yes/no probe

The headline framing says the gain concentrates on bridge questions. How concentrated depends on which metric you read it on:

| metric | bridge delta | comparison delta | ratio |
|---|---|---|---|
| answer F1 | +0.284 | +0.069 | 4.1x |
| joint F1 | +0.228 | +0.142 | 1.6x |

Hypothesis for the gap: the comparison arm is where memorization matters most. 17 of 34 comparison questions have a yes/no gold answer, guessable at 50% with no context at all. If the model already knows those answers, better retrieval cannot improve the *answer* - but it can still improve the *citations*, so joint F1 should move even where answer F1 does not.

Test: split the comparison arm by whether the gold answer is yes/no.

| comparison subset | n | closed-book answer F1 | delta answer F1 | delta joint F1 | delta both-gold |
|---|---|---|---|---|---|
| yes/no gold | 17 | 0.824 | +0.059 | +0.141 | +0.412 |
| open-ended gold | 17 | 0.711 | +0.078 | +0.143 | +0.353 |
| all comparison | 34 | 0.767 | +0.069 | +0.142 | +0.382 |

Difference-in-differences within the comparison arm (open-ended minus yes/no, answer F1): +0.020 [-0.137, +0.176] (**straddles 0**), bootstrap p = 0.8638.

The yes/no split does not discriminate. Both halves of the comparison arm behave the same way: a small answer-F1 gain and a roughly twice-as-large joint-F1 gain. Open-ended comparison questions are nearly as recoverable closed-book (0.711) as yes/no ones (0.824), so guessability is not what separates answer F1 from joint F1 here.

## 6. Headroom: what actually explains the ratio gap

A delta is bounded by the room above it. Normalising each gain by the distance from baseline to the gold-context ceiling shows the ratio gap is largely a headroom effect.

| metric | type | closed-book | baseline | iterative | gold ceiling | headroom | captured | % of headroom |
|---|---|---|---|---|---|---|---|---|
| answer F1 | bridge | 0.502 | 0.464 | 0.747 | 0.837 | 0.374 | +0.284 | 76% |
| answer F1 | comparison | 0.767 | 0.793 | 0.861 | 0.910 | 0.118 | +0.069 | 58% |
| joint F1 | bridge | 0.000 | 0.301 | 0.529 | 0.680 | 0.378 | +0.228 | 60% |
| joint F1 | comparison | 0.000 | 0.609 | 0.751 | 0.817 | 0.208 | +0.142 | 68% |

On answer F1 the comparison arm starts at 87% of its own ceiling against 55% for bridge, leaving only 0.118 of room versus 0.374. On joint F1 the comparison arm captures 68% of its headroom against 60% for bridge - it does proportionally *better*, which is exactly why the joint-F1 difference-in-differences is not distinguishable from zero.

Why is comparison answer-F1 headroom so compressed? Because the answers are already available without retrieval: closed-book scores 0.767 on comparison against a baseline of 0.793 - a difference of -0.025. Retrieval adds almost nothing to comparison *answers*. It adds a great deal to comparison *citations*, which cannot be produced from memory at all. That is the real mechanism behind the two ratios, and it is a property of the whole comparison arm rather than of its yes/no half.

## Verdict

Deltas whose 95% CI straddles zero (not defensible as non-null):

- answer F1 on comparison: +0.069 [+0.000, +0.157]

- Difference-in-differences on answer F1: +0.215 [+0.105, +0.315] - the bridge/comparison gap IS distinguishable from zero (p = 0.0010).
- Difference-in-differences on joint F1: +0.086 [-0.015, +0.177] - the bridge/comparison gap is NOT distinguishable from zero (p = 0.0940).
- Difference-in-differences on both-gold recall: +0.094 [-0.089, +0.271] - the bridge/comparison gap is NOT distinguishable from zero (p = 0.3066).
