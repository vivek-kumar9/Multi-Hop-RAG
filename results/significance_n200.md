# Significance tests: baseline vs iterative (n=200)

Paired tests over the same 200 questions. Bootstrap: 10,000 resamples, 95% percentile intervals, seed 20260815. Sign test: exact two-sided binomial against p=0.5, using only the questions where the two methods differ.

## 1. Sign test

How often iterative beat, lost to or tied with the baseline, and whether that split could just be a coin toss. Ties are left out, as is standard for a sign test.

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

Two significant gains don't prove that one is bigger than the other, so the gap itself is bootstrapped. Resampling is done separately within each question type.

| metric | bridge delta | comparison delta | difference-in-differences [95% CI] | bootstrap p |
|---|---|---|---|---|
| answer F1 | +0.284 | +0.069 | +0.215 [+0.105, +0.315] (excludes 0) | 0.0010 |
| joint F1 | +0.228 | +0.142 | +0.086 [-0.015, +0.177] (**straddles 0**) | 0.0940 |
| both-gold recall | +0.476 | +0.382 | +0.094 [-0.089, +0.271] (**straddles 0**) | 0.3066 |

## 4. Iterative vs the top-6 control

Top-6 gets about as much context as iterative can collect, so this gets the same tests as the main comparison. `unique paragraphs used` shows how much less context iterative reads.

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

Difference-in-differences: is the iterative advantage larger on bridge questions?

| metric | bridge delta | comparison delta | DiD [95% CI] | bootstrap p |
|---|---|---|---|---|
| answer F1 | +0.105 | +0.029 | +0.076 [-0.045, +0.194] (**straddles 0**) | 0.2202 |
| joint F1 | +0.077 | +0.051 | +0.026 [-0.115, +0.157] (**straddles 0**) | 0.6974 |
| both-gold recall | +0.072 | -0.088 | +0.161 [+0.011, +0.315] (excludes 0) | 0.0380 |
| unique paragraphs used | -2.482 | -3.000 | +0.518 [+0.011, +1.001] (excludes 0) | 0.0444 |

Iterative uses -2.57 paragraphs per question relative to top-6 ([-2.76, -2.37]) and scores +0.092 on answer F1 ([+0.035, +0.151]). It does better with less context, so the gain isn't just from reading more.

## 5. Bridge/comparison ratio and the yes/no check

Bridge questions gain more than comparison questions. How much more depends on the metric:

| metric | bridge delta | comparison delta | ratio |
|---|---|---|---|
| answer F1 | +0.284 | +0.069 | 4.1x |
| joint F1 | +0.228 | +0.142 | 1.6x |

First guess: memorization. 17 of 34 comparison questions have a yes/no answer, which anyone can guess right 50% of the time. If the model already knows an answer, better retrieval can't improve the *answer*, but it can still improve the *citations*, so joint F1 would rise even where answer F1 doesn't.

To test this, split the comparison questions by whether the gold answer is yes/no.

| comparison subset | n | closed-book answer F1 | delta answer F1 | delta joint F1 | delta both-gold |
|---|---|---|---|---|---|
| yes/no gold | 17 | 0.824 | +0.059 | +0.141 | +0.412 |
| open-ended gold | 17 | 0.711 | +0.078 | +0.143 | +0.353 |
| all comparison | 34 | 0.767 | +0.069 | +0.142 | +0.382 |

Difference-in-differences between the two halves (open-ended minus yes/no, answer F1): +0.020 [-0.137, +0.176] (**straddles 0**), bootstrap p = 0.8638.

The guess was wrong. Both halves behave the same way: a small gain on answer F1 and about twice as much on joint F1. Without context the model scores nearly as well on open-ended questions (0.711) as on yes/no ones (0.824), so being easy to guess doesn't explain it.

## 6. Headroom explains the ratio

A score can only rise as far as the gold-context ceiling. Dividing each gain by the distance from the baseline to that ceiling explains most of the difference between the two ratios.

| metric | type | closed-book | baseline | iterative | gold ceiling | headroom | captured | % of headroom |
|---|---|---|---|---|---|---|---|---|
| answer F1 | bridge | 0.502 | 0.464 | 0.747 | 0.837 | 0.374 | +0.284 | 76% |
| answer F1 | comparison | 0.767 | 0.793 | 0.861 | 0.910 | 0.118 | +0.069 | 58% |
| joint F1 | bridge | 0.000 | 0.301 | 0.529 | 0.680 | 0.378 | +0.228 | 60% |
| joint F1 | comparison | 0.000 | 0.609 | 0.751 | 0.817 | 0.208 | +0.142 | 68% |

On answer F1, comparison questions start at 87% of their ceiling against 55% for bridge, which leaves 0.118 of room versus 0.374. On joint F1, comparison captures 68% of its headroom and bridge 60%. In proportion, comparison does slightly better, and that is why the joint-F1 difference-in-differences can't be told apart from zero.

There is so little room on comparison answers because the model already knows many of them. Without context it scores 0.767 on comparison questions against 0.793 for the baseline, a difference of -0.025. Retrieval adds almost nothing to those *answers*, but a lot to the *citations*, which can't come from memory. This is true of all comparison questions, not only the yes/no ones.

## Summary

Gains whose 95% CI includes zero, so they can't be claimed as real:

- answer F1 on comparison: +0.069 [+0.000, +0.157]

- Difference-in-differences on answer F1: +0.215 [+0.105, +0.315]. The bridge/comparison gap is distinguishable from zero (p = 0.0010).
- Difference-in-differences on joint F1: +0.086 [-0.015, +0.177]. The bridge/comparison gap is not distinguishable from zero (p = 0.0940).
- Difference-in-differences on both-gold recall: +0.094 [-0.089, +0.271]. The bridge/comparison gap is not distinguishable from zero (p = 0.3066).
