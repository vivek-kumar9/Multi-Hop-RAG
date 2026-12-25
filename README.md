# Multi-Hop RAG with Query Decomposition

Some questions need two lookups: you have to find one fact before you know what to search for next. This project answers such questions by breaking them into follow-up questions, and compares that with a single search (single-shot dense retrieval) on HotpotQA, using the official EM / F1 / joint metrics.

With decomposition, answer F1 goes from 0.520 to 0.767 (95% CI [+0.190, +0.308]), joint F1 from 0.354 to 0.567, and the share of questions where both gold paragraphs are retrieved from 26% to 72%. On answer F1, bridge questions gain much more (+0.284) than comparison questions (+0.069), and that difference is significant (difference-in-differences +0.215 [+0.105, +0.315], p = 0.001). To check that the gain isn't just from reading more text, I also ran a single search that takes the top 6 paragraphs. Iterative scores +0.092 [+0.035, +0.151] higher than that while using 2.57 fewer paragraphs per question.

The bridge/comparison difference depends on the metric. It holds on answer F1 but not on joint F1, where the gap can't be told apart from zero (p = 0.094). See [Statistical significance](#statistical-significance) and [Why the two ratios disagree](#why-the-two-ratios-disagree).

## Setup

| | |
|---|---|
| Dataset | HotpotQA, `distractor` config, `validation` split |
| Sample | First 200 examples, fixed order, no shuffling |
| Retrieval | `all-MiniLM-L6-v2`, cosine similarity over the 10 candidate paragraphs |
| Generator | `gemini-3.5-flash-lite`, temperature 0, native structured output |
| Composition | 166 bridge (83%), 34 comparison (17%), all `level = hard` |

Each question comes with 10 candidate paragraphs: 2 gold ones and 8 hard negatives. There is no corpus or index to build, so retrieval is just a 10x384 matrix and a dot product.

## Conditions

| condition | context | purpose |
|---|---|---|
| `nocontext` | none | how much the model already remembers |
| `baseline` | top-2 paragraphs | single-shot dense retrieval |
| `top6` | top-6 paragraphs | same amount of context as iterative |
| `iterative` | up to 3 hops x top-2, deduplicated | the method being tested |
| `gold` | the 2 gold paragraphs | the best possible score with perfect retrieval |

The iterative loop searches with the original question and asks the model if it can answer. If not, the model writes one self-contained follow-up question, and the loop searches again with that. There are at most 3 hops, and on the last one the model has to answer from everything collected so far. Paragraphs already seen are left out of later searches, so each hop adds new ones.

The loop stops for one of three reasons, and all three came up in the run: the model says it can answer (170), it reaches the hop limit (27), or it asks nearly the same follow-up question again, detected by a normalized exact match or token-set Jaccard >= 0.9 (3).

## Results (n=200)

| method | answer EM | answer F1 | sup-fact EM | sup-fact F1 | joint EM | joint F1 |
|---|---|---|---|---|---|---|
| No context | 0.440 | 0.547 | 0.000 | 0.000 | 0.000 | 0.000 |
| Baseline (top-2) | 0.430 | 0.520 | 0.120 | 0.511 | 0.100 | 0.354 |
| Top-6 control | 0.565 | 0.675 | 0.290 | 0.651 | 0.240 | 0.494 |
| Iterative | 0.625 | 0.767 | 0.265 | 0.666 | 0.210 | 0.567 |
| Gold context | 0.740 | 0.850 | 0.445 | 0.808 | 0.355 | 0.703 |

Iterative closes 75% of the gap between the baseline and gold context on answer F1, and 61% on joint F1.

![Answer F1 by question type](figures/answer_f1_by_type.png)

### Retrieval recall

This looks only at which paragraphs were retrieved, not at the answers.

| method | both gold | one gold | neither | mean unique paragraphs |
|---|---|---|---|---|
| Baseline (top-2) | 26.0% | 61.5% | 12.5% | 2.00 |
| Top-6 control | 67.5% | 32.5% | 0.0% | 5.98 |
| Iterative | 72.0% | 27.0% | 1.0% | 3.41 |

![Retrieval recall](figures/retrieval_recall.png)

The extra hops explain the difference. After hop 1, both gold paragraphs are there for 52/200 questions (26%, the same as the baseline, since the first search is identical). After all hops it is 144/200 (72%).

## Bridge vs comparison

> My hypothesis before the run: iterative decomposition should help bridge questions a lot and comparison questions much less. In a bridge question the second entity is unknown until the first is found, so one search can't get both. A comparison question names both entities, so one search should already be enough.

I was right about the answers but wrong about retrieval: one search was not enough for comparison questions either.

| | bridge (n=166) | comparison (n=34) |
|---|---|---|
| Baseline answer F1 | 0.464 | 0.793 |
| Iterative answer F1 | 0.747 | 0.861 |
| Delta answer F1 | +0.284 | +0.069 (n.s., p = 0.25) |
| Baseline joint F1 | 0.301 | 0.609 |
| Iterative joint F1 | 0.529 | 0.751 |
| Delta joint F1 | +0.228 | +0.142 |
| Baseline both-gold recall | 21.1% | 50.0% |
| Iterative both-gold recall | 68.7% | 88.2% |
| Delta both-gold recall | +0.476 | +0.382 (p = 0.0002) |

The last row is easy to misread. Decomposition did improve retrieval on comparison questions, by 38 points, which is large and highly significant. It just didn't turn into a better answer F1, because the model could already answer most of them. So when I say comparison questions barely moved, I mean answer F1 only, not recall.

The bridge gain is 4.1x the comparison gain on answer F1 but only 1.6x on joint F1. I look at why further down.

### Why bridge questions gain more

Baseline both-gold recall is 21.1% on bridge questions and 50.0% on comparison questions. A single search does better on comparison questions because both entities are in the question text. A bridge question names only the first one ("the director of Big Stone Gap", "the woman who portrayed Corliss Archer"). The second is only described, and a description can't match the right paragraph until the first hop turns it into a name.

So bridge retrieval has more room to improve. That doesn't mean comparison retrieval was good: at 50.0%, one search still missed at least one gold paragraph on half of those questions, and decomposition recovered most of them.

An example run:

```
Q: What government position was held by the woman who portrayed
   Corliss Archer in the film Kiss and Tell?

hop 1  query: <original question>
       retrieved: Kiss and Tell (1945 film), A Kiss for Corliss
       decision: cannot answer
       sub-question: "What government position was held by Shirley Temple?"

hop 2  query: <sub-question>
       retrieved: Shirley Temple, Secretary of State for Constitutional Affairs
       decision: can answer
```

Shirley Temple's page can't be found in hop 1, because her name isn't in the question. Hop 1 finds the name and hop 2 finds her page. Comparison questions don't need this step, since both entities are named, so they more often stop at hop 1. They still get a second search when they need one, which is why their recall rises 38 points even though answer F1 doesn't move.

### Why the two ratios disagree

Joint F1 is the more reliable metric here (see [Training data contamination](#training-data-contamination)), but the main result is stated on answer F1, and the two give different ratios:

| metric | bridge delta | comparison delta | ratio |
|---|---|---|---|
| answer F1 | +0.284 | +0.069 | 4.1x |
| joint F1 | +0.228 | +0.142 | 1.6x |

My first guess was the yes/no questions. Half the comparison questions have a yes/no answer, which anyone can guess right 50% of the time. Better retrieval can't improve an answer the model already has, but it can still improve its citations. The data doesn't support this.

| comparison subset | n | closed-book answer F1 | delta answer F1 | delta joint F1 | delta both-gold |
|---|---|---|---|---|---|
| yes/no gold | 17 | 0.824 | +0.059 | +0.141 | +0.412 |
| open-ended gold | 17 | 0.711 | +0.078 | +0.143 | +0.353 |

Both halves behave almost the same. The difference-in-differences between them on answer F1 is +0.020 [-0.137, +0.176], p = 0.87. Without any context the model scores 0.711 on open-ended comparison questions and 0.824 on yes/no ones, so being easy to guess isn't what separates them.

The better explanation is headroom: a score can only rise as far as the gold-context ceiling.

| metric | type | closed-book | baseline | iterative | gold ceiling | headroom | captured | % of headroom |
|---|---|---|---|---|---|---|---|---|
| answer F1 | bridge | 0.502 | 0.464 | 0.747 | 0.837 | 0.374 | +0.284 | 76% |
| answer F1 | comparison | 0.767 | 0.793 | 0.861 | 0.910 | 0.118 | +0.069 | 58% |
| joint F1 | bridge | 0.000 | 0.301 | 0.529 | 0.680 | 0.378 | +0.228 | 60% |
| joint F1 | comparison | 0.000 | 0.609 | 0.751 | 0.817 | 0.208 | +0.142 | 68% |

On answer F1, comparison questions already start at 87% of their ceiling, against 55% for bridge, which leaves 0.118 of room versus 0.374. On joint F1, comparison captures 68% of its headroom and bridge 60%, so comparison does slightly better in proportion. That is why the joint-F1 difference-in-differences can't be told apart from zero.

Comparison questions have so little room on answer F1 because the model has memorized many of the answers, and not only the yes/no ones. With no context it scores 0.767, against 0.793 for the baseline, a difference of -0.025. Retrieval adds almost nothing to those answers. It adds a lot to the citations (+0.382 both-gold recall), which can't come from memory because the sentence numbers exist only in the prompt.

So "only bridge questions gain" would be too strong. What the data shows is:

> Decomposition improves retrieval on both question types. On bridge questions this leads to much better answers. On comparison questions it mostly doesn't, because the model could already answer them, and the gain shows up in the citations instead. The difference between the two types is significant on answer F1, but part of it comes from how little room comparison answers had left.

### Comparison subset excluding short-context examples

Four HotpotQA dev examples come with only 2 to 5 paragraphs instead of 10, which makes retrieval trivially easy. One of them is in the first 200. Leaving it out changes very little:

| method | comparison F1 (all, n=34) | comparison F1 (full context only, n=33) |
|---|---|---|
| Baseline | 0.793 | 0.786 |
| Iterative | 0.861 | 0.857 |
| Gold | 0.910 | 0.908 |

## The context-budget control

Iterative can collect up to 6 paragraphs over 3 hops while the baseline sees 2, so the gain could simply come from more context. `top6` gives a single search the same budget. Much of the conclusion rests on this comparison, so it gets the same tests as the main one.

Iterative minus top-6, paired bootstrap, 10,000 resamples:

| metric | all (n=200) | bridge (n=166) | comparison (n=34) |
|---|---|---|---|
| answer F1 | +0.092 [+0.035, +0.151] | +0.105 [+0.038, +0.173] | +0.029 [-0.059, +0.118] |
| joint F1 | +0.072 [+0.018, +0.128] | +0.077 [+0.018, +0.137] | +0.051 [-0.063, +0.176] |
| both-gold recall | +0.045 [-0.035, +0.125] | +0.072 [-0.012, +0.163] | -0.088 [-0.206, +0.029] |
| unique paragraphs | -2.570 [-2.760, -2.370] | -2.482 [-2.699, -2.277] | -3.000 [-3.412, -2.529] |

Sign test on answer F1: 36 improved, 20 regressed, 144 tied, p = 0.044 overall; 34/19 on bridge, p = 0.053.

This shows that iterative scores higher on answer F1 (+0.092, CI excludes zero, p = 0.002) while reading 2.57 fewer paragraphs per question (CI [-2.76, -2.37], p < 0.0001). More context does help on its own: top-6 is well above top-2 (0.675 against 0.520), which is why this control was needed.

What it doesn't show:

- That iterative retrieves better than top-6. The difference is +0.045 both-gold recall with a CI of [-0.035, +0.125], and it is negative on comparison questions (-0.088). Both find the gold paragraphs about equally often. Iterative does it with less text, 3.41 paragraphs instead of 5.98, so there is less irrelevant context. That fits the finding in [Training data contamination](#training-data-contamination) that irrelevant context lowers accuracy.
- A result as strong as the main one. The answer-F1 sign test is borderline (p = 0.044 overall, and p = 0.053 on bridge, which is not significant at 0.05), against p < 0.0001 for baseline to iterative.
- That the advantage over top-6 is larger on bridge questions. The difference-in-differences on answer F1 is +0.076 [-0.045, +0.194], p = 0.22. The only significant difference-in-differences on a quality metric is both-gold recall (+0.161 [+0.011, +0.315], p = 0.038), and it comes from top-6 beating iterative on comparison recall.
- Anything about answer quality on comparison questions alone. Nothing there is significant (n=34, with only 3 questions where the answer F1 differs).

In short, with much less context, iterative matches top-6 on retrieval and beats it on answers.

### Hops used

| hops | n | answer F1 | joint F1 | both-gold recall |
|---|---|---|---|---|
| 1 | 86 | 0.771 | 0.557 | 60.5% |
| 2 | 87 | 0.840 | 0.646 | 90.8% |
| 3 | 27 | 0.520 | 0.343 | 48.1% |

The mean is 1.71 hops. More hops don't cause lower scores. Questions answered at hop 1 are the easy ones, and those that use all 3 hops are the ones the loop couldn't solve.

### Regressions

Compared with the baseline question by question, 62 improved, 8 got worse and 130 stayed the same (net +54). None of the 8 found fewer gold paragraphs than the baseline, so these are answering mistakes, not retrieval mistakes.

## Statistical significance

`python significance.py --n 200` runs 10,000 bootstrap resamples with 95% percentile intervals (seed 20260815). The sign tests are exact two-sided binomial tests against p=0.5, using only the questions where the two methods differ. The full output is in [`results/significance_n200.md`](results/significance_n200.md).

Sign test, baseline to iterative (ties excluded):

| metric | subset | improved | regressed | tied | p |
|---|---|---|---|---|---|
| answer F1 | all | 62 | 8 | 130 | < 0.0001 |
| answer F1 | bridge | 59 | 8 | 99 | < 0.0001 |
| answer F1 | comparison | 3 | 0 | 31 | 0.25 |
| joint F1 | all | 91 | 18 | 91 | < 0.0001 |
| joint F1 | bridge | 79 | 16 | 71 | < 0.0001 |
| joint F1 | comparison | 12 | 2 | 20 | 0.0129 |
| both-gold recall | all | 92 | 0 | 108 | < 0.0001 |
| both-gold recall | bridge | 79 | 0 | 87 | < 0.0001 |
| both-gold recall | comparison | 13 | 0 | 21 | 0.0002 |

Paired bootstrap CIs on the mean delta:

| metric | all | bridge | comparison |
|---|---|---|---|
| answer F1 | +0.247 [+0.190, +0.308] | +0.284 [+0.215, +0.351] | +0.069 [+0.000, +0.157] |
| joint F1 | +0.213 [+0.167, +0.262] | +0.228 [+0.174, +0.281] | +0.142 [+0.066, +0.227] |
| both-gold recall | +0.460 [+0.390, +0.530] | +0.476 [+0.398, +0.554] | +0.382 [+0.235, +0.559] |

Difference-in-differences, stratified by question type. Two significant gains don't prove that one is bigger than the other, so the gap itself is bootstrapped:

| metric | bridge delta | comparison delta | DiD [95% CI] | p |
|---|---|---|---|---|
| answer F1 | +0.284 | +0.069 | +0.215 [+0.105, +0.315] | 0.0010 |
| joint F1 | +0.228 | +0.142 | +0.086 [-0.015, +0.177] | 0.094 |
| both-gold recall | +0.476 | +0.382 | +0.094 [-0.089, +0.271] | 0.31 |

### What holds and what doesn't

Holds:

- Iterative beats the baseline on every metric: 62 improved and 8 got worse on answer F1, 92 and 0 on both-gold recall, and every overall CI excludes zero.
- The bridge gains are large and significant on all three metrics.
- Bridge questions gain more than comparison questions on answer F1: +0.215 [+0.105, +0.315], p = 0.001.

Doesn't hold:

- There is no detectable answer-F1 effect on comparison questions: +0.069 with a CI of [+0.000, +0.157], and a sign test of 3-0 with 31 ties (p = 0.25). Three questions are not enough to claim anything. This matches the hypothesis, but with n=34 the test couldn't tell a small effect from none.
- Bridge questions don't gain significantly more on joint F1 (p = 0.094) or retrieval recall (p = 0.31). Retrieval improves about equally on both types, and comparison recall goes from 50.0% to 88.2% (p = 0.0002). The difference is in whether better retrieval leads to a better answer.
- The win over top-6 is less certain than the main result. Iterative is better on answer F1 (+0.092 [+0.035, +0.151]) with 2.57 fewer paragraphs, but the sign test is borderline (p = 0.044) and the recall advantage is not significant (+0.045 [-0.035, +0.125]).

The limit in all of these is the 34 comparison questions. The 166 bridge questions are enough.

## Metric definitions

These follow the official `hotpot_evaluate_v1.py`.

- Answer normalization (SQuAD-style): lowercase, strip punctuation, remove the articles `a`, `an`, `the`, collapse whitespace.
- Answer EM: normalized strings match exactly.
- Answer F1: token-level multiset overlap giving precision, recall and F1.
- Yes/no handling: if either the prediction or the gold normalizes to `yes`, `no` or `noanswer` and they do not match exactly, F1 is set to 0 rather than computed by token overlap.
- Supporting-fact EM/F1: predicted and gold `(title, sent_id)` pairs treated as sets, with EM as exact set equality.
- Joint: `joint_precision = answer_precision * sp_precision`, `joint_recall = answer_recall * sp_recall`, `joint_F1` the harmonic mean of those, `joint_EM = answer_EM * sp_EM`.

### Metric validation

I run `python verify_metrics.py` before any experiment. All checks pass:

1. Gold answers and gold supporting facts fed back as predictions produce all 12 metrics at exactly 1.0 on 200/200 examples.
2. Empty predictions produce all 12 metrics at exactly 0.0 on 200/200.
3. Yes/no handling is scored with the official scorer and with a plain token-overlap F1, to confirm the special case does something.

| prediction | gold | plain token F1 | official F1 |
|---|---|---|---|
| `yes` | `no` | 0.000 | 0.000 |
| `yes, they are` | `yes` | 0.500 | 0.000 |
| `no, they are not` | `no` | 0.400 | 0.000 |

Predicting `yes` against gold `no` scores 0 either way, so that case proves nothing. The longer forms are the ones that get partial credit by mistake. This matters here because 17 of the 200 questions have yes/no answers, all of them comparison questions, which is half of that group.

It also checks supporting-fact scoring (partial, superset, disjoint, ordering, duplicates), the joint metrics and edge cases in normalization.

## Error analysis

31 of the 200 iterative runs scored zero on answer F1: 28 bridge and 3 comparison. I read 15 of them, starting with those where retrieval had worked:

1. Hop 1 picked the wrong entity (5 of 15). This is the main failure specific to decomposition:

```
Q: Born on 6 March 1937, this man was also a citizen of the United Kingdom.
   sub-q 1: "Who was born on 6 March 1937?"   -> retrieved Paul Mefano (wrong person)
   sub-q 2: "What is the nationality of Paul Mefano?"
   gold: Alistair Grant   predicted: Robin Bailie
```

Hop 1 picks a plausible but wrong entity, hop 2 asks about that entity, and nothing in the loop goes back to check. The same thing happened with "1921" for a film actually called "1920", with the 2013 Sugar Bowl for a January 2012 game, and with Peter Levin instead of Chris Hardwick as Nerdist's CEO.

2. Retrieval worked but the answer was wrong (5 of 15). The Corliss Archer example above is one: it found Shirley Temple's page, then answered "United States ambassador" instead of "Chief of Protocol", and both facts are in that paragraph. Another answered "U.S. Representative" instead of "United States Senator" for Chris Van Hollen.

In 9 of the failures both gold paragraphs were retrieved, and 8 of those 9 also failed with gold context. Better retrieval wouldn't fix them. They come from the prompt, or from how exact the answer has to be.

3. The follow-up question can't be answered from the paragraphs (2 of 15). The model starts guessing instead of searching. For "which gospel singer born in July did David Huntsinger work with", it asked for the birth month of Sandi Patti and then of Steve Green. Checking candidates one by one doesn't work with 3 hops over 10 paragraphs.

4. Problems with the labels or the scorer, not the model (3 of 15). For "who did the Star and Dagger bass player marry?" the gold answer `"Sean Yseult."` is the bass player, not the spouse. Predicting `"A41/A5117"` for `"The A41"` scores 0, because removing the punctuation turns it into the single token `a41a5117`.

The first kind is the most important, and it comes from the design: the loop only moves forward, so a wrong entity in hop 1 stays wrong. More hops wouldn't fix that. It would help to check the entity against the original question before the next hop, or to keep two candidates open. This is also why questions that use all 3 hops score worst: the loop keeps searching from a wrong starting point.

## Training data contamination

With no context at all, the model scores 0.547 on answer F1, higher than the retrieval baseline's 0.520. HotpotQA has been public since 2018, and the model has memorized parts of it. Without context it gave `3,677` as the Lewiston Maineiacs' arena capacity, `David Weissman` for an obscure screenwriter, and `YG Entertainment` for a K-pop debut album.

Splitting the baseline by whether retrieval worked shows why:

| baseline retrieval outcome | n | baseline F1 | closed-book F1 | delta |
|---|---|---|---|---|
| found both gold | 52 | 0.864 | 0.662 | +0.202 |
| missed at least one | 148 | 0.399 | 0.507 | -0.108 |

Good retrieval adds 0.20. Failed retrieval costs 0.11, because the wrong context overrides an answer the model already knew. The baseline misses a gold paragraph on 74% of questions, so on average it ends up below no context at all. Bad retrieval is worse than none, which is why I care more about iterative's recall gain than its F1 gain.

What this means for the tables:

- Answer EM and F1 are too high in every condition. Comparing the methods is still fair, but the absolute numbers wouldn't carry over to unseen data.
- Supporting-fact and joint metrics are not affected. The model can't cite `(title, sent_id)` pairs from memory, because the sentence numbers exist only in the prompt. That makes joint F1 the more reliable metric, and it shows the same improvement (0.354 to 0.567).
- `nocontext` measures how much the model has memorized. It is not a lower bound.

## Engineering notes

There were no parse failures in 1,000 question-runs. I report them separately, because once averaged in, a 5% parse failure looks the same as a 5% drop in accuracy. The model returns structured output (`response_schema`), and the retry for bad JSON was never needed. A few answers cited a sentence that wasn't in the context shown: 2/200 for baseline, 1/200 for iterative and 2/200 for gold. They count as false positives, as in the official scorer.

Everything ran on a free tier of 15 requests a minute, 250K tokens a minute and 500 requests a day. Three things brought 200 questions across 5 conditions down to 241 requests:

- Batching. The daily limit counts requests, not questions, so several questions go in one request and each answer is tagged with its `question_id`. The batch size is 5 for the single-call conditions and 2 to 3 for the iterative hops. I kept it smaller there because the follow-up questions are what's being tested, and other questions in the same prompt could influence them. Every ID is checked in the response, and missing ones are retried in smaller batches, down to one at a time.
- Caching per question. The cache key covers one question's own prompt (provider, model, prompt version, hop, question ID), not the batch it was sent in. Changing the batch size costs nothing, and the 20-question trial was reused when I scaled to 200, because the first 20 questions always form the same batches.
- Quota handling. When the per-minute limit is hit, the run waits and retries. When the daily limit is hit, it stops and reports how far it got, since that limit takes hours to reset. The next run continues from there.

In the full run: 241 requests, 0 parse failures, 0 rate-limit errors, 0 API errors and 0 retries for missing IDs.

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
echo 'GEMINI_API_KEY=...' > .env
```

```bash
.venv/bin/python verify_metrics.py
```

```bash
.venv/bin/python -m tests.test_pipeline_mock
```

```bash
.venv/bin/python run.py --method all --n 200
```

```bash
.venv/bin/python analyze.py --n 200
```

```bash
.venv/bin/python significance.py --n 200
```

`run.py` also takes `--method baseline|iterative|nocontext|top6|gold`, `--estimate-only` to see how many requests a run needs before starting it, and `--inspect` for details of each question. The raw results are in `results/`, so `analyze.py` and `significance.py` can redo the whole analysis without any API calls.

```
src/
  dataset.py     load, normalize, validate
  metrics.py     official EM / F1 / joint
  llm.py         cached, rate-limited, batched Gemini wrapper
  schemas.py     structured-output schemas
  prompts.py     prompt construction and PROMPT_VERSION
  retrieve.py    cosine similarity over the 10 paragraphs
  baseline.py    nocontext / baseline / top6 / gold
  iterative.py   decomposition loop
run.py           analyze.py       significance.py    verify_metrics.py
tests/           results/         figures/           cache/
```

## Limitations

- The model has seen parts of HotpotQA in training. This is the biggest one, measured above.
- There are only 34 comparison questions. Their answer-F1 gain (+0.069) has a CI touching zero and rests on 3 questions, so I report it as no detectable effect. The full split of 7,405 questions has roughly 1,250 comparison questions and would settle this, but at 500 requests a day that is a multi-day run.
- Whether bridge questions gain more depends on the metric: significant on answer F1 (p = 0.001), but not on joint F1 (p = 0.094) or retrieval recall (p = 0.31).
- The comparison with top-6 rests on a borderline sign test (p = 0.044 on answer F1). It supports better answers from less context, not better retrieval.
- The loop can't go back to an earlier hop, which causes the most common failure.
- There is no breakdown by difficulty. Every question in the distractor validation split is `level = hard`; easy and medium exist only in train.
- Several questions share one request. The prompt tells the model to treat them independently, but answers could differ slightly if each question were sent alone. Iterative used the smallest batches for this reason.
- 200 questions, one run per condition, temperature 0. The bootstrap intervals cover which questions were sampled, not how much the model's output varies between runs.
- Paragraph titles are left out of the embeddings. Including them would probably raise baseline recall and shrink the gain from decomposition.
