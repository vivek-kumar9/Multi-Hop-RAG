# Multi-Hop RAG with Query Decomposition

Iterative query decomposition compared against a single-shot dense retrieval baseline on HotpotQA, scored with the official EM / F1 / joint metrics.

Decomposition raises answer F1 from 0.520 to 0.767 (95% CI [+0.190, +0.308]), joint F1 from 0.354 to 0.567, and gold-paragraph retrieval recall from 26% to 72%. On answer F1 the gain concentrates on bridge questions (+0.284) over comparison questions (+0.069), and that difference is significant (difference-in-differences +0.215 [+0.105, +0.315], p = 0.001). An equal-budget top-6 control separates decomposition from context volume: iterative scores +0.092 [+0.035, +0.151] higher while using 2.57 fewer paragraphs per question.

One caveat stated up front: the concentration result is metric-dependent. It holds on answer F1 but not on joint F1, where the bridge/comparison gap is not distinguishable from zero (p = 0.094). See [Statistical significance](#statistical-significance) and [Why the two ratios disagree](#why-the-two-ratios-disagree).

## Setup

| | |
|---|---|
| Dataset | HotpotQA, `distractor` config, `validation` split |
| Sample | First 200 examples, fixed order, no shuffling |
| Retrieval | `all-MiniLM-L6-v2`, cosine similarity over the 10 candidate paragraphs |
| Generator | `gemini-3.5-flash-lite`, temperature 0, native structured output |
| Composition | 166 bridge (83%), 34 comparison (17%), all `level = hard` |

Each question ships with 10 candidate paragraphs: 2 gold and 8 hard negatives. There is no corpus to build and no index to maintain, so retrieval is a 10x384 matrix and a dot product.

## Conditions

| condition | context | purpose |
|---|---|---|
| `nocontext` | none | parametric memory, memorization probe |
| `baseline` | top-2 paragraphs | single-shot dense retrieval |
| `top6` | top-6 paragraphs | context volume held equal to iterative |
| `iterative` | up to 3 hops x top-2, deduplicated | the treatment |
| `gold` | the 2 gold paragraphs | prompt ceiling under perfect retrieval |

The iterative loop retrieves for the original question, asks the model whether it can answer, and if not takes one self-contained follow-up sub-question and retrieves for that. It is capped at 3 hops, and the final hop forces an answer from all accumulated context. Paragraphs are deduplicated across hops, and already-seen titles are excluded from later retrievals so each hop adds new material.

All three stopping conditions are implemented and all three occurred in the run: the model reporting `can_answer` (170), the hop limit (27), and a near-identical sub-question detected by normalized exact match or token-set Jaccard >= 0.9 (3).

## Results (n=200)

| method | answer EM | answer F1 | sup-fact EM | sup-fact F1 | joint EM | joint F1 |
|---|---|---|---|---|---|---|
| No context | 0.440 | 0.547 | 0.000 | 0.000 | 0.000 | 0.000 |
| Baseline (top-2) | 0.430 | 0.520 | 0.120 | 0.511 | 0.100 | 0.354 |
| Top-6 control | 0.565 | 0.675 | 0.290 | 0.651 | 0.240 | 0.494 |
| Iterative | 0.625 | 0.767 | 0.265 | 0.666 | 0.210 | 0.567 |
| Gold context | 0.740 | 0.850 | 0.445 | 0.808 | 0.355 | 0.703 |

Iterative closes 75% of the answer-F1 gap between the baseline and the gold-context ceiling, and 61% of the joint-F1 gap.

![Answer F1 by question type](figures/answer_f1_by_type.png)

### Retrieval recall

Measured independently of answer quality.

| method | both gold | one gold | neither | mean unique paragraphs |
|---|---|---|---|---|
| Baseline (top-2) | 26.0% | 61.5% | 12.5% | 2.00 |
| Top-6 control | 67.5% | 32.5% | 0.0% | 5.98 |
| Iterative | 72.0% | 27.0% | 1.0% | 3.41 |

![Retrieval recall](figures/retrieval_recall.png)

The additional hops account for the difference directly: after hop 1 alone, both gold paragraphs are present for 52/200 questions (26%, matching the baseline by construction); after all hops, 144/200 (72%).

## Bridge vs comparison

> Hypothesis, stated before the run: iterative decomposition should improve bridge questions substantially and comparison questions much less. Bridge questions chain, since the second entity is unknown until the first is resolved, which single-shot retrieval cannot do. Comparison questions name both entities in the question, so single-shot already retrieves what it needs.

The prediction about answers held. The premise about retrieval did not, and that distinction matters for the rest of this section.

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

The last row is easily misread. Decomposition improved retrieval on comparison questions by 38 points, which is large and highly significant. Comparison questions are not a case where decomposition does nothing; they are a case where the retrieval it gains does not convert into answer F1, because those answers were already obtainable without it. Any "barely moved" description applies to comparison answer F1 only, never to recall.

The bridge gain is 4.1x the comparison gain on answer F1 but 1.6x on joint F1. Those two numbers disagree, which is worked through below.

### Mechanism

Baseline both-gold recall is 21.1% on bridge against 50.0% on comparison. Single-shot retrieval is more than twice as effective on comparison questions because both entities are named in the question text and both embed into the query. Bridge questions name only the first entity ("the director of Big Stone Gap", "the woman who portrayed Corliss Archer"); the second is a description that cannot match the right paragraph until the first hop resolves it into a name. Decomposition performs exactly that conversion.

This explains why bridge retrieval has further to travel. It does not mean comparison retrieval was adequate: at 50.0%, single-shot was still missing at least one gold paragraph on half of comparison questions, and decomposition recovered most of that.

A trace:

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

Hop 1 cannot retrieve Shirley Temple's page because her name never appears in the question. Hop 1 resolves her name and hop 2 retrieves her. That entity-resolution step has no analogue in a comparison question, where both entities are named up front, so comparison questions more often answer at hop 1 without decomposing. What they still gain from the loop is a second retrieval pass, which is why their recall rises 38 points even when answer F1 does not move.

### Why the two ratios disagree

Joint F1 is the more reliable metric here (see [Training data contamination](#training-data-contamination)), but the headline result is stated on answer F1, and the concentration ratio differs between them:

| metric | bridge delta | comparison delta | ratio |
|---|---|---|---|
| answer F1 | +0.284 | +0.069 | 4.1x |
| joint F1 | +0.228 | +0.142 | 1.6x |

The first candidate explanation was a yes/no artifact: half the comparison arm has yes/no gold answers, guessable at 50% closed-book, so retrieval cannot improve an answer the model already has but can still improve its citations. The data does not support it.

| comparison subset | n | closed-book answer F1 | delta answer F1 | delta joint F1 | delta both-gold |
|---|---|---|---|---|---|
| yes/no gold | 17 | 0.824 | +0.059 | +0.141 | +0.412 |
| open-ended gold | 17 | 0.711 | +0.078 | +0.143 | +0.353 |

The two halves behave almost identically, and the difference-in-differences between them on answer F1 is +0.020 [-0.137, +0.176], p = 0.87. Open-ended comparison questions are nearly as recoverable closed-book (0.711) as yes/no ones (0.824), so guessability is not the discriminating variable.

Headroom explains it instead. A delta is bounded by the room above it:

| metric | type | closed-book | baseline | iterative | gold ceiling | headroom | captured | % of headroom |
|---|---|---|---|---|---|---|---|---|
| answer F1 | bridge | 0.502 | 0.464 | 0.747 | 0.837 | 0.374 | +0.284 | 76% |
| answer F1 | comparison | 0.767 | 0.793 | 0.861 | 0.910 | 0.118 | +0.069 | 58% |
| joint F1 | bridge | 0.000 | 0.301 | 0.529 | 0.680 | 0.378 | +0.228 | 60% |
| joint F1 | comparison | 0.000 | 0.609 | 0.751 | 0.817 | 0.208 | +0.142 | 68% |

On answer F1, comparison starts at 87% of its own ceiling against 55% for bridge, leaving 0.118 of room versus 0.374. On joint F1, comparison captures 68% of its headroom against bridge's 60%, so it does proportionally better. That is why the joint-F1 difference-in-differences is not distinguishable from zero.

The reason comparison answer-F1 headroom is compressed is memorization, though not the yes/no-specific version. Closed-book scores 0.767 on comparison against a baseline of 0.793, a difference of -0.025. Retrieval adds almost nothing to comparison answers because the model already has them. It adds a great deal to comparison citations (+0.382 both-gold recall), which cannot be produced from memory since sentence numbering exists only in the prompt.

The accurate statement of the finding is therefore narrower than "the gain is isolated to bridge questions":

> Decomposition improves retrieval on both question types. On bridge questions that converts into a large, significant answer-quality gain. On comparison questions it mostly cannot, because the answers were already available without retrieval, so the gain appears in citations instead. The bridge/comparison concentration is real and significant on answer F1, and is partly an artifact of how little room comparison answers had left.

### Comparison subset excluding short-context examples

Four HotpotQA dev examples ship with an incomplete distractor set (2 to 5 paragraphs instead of 10), making retrieval trivially easy. One falls inside the first 200. Excluding it changes little, but it is reported for completeness.

| method | comparison F1 (all, n=34) | comparison F1 (full context only, n=33) |
|---|---|---|
| Baseline | 0.793 | 0.786 |
| Iterative | 0.861 | 0.857 |
| Gold | 0.910 | 0.908 |

## The context-budget control

Iterative accumulates up to 6 paragraphs across 3 hops while the baseline sees 2, so a gain could come from context volume alone. `top6` gives a single-shot retriever the same budget. Since this control carries most of the causal claim, it is tested to the same standard as the main contrast.

Iterative minus top-6, paired bootstrap, 10,000 resamples:

| metric | all (n=200) | bridge (n=166) | comparison (n=34) |
|---|---|---|---|
| answer F1 | +0.092 [+0.035, +0.151] | +0.105 [+0.038, +0.173] | +0.029 [-0.059, +0.118] |
| joint F1 | +0.072 [+0.018, +0.128] | +0.077 [+0.018, +0.137] | +0.051 [-0.063, +0.176] |
| both-gold recall | +0.045 [-0.035, +0.125] | +0.072 [-0.012, +0.163] | -0.088 [-0.206, +0.029] |
| unique paragraphs | -2.570 [-2.760, -2.370] | -2.482 [-2.699, -2.277] | -3.000 [-3.412, -2.529] |

Sign test on answer F1: 36 improved, 20 regressed, 144 tied, p = 0.044 overall; 34/19 on bridge, p = 0.053.

What the control establishes: iterative scores higher on answer F1 (+0.092, CI excludes zero, p = 0.002) while consuming 2.57 fewer paragraphs per question (CI [-2.76, -2.37], p < 0.0001). Both halves of "wins at a smaller context budget" are measured quantities with intervals. Top-6 is itself a large gain over top-2 (0.520 to 0.675), so context volume does help, which is why the control was needed.

What it does not establish:

- Iterative's retrieval advantage over top-6 is not significant: +0.045 both-gold recall with a CI of [-0.035, +0.125], going negative on comparison (-0.088). The two arms surface the gold paragraphs at statistically indistinguishable rates. The supported mechanism is therefore not that decomposition retrieves better than taking more paragraphs, but that it reaches comparable recall inside a smaller, less diluted context: 3.41 paragraphs instead of 5.98, with roughly 4 fewer distractors. This is consistent with the finding in [Training data contamination](#training-data-contamination) that irrelevant context costs accuracy.
- The evidence is weaker than for the main baseline contrast. The answer-F1 sign test is marginal (p = 0.044 overall, p = 0.053 on bridge, not significant at 0.05), against p < 0.0001 for baseline to iterative.
- The iterative advantage over top-6 does not concentrate on bridge: difference-in-differences on answer F1 is +0.076 [-0.045, +0.194], p = 0.22. The only difference-in-differences reaching significance here is both-gold recall (+0.161 [+0.011, +0.315], p = 0.038), driven by top-6 doing better than iterative on comparison recall.
- Nothing in the comparison arm is significant in this contrast (n=34, with only 3 discordant pairs on answer F1).

The supported summary is that at a substantially smaller context budget, iterative matches top-6 on retrieval and beats it on answer quality.

### Hops used

| hops | n | answer F1 | joint F1 | both-gold recall |
|---|---|---|---|---|
| 1 | 86 | 0.771 | 0.557 | 60.5% |
| 2 | 87 | 0.840 | 0.646 | 90.8% |
| 3 | 27 | 0.520 | 0.343 | 48.1% |

Mean 1.71 hops. This is selection rather than causation: questions answerable at hop 1 are the easier ones, and questions that exhaust all 3 hops are the ones the loop kept failing to resolve. The dip at 3 hops reflects question difficulty, not harm from hopping.

### Regressions

Question by question against the baseline: 62 improved, 8 regressed, 130 unchanged, for a net of +54. Of the 8 regressions, none retrieved fewer gold paragraphs than the baseline, so every regression is on the synthesis side rather than the retrieval side.

## Statistical significance

`python significance.py --n 200` runs 10,000 bootstrap resamples with 95% percentile intervals at seed 20260815. Sign tests are exact two-sided binomial against p=0.5 over discordant pairs. Full output in [`results/significance_n200.md`](results/significance_n200.md).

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

Difference-in-differences, stratified within question type. Two separately significant deltas do not establish that one exceeds the other, so the gap is bootstrapped directly:

| metric | bridge delta | comparison delta | DiD [95% CI] | p |
|---|---|---|---|---|
| answer F1 | +0.284 | +0.069 | +0.215 [+0.105, +0.315] | 0.0010 |
| joint F1 | +0.228 | +0.142 | +0.086 [-0.015, +0.177] | 0.094 |
| both-gold recall | +0.476 | +0.382 | +0.094 [-0.089, +0.271] | 0.31 |

### What is and is not supported

Supported:

- Iterative beats the baseline overall on every metric: 62-8 on answer F1, 92-0 on both-gold recall, with all CIs excluding zero.
- The bridge gains are large and unambiguous on all three metrics.
- The concentration claim holds on answer F1: the bridge/comparison gap is +0.215 [+0.105, +0.315], p = 0.001.

Not supported:

- Answer F1 on comparison questions is a null result: +0.069 with a CI of [+0.000, +0.157] touching zero, and a sign test of 3-0 with 31 ties giving p = 0.25. Three discordant pairs cannot support a claim, so the correct reading is no detectable answer-F1 effect on comparison questions. That matches the original hypothesis, but the study is not powered to distinguish a small effect from zero at n=34.
- The concentration claim does not replicate on joint F1 (DiD p = 0.094) or on retrieval recall (p = 0.31). Decomposition improves retrieval on both question types roughly equally, with comparison recall rising from 50.0% to 88.2% (p = 0.0002). What differs is whether that retrieval converts into answer quality. Any "comparison barely moved" phrasing refers to answer F1 alone and is wrong if applied to recall.
- The top-6 control is real but thinner than the main result. Iterative beats it on answer F1 (+0.092 [+0.035, +0.151]) at a significantly smaller context budget (-2.57 paragraphs), but the sign test is marginal (p = 0.044) and the recall advantage is not significant (+0.045 [-0.035, +0.125]).

The n=34 comparison subset is the binding constraint on all of these. The bridge side is comfortable at n=166.

## Metric definitions

Ported to match the official `hotpot_evaluate_v1.py`.

- Answer normalization (SQuAD-style): lowercase, strip punctuation, remove the articles `a`, `an`, `the`, collapse whitespace.
- Answer EM: normalized strings match exactly.
- Answer F1: token-level multiset overlap giving precision, recall and F1.
- Yes/no handling: if either the prediction or the gold normalizes to `yes`, `no` or `noanswer` and they do not match exactly, F1 is set to 0 rather than computed by token overlap.
- Supporting-fact EM/F1: predicted and gold `(title, sent_id)` pairs treated as sets, with EM as exact set equality.
- Joint: `joint_precision = answer_precision * sp_precision`, `joint_recall = answer_recall * sp_recall`, `joint_F1` the harmonic mean of those, `joint_EM = answer_EM * sp_EM`.

### Metric validation

`python verify_metrics.py` runs before any experiment. All checks pass:

1. Gold answers and gold supporting facts fed back as predictions produce all 12 metrics at exactly 1.0 on 200/200 examples.
2. Empty predictions produce all 12 metrics at exactly 0.0 on 200/200.
3. Yes/no handling, scored twice: once with the official scorer and once with a plain token-overlap F1, to confirm the special case has an effect.

| prediction | gold | plain token F1 | official F1 |
|---|---|---|---|
| `yes` | `no` | 0.000 | 0.000 |
| `yes, they are` | `yes` | 0.500 | 0.000 |
| `no, they are not` | `no` | 0.400 | 0.000 |

Predicting `yes` against gold `no` scores 0 either way, since the token sets are disjoint, so that case alone proves nothing. The verbose forms are what leak partial credit, and they matter here: 17 of 200 questions have yes/no gold answers, all of them comparison-type, which is half the comparison subset.

The suite also covers supporting-fact set arithmetic (partial, superset, disjoint, ordering, duplicates), joint composition, and normalization edge cases.

## Error analysis

31 of 200 iterative runs scored zero answer F1: 28 bridge and 3 comparison. Reading them, sorted so successful-retrieval cases come first:

1. Error compounding, where hop 1 resolved the wrong entity (5 of 15 read). This is the dominant decomposition-specific failure:

```
Q: Born on 6 March 1937, this man was also a citizen of the United Kingdom.
   sub-q 1: "Who was born on 6 March 1937?"   -> retrieved Paul Mefano (wrong person)
   sub-q 2: "What is the nationality of Paul Mefano?"
   gold: Alistair Grant   predicted: Robin Bailie
```

Hop 1 picks a plausible wrong entity, hop 2 answers a question about that wrong entity, and the error is unrecoverable because nothing in the loop revisits hop 1. The same shape appears elsewhere: "1921" for a film actually called "1920", the 2013 Sugar Bowl for a January 2012 game, and Peter Levin instead of Chris Hardwick as Nerdist's CEO.

2. Synthesis failure, where retrieval succeeded but the wrong span was returned (5 of 15). The Corliss Archer trace above is one: it resolved Shirley Temple and retrieved her page, then answered "United States ambassador" instead of "Chief of Protocol", with both facts present in that paragraph. Another returned "U.S. Representative" instead of "United States Senator" for Chris Van Hollen.

Of the 9 failures where both gold paragraphs were retrieved, 8 also failed in the gold-context condition. Those are prompt and answer-granularity limits rather than retrieval or decomposition limits, and no retrieval improvement would fix them.

3. Sub-questions the corpus cannot answer (2 of 15). The model falls back to guess-and-check enumeration rather than a retrieval-shaped query. For "which gospel singer born in July did David Huntsinger work with", it asked for the birth month of Sandi Patti, then of Steve Green, probing candidates one at a time, which 3 hops over 10 paragraphs cannot support.

4. Annotation and scorer artifacts (3 of 15), which are not model failures. Gold `"Sean Yseult."` for "who did the Star and Dagger bass player marry?" names the bass player rather than the spouse. A prediction of `"A41/A5117"` against gold `"The A41"` scores 0 because punctuation stripping collapses it to the single token `a41a5117`.

The dominant real failure is error compounding, which follows from the architecture: a strictly sequential loop with no backtracking, where hop 1's entity resolution is permanent. The natural fix is not more hops but the ability to revisit, either by verifying the intermediate entity against the original question before spending a hop on it, or by keeping two candidate resolutions alive. This is also why the 3-hop bucket scores worst: those are the questions where the loop kept re-querying from a bad premise.

## Training data contamination

The closed-book condition, with no context at all, scores 0.547 answer F1, above the retrieval baseline's 0.520. HotpotQA is a public 2018 dataset and the model has memorized parts of it: with no context it produced `3,677` for the Lewiston Maineiacs' arena capacity, `David Weissman` for an obscure screenwriter, and `YG Entertainment` for a K-pop debut album.

Splitting the baseline by whether retrieval worked explains the inversion:

| baseline retrieval outcome | n | baseline F1 | closed-book F1 | delta |
|---|---|---|---|---|
| found both gold | 52 | 0.864 | 0.662 | +0.202 |
| missed at least one | 148 | 0.399 | 0.507 | -0.108 |

Successful retrieval is worth +0.20. Failed retrieval costs -0.11, because wrong context overrides correct parametric memory. The baseline fails on 74% of questions, so the average inverts. Bad retrieval is worse than no retrieval, which is the strongest argument for fixing retrieval and the reason the iterative arm's recall gain matters more than its F1 gain.

Reading the tables in light of this:

- Answer EM and F1 are inflated equally across all conditions. Relative comparisons hold; absolute values would not transfer to unseen data.
- Supporting-fact and joint metrics are unaffected. The model cannot cite `(title, sent_id)` pairs from memory, because sentence numbering exists only in the constructed prompt. Joint F1 is therefore the more reliable metric, and it tells the same story (0.354 to 0.567).
- `nocontext` is best read as a memorization probe rather than a floor.

## Engineering notes

Parse failures: 0 across all 1,000 question-runs. These are reported separately from accuracy throughout, since a 5% parse-failure rate and a 5% accuracy drop are indistinguishable once aggregated. Native structured output (`response_schema`) with a repair-retry fallback meant the fallback was never needed. Invalid citations, where a `(title, sent_id)` names a sentence absent from the shown context, occurred on 2/200 baseline, 1/200 iterative and 2/200 gold; they are scored as false positives, matching the official scorer.

The run fits a free tier of 15 RPM, 250K TPM and 500 RPD. Three mechanisms brought 200 questions across 5 conditions down to 241 requests:

- Batching. RPD counts requests rather than questions, so several questions share one request against an array schema tagged with `question_id`. Batch size is 5 for the single-call conditions and 2 to 3 for iterative hops, kept smaller there because sub-question generation is the mechanism under test and neighbouring questions in the context window are a confound. Every sent ID is checked on return, and missing ones are retried in shrinking batches down to singletons.
- Per-question caching. The cache key covers one question's own prompt block (provider, model, prompt version, hop, question ID) rather than the batch it travelled in, so re-running with a different batch size is free and a 20-question trial costs nothing when the run scales to 200. Batch planning is prefix-stable, which is what makes this hold.
- Quota handling. Per-minute 429s back off and retry; per-day 429s raise cleanly, report progress and exit, since that quota does not reset for hours. Runs resume where they stopped.

Observed over the full run: 241 requests, 0 parse failures, 0 rate-limit 429s, 0 API errors, 0 missing-ID retries.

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

`run.py` also accepts `--method baseline|iterative|nocontext|top6|gold`, `--estimate-only` to price a run against the daily quota before spending it, and `--inspect` for per-question detail. Raw per-question JSON is committed to `results/`, so `analyze.py` and `significance.py` rerun the full analysis without any API calls.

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

- Training data contamination, quantified above, is the largest caveat.
- The comparison arm is underpowered at n=34. The answer-F1 delta on comparison questions (+0.069) has a CI touching zero and only 3 discordant pairs, so it is reported as a null rather than a small positive effect. The joint-F1 and recall difference-in-differences are likewise indistinguishable from zero. Scaling to the full 7,405-question split, which holds roughly 1,250 comparison questions, would settle these; at 500 requests per day that is a multi-day run.
- The concentration finding is metric-dependent: significant on answer F1 (DiD p = 0.001), not on joint F1 (p = 0.094) or retrieval recall (p = 0.31). Since joint F1 is the more reliable metric, the accurate summary is that decomposition improves retrieval on both question types and that the conversion of retrieval into answer quality is what concentrates on bridge.
- The equal-budget control rests on a marginal sign test (p = 0.044 on answer F1) and cannot show that iterative retrieves better than top-6 (+0.045 recall, CI straddling zero). It supports comparable recall in a smaller context with better answers, not better retrieval.
- A 3-hop sequential loop cannot backtrack, which is the direct cause of the dominant failure mode.
- `level` is not analyzable. Every question in the distractor validation split is `level = hard`, across all 200 sampled and all 7,405 in the split, since easy and medium exist only in train.
- Batching is a mild confound. Questions are answered several per request. Prompts instruct strict independence and cache keys are per-question, but a solo-call run could differ slightly. Batch sizes were kept smallest on the treatment arm for this reason.
- n=200, single seed, temperature 0. Bootstrap CIs quantify question-sampling variance only, not run-to-run generation variance, since each condition was run once.
- Paragraph embeddings exclude titles. Including them would likely raise baseline recall and shrink the headroom decomposition exploits.

## Summary

- Built an iterative query-decomposition retriever that resolves intermediate entities across hops, evaluated on 200 HotpotQA distractor-setting questions with the official EM/F1/joint metrics.
- Improved answer F1 from 0.520 to 0.767 (95% CI [+0.190, +0.308]) and joint F1 from 0.354 to 0.567 over a single-shot dense retrieval baseline, raising gold-paragraph retrieval recall from 26% to 72%.
- Concentrated the answer-F1 gain on bridge-type questions (+0.284), confirmed by a stratified bootstrap difference-in-differences of +0.215 [+0.105, +0.315], p = 0.001, consistent with bridge questions requiring sequential entity resolution.
- Established a gold-context upper bound of 0.850 F1, separating retrieval failures from answer-synthesis failures. An equal-budget top-6 control isolated decomposition from context volume: +0.092 [+0.035, +0.151] answer F1 while using 2.57 fewer paragraphs per question [-2.76, -2.37].
- Identified training data contamination through a closed-book control scoring 0.547 F1 with no context, showed supporting-fact and joint metrics are unaffected by it, and traced the compressed comparison-arm effect to headroom, with the comparison baseline already at 87% of its ceiling.
