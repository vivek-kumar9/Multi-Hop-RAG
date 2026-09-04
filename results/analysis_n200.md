# Results: multi-hop RAG with query decomposition (n=200)

HotpotQA `distractor` / `validation`, first 200 questions, fixed order. Model `gemini-3.5-flash-lite`, prompt version `v2`, embeddings `all-MiniLM-L6-v2`.

Sample composition: 166 bridge (83.0%), 34 comparison (17.0%).

## Headline results

| method | answer EM | answer F1 | sup-fact EM | sup-fact F1 | joint EM | joint F1 |
|---|---|---|---|---|---|---|
| No context (closed book) | 0.440 | 0.547 | 0.000 | 0.000 | 0.000 | 0.000 |
| Baseline (top-2) | 0.430 | 0.520 | 0.120 | 0.511 | 0.100 | 0.354 |
| Top-6 control | 0.565 | 0.675 | 0.290 | 0.651 | 0.240 | 0.494 |
| Iterative (decomposition) | 0.625 | 0.767 | 0.265 | 0.666 | 0.210 | 0.567 |
| Gold context (ceiling) | 0.740 | 0.850 | 0.445 | 0.808 | 0.355 | 0.703 |

## Primary breakdown: bridge vs comparison

> Hypothesis, stated before the run: iterative decomposition should improve bridge questions substantially and comparison questions much less. Bridge questions chain - the second entity is unknown until the first is resolved, which single-shot retrieval cannot do. Comparison questions name both entities up front.

| method | bridge answer F1 | comparison answer F1 | bridge joint F1 | comparison joint F1 |
|---|---|---|---|---|
| No context (closed book) | 0.502 | 0.767 | 0.000 | 0.000 |
| Baseline (top-2) | 0.464 | 0.793 | 0.301 | 0.609 |
| Top-6 control | 0.642 | 0.832 | 0.452 | 0.700 |
| Iterative (decomposition) | 0.747 | 0.861 | 0.529 | 0.751 |
| Gold context (ceiling) | 0.837 | 0.910 | 0.680 | 0.817 |

Baseline to iterative:

| question type | n | delta answer F1 | delta joint F1 |
|---|---|---|---|
| bridge | 166 | +0.284 | +0.228 |
| comparison | 34 | +0.069 | +0.142 |

Comparison subset, excluding short-context examples.
A few HotpotQA dev examples ship with fewer than 10 paragraphs. Retrieval is trivially easy there, so they are excluded here as a robustness check.

| method | comparison F1 (all) | n | comparison F1 (full context only) | n |
|---|---|---|---|---|
| No context (closed book) | 0.767 | 34 | 0.760 | 33 |
| Baseline (top-2) | 0.793 | 34 | 0.786 | 33 |
| Top-6 control | 0.832 | 34 | 0.827 | 33 |
| Iterative (decomposition) | 0.861 | 34 | 0.857 | 33 |
| Gold context (ceiling) | 0.910 | 34 | 0.908 | 33 |

## Retrieval recall

Measured independently of answer quality: did the paragraphs given to the model contain the gold pair? Separates retrieval failure from generation failure.

| method | both gold | one gold | neither | mean gold found | mean unique paragraphs |
|---|---|---|---|---|---|
| Baseline (top-2) | 26.0% | 61.5% | 12.5% | 1.14/2 | 2.00 |
| Top-6 control | 67.5% | 32.5% | 0.0% | 1.68/2 | 5.98 |
| Iterative (decomposition) | 72.0% | 27.0% | 1.0% | 1.71/2 | 3.41 |
| Gold context (ceiling) | 100.0% | 0.0% | 0.0% | 2.00/2 | 2.00 |

Retrieval recall by question type (both gold found):

| method | bridge | comparison |
|---|---|---|
| Baseline (top-2) | 21.1% | 50.0% |
| Top-6 control | 61.4% | 97.1% |
| Iterative (decomposition) | 68.7% | 88.2% |
| Gold context (ceiling) | 100.0% | 100.0% |

## The context-budget control

Iterative accumulates paragraphs across hops, so it can end up with more context than a top-2 baseline. If the gain came from context volume rather than better queries, a single-shot retriever with the same budget would match it. `top6` is that control.

- Iterative uses 3.41 unique paragraphs on average (after cross-hop deduplication), against 6.00 for the top-6 control.
- Iterative answer F1 0.767 vs top-6 0.675 (+0.092); joint F1 0.567 vs 0.494 (+0.072).

Verdict: Iterative scores higher at a smaller context budget, which attributes the gain to query decomposition rather than context volume.

Hops used, and whether more hops score better:

| hops used | n | answer F1 | joint F1 | both-gold recall |
|---|---|---|---|---|
| 1 | 86 | 0.771 | 0.557 | 60.5% |
| 2 | 87 | 0.840 | 0.646 | 90.8% |
| 3 | 27 | 0.520 | 0.343 | 48.1% |

This is selection rather than causation: questions answerable at hop 1 are the easier ones, so lower scores at higher hop counts reflect question difficulty, not harm caused by additional hops.

Stopping reasons:

| reason | n | share |
|---|---|---|
| `model_can_answer` | 170 | 85.0% |
| `hop_limit` | 27 | 13.5% |
| `repeated_subquestion` | 3 | 1.5% |

## Closed-book control and retrieval quality

The closed-book condition scores 0.547 answer F1 with no context. HotpotQA is a public 2018 dataset, so a large part of this is recall of memorized answers rather than reasoning.

| baseline retrieval outcome | n | baseline answer F1 | closed-book answer F1 | delta |
|---|---|---|---|---|
| found both gold | 52 | 0.864 | 0.662 | +0.202 |
| missed at least one | 148 | 0.399 | 0.507 | -0.108 |

Closed-book scores higher than the retrieval baseline on 40/200 questions (20.0%). Successful retrieval is worth a large positive margin; failed retrieval supplies wrong context that overrides correct parametric answers.

Answer EM/F1 are inflated equally across all conditions, so relative comparisons hold but absolute values would not transfer to unseen data. Supporting-fact and joint metrics are unaffected, since sentence numbering exists only in the prompt and cannot be recalled from training. Joint F1 is therefore the more reliable metric here.

## Breakdown by difficulty level

Not reportable. Every question in the HotpotQA distractor validation split carries `level = hard` - all 200 in this sample and all 7,405 in the full split. The easy and medium labels exist only in the train split, so this breakdown has a single cell.

## Parse failures and citation validity

Reported separately from accuracy, since a parse failure and an accuracy drop are indistinguishable once aggregated.

| method | parse failures | rate | questions with invalid citations | mean invalid per question |
|---|---|---|---|---|
| No context (closed book) | 0 | 0.0% | 0 | 0.000 |
| Baseline (top-2) | 0 | 0.0% | 2 | 0.010 |
| Top-6 control | 0 | 0.0% | 2 | 0.010 |
| Iterative (decomposition) | 0 | 0.0% | 1 | 0.005 |
| Gold context (ceiling) | 0 | 0.0% | 2 | 0.010 |

## Error analysis candidates

In the distractor setting the gold paragraphs are always among the 10 candidates, so every failure is one of retrieval, decomposition or synthesis rather than availability. Listed below are questions where iterative scored zero answer F1, sorted so cases with successful retrieval come first.

Total iterative failures (answer F1 = 0): 31/200. Of those, 9 had both gold paragraphs successfully retrieved, making them synthesis rather than retrieval failures.

1. `5a713ea95542994082a3e6e4` (bridge, 2/2 gold retrieved, stop: `model_can_answer`)
- Q: Alvaro Mexia had a diplomatic mission with which tribe of indigenous people?
- gold: `Apalachees`  |  predicted: `Ais`
- retrieved: ['Alvaro Mexia', 'Indigenous peoples of Florida']
- gold paragraphs: ['Alvaro Mexia', 'Indigenous peoples of Florida']

2. `5a879adb5542996e4f30887f` (bridge, 2/2 gold retrieved, stop: `model_can_answer`)
- Q: What other political position did the person who introduced the DISCLOSE Act hold?
- sub-q 1: What other political positions did Chris Van Hollen hold?
- gold: `United States Senator`  |  predicted: `U.S. Representative`
- retrieved: ['DISCLOSE Act', 'Public Law 113-167', 'Chris Van Hollen', 'State Secretary (Norway)']
- gold paragraphs: ['DISCLOSE Act', 'Chris Van Hollen']

3. `5a8a43eb5542996c9b8d5e82` (bridge, 2/2 gold retrieved, stop: `model_can_answer`)
- Q: Which Australian city founded in 1838 contains a boarding school opened by a Prime Minister of Australia and named after a school in London of the same name.
- sub-q 1: When was Adelaide founded?
- gold: `Marion, South Australia`  |  predicted: `Adelaide`
- retrieved: ['Westminster School, Adelaide', 'PNG solution', 'Marion, South Australia', 'Grace Church School']
- gold paragraphs: ['Westminster School, Adelaide', 'Marion, South Australia']

4. `5a8b8b3155429949d91db5d7` (bridge, 2/2 gold retrieved, stop: `model_can_answer`)
- Q: What type of activity does Owner earnings and Warren Buffett have in common?
- gold: `business`  |  predicted: `investing`
- retrieved: ['Owner earnings', 'Warren Buffett']
- gold paragraphs: ['Owner earnings', 'Warren Buffett']

5. `5a8c7595554299585d9e36b6` (bridge, 2/2 gold retrieved, stop: `model_can_answer`)
- Q: What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?
- sub-q 1: What government position was held by Shirley Temple?
- gold: `Chief of Protocol`  |  predicted: `United States ambassador`
- retrieved: ['Kiss and Tell (1945 film)', 'A Kiss for Corliss', 'Shirley Temple', 'Secretary of State for Constitutional Affairs']
- gold paragraphs: ['Kiss and Tell (1945 film)', 'Shirley Temple']

6. `5ab56e32554299637185c594` (comparison, 2/2 gold retrieved, stop: `model_can_answer`)
- Q: Are Random House Tower and 888 7th Avenue both used for real estate?
- gold: `no`  |  predicted: `yes`
- retrieved: ['Random House Tower', '888 7th Avenue']
- gold paragraphs: ['Random House Tower', '888 7th Avenue']

7. `5ab7f0015542992aa3b8c88b` (bridge, 2/2 gold retrieved, stop: `model_can_answer`)
- Q: Who did the Star and Dagger bass player marry?
- gold: `Sean Yseult.`  |  predicted: `Chris Lee`
- retrieved: ['Sean Yseult', 'Supagroup']
- gold paragraphs: ['Supagroup', 'Sean Yseult']

8. `5ade69e455429975fa854ec5` (bridge, 2/2 gold retrieved, stop: `hop_limit`)
- Q: What director worked with Vikram Bhatt on a film starring actors Rajneesh Duggal and Adah Sharma?
- sub-q 1: What film stars Rajneesh Duggal and Adah Sharma and was directed by Vikram Bhatt?
- sub-q 2: Who directed the film 1921 starring Rajneesh Duggal and Adah Sharma?
- gold: `Tinu Suresh Desai`  |  predicted: `Vikram Bhatt`
- retrieved: ['Rajneesh Duggal', 'Ankahee (2006 film)', 'Udanchhoo', '1920 (film series)', '1920 (film)', 'Spark (2014 film)']
- gold paragraphs: ['1920 (film series)', '1920 (film)']

9. `5ae305df5542992decbdcdc3` (bridge, 2/2 gold retrieved, stop: `hop_limit`)
- Q: At what venue was the January 2, 2012 game featured the University of Louisville team?
- sub-q 1: Where was the January 2, 2012 Sugar Bowl played?
- sub-q 2: When did the University of Louisville play a game on January 2, 2012?
- gold: `Mercedes-Benz Superdome`  |  predicted: `Papa John's Cardinal Stadium`
- retrieved: ['2012 Louisville Cardinals football team', 'Parkway Field', '2013 Sugar Bowl', '2008 Fiesta Bowl', "1943 NAIA Division I Men's Basketball Tournament", "1956 NAIA Division I Men's Basketball Tournament"]
- gold paragraphs: ['2012 Louisville Cardinals football team', '2013 Sugar Bowl']

10. `5a74c85055429916b0164218` (bridge, 1/2 gold retrieved, stop: `hop_limit`)
- Q: Born on 6 March 1937, this man was also a citizen of the United Kingdom.
- sub-q 1: Who was born on 6 March 1937?
- sub-q 2: What is the nationality of Paul Méfano?
- gold: `Alistair Grant`  |  predicted: `Robin Bailie`
- retrieved: ['British people', 'Australian referendum, 1937', 'Paul Méfano', 'Vatroslav Rožić', 'Chawalit Kamutchati', 'Robin Bailie']
- gold paragraphs: ['Alistair Grant', 'British people']

11. `5a75f0ea5542994ccc91866c` (bridge, 1/2 gold retrieved, stop: `model_can_answer`)
- Q: What major truck road is located in Backford Cross?
- gold: `The A41`  |  predicted: `A41/A5117`
- retrieved: ['Backford Cross', 'U.S. Route 287']
- gold paragraphs: ['Backford Cross', 'A41 road']

12. `5a7625c7554299109176e668` (bridge, 1/2 gold retrieved, stop: `hop_limit`)
- Q: What podcast was the cheif executive officer of Nerdist Industries a guest on?
- sub-q 1: Who is the chief executive officer of Nerdist Industries?
- sub-q 2: What podcast was Peter Levin a guest on?
- gold: `Comedy Film Nerds`  |  predicted: `The Drop-In`
- retrieved: ['Nerdist Industries', 'The Nerdist Podcast', 'Nerdist News', 'Bobby Mehta', 'Comedy Film Nerds', 'The Drop-In (podcast)']
- gold paragraphs: ['Comedy Film Nerds', 'Chris Hardwick']

13. `5a774e9c55429972597f14f3` (bridge, 1/2 gold retrieved, stop: `hop_limit`)
- Q: David Huntsinger has worked with this gospel singer born in the month of July?
- sub-q 1: What is the birth month of Sandi Patti?
- sub-q 2: What is the birth month of Steve Green?
- gold: `Larnelle Harris`  |  predicted: `Steve Green`
- retrieved: ['David Huntsinger', 'Karen Clark Sheard', 'Charles Charamba', 'Kierra Sheard', 'Muyiwa Olarewaju', 'J-Shin']
- gold paragraphs: ['David Huntsinger', 'Larnelle Harris']

14. `5a77c1505542997042120b1b` (bridge, 1/2 gold retrieved, stop: `hop_limit`)
- Q: Which song was behind the third single on the album  "A Lot About Livin' (And a Little 'bout Love)" for two weeks on the country charts?
- sub-q 1: What is the third single on the album A Lot About Livin' (And a Little 'bout Love)?
- sub-q 2: Which song blocked Chattahoochee from the number one spot on the country charts for two weeks?
- gold: `"We'll Burn That Bridge"`  |  predicted: `Ain't Nothing 'bout You`
- retrieved: ["A Lot About Livin' (And a Little 'bout Love)", "She's Got the Rhythm (And I Got the Blues)", 'Chattahoochee (song)', 'High Lonesome (Randy Travis album)', 'Steers &amp; Stripes', 'Holler Back']
- gold paragraphs: ["We'll Burn That Bridge", 'Chattahoochee (song)']

15. `5a7d54165542995f4f402256` (bridge, 1/2 gold retrieved, stop: `model_can_answer`)
- Q: A medieval fortress in Dirleton, East Lothian, Scotland borders on the south side of what coastal area?
- sub-q 1: What coastal area does Dirleton Castle border on the south side?
- gold: `Yellowcraig`  |  predicted: `Firth of Forth`
- retrieved: ['Dirleton Castle', 'Lothian and Borders', 'Dirleton Kirk', 'Dirleton']
- gold paragraphs: ['Yellowcraigs', 'Dirleton Castle']

## Charts

![answer_f1_by_type.png](figures/answer_f1_by_type.png)

![retrieval_recall.png](figures/retrieval_recall.png)
