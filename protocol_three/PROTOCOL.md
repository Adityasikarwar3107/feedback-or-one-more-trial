# Protocol: what is it worth to choose the next comparison if there are three policies?

Written after an exploration on the first data and before any triple of the later data was analysed. The programs, this text and the five input files are hashed in `FREEZE.json`. `three.py final` is run once.

## Why
With two policies feedback can only choose how to compare them. One more trial in a fixed schedule was nearly always worth as much (predictions P1, R1 and A1 of the earlier protocols), and learned schedules with nine trials erred less than learned adaptive designs with eight (P2, R2, A2). With more policies feedback can also choose which two to compare. Proposition 8.10 says that a fixed plan then needs in the long run at least K-1 times as many trials as the best adaptive design with K policies, and at least K/2 times as many as a knockout tournament. It assumes one accuracy for all pairs and says nothing about eight trials. The Article named the case of three policies as not studied.

## Setting
Three policies are in an unknown strict order, and all six orders are equally likely. A trial compares two of them with a vote or with a confirmation and ends with a win of the first, a win of the second or silence. The probabilities are the recorded ones of this pair. After eight trials one policy is named. The error is the probability that it is not the best of the three. It is calculated exactly, by recursion over the numbers of all outcomes.
* *Adaptive*: pair and instrument are chosen after every outcome.
* *Fixed*: the numbers of trials of every pair and instrument are fixed in advance.
* *One decision*: four trials are fixed in advance; the other four are chosen together when the first four outcomes are known.

## Data
Triples of policies whose three pairs all have a clear winner (margin as in the earlier protocols) and form an order. Votes with m items, m in {1, 3, 5, 9, 15, 25}, and confirmations are those of the earlier protocols, judges asked in both orders, ties silent.

| set | learning triples | test triples | file |
|---|---|---|---|
| Later translations (seven evaluations, 2022 to 2024) | 204 of the campaign of 2020 | 1,250 | ratings_final.json |
| 20 new models (SVAMP, MMLU), two judges | 182 of the first 12 models on GSM8K, for the same judge | 1,888 | confirm.json |
| Chat models of 2025, two judges | 31 of the chat models of 2023 and early 2024, for the same judge | 208 | arena.json |

These numbers were counted by `three.py count` before the freeze (`v9_three_final`, version 1). It printed nothing else.

* *Known laws*: at most 150 triples of every evaluation (or judge and benchmark), drawn at random with a fixed seed. The six values of m take turns. Triples in which a vote or a confirmation misleads are left out, as in the earlier protocols.
* *Learned designs*: chosen for the average of all learning triples with the same judge and the same m, and applied unchanged to all test triples. Errors are averaged over the triples and then over the settings (six values of m, times two judges).
* Intervals: 10,000 bootstrap draws of the policies. A triple has the product of the numbers of copies of its three policies as weight.

## What was known
All later data had been analysed before, for pairs of policies: their laws, the shares of misleading votes and the errors of designs for two policies are in the Supplement. No triple of them had been analysed. The exploration (`v9_three`, version 1) used the first data only:

| | translations 2020 | summaries | first 12 models |
|---|---|---|---|
| cases with known laws | 196 | 381 | 495 |
| at least two more fixed trials needed, eight trials | 98.5% | 97.1% | 99.6% |
| additional trials, median and mean | 3, 4.0 | 3, 4.1 | 6, 6.8 |
| gain at known laws, points | 2.90 (1.90 to 3.78) | 3.89 (2.91 to 4.73) | 3.50 (2.57 to 4.69) |
| learned: fixed (8) minus adaptive (8) | 3.26 (1.53 to 4.13) | 4.17 (3.52 to 4.75) | 2.84 (2.17 to 3.49) |
| learned: fixed (9) minus adaptive (8) | 2.02 (0.99 to 2.55) | 2.75 (2.21 to 3.31) | 2.30 (1.55 to 3.09) |
| learned: fixed (10) minus adaptive (8) | 1.02 (0.53 to 1.37) | 1.65 (1.10 to 2.24) | 1.77 (0.98 to 2.56) |
| worth of learned feedback in trials | 3.07 (2.87 to 3.28) | 3.61 (3.13 to 4.26) | 4.22 (2.06 to 4.78) |
| share of the learned gain kept by one decision | 0.75 (0.73 to 0.82) | 0.72 (0.69 to 0.74) | 0.81 (0.74 to 0.88) |

## Predictions, for each of the three later sets
* **U1.** Known laws, eight trials: in at least 95% of the cases a fixed schedule needs at least two more trials to be as good as the best adaptive design. With two policies one more was enough in at least 95%.
* **U2.** The learned adaptive design with eight trials errs less than the learned fixed schedule with nine (interval above zero). With two policies it was the other way round.
* **U3.** It also errs less than the learned fixed schedule with ten (interval above zero).
* **U4.** One decision after four of the eight trials keeps more than half of what the learned adaptive design gains over the learned fixed schedule with eight (interval above 0.5).

Failed predictions are reported as such.

## Reported whatever the outcome
The same numbers at known laws for four trials and, with the better single instrument, for four, eight and 16; what the choice of the instrument adds to the choice of the pair; the errors of learned fixed schedules with five to 14 trials and the worth of feedback in trials (at most six by this grid); every setting by itself.

## Limits
Triples share policies, and the later data are not new. Three policies are the smallest case beyond two. The laws are recorded shares of a finite number of judgements. Every triple has the same weight.
