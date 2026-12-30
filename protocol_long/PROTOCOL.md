# Protocol: longer experiments, and confirmations that cost more than votes

Written before `long_runs.py final` and `unequal_costs.py final` were run. The programs, this text and the four input files are hashed in `FREEZE.json`. Each of the three analyses (length, stop, prices) is run once.

## Why
The earlier analyses of learned designs had at most 24 slots, and every slot bought a vote or a test at the same price. Two questions remained open.
1. With known laws feedback can be worth more and more trials as an experiment grows, although only at exact ties. With unknown laws a long experiment could also find out which instrument suits a pair. Is learned feedback worth more in experiments of up to 64 slots?
2. If a test costs as much as c votes, a budget can be split freely between votes and tests. Is feedback about the split worth more than the price of one more test?

## Data
Learning pairs and test pairs are those of `protocol_stopping`. Nothing is collected or read anew.
* **New models**: designs learned on GSM8K from the first twelve language models (`config_ties.json`), applied to the 20 new models on SVAMP and MMLU (`confirm.json`), for each of the two judges, who are asked in both orders. The same with judges asked once is reported without predictions.
* **Later translations**: designs learned on the campaign of 2020 (`human_counts_ties.json`, both language pairs), applied to the seven evaluations of 2022 to 2024 (`ratings_final.json`).

Laws, truth, margins, weights and bootstrap intervals (10,000 draws of the test systems, percentile intervals) are those of `protocol_confirm` and `protocol_ratings`. All computations are exact.

## Designs
Every design is chosen on the learning pairs and applied unchanged to the test pairs. "Best common design" means that it is chosen on the test pairs themselves. This is a limit for every way of learning one design for all pairs.

**Length** (`long_runs.py`, 12 settings for the new models and 6 for the translations: judges times m in {1, 3, 5, 9, 15, 25}). A slot buys a vote or a test. *adaptive N*: after every report the better of the two, N slots in all, N in {4, 8, 16, 32, 64}. *fixed n*: the best number of tests among n slots, all at once. *look N k*: one decision after the first k slots. The **worth of feedback** is the number n of slots with which the fixed design first has the error of *adaptive N* on the same test pairs, minus N.

**Stop** (`long_runs.py`, the same settings). At most 64 slots, and the comparison can stop after every slot. *even*: the kinds of the slots are fixed in one of 16 evenly spread orders. *choice*: every slot is chosen. Both minimise error + c (mean number of slots) on the learning pairs for twelve values of c. Compared are the mean numbers of slots at the error of 17 and of 33 slots at once.

**Prices** (`unequal_costs.py`, 10 settings for the new models and 5 for the translations: judges times c). A vote (m = 1) costs 1 and a test costs c in {3, 5, 9, 15, 25}. A design may buy any sequence whose prices add up to its budget. Budgets are those of 4 and 8 tests. *adaptive*: after every report the better purchase. *fixed*: the best split, all at once. *Known laws*: every pair has its own designs, budgets of 4, 8 and 16 tests; pairs whose votes mislead are left out here.

## What was known
1. The same programs were run on the first data. Worth of learned feedback in slots, with 95% intervals (`v9_long_length`, version 1):

   | first data | 4 | 8 | 16 | 32 | 64 |
   |---|---|---|---|---|---|
   | translations | 0.03 (0.03 to 0.05) | -0.02 (-0.06 to 0.00) | -0.02 (-0.05 to 0.00) | -0.02 (-0.04 to -0.01) | -1.50 (-2.47 to -0.28) |
   | summaries | 0.00 (0.00 to 0.00) | 0.00 (0.00 to 0.00) | -0.03 (-0.10 to 0.00) | -0.34 (-0.80 to -0.02) | -2.21 (-6.12 to -0.05) |
   | judges asked once | -0.25 (-0.79 to 0.15) | 0.09 (-0.98 to 0.18) | 0.15 (-0.04 to 0.39) | -0.04 (-0.59 to 1.20) | -1.13 (-2.46 to 0.38) |
   | judges asked in both orders | -0.47 (-1.01 to 0.44) | -0.46 (-1.79 to 0.14) | 0.05 (-1.98 to 1.38) | -0.87 (-2.90 to 2.52) | -7.61 (-13.74 to 3.35) |
   | *best common design* | | | | | |
   | translations | 0.01 | 0.02 | 0.12 (0.03 to 0.19) | 0.20 (-0.18 to 0.69) | 0.37 (-0.58 to 1.85) |
   | summaries | 0.01 | 0.02 | 0.05 | 0.23 (-0.22 to 1.16) | 0.93 (-0.53 to 4.94) |
   | judges asked once | 0.01 | 0.16 | 0.36 (-0.04 to 1.10) | 0.57 (-0.26 to 1.39) | 0.97 (-0.63 to 3.55) |
   | judges asked in both orders | 0.15 | 0.27 | 0.57 (-0.76 to 1.60) | 1.07 (-0.18 to 2.74) | 2.08 (0.07 to 6.83) |

   Prediction L2 below would have failed for the judges asked in both orders of the first data (1.60 of 16 and 6.83 of 64 slots). The new test sets are about three times (new models) and ten times (translations) as large.
2. Stopping (`v9_long_stop`, version 1). Mean number of slots of *even* at the error of 17 and 33 slots at once, and slots saved by choosing: translations 9.49 (8.31 to 10.79), saved 0.00; 16.80 (13.77 to 20.76), saved -0.01 (-0.07 to 0.04). Summaries 8.42 (7.56 to 9.32), -0.07 (-0.16 to -0.01); 14.17 (12.10 to 16.32), -0.26 (-0.56 to -0.09). Judges asked once 8.55 (7.03 to 10.11), 0.48 (-0.09 to 1.09); 13.70 (10.87 to 17.52), 0.25 (-0.41 to 0.97). Judges asked in both orders 8.25 (6.64 to 9.99), 1.03 (0.21 to 1.63); 13.59 (10.43 to 17.88), 0.69 (-16.12 to 1.83). The part of this run with the best common designs had not finished when this text was frozen. No prediction concerns it.
3. Prices (`v9_long_costs`, version 1), budgets of eight tests. Learned designs: the adaptive one erred more than the fixed split with one more test by 0.74 (0.56 to 0.92) points for translations, 0.94 (0.80 to 1.06) for summaries, 0.61 (0.37 to 0.89) for judges asked once and 2.41 (1.05 to 4.07) for judges asked in both orders. In the last case it even erred 1.90 (0.68 to 3.47) points more than the fixed split with the same budget. Best common designs: 0.72 (0.54 to 0.87), 0.90 (0.75 to 1.03), 0.47 (0.23 to 0.75) and 0.23 (0.03 to 0.48) points more than with one more test. Known laws: the price of one more test was enough to replace feedback in 100%, 98.9%, 100% and 100% of the cases in which feedback helps. On the held-out parameter grid the share was 99.7% with votes that always arrive and 99.3% with votes that are silent in one fifth of the cases.
4. Both test sets had already been used for other questions, among them designs with 4 to 24 slots at equal prices (predictions P1 to P3, S1 to S3, R1 to R5, F1 to F5, G1 to G3). This is a new question to known data, not a test on unseen data. No learned design with more than 24 slots and no design with different prices had been applied to them. For known laws and equal prices one additional trial had been found to be enough at every horizon in 1,649 of the 1,714 cases of all data sets in which feedback helps (`v9_every_horizon`).
5. Supplementary Proposition 8.5 shows for known laws that the additional budget stays bounded, however large the budget, unless the two instruments have exactly the same rate per unit of the budget. It gives no number.

## Predictions
Each prediction has to hold for the new models (both orders) **and** for the later translations; otherwise it counts as failed and is reported as such. "Interval" is the 95% interval.
* **L1.** At 16, 32 and 64 slots the interval of the worth of learned feedback ends below one tenth of the slots.
* **L2.** The same holds for the best common designs.
* **L3.** Free stopping in an evenly spread order saves more than a third of 17 and of 33 slots: the intervals of the mean numbers of slots end below 11.33 and 22.
* **L4.** Choosing as well saves less than a tenth: the intervals of the slots saved by choosing end below 1.7 and 3.3.
* **K1.** Known laws, budgets of eight tests, all five prices together: the price of one more test is enough to replace feedback in at least 95% of the cases in which it helps.
* **K2.** Learned designs, budgets of eight tests: the adaptive design errs more than the fixed split with one more test (interval above zero).
* **K3.** Learned designs, budgets of eight tests: feedback lowers the error by less than half a percentage point (the interval of the gain ends below 0.5).
* **K4.** K2 also holds for the best common designs.

## Reported whatever the outcome
All lengths, budgets, prices and settings, one look instead of full feedback, the better single instrument instead of a split, and the new models with judges asked once in random order.

## Limits
Votes and tests are drawn independently from recorded laws. The prices are assumed, not measured. The findings do not cover experiments with more than 64 slots, prices that depend on the outcome, or errors of a test beyond those recorded.
