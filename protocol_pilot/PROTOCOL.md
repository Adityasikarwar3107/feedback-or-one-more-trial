# Protocol: does one additional trial still replace feedback if the designs come from a small pilot?

Written while the data-collection run `v9_confirm_collect` was still going. Its output had not been opened, and `confirm.py final` had not been run. All programs and this text are hashed in `FREEZE.json` before either happens.
The analysis (`pilot.py final`) is run once, after `confirm.py final`.

## Why
In `protocol_lm` and `protocol_confirm` the designs are learned from all pairs of the twelve models of the first data. A new study has at best a small pilot. A learned adaptive design could then do badly for two reasons: because feedback is worth little, or because the design was learned from too little.
This analysis separates the two. It computes a limit that holds for every way of learning, and it compares fixed and adaptive designs that are learned from the same pilot with the same freedom.

## Designs
A slot buys a vote or a test. Fixed designs send nine slots at once, adaptive ones choose each of eight slots after all earlier outcomes. "Best" refers to the mean error over the learning pairs with equal weights.
* **count**: every report counts once, the system that is ahead is chosen, and a coin decides if none is. One number is learned, the best number of tests among the nine slots (among equally good ones the most even split).
* **adaptive_count**: its adaptive counterpart, the best adaptive choice of the instruments if every report counts once at the end.
* **table**: the best number of tests with the best decision for every outcome.
* **adaptive**: its adaptive counterpart, the best adaptive design with the best decision for every outcome.
* **best** and **best_adaptive**: the best schedule with its table and the best adaptive design for the test pairs themselves. No adaptive design that treats all pairs alike has a smaller mean error on these pairs than *best_adaptive*, however it was learned.
* For orientation only: **even** (four votes and five tests, every report counts once, no data used), **careful** (like *count*, but the most even split whose mean error on the learning pairs is at most two standard errors above that of the best one) and the better single instrument.

## Pilots
A pilot is a random set of M systems (3, 4, 6 or 12) and k items (10, 20, 50 or 100) for which both instruments have been recorded for all pairs of these systems. The better system of a pilot pair is the one that more tests of the pilot favour, and pairs with a balance of zero are left out. Half an item is added to
each of the three outcomes of a vote and of a test. For every size 200 pilots are drawn with fixed seeds. Pilots from the test benchmark are applied to all pairs of models that are not in the pilot. Pilots from GSM8K consist of models of the first data and are applied to all pairs of new models.
The test pairs, judges, numbers m of items per vote and exact errors are those of `protocol_confirm`. Errors are averaged over both judges and all six m. Intervals are 95% percentile intervals from 10,000 bootstrap draws of the test models.

## What was known
All of the following was computed on the first data (`v9_pilot_explore`, `v9_split_explore` versions 1 to 5; programs in the folders `first_look` to `sixth_look`). It is exploration and suggested the predictions.
1. *Limit.* Differences of mean errors at eight slots in points, with 95% intervals. Best common schedule minus best common adaptive design: 0.10 (-0.01 to 0.28) for judges asked in both orders, 0.08 (-0.07 to 0.26) for judges asked once, 0.02 (-0.04 to 0.09) for translations and 0.02 (-0.01 to 0.06) for summaries.
   Best common adaptive design with eight slots minus best common schedule with nine: 0.38 (0.22 to 0.56), 0.57 (0.32 to 0.82), 0.81 (0.54 to 0.97) and 0.91 (0.77 to 1.03).
2. *Same pilot, same freedom.* Mean errors in per cent over the four numbers of items. Judges are asked in both orders.

   | data and pilot | systems | count | adaptive_count | table | adaptive | count minus adaptive_count | table minus adaptive | table minus count |
   |---|---|---|---|---|---|---|---|---|
   | judges, same benchmark | 3 | 14.73 | 15.08 | 18.97 | 19.50 | -0.35 (-0.50 to -0.19) | -0.53 (-0.62 to -0.42) | 4.24 (2.96 to 5.26) |
   | | 4 | 14.61 | 14.93 | 16.45 | 16.88 | -0.32 (-0.52 to -0.14) | -0.43 (-0.54 to -0.32) | 1.84 (1.23 to 2.46) |
   | | 6 | 14.42 | 14.77 | 14.64 | 15.11 | -0.35 (-0.55 to -0.18) | -0.46 (-0.62 to -0.30) | 0.22 (-0.00 to 0.44) |
   | judges, GSM8K | 3 | 14.92 | 15.24 | 18.13 | 18.68 | -0.32 (-0.48 to -0.14) | -0.55 (-0.64 to -0.43) | 3.21 (2.52 to 3.71) |
   | | 4 | 14.95 | 15.19 | 16.18 | 16.70 | -0.24 (-0.48 to 0.01) | -0.53 (-0.69 to -0.35) | 1.22 (0.89 to 1.53) |
   | | 6 | 15.01 | 15.22 | 15.02 | 15.49 | -0.21 (-0.48 to 0.08) | -0.46 (-0.72 to -0.21) | 0.01 (-0.17 to 0.15) |
   | | 12 | 15.06 | 15.13 | 14.57 | 14.97 | -0.07 (-0.43 to 0.28) | -0.41 (-0.78 to -0.09) | -0.49 (-0.75 to -0.30) |
   | translations | 3 | 21.25 | 21.99 | 23.86 | 24.52 | -0.75 (-0.87 to -0.61) | -0.66 (-0.79 to -0.52) | 2.61 (1.61 to 3.34) |
   | | 4 | 21.54 | 22.22 | 22.63 | 23.35 | -0.67 (-0.80 to -0.54) | -0.71 (-0.84 to -0.57) | 1.09 (0.74 to 1.33) |
   | | 6 | 21.44 | 22.11 | 21.63 | 22.30 | -0.66 (-0.82 to -0.53) | -0.68 (-0.82 to -0.55) | 0.18 (0.09 to 0.28) |
   | summaries | 3 | 20.21 | 21.10 | 22.62 | 23.49 | -0.89 (-1.07 to -0.68) | -0.87 (-1.04 to -0.66) | 2.41 (1.62 to 3.16) |
   | | 4 | 19.41 | 20.39 | 20.55 | 21.60 | -0.98 (-1.17 to -0.75) | -1.06 (-1.20 to -0.87) | 1.14 (0.77 to 1.53) |
   | | 6 | 18.35 | 19.37 | 18.73 | 19.82 | -1.02 (-1.23 to -0.79) | -1.09 (-1.24 to -0.91) | 0.38 (0.29 to 0.49) |
   | | 12 | 18.11 | 19.10 | 18.19 | 19.16 | -0.99 (-1.17 to -0.78) | -0.97 (-1.12 to -0.79) | 0.08 (0.04 to 0.13) |
3. *No recipe without data.* The even split with nine slots erred in 12.81% with judges, less than every learned design, but in 28.45% with summaries, where the best schedule erred in 18.09%. The careful rule was better than *count* with judges (12.93 to 13.16%) and worse with summaries (24.25, 22.89, 20.64 and 18.47%).
   It is therefore not recommended, and no prediction is made about it.
4. *Dropped on the way.* Splitting the pilot items into one half that decides which system is better and another that measures the instruments made tables learned from few items worse. Weighting the reports by their estimated reliability changed little. Margins of 0.25 to 6 points or 0.5 to 3 standard errors in favour of the even split helped with judges.
   With translations small margins changed the error by at most 1.1 points in either direction, and with summaries two standard errors harmed.

## Predictions
All of them concern judges who are asked in both orders and the average over both judges and all six m on the new models and benchmarks.
* **S1 (limit).** The error of *best_adaptive* with eight slots minus that of *best* with nine has a 95% interval above zero, and the error of *best* with eight slots minus that of *best_adaptive* with eight has an interval that ends below 0.5 points.
* **S2 (same pilot, same freedom).** For pilots of 3, 4 and 6 models from the test benchmark, averaged over the four numbers of items, *count* minus *adaptive_count* and *table* minus *adaptive* have 95% intervals below zero (six conditions).
* **S3 (one number, not a table).** For pilots of 3 and 4 models, averaged in the same way, *table* minus *count* has a 95% interval above zero (two conditions).

A prediction whose condition is not met counts as failed and is reported as such. A size for which there are too few models or items counts as failed as well.

## Reported whatever the outcome
All designs at four, eight and 16 slots (fixed ones also with one slot more), learned from all pairs of the first data; judges asked once in random order; each benchmark; each size of the pilots with its own numbers, also for pilots from GSM8K; the excess over the even split that a tenth of the pilots exceeds; how often a learned table reads
the votes the wrong way round; pilots with many models and few items against pilots with few models and many items.
