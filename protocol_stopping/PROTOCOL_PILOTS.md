# Protocol: does stopping early still save trials if the rule is learned from a small pilot?

Written after the analysis of `PROTOCOL.md` in this folder had been run and read, and before `small_pilots.py final` was run. The programs, this text and the two input files are hashed in `FREEZE_PILOTS.json`. The analysis is run once.

## Why
The analysis of `PROTOCOL.md` learned its designs from all pairs of other systems. A new study has at best a small pilot. This analysis asks whether a stopping rule with three learned numbers keeps its value if it is learned from three or four systems of the same study.

## Data
* **New models**: recorded answers and preferences of the 20 new models on SVAMP and MMLU (`v9_confirm_collect`), judges asked in both orders, test pairs of `confirm.json`, two judges and m in {1, 3, 5, 9, 15, 25} (12 settings).
* **Later translations**: the evaluations of 2022 to 2024 with at least eight systems and 100 segments that have both kinds of ratings for all systems, read and selected by `protocol_ratings/ratings.py`, for each m (6 settings). The program stops if the counts of all pairs differ from those of the frozen analysis (`ratings_final.json`).

## Designs
The pilots are those of `protocol_pilot`: a random set of M systems and k items with both instruments for all pairs of these systems, 200 for every size with M in {3, 4, 6} and k in {10, 20, 50, 100}, as far as at least four systems remain. The better system of a pilot pair is the one that more tests of the pilot favour, and half an item is added to every outcome. Every pilot is applied to all pairs of the other systems of the same data.
From each pilot two plans are learned, and in both every report counts once.
* **count**: nine slots at once with the best number of tests for the pilot pairs. One number is learned.
* **simple**: votes and tests in a fixed proportion, stop as soon as one system leads by k reports, at the latest after 24 slots. Three numbers are learned: the proportion in eighths, the kind that comes first, and k. **simple/4** looks at the lead only after every fourth slot.

The rule minimises error + c (mean number of slots) on the pilot pairs for each of the 24 values of c of `PROTOCOL.md`. Errors and mean numbers of slots on the test pairs are exact and are averaged over the pilots for every c. The main quantity is the mean number of slots at which the path of these averages first has the average error of *count* from the same pilots. All pairs and all settings have equal weights. Intervals (95%) come from 10,000 draws of the test systems.

## What was known
1. The same program was run on the first data (`v9_stop_pilots_explore`). Means over the four numbers of items:

   | first data | pilot systems | error of nine at once | slots, simple | slots, simple/4 | saved by simple, % | saved by simple/4, % |
   |---|---|---|---|---|---|---|
   | judges asked in both orders | 3 | 14.73 | 4.41 | 5.35 | 51.0 (44.9 to 58.4) | 40.6 (34.3 to 46.8) |
   | | 4 | 14.61 | 4.38 | 5.21 | 51.4 (43.6 to 62.4) | 42.1 (32.4 to 48.8) |
   | | 6 | 14.42 | 4.39 | 5.24 | 51.2 (42.1 to 65.2) | 41.8 (30.5 to 50.0) |
   | translations | 3 | 21.25 | 5.57 | 6.05 | 38.1 (32.0 to 44.3) | 32.8 (27.7 to 37.5) |
   | | 4 | 21.54 | 5.35 | 5.96 | 40.5 (34.2 to 47.1) | 33.8 (28.2 to 38.9) |
   | | 6 | 21.44 | 5.18 | 5.85 | 42.4 (35.9 to 48.9) | 35.0 (29.0 to 39.9) |
   | summaries | 3 | 20.21 | 5.87 | 6.20 | 34.8 (31.2 to 39.6) | 31.2 (28.3 to 34.7) |
   | | 4 | 19.41 | 5.78 | 6.13 | 35.8 (32.0 to 40.8) | 31.9 (28.7 to 35.5) |
   | | 6 | 18.35 | 5.71 | 6.03 | 36.6 (32.8 to 42.0) | 33.0 (29.3 to 36.8) |

   With the smallest pilot, three systems and ten items, the simple rule saved 50.7% (44.9 to 56.9) with judges, 38.5% (32.0 to 44.4) for translations and 34.5% (30.4 to 39.6) for summaries. Most rules learned from three systems use one instrument only and stop at a lead of one to three reports. These results suggested the predictions.
2. Both test sets had been used before (P1 to P3, S1 to S3, R1 to R5, F1 to F5). With designs learned from all pairs of the earlier data the simple rule had saved 43.7% (39.7 to 47.8) on the new models and 37.4% (35.1 to 40.2) on the later translations. No stopping rule learned from pilots had been applied to them. This is a new question to known data.

## Predictions
Each prediction has to hold for the new models **and** for the later translations; otherwise it counts as failed and is reported as such.
* **G1.** The simple rule learned from pilots of three and of four systems saves more than a quarter of the nine slots: for both sizes (means over the numbers of items) the 95% interval of the percentage lies above 25.
* **G2.** With a look only after every fourth slot it saves more than a fifth: for both sizes the 95% interval lies above 20.
* **G3.** G1 also holds for the smallest pilot alone, three systems and ten items.

## Reported whatever the outcome
All sizes, every setting, the shares of the learned leads and of rules that use both instruments, and pilots of six systems where enough systems remain.

## Limits
The pilot comes from the study in which the rule is used, and its systems are not compared again. The findings concern errors of about 10 to 30%, pairs that differ by at least 2% of the items, and at most 24 slots.
