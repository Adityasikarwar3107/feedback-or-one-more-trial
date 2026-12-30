# Protocol: is feedback worth more for stopping than for choosing if the designs are learned on other data?

Written before `stopping.py final` was run. The programs, this text and the four input files are hashed in `FREEZE.json`. The analysis is run once.

## Why
Supplementary Proposition 19.19 concerns known instruments: if a comparison can stop at any time, one instrument that is fixed in advance needs at most a constant number of trials more than the best adaptive design with the same error.
In practice the instruments of a new pair are unknown. A design learned on other pairs could then profit from choosing, because the outcomes also show which instrument suits the pair. This analysis asks what stopping and choosing are each worth for learned designs.

## Data
Learning pairs and test pairs are those of two earlier analyses. Nothing is collected or read anew.
* **New models**: designs learned on GSM8K from the first twelve language models (`config_ties.json`), applied to the 20 new models on SVAMP and MMLU (`confirm.json`), for each of the two judges, who are asked in both orders, and each m in {1, 3, 5, 9, 15, 25} (12 settings).
* **Later translations**: designs learned on the campaign of 2020 (`human_counts_ties.json`, both language pairs), applied to the seven evaluations of 2022 to 2024 (`ratings_final.json`), for each m (6 settings).

Laws, truth, margins and bootstrap intervals (10,000 draws of the test systems, percentile intervals) are those of `protocol_confirm` and `protocol_ratings`. All pairs and all settings have equal weights.

## Designs
A slot buys a vote or a test. Every design is chosen on the learning pairs and applied unchanged to the test pairs, where its error and its mean number of slots are computed exactly. All designs except the first can use at most 24 slots.
* **at once**: the best number of tests among n slots, sent together, with the best decision for every outcome.
* **order**: the kind of every slot is fixed in advance. After every slot the comparison stops or goes on, as is best for the learning pairs given all outcomes so far. This is feedback for stopping only. The order is found by a local search.
* **choice**: after every slot the best of stopping, a vote and a test, given all outcomes so far. This is feedback for stopping and for choosing.
* **simple**: votes and tests in a fixed proportion. Every report counts once, and the comparison stops when one system leads by k reports. Only the proportion (in eighths), which kind comes first, and k are learned.
* **lead**: like *simple*, but with one instrument only.
* **order/b** and **simple/b**: like *order* and *simple*, but the slots are sent in batches of b = 2, 3, 4 or 6, and the comparison can stop only after a complete batch.

All of them except *at once* minimise error + c (mean number of slots) on the learning pairs for 24 values of c between 0.1 and 0.0005. A draw made in advance between two neighbouring designs gives every point of the line between them. The main quantity is the mean number of slots at which such a path first has the error of *at once* with nine slots on the same test pairs. If it never has, 24 slots are counted.
"Saved by stopping" is nine minus this number for *order*. "Saved by choosing" is the number for *order* minus that for *choice*.
**Known laws**: the same with all designs chosen on the test pairs themselves.

## What was known
1. The same programs were run on the first data (`v9_stopping_explore`, versions 1 and 2). At the error of nine slots at once they gave the following mean numbers of slots, with 95% intervals.

   | first data | pairs | error of nine at once | lead | simple | order | choice | order/4 | saved by stopping, % | saved by choosing | the same with known laws |
   |---|---|---|---|---|---|---|---|---|---|---|
   | translations | 41 | 24.99 | 5.59 | 5.59 | 5.51 | 5.51 | 6.30 | 38.7 (35.2 to 43.3) | 0.00 (0.00 to 0.00) | 0.00 (-0.02 to 0.03) |
   | summaries | 471 | 18.10 | 5.58 | 5.58 | 5.22 | 5.22 | 6.02 | 42.0 (38.5 to 46.1) | 0.00 (0.00 to 0.00) | 0.00 (-0.01 to 0.03) |
   | judges asked once | 124 | 15.16 | 6.46 | 5.69 | 4.83 | 4.82 | 6.01 | 46.4 (39.9 to 54.8) | 0.01 (-0.02 to 0.05) | 0.02 (-0.04 to 0.06) |
   | judges asked in both orders | 124 | 14.00 | 6.66 | 4.93 | 3.99 | 3.99 | 5.39 | 55.7 (46.4 to 69.6) | 0.00 (-0.07 to 0.02) | 0.01 (-0.01 to 0.04) |

   In the same order *simple* saved 37.9% (34.7 to 42.5), 38.0% (35.0 to 42.4), 36.7% (28.4 to 46.6) and 45.2% (33.5 to 66.7), and *order/4* 30.0% (25.6 to 34.2), 33.1% (29.4 to 36.5), 33.3% (28.7 to 38.4) and 40.1% (33.4 to 44.2). These results suggested the predictions.
2. Both test sets had already been used for other questions (predictions P1 to P3, S1 to S3 and R1 to R5), so this is a new question to known data and not a test on unseen data. With known laws, in the cases in which feedback helps at eight slots, one instrument stopped at a lead needed on average 4.29 slots on the new models and 4.95 on the later translations for the error of the best adaptive design with eight slots, and free choice needed 4.24 and 4.91 (`v9_free_stopping`).
   On the new models the learned designs with nine slots at once needed 6.92 slots if they stop when the decision can no longer change (`v9_when_to_stop`). Apart from this, no learned design that can stop early had been applied to the new models or to the later translations.
3. For the later translations the campaign of 2020 was a poor guide: the designs learned there use votes alone for m of three or more.

## Predictions
All concern the error of nine slots at once. Each prediction has to hold for the new models **and** for the later translations; otherwise it counts as failed and is reported as such.
* **F1.** Stopping (*order*) saves more than a quarter of the nine slots: the 95% interval of the percentage saved lies above 25.
* **F2.** Choosing as well changes this little: the 95% interval of "saved by choosing" lies within a quarter of a slot of zero.
* **F3.** The *simple* rule also saves more than a quarter (as in F1).
* **F4.** With a look only after every fourth slot (*order/4*) more than a fifth is saved: the 95% interval of the percentage lies above 20.
* **F5.** F2 also holds with known laws. Better ways of learning one design for all pairs therefore cannot make choosing worth much more.

## Reported whatever the outcome
The same quantities at the errors of five and 13 slots at once, the errors of all designs with five slots on average, every setting, all four sizes of the batches, *lead*, and the new models with judges asked once in random order.

## Limits
The findings concern errors of about 10 to 30% and at most 24 slots. With unknown instruments and much smaller errors a design could first find out which instrument suits the pair (Supplementary Proposition 20.1). The mean number of slots of a comparison that can stop at any time is smaller than nine, but a single comparison can take longer.
