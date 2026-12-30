# Human experts and GPT-4 as instruments: a further public data set

Written before any row of the data had been read. Known beforehand: the description of the data set (six chat models, 80 questions with two turns, about 3,350 verdicts of human
experts and 2,400 verdicts of GPT-4, names of the columns), the agreement rates published with it, and the results of the earlier analyses in `protocol_human`, `protocol_lm` and the exploratory part of
`protocol_confirm`. The confirmatory data of `protocol_confirm` and the live run of `protocol_live` had not been read.

## Data
`lmsys/mt_bench_human_judgments` on the Hugging Face Hub (CC BY 4.0), splits `human` and `gpt4_pair`. Only the columns `question_id`, `turn`, `model_a`, `model_b` and `winner` are used, no text. A verdict
is for one of the two models or a tie; every label other than `model_a` and `model_b` counts as a tie, and all labels are printed with their frequencies.

## Instruments
For every pair of models:
* **vote**: the sign of the sum of m verdicts of GPT-4, drawn with replacement from its verdicts on this pair (questions and turns together); ties count zero, and a sum of zero is a silent vote. m = 1, 3, 5, 9, 15, 25;
* **confirmation**: one verdict of a human expert on this pair, drawn at random with replacement; a tie is a silent confirmation.
The better model of a pair is the one with more verdicts of human experts. Pairs in which the two numbers differ by less than 2% of all human verdicts on the pair are left out.
The laws are therefore known and all errors are computed exactly. If confirmations err more often than votes, the two exchange roles, as in Corollary 1 and Table 1 of the article.

## Analysis
The programs are those of `protocol_lm`, `protocol_human` and `protocol_confirm`, unchanged.
1. Every pair at its own law: which case applies, the gain of feedback at 4, 8 and 16 slots, and the smallest number of additional slots with which a fixed schedule is at least as good as the best adaptive design.
2. Learned designs: for every pair the designs are learned on the pairs that share no model with it (at most six) and applied to this pair. Adaptive design with n slots, fixed schedules with n, n+1 and n+2 slots,
   n = 4, 8, 16. Results are averaged over pairs and, for the summary, over the six values of m. Intervals are 95% percentile intervals from 10,000 bootstrap draws of the six models.

## Predictions
* **C1**: in at least 95% of the cases (pair and m) in which feedback helps at eight slots, a fixed schedule with nine slots is at least as good as the best adaptive design with eight. If feedback helps in no case, C1 is void and is reported as such.
* **C2**: averaged over pairs and the six values of m, the learned fixed schedule with nine slots has a lower error than the learned adaptive design with eight.
The intervals are reported but do not enter the predictions, because six models and at most six learning pairs are few. For the same reason no prediction is made for the difference between the learned
adaptive design and the learned fixed schedule with the same number of slots; it is reported whatever it is.
Failed predictions are reported as failed. The analysis is run once. If a technical error stops it, the error is corrected, the correction is described here, and no analysis choice changes.
