# Protocol: does one additional trial replace feedback?  A confirmatory test with new models and new tasks

Written before any output of the data-collection run `v9_confirm_collect` existed. All programs, the list of models and this text are hashed in `FREEZE.json` before that run
is started. The analysis (`confirm.py final`) is run once, after the data are complete.

## What was known
The first data had been analysed: twelve small language models on GSM8K, ARC-Challenge and CommonsenseQA with votes that always report (`protocol_lm`), and two public sets of human ratings (`protocol_human`).
Three observations were made on them **after** the results were known, so they are hypotheses and not tests:
1. *Known laws.* If the laws of both instruments are known, feedback lowered the best guaranteed error at eight slots in 532 cases (a case is a pair of systems with a number m of items per vote). In 530 of
   them the best fixed schedule with nine slots was at least as good as the best adaptive design with eight. The other two needed ten.
2. *Learned designs.* The fixed schedule with nine slots learned on some pairs had, on other pairs, a lower mean error than the learned adaptive design with eight slots in all settings: by 1.12 points for translations
   (95% interval 0.66 to 1.43), 0.93 for summaries (0.78 to 1.05) and 0.48 for language-model judges (-0.29 to 1.40) in the settings most favourable to feedback on the learning pairs.
3. *Size.* At equal numbers of slots the learned adaptive design was never better than the learned fixed schedule by more than 0.26 points at eight slots.
The second run of the judges for the first data (`v9_lm_swap`, both orders of the two answers, `protocol_lm/AMENDMENT_2.md`) was still running. No agreement or disagreement between the two orders had been seen on any task.

## New data
* **Models.** The 20 models in `models.json`. Candidates were 28 instruction-tuned models from 15 organisations with 0.1 to 4 billion parameters that can be downloaded without registration and need no code from outside the library
  (the list is in `release/kaggle/build_confirm.py`). None of them took part in the first data, as a contestant or as a judge. A test run let each answer 48 questions of the development task GSM8K and one made-up question (`v9_confirm_smoke`).
  26 loaded and gave an answer to every question, and of these the largest and the smallest of each organisation were taken. No accuracy was used, and none on the new tasks was seen.
* **Tasks.** SVAMP (all 1,000 word problems, answered with a number) and MMLU (1,200 random questions of the test split, four options). Neither was used before.
* **Answers and judges.** Prompts, scoring, greedy decoding and the two judges, Phi-4-mini-instruct and Qwen3-4B, are those of `protocol_lm`. On 150 random items per task each judge sees the two answers of every pair of models in both orders.
  The program prints no accuracy and no preference on the new tasks.
* **Truth, margin, instruments.** As in `protocol_lm` with Amendment 2. The better model of a pair is the one with the higher accuracy on all items of the task, and pairs that differ by less than 0.02 are left out. A *test* scores both answers to a random item and is
  silent unless exactly one is right. A *vote* draws m random items, m in {1, 3, 5, 9, 15, 25}. An item counts for a model only if the judge prefers it in both orders, and the vote is silent if the counts are equal. All errors are computed exactly from the recorded answers and preferences.

## Predictions
A case is a pair of models on one task with one judge and one m. "Feedback helps" means that the best adaptive design has a lower guaranteed error than the best fixed schedule when both laws are known.
* **P1 (primary).** Of all cases in which feedback helps at eight slots, the best fixed schedule with nine slots is at least as good as the best adaptive design with eight in **at least 95%**.
* **P2.** The designs are learned on GSM8K from the twelve models of the first data (`config_ties.json`) and applied unchanged to the new models and tasks. Averaged over both judges and all six m, the error of the learned adaptive design with eight slots minus that of the learned fixed
  schedule with nine slots has a 95% interval **above zero**.
* **P3.** Averaged in the same way, the error of the learned fixed schedule with eight slots minus that of the learned adaptive design with eight slots has a 95% interval **within half a percentage point of zero**.

Intervals are percentile intervals from 10,000 bootstrap draws of the models with replacement (a pair has weight copies of one times copies of the other). A prediction whose condition is not met counts as failed and is reported as such.

## Reported whatever the outcome
The same quantities at four and 16 slots, for each task, for each judge and m, for the setting with the largest gain of feedback on GSM8K (the main comparison of Amendment 2), for a judge who is asked only once in random order (tied items decided by a fair coin), the largest gains, the numbers of additional
slots needed in the exceptions, and the comparison of a mixed fixed schedule with the better of the two schedules that use one instrument only. A model that fails to finish is left out, and the text says so.
