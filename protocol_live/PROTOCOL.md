# Protocol: the two rules allocate real measurements

Written before the run `v9_live` was started. This text and all programs are hashed in `FREEZE.json`. The analysis (`live.py analyse`) is run once, after the run has ended.

## Why
All errors reported so far are exact calculations from recorded answers and preferences. They assume that the outcomes of a comparison follow the recorded law and are independent. No rule has yet decided, while models are answering,
which measurement comes next. This run lets the rules do that. It asks two questions: do the realised errors agree with the calculated ones, and how long does each rule take?

## What was known
* On the first data (`protocol_lm`, twelve models, judges asked in both orders) the adaptive design learned on GSM8K with eight slots had a calculated misranking rate of 13.99% on ARC-Challenge and CommonsenseQA, and the learned fixed schedule with nine slots 13.37%.
* The data of the confirmatory protocol (`protocol_confirm`, run `v9_confirm_collect`) were still being collected. No accuracy, preference or result on SVAMP or MMLU had been seen. Its generation times per model had been seen.
* The time that the two rules take had not been measured.

## Design
* **Rules.** Judge Qwen3-4B, three questions per vote, both orders of the two answers: the main setting chosen on the development task (`config_ties.json`). *Adaptive*: the best adaptive design with **eight** slots. *Fixed*: the best fixed schedule with **nine** slots.
  Both are computed from the development pairs of the first twelve models on GSM8K and are not changed.
* **Models.** The 14 models of `protocol_confirm/models.json` with fewer than 2.7 billion parameters, because a contestant has to share the memory of one T4 with the judge. All 91 pairs are put in random order (seed 0x135296e) and run until the time budget is used up. Time alone decides where the run stops.
* **Questions.** The questions of the MMLU test split that `worker_confirm.py` did not draw. For each pair of models 16 comparisons are made. Each has 36 random questions of its own, 27 for up to nine votes and nine for up to nine tests. No question serves two purposes within a pair. Both rules use the
  same reserved questions, so the k-th vote of a comparison asks the same questions under both.
* **Allocation.** A *vote* lets both models answer three questions, and the judge sees each pair of answers in both orders. A *test* lets both models answer one question and scores the answers against the reference. The adaptive rule chooses the next slot after all earlier outcomes of the comparison are known, so it needs eight rounds.
  The fixed schedule sends all nine slots at once. Models answer anew for every rule. Prompts, scoring, decoding and judging are those of `protocol_confirm`.
* **Time.** One comparison of each pair is run alone and timed under both rules, in random order of the rules. The other 15 are run side by side to save time. Contestants and judge stay in memory (one contestant and one copy of the judge on each of two T4 GPUs), so loading is not counted. This favours the adaptive rule.
* **Blinding.** The log shows times but no outcome, decision or accuracy.

## Analysis
The better model of a pair is the one with the higher recorded accuracy on the 1,200 MMLU questions of `protocol_confirm`. Pairs that differ by less than 0.02 are left out, as there. The *observed* error of a rule is the share of comparisons that end with the wrong model, an undecided comparison counting one half.
The *predicted* error of a pair is calculated from its recorded law (1,200 questions for tests, 150 for votes), which contains none of the questions of this run. Intervals are percentile intervals from 10,000 bootstrap draws of the models. The error of the learned fixed schedule with eight slots is read off the first
votes and tests of the schedule with nine.

## Predictions
* **T1 (time).** The time for one comparison under the fixed schedule with nine slots, divided by that under the adaptive design with eight, has a geometric mean whose 95% interval lies **below one third**.
* **T2 (calibration).** For both rules the mean observed error differs from the mean predicted error by **at most three percentage points**. With 50 pairs the standard error is about one to two points.

No prediction is made about the observed difference between the two rules. The expected value is about 0.6 points in favour of the fixed schedule, and the run is too small to establish a difference of that size. It is reported with its interval.

## Reported whatever the outcome
Observed and predicted errors of all three designs with intervals, their differences, times, numbers of generated tokens and of judge prompts, numbers of pairs run and used, failed pairs, and both decisions. A prediction whose condition is not met counts as failed.
