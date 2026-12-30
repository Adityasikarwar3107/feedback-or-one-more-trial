# Deviation 1 from the protocol

Written after the data-collection run (`v9_lm_verdicts`, Version 1) had finished and before any of its output files was opened by an analysis.
Known at this point: the run log, which prints accuracies for the development task only, and hides every held-out accuracy and every preference.

1. **What happened.** Phi-3.5-mini-instruct, one of the thirteen planned contestants, ran out of GPU memory after 131 seconds, before it had answered an item.
   The other twelve finished all three tasks, and both judges finished all prompts without a missing value.
2. **Consequence.** The analysis uses twelve contestants and therefore 66 pairs per task (19,800 judged comparisons per judge and task) instead of 78.
   The bootstrap draws twelve models with replacement. Nothing else changes: the analysis code takes the list of models from the files that exist.
3. **Why the model is not run again.** The failure is unrelated to any answer or preference. A repair would need changed code (a smaller batch), a second
   judging run for twelve further pairs and a merging step that the frozen analysis does not have. The loss of one contestant only widens the interval.
4. **Reporting.** The Article or the Supplement states that thirteen models were planned and that one failed for lack of memory.
