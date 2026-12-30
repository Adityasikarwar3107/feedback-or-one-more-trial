# Protocol: does one additional trial replace feedback when people compare large chat models?

Written before any judge was run on these battles and before any human vote of them had been counted, compared or summarised by us. The programs, this text and the two files with the chosen battles are hashed in `FREEZE.json`. `arena.py final` is run once.

## Why
1. All language models compared so far in this project had at most about four billion parameters, and the truth came from benchmark answers. The most common use of cheap judges is another one: large chat models are compared by human preferences, and a language model stands in for the person.
2. Prediction L1 of `protocol_long` failed. The explanation, that the effects of learned feedback in long experiments come from pairs whose votes mislead, was found after the results had been seen. Here it is a prediction.

## Data
Two public sets of votes of visitors of Chatbot Arena, who asked a question, saw the answers of two anonymous models and voted for one of them, for a tie or for "both bad".
* *Learning*: `lmarena-ai/arena-human-preference-55k`, revision 18c29834 (models of 2023 and early 2024).
* *Test*: `lmarena-ai/arena-human-preference-140k`, revision 6322995a (2025). These votes were published after both judges.

A battle is used if it has one question and one answer of each model, no text is empty, the question has at most 2,000 characters and each answer at most 3,000. The judges thus read every text in full, and pairs of models that mostly write longer answers are left out. The pairs with the most such battles are taken, 57 for learning and 114 for the test, in this order in 19 blocks of three and six pairs. Of every pair 100 battles, drawn at random with a fixed seed, are judged. `v9_arena_select` made this choice:

| set | pairs | models | battles | battles of a pair (smallest, median, largest) | judged battles |
|---|---|---|---|---|---|
| learning | 57 | 25 | 14,936 | 139, 209, 775 | 5,700 |
| test | 114 | 28 | 14,798 | 100, 121.5, 257 | 11,400 |

## Instruments, truth and laws
* *Test*: the human vote of a random battle of the pair, all battles of the pair included. A tie or "both bad" is silence.
* *Vote*: draw m judged battles, m in {1, 3, 5, 9, 15, 25}, and report the majority of the judge's preferences; a tie is silence. The judges are those of the earlier experiments, Phi-4-mini-instruct and Qwen3-4B, with the same prompt. A preference counts only if it is the same in both orders of the answers. The judges' run gets a file without the human votes.
* *Truth*: the model that people preferred in more battles. Pairs whose numbers of wins differ by less than 2% of the battles are left out.
* Slots, designs, exact errors and bootstrap intervals (10,000 draws of the 28 test models) are those of `protocol_confirm`, `protocol_stopping` and `protocol_long`. Votes and tests are drawn independently from the recorded laws. All pairs have the same weight, and so have the 12 settings (two judges times six numbers m).
* "Learned designs" are learned from the learning pairs for the same judge and the same m and applied unchanged to the test pairs. "Best common designs" are chosen on the test pairs themselves and are a limit for every way of learning one design for all pairs.
* The votes of a pair *mislead* if the judge prefers the better model on at most as many judged battles as the worse one. Otherwise they help.

## The run of the judges
Two T4 GPUs, one judge on each, block after block, for at most 16,800 seconds. Blocks that both judges completed are used. The analysis needs at least ten of them; otherwise all predictions count as failed. No preference is printed.

## What was known
* Results of the earlier protocols for smaller language models and for ratings of translations and summaries: one more trial replaced feedback at eight slots in 672 of 674 cases of the first data and in 1,038 of 1,040 of the later ones (P1, R1). Learned designs with nine slots at once erred less than adaptive ones with eight by 0.72 (0.52 to 1.01) and 0.85 points, and the difference at eight slots was below half a point (P2, P3, R2, R3). Free stopping saved 38 to 51% of nine slots, and choosing as well changed this by less than a quarter of a slot (F1 to F5).
* At 64 slots learned feedback was worth 4.93 (0.72 to 8.16) slots for the later translations and -11.08 (-16.93 to -1.68) for the new models. Pairs whose votes help, five sixths of all, contributed -0.07 (-0.44 to 0.25) and -0.03 (-0.11 to 0.04) points to the gains of 0.93 and -0.63 points. For the best common designs feedback was worth 1.22 (-0.79 to 3.86) and 1.07 (-0.61 to 4.74) of 64 slots.
* Of the two sets of battles: the column names, the possible kinds of votes, the names of the models, and the numbers of battles, languages and characters (`arena_layout.py`, `arena_sizes.py`, `arena.py select`). The limits on the lengths and the number of 100 judged battles were chosen from these numbers and from the speed of the judges. General knowledge about these models and their public ranks could not be avoided. It says nothing about the judges.

## Predictions
"Interval" is the 95% interval.
* **A1.** Known laws, eight slots: in at least 95% of the cases (pairs times judges times m) in which feedback helps, one more slot in the best fixed schedule is enough to replace it.
* **A2.** Averaged over the settings, the learned adaptive design with eight slots errs more than the learned schedule with nine (interval above zero).
* **A3.** Averaged over the settings, the learned adaptive design and the learned schedule with eight slots differ by less than half a point (interval within 0.5 points of zero).
* **A4.** Free stopping with learned designs saves more than a quarter of nine slots at the same error, both with a learned fixed order and with the rule that counts every report once and stops at a lead (both intervals above 25%).
* **A5.** Choosing the next instrument as well changes the number of slots by less than a quarter of a slot (interval within 0.25 of zero).
* **A6 (the explanation of the failed L1).** At 64 slots the test pairs whose votes help contribute less than half a point to the effect of learned feedback (interval within 0.5 points of zero), and the mean effect per pair is larger in absolute value for the pairs whose votes mislead.
* **A7.** For the best common designs feedback is worth less than a tenth of the slots at 16, 32 and 64 slots (all intervals end below).

A prediction whose data are missing counts as failed. Failed predictions are reported as such.

## Reported whatever the outcome
All of the above at 4 and 16 slots; the worth of learned feedback at up to 64 slots, for which no prediction is made because L1 failed; the same with judges asked once in random order; the better single instrument against a mixture; the share of misleading votes and the agreement of the judges with the human votes.

## Limits
The votes come from visitors who chose their own questions; they are no random sample of people or tasks. Battles with long answers are left out. A pair has 100 to 775 battles, so its recorded law differs from the law of all possible battles. The judges may have seen battles of 2023 during their training. Both judges are small.
