# Protocol: feedback in comparisons of small language models

Written before any output of the data-collection run existed. Sections 1 to 6 are fixed from then on. Section 7 is filled in from
the development task only. Then all files are hashed (`FREEZE.json`), and only after that are the held-out files opened, once.

1. **Data.** Thirteen small open instruction-tuned models answer every item of three public benchmarks by greedy decoding: the GSM8K test split
   (development), the ARC-Challenge test split and the CommonsenseQA validation split (both held out). Answers are scored pass or fail against the
   reference. Two further models act as judges. On 300 random items per task they see the two answers of every pair of models, in random order and without the
   reference, and prefer one (the larger of the two label probabilities; exact ties count one half). The collection program never prints a held-out accuracy or a held-out preference.
2. **Truth.** The better model of a pair is the one with the higher accuracy on all items of the task. Pairs that differ by less than 0.02 are left out.
3. **Instruments, one slot each.** *Test*: draw an item and score both models; if exactly one passes, the test favours it, otherwise it is silent.
   *Vote*: the judge compares the two models on m random items and reports the majority, m in {1, 3, 5, 9, 15, 25}. Items are drawn with
   replacement, so the law of each instrument is known exactly for each pair, and every misranking probability is computed exactly, without simulation.
4. **Part A, each pair at its own law.** Verdict of Theorem 3 and the gap between the best fixed and the best adaptive error for 4, 8, 16 and 32 slots.
   A vote can have accuracy at or below one half; such cases are counted as "outside". e is clipped below at 1e-6 and p above at 1 - 1e-9.
5. **Part B, designs learned on GSM8K.** For each judge, m and 4, 8 or 16 slots, the adaptive design and the fixed number of tests that are best for the
   development pairs (equal weights, both orders equally likely) are computed exactly and applied unchanged to the held-out tasks. Comparators: all slots on
   tests, ranking by the number of passes, and all slots on votes.
   *Primary comparison:* 8 slots, the judge and m with the largest development gain of feedback, both held-out tasks pooled, mean over pairs of
   the misranking probability of the learned fixed design minus that of the learned adaptive design.
   *Decisions:* feedback lowers misranking if the 95% interval lies above 0. The difference is called negligible if the interval lies within 0.5 percentage points of 0. Both can hold.
   *Interval:* 10,000 bootstrap draws of the thirteen models with replacement; a pair has weight (copies of one) x (copies of the other); percentiles.
6. **What is reported.** Parts A and B for every judge, m and number of slots, whatever the outcome. The held-out tasks involve the same models as the development
   task, so the test concerns transfer between tasks, not to new models. The models were chosen by size and availability before any run.
7. **Fixed from the development task:** see `config.json` (written by `choose.py`).
