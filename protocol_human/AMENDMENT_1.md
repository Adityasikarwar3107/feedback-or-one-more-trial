# Amendment 1: ties are reported instead of broken

**This analysis is post hoc.** It was written after the results of the first analysis (`human_verdicts.py`) had been seen. In that analysis a tied item counted as a fair coin, so that a vote always arrives and Theorem 3 applies.
Ties are frequent in ratings, and breaking them at random throws information away. After the first analysis we proved a corollary for votes that can be silent (Supplementary Corollary 19.14) and wrote the same analysis for the
language-model judges before any of their outputs had been opened (`protocol_lm/AMENDMENT_2.md`). Here it is applied to the human ratings, with the same programs (`protocol_lm/silent.py`, `silent_analysis.py`).

1. **Counts.** As in the first analysis, but the tied comparisons are counted separately. The program stops unless the counts without the new column have the SHA-256 of the first analysis.
2. **Vote with ties.** Draw m items, m in {1, 3, 5, 9, 15, 25}, and compare one quick rating of either system on each. The vote reports the system with more wins and is silent if the numbers of wins are equal.
   Panel, truth, margin and clipping are as before.
3. **Each pair at its own law.** Verdict of Theorem 3 or Corollary 19.14, the ratio of the availability of the more reliable instrument to s q_c, exact errors at 4, 8 and 16 slots of the best adaptive design, the best fixed schedule,
   the waiting rule and the best design with two adaptive slots, and the same errors when a fair coin breaks the ties.
4. **Learned designs.** English-German to Chinese-English, and for each quality dimension one half of the articles to the other. Main rows: 8 slots and the m with the largest gain on the learning pairs. Intervals over systems as before.

Everything is reported whatever the outcome.
