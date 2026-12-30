# Amendment 1 to the protocol

Written while the data-collection run (`v9_lm_verdicts`) was still running. The run had been going for 8,094 seconds, its page listed no output,
and nothing but the running time had been read from it. The protocol, its primary comparison and all programs hashed in `FREEZE_BEFORE_DEV.json` are unchanged.

**Why.** After the protocol was frozen, the open part of Theorem 3 was proved (Supplementary Proposition 19.10), and a corollary showed that at every even
horizon at which feedback lowers the guaranteed error, it does so when only the last two trials react to the data (Corollary 19.13). A design with a fixed first batch can run that
batch in parallel, so it matters in practice how much of any gain it keeps.

**Added secondary analyses** (`last_two.py`, tested by `test_last_two.py`; run after the primary program and reported whatever the outcome):
1. For each judge, m and 4, 8 or 16 slots, the design that is best for the development pairs among those that fix the first n-2 slots in advance and adapt only the last two.
   It is applied unchanged to the held-out pairs, next to the learned adaptive and the learned fixed design, with the same interval over models.
2. For each held-out pair, judge and m, the ratio q/q_c of the availability of a test to the critical availability of Theorem 3 at the pair's own law. The verdict
   "between: C1-C3 hold" of Part A now follows from the theorem and is counted as "feedback never helps".

These analyses do not change any decision of the protocol.
