# Amendment 2 to the protocol

Written while the data-collection run (`v9_lm_verdicts`) was still running. Its page listed no output, and nothing but the running time had been read from it. The protocol, its primary
comparison, Amendment 1 and all programs hashed before are unchanged.

**Why.** Theorem 3 assumes that a vote always arrives. Raters and automatic judges often declare a tie, and a common convention for language-model judges is to ask twice, with the two answers in
both orders, and to call a tie if the verdicts disagree. We proved a corollary for votes that can be silent (Supplementary Corollary 19.14). Unless one instrument dominates, feedback then lowers the
guaranteed error at every horizon from two. If the availability q of the more reliable instrument is at least s q_c(p, e), where s is the probability that a vote arrives, it is optimal to repeat the vote until one arrives and to use only
confirmations from then on.

**Added data.** The same two judges see the same pairs and items a second time, with the two answers in the opposite order (`v9_lm_swap`; same prompt, precision and batching). As before, no held-out preference is printed.

**Instrument.** *Vote with ties*: draw m items, m in {1, 3, 5, 9, 15, 25}. An item counts for a model only if the judge prefers this model in both orders; otherwise it is a tie. The vote reports the model with more counts and is silent
if the counts are equal. Test, truth, margin, clipping and drawing with replacement are as in the protocol.

**Added secondary analyses** (`silent_lm.py` with `silent.py` and `silent_analysis.py`; tested by `test_silent.py` and `test_silent_lm.py`), reported whatever the outcome:
1. *Each held-out pair at its own law*: verdict of Theorem 3 or Corollary 19.14, the ratio q/(s q_c), and the exact errors at 4, 8 and 16 slots of the best adaptive design, the best fixed schedule, the waiting rule and the best design whose last two slots react to the data.
   The same errors are computed when every tied item is decided by a fair coin. That is the law of a judge who is asked only once, in random order.
2. *Designs learned on GSM8K*: the same four designs, each optimal in its class for the development pairs, applied unchanged to the held-out pairs. *Main comparison of this amendment*: 8 slots, the judge and m with the largest development gain
   (best fixed minus best adaptive error; ties: first judge in alphabetical order, then smallest m), both held-out tasks pooled, learned fixed minus learned adaptive. Interval over models, "lowers misranking" and "negligible" as in the protocol.

Before the held-out files of the second run are opened, the choice made on the development task is written to `config_ties.json` and hashed together with all programs in `FREEZE_TIES.json`.
