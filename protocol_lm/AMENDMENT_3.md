# Amendment 3 to the protocol

**What was known.** The development stage and the held-out stage of the protocol (votes that always report) and Amendment 1 had been run and read. The second run of the judges
(`v9_lm_swap`), on which this amendment and Amendment 2 depend, was still queued and had no output. No tie between the two orders had therefore been seen, on any task.
Nothing in the protocol, its primary comparison or Amendments 1 and 2 changes.

**Why.** We proved a proposition for menus with any number of instruments that may be silent (Supplementary Proposition 19.15). Take the instrument with the largest edge, that is, the availability times
one minus twice the error. If no other instrument errs less, only this one is needed and feedback never helps. If another one errs less and the first can be silent, feedback lowers the guaranteed error at
every horizon from two. The experiment has three such instruments: the two judges and the test on the reference answers. The analyses so far use one judge at a time.

**Instruments.** One slot buys one of three measurements: the vote of Phi-4-mini-instruct or that of Qwen3-4B on m random items with ties as in Amendment 2, m in {1, 3, 5, 9, 15, 25}, or one test item. Truth, margin, clipping and drawing
with replacement are as in the protocol.

**Added secondary analyses** (`menu_lm.py` with `menus.py`; tested by `test_menus.py` and `test_menu_lm.py`), reported whatever the outcome:
1. *Each held-out pair at its own law.* Instruments that err in half or more of their reports are removed. Then: the verdict of Proposition 19.15, the number of instruments that no other one dominates, and the exact
   errors at 4 and 8 slots of the best adaptive design, the best fixed schedule, the best design in which only the last slot reacts, and the best adaptive design with only two of the three instruments.
2. *Designs learned on GSM8K.* The best adaptive design and the best fixed schedule for the development pairs, applied unchanged to the held-out pairs. *Main comparison of this amendment*: 8 slots, the m with the largest development gain
   (ties: smallest m), both held-out tasks pooled, learned fixed minus learned adaptive. Interval over models, "lowers misranking" and "negligible" as in the protocol.

Before the held-out files of the second run are opened, the choice made on the development task is written to `config_menu.json` and hashed with all programs in `FREEZE_TIES.json`.
