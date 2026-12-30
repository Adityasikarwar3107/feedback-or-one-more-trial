# Protocol: quick ratings and expert panels in two public evaluations of generated text

Written before any individual rating of either data set had been compared or summarised by us. We had looked at the layout of the files (column names, numbers of
systems, items and raters) and had seen the table of published system averages on the web page of the translation data. All definitions follow `protocol_lm/PROTOCOL.md` where they apply.

1. **Data.** Both sets are public ratings of system outputs; no new data are collected and no text is used.
   *Translation* (WMT 2020, released with Freitag et al. 2021, Apache 2.0): ten sources of translations for each of English-German (1,418 segments) and Chinese-English (2,000 segments).
   Quick rating: a 0 to 6 score by one professional translator (three raters per segment, the same three for all sources). Panel: the published mean over three raters of the error score from detailed
   error annotation (MQM).
   *Check of the files*: the program stops unless at least 90% of the published averages can be recomputed from the detailed annotations with the published weights, and at least 90% of the segment
   numbers refer to the same source sentence in both files.
   *Summarisation* (SummEval, Fabbri et al. 2021, MIT licence): all systems with ratings of all 100 news articles, on coherence, consistency, fluency and relevance. Quick rating: a 1 to 5 score by one crowd worker
   (five per summary). Panel: the mean score of the three experts.
2. **Truth.** The better system of a pair is the one that the panel prefers on more items. Pairs whose numbers of wins differ by less than 2% of the items are left out.
3. **Instruments, one slot each.** *Confirmation*: draw an item and compare the panel's scores of the two systems; a tie is silence. *Vote*: draw m items, m in {1, 3, 5, 9, 15, 25}; on each compare one
   quick rating of either system (translation: the same random rater for both; summarisation: independent random workers, because workers are not identified across summaries); ties
   count as a fair coin; report the majority. Items are drawn with replacement, so p, q and e are known exactly for each pair and all misranking probabilities are computed exactly.
4. **Part A, each pair at its own law.** Verdict of Theorem 3, the ratio q/q_c, the largest gain of feedback (best fixed minus best adaptive error) for 4, 8, 16 and 32 slots, and the share of it
   that is kept at 8 slots when only the last two slots react to the data (Corollary 19.13). Votes with accuracy at or below one half, or panels that are wrong at least half of the time, are "outside".
   e is clipped below at 1e-6 and p above at 1 - 1e-9.
5. **Part B, learned designs.** The best adaptive design, the best fixed design and the best design with two adaptive slots are learned for a population of pairs (equal weights) and applied unchanged to others:
   English-German to Chinese-English; and, for each quality dimension of the summaries, a random half of the articles to the other half. Slots 4, 8 and 16. Main comparison: 8 slots and the m with the largest
   gain of feedback on the learning pairs (ties: smallest m). Interval: 10,000 bootstrap draws of the systems, as in the language-model protocol. "Negligible" means that the 95% interval lies within 0.5 percentage points of 0.
6. **Reporting.** All of the above, whatever the outcome. The analysis is descriptive: the systems were chosen by the authors of the data sets, not sampled.
