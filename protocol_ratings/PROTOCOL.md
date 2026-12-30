# Protocol: does one additional trial replace feedback for human raters in later evaluations as well?

Written before any quick rating or expert score of these evaluations had been compared or summarised by us. The programs and this text are hashed in `FREEZE.json`. `ratings.py final` is run once.

## Why
The first analysis of human ratings (`protocol_human`) used one translation campaign (WMT 2020) and one set of summaries. That one additional trial replaces feedback there was found after the data had been seen.
This analysis repeats the question on later campaigns with other systems, other raters and other rating scales, with predictions fixed in advance.

## Data
All language pairs of the general translation task of WMT 2022, 2023 and 2024 for which we found both kinds of public human ratings of the same segments: English to German, Russian and Chinese and Chinese to English (2022), English to German and Chinese to English (2023), and English to Spanish (2024).
* *Quick ratings*: one person gives a number from 0 to 100 to one translated segment (2022 and 2023 on a scale with labelled marks, "DA+SQM"; 2024 after marking error spans, "ESA"). Ratings of the main task are used, without tutorials, fillers and controls, and the last one if a person changed a rating.
* *Expert scores*: professional raters mark and classify all errors ("MQM"). The score is minus the weighted number of errors: major and critical 5, minor 1, minor punctuation 0.1, no translation 25, errors of the source text 0. It is averaged over the raters of the segment.
* *Alignment*: both files are matched through the official test sets. The numbering of the quick ratings must exist there, and a segment of the expert file is used only if its source text has the same letters and digits. The program stops unless one numbering fits at least 90% and every other one less than 80%.
* Systems are used if both files contain them under the same name. Names are compared without case, punctuation, language suffix and the word "human". Reference translations count as systems if they are named alike.

## Instruments, truth and laws
An item is a segment for which both systems of a pair have a quick rating and an expert score. All definitions are those of `protocol_human` with its first amendment, except that raters differ from item to item.
* *Test*: draw an item and compare the expert scores; a tie is silence.
* *Vote*: draw m items, m in {1, 3, 5, 9, 15, 25}, and compare one quick rating of either system on each. If somebody rated both translations, the ratings of such a person are compared, otherwise those of different people; if there are several, one comparison is drawn at random. The majority is reported and a tie is silence.
* *Truth*: the system that the experts prefer on more items. Pairs with fewer than 50 items, or whose numbers of wins differ by less than 2% of the items, are left out.
* Slots, designs, exact errors and bootstrap intervals (10,000 draws of the systems of all evaluations) are those of `protocol_confirm` and `protocol_pilot`. A system is a different one in every evaluation. All pairs have the same weight, and averages over m have the same weight for every m.
* "Learned designs" are learned from the pairs of the first campaign (WMT 2020, both language pairs) and applied unchanged.

## What was known
From the first campaign: feedback helped in 42 of 504 cases, and one additional slot was enough in all of them. Learned adaptive designs with eight slots erred 0.85 points (0.61 to 1.00) more than learned schedules with nine, and learned schedules with eight erred 0.02 points less than learned adaptive designs.
The best common adaptive design with eight slots erred 0.81 points (0.54 to 0.97) more than the best common schedule with nine. With pilots of three and four systems nine slots at once erred 0.66 to 0.75 points less than eight adaptive ones.
Of the new files we had seen the column names, a few lines with single ratings, the names of the systems, how often each severity occurs in a whole file, and the numbers of documents, segments, raters and items (`ratings.py layout`: 9 to 15 systems per evaluation and 448 to 1,181 items per pair). The alignment was developed on these numbers; the limit of 90% was chosen because one file (English to Russian, 2022) fits 94%. No scores of systems had been computed, compared or summarised.
The web page of the expert ratings shows system averages for the campaigns of 2020 and 2021, which are not used here.

## Predictions
* **R1.** Of all cases (pairs times six numbers m) in which feedback helps at eight slots, the best fixed schedule with nine slots is at least as good as the best adaptive design with eight in at least 95%.
* **R2.** Averaged over all m, the learned adaptive design with eight slots minus the learned schedule with nine has a 95% interval above zero.
* **R3.** Averaged over all m, the learned schedule with eight slots minus the learned adaptive design with eight has a 95% interval within 0.5 points of zero.
* **R4 (limit for every way of learning).** Averaged over all m, the best adaptive design with eight slots for all these pairs together minus the best schedule with nine has a 95% interval above zero.
* **R5 (same pilot, same freedom).** For pilots of three and of four systems of the same evaluation, applied to all pairs of its other systems and averaged over the four numbers of items, *count* minus *adaptive_count* and *table* minus *adaptive* have 95% intervals below zero (four conditions; names as in `protocol_pilot`).

A prediction whose condition is not met, or for which the data are missing, counts as failed and is reported as such.

## Reported whatever the outcome
All of the above at four and 16 slots, for each evaluation and for each m; the number of cases in which one instrument dominates, in which feedback never helps and in which it helps, the gains and the number of additional slots in the exceptions; mixed schedules against the better single instrument; each size of the pilots.
The systems were chosen by the organisers of the campaigns, not sampled, and the ratings were recorded earlier: nobody was asked anew.
