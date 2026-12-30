# When feedback is worth more than one extra trial

Code, data and results. Aditya Sikarwar and Sanidhya Dhangar.

## System requirements
- Python 3.13 (tested with 3.13.14 on Windows 11 and with 3.13.16 and 3.13.18 on Linux).
- NumPy, SciPy, SymPy and Matplotlib, see `requirements.txt`. The exact solvers use only the standard library.
- PyTorch 2.11 for the notebooks that need a GPU and for checks 15, 16 and 20. Java 21 for checks 18 to 20. Node.js for the test of the browser page.
- No special hardware for the analyses. The searches and the runs of the language models used two NVIDIA T4 GPUs.

## Installation
`python -m pip install -r requirements.txt` (about one minute).

## Demo
`python -B tools/feedback_rule.py 0.7 0.25 0.1 -n 4` takes the accuracy of a vote, the availability of a confirmation and its largest
error. It reports that feedback helps, by 0.1688 percentage points (a few seconds). `tools/which_design.html` does the same in a browser.

## Reproducing the results
`python -B reproduce_all.py` recomputes the results, compares each with the saved one and prints PASS or FAIL (135 computations, about
10 minutes on a laptop). `--full` adds the complete held-out evaluation and the tests on generated tasks (about 20 minutes more).
`REPRODUCE.md` has one command for each result, with the expected output and the run time.

## Contents
| Folder | Contents |
|---|---|
| `protocol` | held-out grid, classification rule and scorer; the two tests on generated tasks |
| `protocol_lm` | twelve language models and two judges |
| `protocol_human` | human ratings of translations and summaries |
| `protocol_confirm` | twenty further models and two further benchmarks |
| `protocol_ratings` | later evaluations of translations, 2022 to 2024 |
| `protocol_chat` | verdicts on six chat models |
| `protocol_arena` | human votes on large chat models |
| `protocol_live` | live run |
| `protocol_pilot` | designs learned from small pilots |
| `protocol_stopping` | designs that may stop at any time |
| `protocol_long` | longer experiments and dearer confirmations |
| `protocol_three` | three policies |
| `research/scripts`, `research/checks` | exact solvers; numbered checks of the theorems and of the results, with their outputs |
| `research/band_proof` | certificates used in the proof of Theorem 2 and the program that found them |
| `research/figures` | programs and data of Figures 1 to 4 |
| `research/results` | held-out evaluation and development grids |
| `release/kaggle` | programs that ran the language models, the numerical searches and the analyses of recorded data; the notebooks as they were run |
| `data` | recorded data: marks of all answers of the language models, all preferences of the judges, the live run (`data/README.md`) |
| `results` | results of the studies and of the searches |
| `tools` | design tools and their tests |

## Protocols and hashes
Each study folder has its protocol (`PROTOCOL.md`) and the SHA-256 hashes that were recorded before the analysis (`FREEZE*.json`,
`*.sha256`). Files covered by these hashes keep their names. For this release calendar dates were removed from them and some seeds
are written in hexadecimal with the same value; nothing else was changed. Hashes of files changed in this way were taken again, also where
a result states them. Where only the writing of a seed changed, the hash recorded before the analysis is kept next to the new one
(`original_sha256` in the `.json` files). The authors keep the original files with all recorded hashes and give them to editors and referees
on request. `protocol_human/FREEZE.json` also lists the first version
of one program and its test, which `CORRECTION_1.md` replaced. The protocols name the runs with the prefix `v9_`: the run `v9_NAME` is
`release/kaggle/notebooks/NAME.ipynb`, and its results are in `results`. Exploratory runs named there are not included, except `three`. The hashes of `config.json`, `config_ties.json` and
`config_menu.json` belong to the files in `results/language_model_judges`.

## Numbers of notes and statements
Programs and protocols use the numbers of the technical report. The Supplementary Information has its own:

| Technical report, programs | Supplementary Information |
|---|---|
| Notes 13, 19, 8, 20, 21, 22, 24, 25 | Notes 1, 2, 3, 4, 5, 6, 7, 8 |
| Statements 19.k, 8.k, 20.1 | 2.k, 3.k, 4.1 |
| Theorem S13 | Theorem S1 |

The oldest protocols (`protocol`, `protocol_lm`, `protocol_human`) and the searches count Theorems 2 and 3 of the article as 3 and 4.

## Data
`data` has the marks and preferences recorded in our own runs, without the written answers of the models. `check52_raw_data.py` compares them
with the results. The human ratings, votes and benchmarks are public and are read from their original addresses. No rated text is included. In the result
files, in check 40 and in the table that it reads, the names of the evaluated chat models and translation systems are replaced by labels (`chat_model_01`, `assistant_01`,
`system_01`). The numbers are unchanged, and the programs give the original names when they are run on the public data. The recorded
input hashes of `ratings_final.json` and `arena.json` refer to the files with the original names.

## Licence
MIT, see `LICENSE`.
