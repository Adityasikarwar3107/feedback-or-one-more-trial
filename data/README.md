# Recorded data of the studies with language models

| Folder | Contents |
|---|---|
| `first_models/dev`, `first_models/heldout` | twelve models on GSM8K (`dev`), ARC-Challenge (`arc`) and CommonsenseQA (`csqa`), two judges |
| `new_models/heldout` | twenty further models on SVAMP and MMLU, the same two judges |
| `chat_models` | the two judges on battles of large chat models, one file for each judge and block |
| `live_run` | the live run, one line for each pair of models |

## Files
- `gen_TASK_MODEL.json.gz`: one row for each question, with its number in the benchmark (`id`), the length of the answer in tokens and
  whether the answer was right (`ok`).
- `judge_TASK_JUDGE.json.gz`: one entry in `pairs` for each comparison, namely model a, model b, the position of the question in the rows of
  the `gen` files, and 1 if the answer of b was shown first. `logp_AB` has the logarithms of the probabilities of the replies A (first answer) and B.
- `swap_TASK_JUDGE.json.gz`: the same comparisons with the two answers in the opposite order.
- `chat_models/judge_JUDGE_BLOCK.json.gz`: `logp_AB` has, for each pair of models, 100 battles in two orders. The battles, their texts and
  the human votes are public; `protocol_arena/arena.py select FOLDER` reads them and gives the battles and the first order in the same sequence.
  The chat models have the labels of `results/chatbot_arena`.
- `live_run/live.jsonl`: outcomes of all trials (V vote, T test; +, - or 0 for no preference), decisions, times and numbers of tokens.

## What is not here
The written answers of the models are left out, because the models have different licences. The programs in `release/kaggle/lm_verdicts` produce
them again (greedy decoding). Human ratings, votes and benchmarks are read from their public addresses.

## Check
`python -B research/checks/check52_raw_data.py` computes the laws of all instruments and the results of the live run from these files and
compares them with the saved results (a few seconds). `protocol_lm/silent_lm.py`, `protocol_confirm/confirm.py` and `protocol_live/live.py`
read the files as they are; `first_models` and `new_models` hold both orders in one folder, which is given twice.
