"""Descriptive, written after protocol_arena had been frozen: how many of the chosen battles of 2025 continue an earlier conversation, which the judges did not see, and their languages.
It prints numbers of battles and nothing about the votes, and it enters no decision.   usage: python arena_orders.py VOTES.json TEXTS.json.gz"""
import collections, gzip, json, sys
import numpy as np
from datasets import load_dataset
votes, texts = json.load(open(sys.argv[1])), json.load(gzip.open(sys.argv[2], "rt")); SET, REVISION = "lmarena-ai/arena-human-preference-140k", "6322995ab34d7c2693e3f47dd13fa5caa0789a74"
d = load_dataset(SET, split="train", revision=REVISION); keep = [c for c in ("evaluation_order", "language", "is_code", "evaluation_session_id") if c in d.column_names]; info = {str(i): z for i, *z in zip(d["id"], *[d[c] for c in keep])}; col = {c: k for k, c in enumerate(keep)}
chosen = {(p["a"], p["b"]): p["ids"] for p in votes["test"]}; judged = {(p["a"], p["b"]): [i[0] for i in p["items"]] for k in texts for p in k if p["set"] == "test"}; assert set(chosen) == set(judged) and all(set(judged[p]) <= set(chosen[p]) for p in chosen)
for name, P in (("chosen", chosen), ("judged", judged)):
    ids = [i for v in P.values() for i in v]; assert len(ids) == len(set(ids)); order = np.array([info[i][col["evaluation_order"]] for i in ids]); share = np.array([np.mean([info[i][col["evaluation_order"]] > 1 for i in v]) for v in P.values()])
    print(name, "battles", len(ids), "of", len(P), "pairs | place in the conversation 1, 2, 3, 4 or later:", [int((order == k).sum()) for k in (1, 2, 3)] + [int((order > 3).sum())], "| continue a conversation: %.4f, per pair smallest %.3f median %.3f largest %.3f" % ((order > 1).mean(), share.min(), np.median(share), share.max()))
    if "language" in col: n = collections.Counter(info[i][col["language"]] for i in ids); print("  languages", len(n), {k: round(v / len(ids), 4) for k, v in n.most_common(8)})
    if "is_code" in col: print("  about code %.4f" % np.mean([bool(info[i][col["is_code"]]) for i in ids]))
    if "evaluation_session_id" in col: print("  sessions", len({info[i][col["evaluation_session_id"]] for i in ids}))
for s in ("learning", "test"): L = np.array([[len(i[1]), len(i[2]), len(i[3])] for k in texts for p in k if p["set"] == s for i in p["items"]]); print(s, "judged battles", len(L), "| characters, median: question %d, answer %d" % (np.median(L[:, 0]), np.median(L[:, 1:])))
