"""Does one additional trial replace feedback when people compare large chat models?  Analysis of PROTOCOL.md in this folder, with the engines of the earlier protocols.
usage: python arena.py select FOLDER                                   reads two public sets of human votes, chooses pairs of models and battles, writes votes.json and texts.json.gz; prints numbers of battles and nothing about the votes
       python arena.py final VOTES.json TEXTS.json.gz FOLDER OUT.json  (once; needs FREEZE.json; FOLDER holds the files of worker_arena.py)
A battle is one question, the answers of two chat models and the vote of the person who asked: for one of the two answers or for neither (a tie, or both bad).
Test: the human vote of a random battle of the pair.  Vote: the majority of a judge's preferences on m random battles of the pair; a preference counts only if it is the same in both orders of the answers.
Designs are learned from the battles of 2023 (set `learning`) and applied unchanged to those of 2025 (set `test`)."""
import collections, glob, gzip, hashlib, json, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", *d.split("/")) for d in ("protocol_lm", "protocol_confirm", "protocol_human", "protocol_stopping", "protocol_long", "release/kaggle")]
SETS = dict(learning=("lmarena-ai/arena-human-preference-55k", "18c298340948c0e7f7727399fd459cca6ce0ca6f"), test=("lmarena-ai/arena-human-preference-140k", "6322995ab34d7c2693e3f47dd13fa5caa0789a74"))
QUESTION, ANSWER = 2000, 3000                      # longest texts in characters: the judges read every text in full
JUDGED, BLOCKS, BLOCK, ENOUGH = 100, 19, dict(learning=3, test=6), 10          # judged battles of a pair; blocks of pairs; pairs of a block; fewest blocks for an analysis
SEED, MARGIN, JUDGES = 0x1354c15, .02, ("Phi-4-mini-instruct", "Qwen3-4B")
TITLE = "chat models of 2025"

# ---------------------------------------------------------------- choice of pairs and battles
def battles(key):
    """(id, model, model, question, answer, answer, vote) for every battle with one question; vote 1 or -1 for the first or the second model, 0 for neither"""
    from datasets import load_dataset
    d = load_dataset(SETS[key][0], split="train", revision=SETS[key][1]); col = lambda *c: zip(*[d[x] for x in c]); text = lambda c: c if isinstance(c, str) else "".join(z.get("text") or "" for z in c)
    if key == "learning":
        for i, a, b, q, x, y, u, v, t in col("id", "model_a", "model_b", "prompt", "response_a", "response_b", "winner_model_a", "winner_model_b", "winner_tie"):
            q, x, y = (json.loads(z) for z in (q, x, y)); assert sorted((u, v, t)) == [0, 0, 1]
            if len(q) == len(x) == len(y) == 1: yield str(i), a, b, q[0] or "", x[0] or "", y[0] or "", u - v
    else:
        for i, a, b, x, y, w in col("id", "model_a", "model_b", "conversation_a", "conversation_b", "winner"):
            if [z["role"] for z in x] == [z["role"] for z in y] == ["user", "assistant"] and text(x[0]["content"]) == text(y[0]["content"]): yield str(i), a, b, text(x[0]["content"]), text(x[1]["content"]), text(y[1]["content"]), dict(model_a=1, model_b=-1, tie=0, both_bad=0)[w]

def choose(B, key):
    """the pairs with the most battles whose texts are not empty and not too long, in this order (equal numbers: by name); every battle is seen from the model whose name comes first"""
    P = collections.defaultdict(list)
    for i, a, b, q, x, y, v in B:
        q, x, y = q.strip(), x.strip(), y.strip()
        if a != b and 0 < len(q) <= QUESTION and 0 < min(len(x), len(y)) and max(len(x), len(y)) <= ANSWER: P[min(a, b), max(a, b)].append((i, q, x, y, v) if a < b else (i, q, y, x, -v))
    order = sorted(P, key=lambda p: (-len(P[p]), p))[:BLOCKS * BLOCK[key]]; assert len(order) == BLOCKS * BLOCK[key] and len(P[order[-1]]) >= JUDGED, "too few pairs with enough battles"; return [(p, sorted(P[p])) for p in order], sum(map(len, P.values())), len(P)

def select(folder):
    texts, votes = [[] for _ in range(BLOCKS)], {}; os.makedirs(folder, exist_ok=True)
    for key in SETS:
        C, usable, pairs = choose(battles(key), key); votes[key] = []
        for n, ((a, b), L) in enumerate(C):
            rng = random.Random("%d-%s-%s-%s" % (SEED, key, a, b)); pick = rng.sample(range(len(L)), JUDGED); k = n // BLOCK[key]; votes[key].append(dict(a=a, b=b, block=k, ids=[z[0] for z in L], votes=[z[4] for z in L]))
            texts[k].append(dict(set=key, a=a, b=b, items=[[*L[i][:4], int(rng.random() < .5)] for i in pick]))                                    # id, question, answer of a, answer of b, 1 if the answer of b comes first in the first order
        n = [len(L) for _, L in C]; names = collections.Counter(z for p, _ in C for z in p); print("SET", key, SETS[key], "| usable battles", usable, "in", pairs, "pairs | chosen", len(C), "pairs of", len(names), "models with", sum(n), "battles, per pair smallest %d median %g largest %d" % (min(n), np.median(n), max(n)), "| judged", len(C) * JUDGED, "| pairs of every model", dict(names.most_common()), flush=True)
    json.dump(votes, open(os.path.join(folder, "votes.json"), "w"))
    with open(os.path.join(folder, "texts.json.gz"), "wb") as f: f.write(gzip.compress(json.dumps(texts).encode(), 6, mtime=0))
    for f in ("votes.json", "texts.json.gz"): print(sha(os.path.join(folder, f)), os.path.getsize(os.path.join(folder, f)), f)

def sha(f): return hashlib.sha256(open(f, "rb").read()).hexdigest()

# ---------------------------------------------------------------- laws
def preferences(z, first):
    """battles x 2 orders x log-probabilities of A and B -> 1 or -1 if the judge prefers the answer of the first or the second model in both orders, otherwise 0"""
    d = np.sign(z[..., 0] - z[..., 1]) * np.where(np.stack([first, 1 - first], 1) == 1, -1, 1); return np.where(d[:, 0] == d[:, 1], d[:, 0], 0).astype(int)

def judged(texts, folder):
    """judge -> {(set, model, model): {id of the battle: preference}} for the blocks that all judges completed; number of these blocks"""
    F = {j: {} for j in JUDGES}
    for f in sorted(glob.glob(os.path.join(folder, "judge_*.json.gz"))): x = json.load(gzip.open(f, "rt")); F[x["judge"].split("/")[-1]][x["block"]] = x
    common = sorted(set.intersection(*[set(x) for x in F.values()])); assert common == list(range(len(common))), common; out = {j: {} for j in JUDGES}
    for j in JUDGES:
        for k in common:
            z = np.array(F[j][k]["logp_AB"]); assert z.shape == (len(texts[k]), JUDGED, 2, 2) and np.isfinite(z).all() and F[j][k]["pairs"] == [[p["set"], p["a"], p["b"]] for p in texts[k]]
            for p, y in zip(texts[k], z): out[j][p["set"], p["a"], p["b"]] = dict(zip([i[0] for i in p["items"]], preferences(y, np.array([i[4] for i in p["items"]])).tolist()))
    return out, len(common)

def rows(votes, J):
    """one row for every judge and every pair with a clear winner, seen from the model that people preferred in more battles"""
    out = []
    for j in J:
        for key in SETS:
            for p in votes[key]:
                if (key, p["a"], p["b"]) not in J[j]: continue
                a, b, v, u = p["a"], p["b"], np.array(p["votes"]), np.array(list(J[j][key, p["a"], p["b"]].values())); n, W, L, w, l = len(v), int((v > 0).sum()), int((v < 0).sum()), float((u > 0).mean()), float((u < 0).mean())
                if abs(W - L) < MARGIN * n: continue
                if W < L: a, b, W, L, w, l = b, a, L, W, l, w
                out.append(dict(group=j, task=key, a=a, b=b, items=n, gap=(W - L) / n, w=w, l=l, q=(W + L) / n, e=L / (W + L)))
    return out

def describe(votes, J, R):
    """what the instruments are like; nothing of this enters a decision"""
    q3 = lambda x: "/".join("%.3f" % z for z in np.quantile(x, [.1, .5, .9])); out = {}
    for key in SETS:
        for j in J:
            r = [x for x in R if x["task"] == key and x["group"] == j]; human = {(p["a"], p["b"]): dict(zip(p["ids"], p["votes"])) for p in votes[key]}; both = np.array([(v, human[k[1:]][i]) for k, z in J[j].items() if k[0] == key for i, v in z.items()]); clear = both[(both != 0).all(1)]
            d = out[key + ", " + j] = dict(pairs=len(r), models=len({z for x in r for z in (x["a"], x["b"])}), battles=sum(x["items"] for x in r), judged=len(both), silent=float((both[:, 0] == 0).mean()), neither=float((both[:, 1] == 0).mean()), agreement=float((clear[:, 0] == clear[:, 1]).mean()), misleading=sum(x["w"] <= x["l"] for x in r))
            print(key, j, json.dumps(d), "| 10, 50, 90%% quantiles: margin of the human votes %s, q %s, e %s, share of votes %s, their accuracy %s" % tuple(q3(z) for z in zip(*[(x["gap"], x["q"], x["e"], x["w"] + x["l"], x["w"] / max(x["w"] + x["l"], 1e-9)) for x in r])), flush=True)
    return out

# ---------------------------------------------------------------- analysis
def contributions(groups):
    """effects of learned feedback in pairs whose votes mislead (w <= l) and in the others"""
    import describe_long as E, lm_core as L; out = {}
    with ProcessPoolExecutor() as pool:
        for title, parts in groups.items():
            for N in E.SLOTS: out["%s, %d slots" % (title, N)] = E.describe(list(pool.map(E.setting, [(k, m, None, N, p) for k, p in parts.items() for m in L.M_LIST])), "%s, %d slots" % (title, N))
    return out

def analyse(R):
    import confirm as C, stopping as P, long_runs as V, silent_analysis as A
    pick = lambda key, j: [r for r in R if r["task"] == key and r["group"] == j]; judges = sorted({r["group"] for r in R}); parts = {j: [(pick("learning", j), pick("test", j))] for j in judges}; once = {j: [tuple([A.broken(r) for r in x] for x in p[0])] for j, p in parts.items()}; every = lambda G: [r for p in G.values() for r in p[0][1]]; G = P.limit({TITLE: parts})
    out = dict(slots=C.run(TITLE, every(parts), parts), once=C.run(TITLE + ", judges asked once", every(once), once), stopping=P.run(G), length=V.run(G, "length"), pairs=contributions(G)); out["decisions"] = decisions(out); return out

def decisions(out):
    """the predictions of PROTOCOL.md; anything that is missing counts as failed"""
    from stopping import LIMIT
    one, a = (lambda: out["slots"]["summary"]["8"]), (lambda k: out["slots"]["average"]["8"]["difference"][k]["ci"]); s = lambda: out["stopping"][TITLE]["at the error of 9 at once"]; within = lambda c, x: -x < c[0] and c[1] < x; share = lambda k: out["pairs"][TITLE + ", 64 slots"]["classes"][k]; effect = lambda k: abs(share(k)["fixed"] - share(k)["adaptive"])
    F = dict(A1_one_more_trial_replaces_feedback_in_95_per_cent=lambda: one()["helps"] > 0 and one()["one_is_enough"] >= .95, A2_learned_nine_at_once_err_less_than_eight_adaptive=lambda: a("adaptive_minus_fixed_plus_1")[0] > 0, A3_learned_feedback_is_worth_less_than_half_a_point=lambda: within(a("fixed_minus_adaptive"), .5),
             A4_stopping_saves_more_than_a_quarter=lambda: all(s()["saves_per_cent"][k]["ci"][0] > 25 for k in ("order", "simple")), A5_choosing_changes_this_by_less_than_a_quarter_of_a_slot=lambda: within(s()["saved_by_choosing"]["ci"], .25),
             A6_effects_at_64_slots_come_from_misleading_votes=lambda: within(share("votes help")["contribution"]["ci"], .5) and effect("votes mislead") > effect("votes help"), A7_best_common_feedback_is_worth_less_than_a_tenth_of_the_slots=lambda: all(out["length"][TITLE + LIMIT]["lengths"][str(N)]["worth"]["ci"][1] < N / 10 for N in (16, 32, 64)))
    d = {}
    for k, h in F.items():
        try: d[k] = bool(h())
        except (KeyError, IndexError, TypeError): d[k] = False
    return d

def final(votes, texts, folder, target):
    fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "the final analysis has already been run"
    for f, h in fr["sha256"].items(): assert sha(os.path.join(here, "..", f)) == h, f"{f} differs from the frozen file"
    for f, h in fr["inputs"].items(): assert sha(dict(zip(("votes.json", "texts.json.gz"), (votes, texts)))[f]) == h, f"{f} differs from the frozen input"
    votes, texts = json.load(open(votes)), json.load(gzip.open(texts, "rt")); J, blocks = judged(texts, folder); print("blocks completed by all judges:", blocks, "of", len(texts), flush=True); assert blocks >= ENOUGH, "too few blocks"
    R = rows(votes, J); note = describe(votes, J, R); out = dict(analyse(R), blocks=blocks, instruments=note, rows=R); json.dump(out, open(target, "w")); print("DECISIONS", json.dumps(out["decisions"], indent=1), flush=True)

if __name__ == "__main__": t = time.time(); {"select": select, "final": final}[sys.argv[1]](*sys.argv[2:]); print("seconds %.0f" % (time.time() - t))
