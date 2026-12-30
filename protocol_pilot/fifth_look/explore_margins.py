"""Exploration on the first data only: how cautious should the rule be that learns the number of tests from a pilot?   usage: python explore_margins.py FIRST SECOND lm_ties_heldout.json human_counts_ties.json OUT.json [FOLDER]
Every rule counts each report once and differs only in the number of tests.  "best": the smallest mean error on the pilot pairs.  "+x": the most even split whose mean error on the pilot pairs is at most x percentage points above the smallest one.
"x se": the most even split whose mean excess over the best one is at most x standard errors (over the pilot pairs).  Nine slots at once; the adaptive designs have eight."""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pilot as P
A, C, L = P.A, P.C, P.L; POINTS, ERRORS = (0, .25, .5, 1, 1.5, 2, 3, 4, 6), (.5, 1, 1.5, 2, 3)
RULES = ["+%g" % x for x in POINTS] + ["%g se" % x for x in ERRORS]; NAMES = ["even"] + RULES + ["table", "adaptive_count", "adaptive"]

def choose(E, n):
    """numbers of tests chosen by all rules (E: pilot pairs x numbers of tests)"""
    f = E.mean(0); i = int(np.argmin(f)); D = E - E[:, [i]]; se = D.std(0, ddof=1) / len(E) ** .5 if len(E) > 1 else np.zeros(n + 1); pick = lambda ok: int(min(np.flatnonzero(ok), key=lambda j: (abs(2 * j - n), -j)))
    return [pick(f <= f[i] + x / 100 + 1e-12) for x in POINTS] + [pick(D.mean(0) <= x * se + 1e-12) for x in ERRORS]

def job(arg):
    names, score, votes, test, m, sizes, draws, same = arg; n = P.SLOTS; Y = [A.law(r, m) for r in test]; W, V, F = P.weights(n + 1, Y), P.weights(n, Y), P.count(n + 1); E = 100 * W @ F; pair = np.array([(names.index(r["a"]), names.index(r["b"])) for r in test]) if same else None; out = {}
    for M_, k in sizes:
        total, seen = np.zeros((len(Y), len(NAMES))), np.zeros(len(Y), int)
        for who, items in P.sets(len(score), score.shape[1], M_, k, draws):
            free = ~np.isin(pair, who).any(1) if same else np.ones(len(Y), bool); Z = [A.law(r, m) for r in P.pilot_rows(score, votes, who, items)]
            if not Z or not free.any(): continue
            X = np.stack([E[:, j] for j in [P.even(n + 1)] + choose(P.weights(n + 1, Z) @ F, n + 1)] + [100 * W @ P.fixed(Z, n + 1)[0], 100 * V @ P.adaptive(Z, n, True), 100 * V @ P.adaptive(Z, n)], 1); total[free] += X[free]; seen[free] += 1
        out[M_, k] = total / seen[:, None]
    return out

def everything(arg):
    """learned from all learning pairs, 8 slots and one more; the last three columns: best table for the test pairs themselves with 8 and 9 slots, best adaptive design for them with 8"""
    m, parts = arg; X = []
    for a, b in parts:
        Z, Y = [A.law(r, m) for r in a], [A.law(r, m) for r in b]; n = P.SLOTS; V, W = P.weights(n, Y), P.weights(n + 1, Y); E = W @ P.count(n + 1); X.append(100 * np.stack([E[:, j] for j in [P.even(n + 1)] + choose(P.weights(n + 1, Z) @ P.count(n + 1), n + 1)] + [W @ P.fixed(Z, n + 1)[0], V @ P.adaptive(Z, n, True), V @ P.adaptive(Z, n), V @ P.fixed(Y, n)[0], W @ P.fixed(Y, n + 1)[0], V @ P.adaptive(Y, n)], 1))
    return np.concatenate(X)

def main(first, second, f, counts, target, folder=None):
    import human_ties as H; c = json.load(open(counts)); rows = json.load(open(f))["rows"]; dev = P.M.load(first + "/dev", second + "/dev", "gsm8k"); names, ok, votes = P.recorded(first + "/dev", second + "/dev"); judges = sorted(votes); by = lambda R, j: [r for r in R if r["group"] == j]; tasks = sorted({r["task"] for r in rows}); rows = [r for t in tasks for r in rows if r["task"] == t]
    half = [(H.rows(k, c[k + "/learn"]), H.rows(k, c[k + "/test"])) for k in H.H.DIMS]; people = P.human(counts, folder); full = {"judges": [[(by(dev, j), by(rows, j))] for j in judges], "translations": [[(H.rows("ende", c["ende"]), H.rows("zhen", c["zhen"]))]], "translations, exchanged": [[(H.rows("zhen", c["zhen"]), H.rows("ende", c["ende"]))]], "summaries": [half]}; out = dict(names=NAMES, all_pairs={}, pilots={})
    groups = {"judges, same benchmark": ([(*P.recorded(first + "/heldout", second + "/heldout", t), [r for r in rows if r["task"] == t], True) for t in tasks], judges), "judges, GSM8K": ([(names, ok, votes, rows, False)], judges), "translations": (people["translations"], ["raters"]), "summaries": (people["summaries"], ["raters"])}
    with ProcessPoolExecutor() as pool:
        for k, parts in full.items(): X = np.mean([x.mean(0) for x in pool.map(everything, [(m, p) for p in parts for m in L.M_LIST])], 0); out["all_pairs"][k] = X.tolist(); print("ALL", k, "|", " ".join("%s %.2f" % z for z in zip(NAMES + ["best 8", "best 9", "best adaptive 8"], X)), flush=True)
        for k, (sources, js) in groups.items():
            sizes = [(M_, i) for M_ in P.MODELS for i in P.ITEMS if all(M_ <= len(x[0]) - 4 * x[4] and i <= x[1].shape[1] for x in sources)]; R = list(pool.map(job, [(x[0], x[1], x[2][j], by(x[3], j), m, sizes, P.DRAWS, x[4]) for x in sources for j in js for m in L.M_LIST])); s = len(js) * len(L.M_LIST); print("PILOTS", k, NAMES)
            for z in sizes: X = np.mean([np.concatenate([R[i + s * h][z] for h in range(len(sources))]).mean(0) for i in range(s)], 0); out["pilots"].setdefault(k, {})["%d %d" % z] = X.tolist(); print("%s %d x %d |" % (k[:14], *z), " ".join("%.2f" % v for v in X), flush=True)
    json.dump(out, open(target, "w"), indent=1)
if __name__ == "__main__": t = time.time(); main(*sys.argv[1:]); print("seconds %.0f" % (time.time() - t))
