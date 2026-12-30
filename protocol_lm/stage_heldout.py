"""Held-out stage.  Runs once, after PROTOCOL.md, config.json and all code are frozen by SHA-256 (FREEZE.json).
usage: python stage_heldout.py FOLDER/heldout OUT.json"""
import collections, hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import lm_core as L, designs as D, population as P
here = os.path.dirname(os.path.abspath(__file__)); NAMES = ["adaptive", "fixed", "tests", "votes"]; TASKS = ("arc", "csqa")

def own(arg):
    """part A: verdict of Theorem 3 and largest gain at the pair's own law"""
    r, m = arg; g = {str(n): D.own_gain(r, m, n) for n in L.N_LIST}; name, c, _ = g["8"]
    return dict(judge=r["judge"], a=r["a"], b=r["b"], m=m, p=L.majority(r["p1"], m), verdict=name, c=None if c != c else c, gain={n: x[2] for n, x in g.items()})

def four(d, rows):
    """pairs x 4 errors in percent: learned adaptive, learned fixed, n tests ranked by passes, n judge reports ranked by votes"""
    n = d["n"]; X = P.evaluate(d, rows); F = np.array([[L.fixed_errors(p, q, e, n, 1.0, 1.0)[k] for k in (n, 0)] for p, q, e in P.laws(rows, d["m"])]); return 100 * np.concatenate([X, F], 1)

def learned(arg):
    """part B: designs learned on GSM8K, evaluated on the two held-out tasks together and separately"""
    j, m, n, dev, held = arg; d = P.learn([r for r in dev if r["judge"] == j], m, n); R = {t: [r for r in held[t] if r["judge"] == j] for t in TASKS}; X = {t: four(d, R[t]) for t in TASKS}; out = dict(judge=j, m=m, n=n, k=d["k"])
    for name, ts in (("both", TASKS), ("arc", ("arc",)), ("csqa", ("csqa",))):
        x = np.concatenate([X[t] for t in ts]); pairs = [(r["a"], r["b"]) for t in ts for r in R[t]]; models = sorted({z for q in pairs for z in q}); diff = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 2] - x[:, 1], x[:, 3] - x[:, 0]], 1); ci = np.array(D.dyadic(diff, pairs, models)).T
        out[name] = dict(rows=len(x), mean=dict(zip(NAMES, x.mean(0).tolist())), lower={k: dict(mean=float(diff[:, i].mean()), ci=ci[i].tolist(), better=int((diff[:, i] > 1e-9).sum()), worse=int((diff[:, i] < -1e-9).sum())) for i, k in enumerate(["adaptive_vs_fixed", "adaptive_vs_tests", "fixed_vs_tests", "adaptive_vs_votes"])})
    out["per_pair"] = {t: X[t].tolist() for t in TASKS}; return out

def main(folder, target):
    fr = json.load(open(os.path.join(here, "FREEZE.json")))
    for f, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, f), "rb").read()).hexdigest() == h, f"{f} differs from the frozen file"
    assert not os.path.exists(target), "the held-out stage has already been run"
    cfg = json.load(open(os.path.join(here, "config.json"))); held, res = {}, dict(tasks={})
    for t in TASKS:
        G, V = L.load(folder, t); held[t] = L.pair_rows(G, V); res["tasks"][t] = dict(items=len(next(iter(G.values()))), accuracy={k: float(v.mean()) for k, v in G.items()}, rows=held[t])
    with ProcessPoolExecutor() as pool:
        for t in TASKS:
            res["tasks"][t]["own"] = o = list(pool.map(own, [(r, m) for r in held[t] for m in L.M_LIST], chunksize=16)); print(t, "rows", len(held[t]), dict(collections.Counter(x["verdict"] for x in o)), flush=True)
        jobs = [(j, m, n, cfg["dev_rows"], held) for j in sorted({r["judge"] for r in held["arc"]}) for m in L.M_LIST for n in (4, 8, 16)]; res["learned"] = list(pool.map(learned, jobs))
    pr = next(x for x in res["learned"] if (x["judge"], x["m"], x["n"]) == (cfg["primary"]["judge"], cfg["primary"]["m"], cfg["primary_n"])); lo, hi = pr["both"]["lower"]["adaptive_vs_fixed"]["ci"]
    res["primary"] = dict({k: pr[k] for k in ("judge", "m", "n", "k", "both", "arc", "csqa")}, feedback_lowers_misranking=bool(lo > 0), difference_below_half_a_point=bool(-.5 < lo and hi < .5)); json.dump(res, open(target, "w")); print(json.dumps(res["primary"], indent=1))
if __name__ == "__main__": main(*sys.argv[1:3])
