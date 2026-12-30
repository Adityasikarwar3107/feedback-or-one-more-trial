"""AMENDMENT_2.md: a judge's preference counts only if it is the same in both orders of the two answers.
usage: python silent_lm.py dev     FIRST/dev     SECOND/dev     config_ties.json
       python silent_lm.py heldout FIRST/heldout SECOND/heldout OUT.json            (once; needs FREEZE_TIES.json)
FIRST holds the files of v9_lm_verdicts, SECOND those of v9_lm_swap (same judges, pairs and items, opposite order)."""
import glob, gzip, hashlib, json, os, sys
import numpy as np
import lm_core as L, silent_analysis as A
here = os.path.dirname(os.path.abspath(__file__)); TASKS = {"dev": ("gsm8k",), "heldout": ("arc", "csqa")}; J = lambda f: json.load(gzip.open(f, "rt"))

def prefers(d):
    """(a, b, item) -> 1 if the judge prefers a, -1 if it prefers b, 0 for equal probabilities"""
    assert d["complete"]; return {(a, b, i): int(np.sign(x - y)) * (-1 if swap else 1) for (a, b, i, swap), (x, y) in zip(d["pairs"], d["logp_AB"])}

def load(first, second, task):
    """one row per judge and pair of models that differ by at least the margin, seen from the better model"""
    G = {}; rows = []
    for f in sorted(glob.glob(f"{first}/gen_{task}_*.json.gz")): d = J(f); G[d["model"].split("/")[-1]] = np.array([r["ok"] for r in d["rows"]])
    for f in sorted(glob.glob(f"{first}/judge_{task}_*.json.gz")):
        x, y = J(f), J(f"{second}/swap_{task}_" + os.path.basename(f).split("_", 2)[2]); assert x["judge"] == y["judge"] and all(p[:3] == q[:3] and p[3] + q[3] == 1 for p, q in zip(x["pairs"], y["pairs"], strict=True)); u, v = prefers(x), prefers(y); T = {}
        for (a, b, i), z in u.items(): T.setdefault((a, b), []).append((z > 0 and v[a, b, i] > 0, z < 0 and v[a, b, i] < 0))
        for (a, b), z in T.items():
            gap = G[a].mean() - G[b].mean(); w, l = np.mean(z, 0)
            if abs(gap) < L.MARGIN: continue
            if gap < 0: a, b, w, l = b, a, l, w
            up, dn = float((G[a] > G[b]).mean()), float((G[b] > G[a]).mean()); rows.append(dict(group=x["judge"].split("/")[-1], task=task, a=a, b=b, gap=abs(float(gap)), w=float(w), l=float(l), q=up + dn, e=dn / (up + dn)))
    return rows

def main(stage, first, second, target):
    for x in (first, second): assert os.path.basename(os.path.normpath(x)) == stage
    if stage == "heldout":
        fr = json.load(open(os.path.join(here, "FREEZE_TIES.json"))); assert not os.path.exists(target), "this analysis has already been run"
        for f, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, f), "rb").read()).hexdigest() == h, f"{f} differs from the frozen file"
    rows = [r for t in TASKS[stage] for r in load(first, second, t)]; judges = sorted({r["group"] for r in rows}); pick = lambda R, j: [r for r in R if r["group"] == j]
    dev = rows if stage == "dev" else json.load(open(os.path.join(here, "config_ties.json")))["dev_rows"]; own, res = A.run(rows, [(j, m, n, [(pick(dev, j), pick(rows, j))]) for j in judges for m in L.M_LIST for n in A.SLOTS]); A.show(own, res, [(j, (j,)) for j in judges])
    if stage == "dev": best = A.main_row(res, judges); json.dump(dict(main=dict(judge=best["name"], m=best["m"]), dev_rows=rows, dev_table=res), open(target, "w"), indent=1); print("MAIN", best["name"], best["m"], best["learning_gain"])
    else: best = A.main_row(res, judges); cfg = json.load(open(os.path.join(here, "config_ties.json")))["main"]; assert (best["name"], best["m"]) == (cfg["judge"], cfg["m"]); json.dump(dict(rows=rows, own=own, learned=res, main=best), open(target, "w")); print("MAIN", json.dumps(best, indent=1))
if __name__ == "__main__": main(*sys.argv[1:5])
