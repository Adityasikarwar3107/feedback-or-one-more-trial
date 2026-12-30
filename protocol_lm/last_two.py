"""Secondary analysis of AMENDMENT_1.md: designs whose first n-2 slots are fixed in advance and whose last two slots react to the data.
As in population.py, each design is optimal in its class for the development pairs and is applied unchanged to the held-out pairs.
usage: python last_two.py FOLDER/heldout OUT.json      (after stage_heldout.py; needs config.json and FREEZE.json)"""
import hashlib, json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from math import comb
import numpy as np
import lm_core as L, designs as D, population as P
here = os.path.dirname(os.path.abspath(__file__)); TASKS = ("arc", "csqa")

def multiplicity(S): return np.array([comb(a + b, a) * comb(c + d + z, c) * comb(d + z, d) for a, b, c, d, z in S.tolist()], float)

def learn_last(rows, m, n, last=2):
    """best number of votes in the first batch and best policy for the last slots, for these pairs"""
    Z = P.laws(rows, m); S = P.states(n)[0]; up, dn = P.weight(S, Z).mean(0), P.weight(S, Z, -1).mean(0); V = np.minimum(up, dn) / 2; policy = {}
    for t in range(n - 1, n - last - 1, -1):
        c = P.succ(t); vote = V[c[:, 0]] + V[c[:, 1]]; test = V[c[:, 2]] + V[c[:, 3]] + V[c[:, 4]]; policy[t] = test < vote - 1e-15; V = np.minimum(vote, test)
    B = P.states(n - last)[0]; mult = multiplicity(B); votes = B[:, 0] + B[:, 1]; value = np.array([(mult * V)[votes == a].sum() for a in range(n - last + 1)])
    return dict(n=n, m=m, last=last, policy=policy, votes=int(np.argmin(value)), error=float(value.min()), start=mult * (votes == np.argmin(value)),
                decide=np.where(np.isclose(up, dn, rtol=1e-9, atol=0), .5, np.where(up > dn, 0., 1.)))

def evaluate_last(d, rows):
    """exact misranking probability of the learned design for each pair"""
    n, k = d["n"], d["last"]; Z = P.laws(rows, d["m"]); p, q, e = Z.T; c = [p, 1 - p, q * (1 - e), q * e, 1 - q]; M = P.weight(P.states(n - k)[0], Z) * d["start"]
    for t in range(n - k, n):
        s = P.succ(t); use = d["policy"][t]; new = np.zeros((len(Z), len(P.states(t + 1)[0])))
        for j in range(5): np.add.at(new.T, s[:, j], (M * (use if j > 1 else ~use) * c[j][:, None]).T)
        M = new
    return M @ d["decide"]

def critical(p, e):
    """critical availability q_c(p,e) of Theorem 3, for e < 1-p"""
    r = 1 - p; lam, mu = p / r, (1 - e) / e; al = 1 - e - e * lam; de = max(p * lam / mu - r, 0); k = lam ** 2 / mu; root = lambda a, b, c: 2 * c / (b + math.sqrt(b * b + 4 * a * c))
    q = [root(e * (1 - e) * (lam - 1) - al, al + p * (1 - 2 * e) - (1 - e) * de, p * (p - r)), de / (e * (lam - 1))]
    if k > 1: q.append(root(e * (al - lam + 1), e * (lam - 1) + de + r * (1 - e - e * k), de + r * (p - r * k)))
    return max(q)

def place(r, m):
    """q/q_c at the pair's own law (None where feedback is excluded because the vote is at or below one half or at least as reliable as a flag)"""
    p, e = min(L.majority(r["p1"], m), 1 - 1e-9), max(r["e"], 1e-6); return None if p <= .5 or e >= 1 - p else r["q"] / critical(p, e)

def job(arg):
    j, m, n, dev, held = arg; mine = [r for r in dev if r["judge"] == j]; full, two = P.learn(mine, m, n), learn_last(mine, m, n); rows = {t: [r for r in held[t] if r["judge"] == j] for t in TASKS}
    x = np.concatenate([np.column_stack([P.evaluate(full, rows[t]), evaluate_last(two, rows[t])]) for t in TASKS]) * 100; pairs = [(r["a"], r["b"]) for t in TASKS for r in rows[t]]
    diff = np.stack([x[:, 1] - x[:, 2], x[:, 2] - x[:, 0]], 1); ci = np.array(D.dyadic(diff, pairs, sorted({z for q in pairs for z in q}))).T
    return dict(judge=j, m=m, n=n, votes_in_batch=two["votes"], dev=dict(adaptive=100 * full["adaptive_error"], fixed=100 * float(full["fixed_errors"].min()), last_two=100 * two["error"]),
                heldout=dict(zip(("adaptive", "fixed", "last_two"), x.mean(0).tolist())), fixed_minus_last_two=dict(mean=float(diff[:, 0].mean()), ci=ci[0].tolist()), last_two_minus_adaptive=dict(mean=float(diff[:, 1].mean()), ci=ci[1].tolist()))

def main(folder, target):
    fr = json.load(open(os.path.join(here, "FREEZE.json")))
    for f, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, f), "rb").read()).hexdigest() == h, f"{f} differs from the frozen file"
    assert not os.path.exists(target), "this analysis has already been run"
    cfg = json.load(open(os.path.join(here, "config.json"))); held = {t: L.pair_rows(*L.load(folder, t)) for t in TASKS}
    with ProcessPoolExecutor() as pool: res = list(pool.map(job, [(j, m, n, cfg["dev_rows"], held) for j in sorted({r["judge"] for r in held["arc"]}) for m in L.M_LIST for n in (4, 8, 16)]))
    where = [dict(task=t, judge=r["judge"], a=r["a"], b=r["b"], m=m, ratio=place(r, m)) for t in TASKS for r in held[t] for m in L.M_LIST]; json.dump(dict(designs=res, own_law=where), open(target, "w"))
    for x in res:
        if x["n"] == 8: print(x["judge"], "m", x["m"], {k: round(v, 3) for k, v in x["heldout"].items()}, "fixed - last two", [round(z, 3) for z in (x["fixed_minus_last_two"]["mean"], *x["fixed_minus_last_two"]["ci"])], flush=True)
if __name__ == "__main__": main(*sys.argv[1:3])
