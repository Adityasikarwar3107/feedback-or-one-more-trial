"""Feedback in comparisons of small language models: exact evaluation from recorded model outputs.

Data (made by release/kaggle/lm_verdicts/worker.py): for every ordered-by-list pair of 13 contestants, pass/fail of both models on every
benchmark item, and on 300 items a blind A/B preference of two judge models that are not contestants.
Truth of a pair: the model with the larger accuracy on the whole benchmark.  Pairs whose accuracies differ by less than MARGIN are left out.
Instruments, one slot each:
  E(test)   draw one item with its reference answer and score both models.  If exactly one passes, E flags that model; otherwise it is silent.
  N(judge)  draw m items without reference and let the judge compare the two responses on each; report the majority (m odd).
m is the number of judge calls that cost as much as one reference-checked item.  All items are drawn independently with replacement, so the
law of every instrument is known exactly for every pair: q = share of discordant items, e = share of those that favour the worse model,
p_1 = share of judged items on which the judge prefers the better model, p_m = binomial majority of m votes.
Every misranking probability below is computed exactly from these laws; no simulation is used.
"""
import glob, gzip, json, math, os
from math import comb
import numpy as np
MARGIN = 0.02
N_LIST = [4, 8, 16, 32]
M_LIST = [1, 3, 5, 9, 15, 25]
TIE = 1e-12

# ---------------------------------------------------------------- designs for nominal parameters
def advantage(p, q, e, n):
    """D_t / min(1,x) on net counts |i|,|j| <= n+1, for t=1..n (scaled by the smaller mass, so entries stay in range)"""
    r = 1 - p; u, v = math.log(p / r), math.log((1 - e) / e); W = n + 1; I = np.arange(-W - 1, W + 2)
    s = I[:, None] * u + I[None, :] * v; a = np.abs(s); lr = lambda d: np.exp(np.minimum(s + d, 0) - np.minimum(s, 0))     # min(1,x')/min(1,x)
    rho = np.exp(np.minimum(a, 700)); D = q * np.maximum((1 - e) - e * rho, 0) - np.maximum(p - r * rho, 0); out = {1: D}
    sh = lambda A, k, ax: np.roll(A, -k, ax)                                    # value at the neighbour k steps up; the rim is never used
    wu, wd, wup, wdn = lr(v), lr(-v), lr(u), lr(-u)
    for t in range(2, n + 1):
        P, M = np.maximum(D, 0), np.maximum(-D, 0)
        D = (1 - q) * P + q * e * wu * sh(P, 1, 1) + q * (1 - e) * wd * sh(P, -1, 1) - r * wup * sh(M, 1, 0) - p * wdn * sh(M, -1, 0); out[t] = D
    return out, W + 1

def loss_table(u, v, W):
    s = np.arange(-W, W + 1)[:, None] * u + np.arange(-W, W + 1)[None, :] * v; return np.where(s < -1e-9, 1.0, np.where(s > 1e-9, 0.0, 0.5))

def fixed_errors(p, q, e, n, u=None, v=None):
    """error of every fixed count k=0..n of tests, deciding by the sign of the nominal log odds"""
    r = 1 - p; u = math.log(p / r) if u is None else u; v = math.log((1 - e) / e) if v is None else v; out = []; d = np.array([1.0])
    for k in range(n + 1):
        a = n - k; w = np.array([comb(a, x) * p ** x * r ** (a - x) for x in range(a + 1)])
        s = (2 * np.arange(a + 1) - a)[:, None] * u + np.arange(-k, k + 1)[None, :] * v
        out.append(float(w @ np.where(s < -1e-9, 1.0, np.where(s > 1e-9, 0.0, 0.5)) @ d))
        z = np.zeros(2 * k + 3); z[1:-1] += (1 - q) * d; z[2:] += q * (1 - e) * d; z[:-2] += q * e * d; d = z
    return np.array(out)

def design(p, q, e, n):
    """use[t] = True where a test comes first with t slots left.  Nominal ties follow the best fixed schedule."""
    f = fixed_errors(p, q, e, n); k = int(np.flatnonzero(f <= f.min() + 1e-13)[0]); D, W = advantage(p, q, e, n)
    return {t: np.where(np.abs(D[t]) <= TIE, 2 * k >= n, D[t] > 0) for t in D}, W, k

def propagate(use, W, n, p, q, e, u, v):
    """exact misranking probability of an adaptive policy for arrays of true (p,q,e)"""
    p, q, e = (np.asarray(x, float)[:, None, None] for x in (p, q, e)); M = np.zeros((len(p), 2 * W + 1, 2 * W + 1)); M[:, W, W] = 1
    for t in range(n, 0, -1):
        A = M * use[t]; B = M - A; M = (1 - q) * A
        M[:, :, 1:] += (q * (1 - e) * A)[:, :, :-1]; M[:, :, :-1] += (q * e * A)[:, :, 1:]
        M[:, 1:] += (p * B)[:, :-1]; M[:, :-1] += ((1 - p) * B)[:, 1:]
    return (M * loss_table(u, v, W)).sum((1, 2))

def majority(p, m): return float(sum(comb(m, k) * p ** k * (1 - p) ** (m - k) for k in range(m // 2 + 1, m + 1)))

def rule(p, q, e):
    """verdict of Theorem 3 for one parameter triple"""
    r = 1 - p
    if p <= .5 or e >= .5: return "outside", float("nan")
    if e >= r - TIE: return "vote dominates", float("nan")                      # tolerance: 1-0.7 > 0.3 in floating point
    if q * (1 - 2 * e) >= p - r - TIE: return "test dominates", float("nan")
    c = math.log((p - q * (1 - e)) / (r - q * e)) / math.log(p / r); h = math.log((1 - e) / e) / math.log(p / r)
    if c > h - 1 + TIE or c >= 2 / 3: return "feedback helps", c
    if c <= .5 + TIE: return "feedback never helps", c
    D, W = advantage(p, q, e, 2); D2 = D[2]; ok = D2[W + 1, W] >= -TIE and D[1][W + 1, W - 1] >= -TIE and D2[W + 1, W - 1] >= -TIE
    return ("between: C1-C3 hold" if ok else "feedback helps"), c

# ---------------------------------------------------------------- data
def load(folder, task):
    J = lambda f: json.load(gzip.open(f, "rt")); G = {}
    for f in sorted(glob.glob(f"{folder}/gen_{task}_*.json.gz")): d = J(f); G[d["model"].split("/")[-1]] = np.array([r["ok"] for r in d["rows"]])
    V = {}
    for f in sorted(glob.glob(f"{folder}/judge_{task}_*.json.gz")):
        d = J(f); assert d["complete"], f; name = d["judge"].split("/")[-1]
        for (a, b, i, swap), (x, y) in zip(d["pairs"], d["logp_AB"]):
            first = .5 if x == y else float(x > y); V.setdefault(name, {}).setdefault((a, b), []).append(1 - first if swap else first)      # 1 = prefers a
    return G, {j: {k: float(np.mean(x)) for k, x in d.items()} for j, d in V.items()}

def pair_rows(G, V):
    rows = []
    for j, d in sorted(V.items()):
        for (a, b), pa in d.items():
            A, B = G[a], G[b]; gap = A.mean() - B.mean()
            if abs(gap) < MARGIN: continue
            x, y = (A, B) if gap > 0 else (B, A); up, dn = float((x > y).mean()), float((y > x).mean())
            rows.append(dict(judge=j, a=a, b=b, gap=abs(float(gap)), p1=pa if gap > 0 else 1 - pa, q=up + dn, e=dn / (up + dn)))
    return rows
