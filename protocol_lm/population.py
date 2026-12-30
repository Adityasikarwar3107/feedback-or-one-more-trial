"""Best adaptive and best fixed design for a population of model pairs, each optimal in its class for the development pairs (equal weights, equal
prior on the two orders).  A history is summarised by the counts (a+, a-, b+, b-, b0): judge reports for and against the first model, tests passed
by the first model only, by the second only, and silent tests.  Values are path probabilities, so no multiplicities enter the recursion.
Both classes use the same decision rule (larger posterior mass), and both are then evaluated exactly on other pairs without any refitting."""
from functools import lru_cache
from math import comb
import numpy as np
import lm_core as L

@lru_cache(None)
def states(t):
    """all count vectors with total t, their index, and the index at level t+1 of the five successors"""
    S = [(a, b, c, d, t - a - b - c - d) for a in range(t + 1) for b in range(t + 1 - a) for c in range(t + 1 - a - b) for d in range(t + 1 - a - b - c)]
    return np.array(S), {s: i for i, s in enumerate(S)}

@lru_cache(None)
def succ(t):
    S, _ = states(t); nx = states(t + 1)[1]; return np.array([[nx[tuple(s + np.eye(5, dtype=int)[j])] for j in range(5)] for s in S])

def laws(rows, m): return np.array([[L.majority(r["p1"], m), r["q"], r["e"]] for r in rows])

def weight(S, Z, sign=1):
    """pairs x states: probability of one ordered history with these counts when the first (sign=1) or second (sign=-1) model is better"""
    p, q, e = Z[:, 0], Z[:, 1], Z[:, 2]; c = [p, 1 - p, q * (1 - e), q * e, 1 - q]
    if sign < 0: c = [c[1], c[0], c[3], c[2], c[4]]
    out = np.ones((len(Z), len(S)))
    for j in range(5): out *= np.power(np.clip(c[j], 0, 1)[:, None], S[:, j][None, :])
    return out

def learn(rows, m, n):
    """adaptive policy (True: test next) and best fixed number of tests for these pairs, with their mean errors on them"""
    Z = laws(rows, m); S = states(n)[0]; up, dn = weight(S, Z).mean(0), weight(S, Z, -1).mean(0); V = np.minimum(up, dn) / 2; policy = {}; end = V
    for t in range(n - 1, -1, -1):
        c = succ(t); vote = V[c[:, 0]] + V[c[:, 1]]; test = V[c[:, 2]] + V[c[:, 3]] + V[c[:, 4]]; policy[t] = test < vote - 1e-15; V = np.minimum(vote, test)
    k = S[:, 2] + S[:, 3] + S[:, 4]; mult = np.array([comb(a + b, a) * comb(c + d + z, c) * comb(d + z, d) for a, b, c, d, z in S.tolist()], float)
    fixed = np.array([(mult * end)[k == j].sum() for j in range(n + 1)]); decide = np.where(np.isclose(up, dn, rtol=1e-9, atol=0), .5, np.where(up > dn, 0., 1.))
    return dict(n=n, m=m, policy=policy, k=int(np.argmin(fixed)), decide=decide, mult=mult, tests=k, adaptive_error=float(V[0]), fixed_errors=fixed)

def evaluate(d, rows):
    """pairs x 2 exact misranking probabilities (adaptive, fixed) under the laws of these pairs"""
    n = d["n"]; Z = laws(rows, d["m"]); p, q, e = Z.T; c = [p, 1 - p, q * (1 - e), q * e, 1 - q]; M = np.ones((len(Z), 1))
    for t in range(n):
        s = succ(t); use = d["policy"][t]; new = np.zeros((len(Z), len(states(t + 1)[0])))
        for j in range(5): np.add.at(new.T, s[:, j], (M * (use if j > 1 else ~use) * c[j][:, None]).T)
        M = new
    f = weight(states(n)[0], Z) * d["mult"] * (d["tests"] == d["k"]); return np.stack([M @ d["decide"], f @ d["decide"]], 1)
