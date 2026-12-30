"""Supplementary Proposition 19.17.  Where it is optimal to ask for votes until one arrives and only for confirmations from then on (s < 1, no dominance, q >= s q_c), let a_j be the error of one arrived vote
and j confirmations and f_k that of k scheduled votes and k+1 confirmations.  If f_k <= sum_{t=1..k} s(1-s)^(t-1) a_{k+1-t} + (1-s)^k (1-p)   (C_k), then k votes and n confirmations, fixed in advance, are at
least as good as the best adaptive design with n trials for every n > k, and k additional trials are enough at every n.
exact   rational arithmetic from the definitions (Bellman recursion for the adaptive optimum, all fixed schedules by recursion; neither the coupling nor the waiting rule is used), random laws at 1 to 6 trials,
        many of them within 0.01-10% above s q_c: the smallest k with (C_k); the claim; the closed form of (C_1); "exactly one trial" if (C_1) holds; and that k+1 confirmations with an error of at most 1-p imply (C_k)
long    double precision, random laws at every horizon up to 80
grid    the 332 held-out triples (p, q, e) with q >= q_c when every trial fails with probability 1-s: smallest k with (C_k), and the number of additional trials that is really needed at 2 to 12 trials
usage: python check37_parallel_replacement.py exact [DRAWS [SEED]] | long [DRAWS [SEED]] | grid | all        (`all` writes check37_parallel_replacement.json; about half a minute on 6 cores)"""
import json, math, os, random, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Fr
from functools import lru_cache
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from check29_critical_availability import critical
from check32_silent_votes import heldout
from check35_trials_saved import errors, extra, walk

def exact_errors(s, p, q, e, n):
    r = 1 - p; lam, mu = p / r, (1 - e) / e; end = lru_cache(None)(lambda i, j: min(lam ** i * mu ** j, Fr(1)))
    N = lambda f, i, j, a=s: a * (r * f(i + 1, j) + p * f(i - 1, j)) + (1 - a) * f(i, j); E = lambda f, i, j: q * (e * f(i, j + 1) + (1 - e) * f(i, j - 1)) + (1 - q) * f(i, j)
    @lru_cache(None)
    def g(t, i, j): return end(i, j) if t == 0 else min(N(lambda a, b: g(t - 1, a, b), i, j), E(lambda a, b: g(t - 1, a, b), i, j))
    @lru_cache(None)
    def f(m, k, i, j): return N(lambda a, b: f(m - 1, k, a, b), i, j) if m else E(lambda a, b: f(0, k - 1, a, b), i, j) if k else end(i, j)
    return [g(t, 0, 0) / 2 for t in range(n + 1)], lambda m, k: f(m, k, 0, 0) / 2, lambda j: N(lambda a, b: f(0, j, a, b), 0, 0, Fr(1)) / 2

def condition(k, s, r, a, f): return f(k, k + 1) <= sum(s * (1 - s) ** (t - 1) * a(k + 1 - t) for t in range(1, k + 1)) + (1 - s) ** k * r
def closed(s, p, q, e): r = 1 - p; return (1 - s) * ((p - r) - q * (2 - q) * (1 - 2 * e)) <= 2 * s * q * ((1 - q) * (r - e) + q * e * (1 - e) * (p - r))

def exact(draws=150, seed=1):
    rng = random.Random(seed); c = dict(laws=0, comparisons=0, one_trial=0, close=0, dominated=0); ks = {}
    while c["laws"] < draws:
        p = Fr(rng.randint(52, 97), 100); r = 1 - p; e = r * Fr(rng.randint(1, 99), 100); s = Fr(rng.randint(20, 99), 100); near = rng.random() < 1 / 3; qc = critical(float(p), float(e), math)[0]
        x = Fr(round(10 ** 6 * qc * (1 + 10 ** rng.uniform(-4, -1))), 10 ** 6) if near else Fr(rng.randint(1, 1000), 1000); q = s * x
        if float(x) < qc * (1 + 1e-9) or q * (1 - 2 * e) >= s * (p - r): continue
        n = rng.randint(3, 6); ad, f, a = exact_errors(s, p, q, e, n); assert a(0) == r
        k = next((k for k in range(1, 7) if condition(k, s, r, a, f)), None); assert condition(1, s, r, a, f) == closed(s, p, q, e)
        if k is None: continue                                            # longer schedules are left to `long`
        d = next((j for j in range(1, 9) if f(0, j) <= r), None)          # d confirmations err at most as often as one arrived vote: then (C_{d-1})
        if d is not None: assert d - 1 >= k and condition(d - 1, s, r, a, f); c["dominated"] += 1
        for t in range(1, n + 1):
            if t > k: assert f(k, t) <= ad[t]
            assert min(f(m, t + k - m) for m in range(t + k + 1)) <= ad[t]; c["comparisons"] += 1
            if t > 1: assert min(f(m, t - m) for m in range(t + 1)) > ad[t]       # so that at least one additional trial is needed
        c["laws"] += 1; c["one_trial"] += k == 1; c["close"] += near; ks[k] = ks.get(k, 0) + 1
    return dict(c, k=ks)

def curves(s, p, q, e, top, K):
    """a(j) for j <= top+K and f(m, j) for m <= K, in double precision"""
    r = 1 - p; N = top + K + 1; L = np.arange(-N, N + 1) * math.log((1 - e) / e); E = walk(q, e, N); la = math.log(p / r); H = {i: E @ np.exp(np.clip(np.minimum(i * la + L, 0), -700, 0)) / 2 for i in range(-K - 1, K + 2)}
    V = walk(s, r, K + 1); one = r * H[1] + p * H[-1]; return one, lambda m, j: sum(V[m, K + 1 + i] * float(H[i][j]) for i in range(-m, m + 1))

def certified(s, p, q, e, K=12):
    one, f = curves(s, p, q, e, 2, K); return next((k for k in range(1, K + 1) if f(k, k + 1) <= (sum(s * (1 - s) ** (t - 1) * one[k + 1 - t] for t in range(1, k + 1)) + (1 - s) ** k * (1 - p)) * (1 + 1e-13)), None)

def long(draws=500, seed=1):
    rng = np.random.default_rng(seed); top = 80; done = 0; worst = -1.; big = {}; n8 = one8 = 0
    while done < draws:
        p = rng.uniform(.505, .985); r = 1 - p; e = float(np.exp(rng.uniform(math.log(1e-5), math.log(r)))) if rng.random() < .5 else rng.uniform(.001, 1) * r; s = rng.uniform(.05, .999); q = rng.uniform(.1, 1) * min(1, s * (2 * p - 1) / (1 - 2 * e))
        if q < s * critical(p, e, math)[0] or q * (1 - 2 * e) >= s * (2 * p - 1): continue
        k = certified(s, p, q, e); done += 1; big[k] = big.get(k, 0) + 1; n8 += s >= .8; one8 += s >= .8 and k == 1; assert (k == 1) == closed(s, p, q, e)
        if k is None: continue
        one, f = curves(s, p, q, e, top, k); A = [.5]
        for n in range(1, top + 1): A.append(s * one[n - 1] + (1 - s) * A[-1])                                                                          # the waiting rule: optimal by Corollary 19.14
        if done < 6:
            ad, _ = errors(s, p, q, e, 12, 0); assert max(abs(x / 2 - y) for x, y in zip(ad, A)) < 1e-12                                                    # and by backward induction
        for n in range(k + 1, top + 1): z = float(f(k, n) / A[n] - 1); worst = max(worst, z); assert z < 1e-11, (s, p, q, e, k, n, z)
    return done, worst, big, n8, one8

def grid_row(s):
    T = [(p, q, e) for p, q, e in heldout() if q >= critical(p, e, math)[0]]; K = []; M = []
    for p, q, e in T: k = certified(s, p, s * q, e); K.append(k); ad, fx = errors(s, p, s * q, e, 12, k); m = max(extra(ad, fx, n) for n in range(2, 13)); assert 1 <= m <= k; M.append(m)
    return dict(s=s, triples=len(T), certified={str(k): K.count(k) for k in sorted(set(K))}, needed_2_to_12={str(m): M.count(m) for m in sorted(set(M))})

def add(ds):
    out = {}
    for d in ds:
        for k, v in d.items(): out[str(k)] = out.get(str(k), 0) + v
    return {k: out[k] for k in sorted(out)}
def run(what, draws=None, seed=1):
    W = 6
    with ProcessPoolExecutor(W) as pool:
        if what == "exact": R = list(pool.map(exact, [(draws or 900) // W] * W, range(seed, seed + W))); out = dict({k: sum(x[k] for x in R) for k in R[0] if k != "k"}, k=add([x["k"] for x in R]))
        elif what == "long": R = list(pool.map(long, [(draws or 3000) // W] * W, range(seed, seed + W))); out = dict(laws=sum(x[0] for x in R), horizons=80, largest_relative_excess=max(x[1] for x in R), k=add([x[2] for x in R]), laws_with_s_from_08=int(sum(x[3] for x in R)), of_these_k_1=int(sum(x[4] for x in R)))
        else: out = list(pool.map(grid_row, (.95, .9, .8, .65, .5)))
    for x in out if what == "grid" else [out]: print(what + ":", x)
    return out

if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    if a[0] == "all": json.dump({w: run(w) for w in ("exact", "long", "grid")}, open(os.path.join(HERE, "check37_parallel_replacement.json"), "w"), indent=1); print("PASS")
    else: run(a[0], *map(int, a[1:])); print("PASS")
