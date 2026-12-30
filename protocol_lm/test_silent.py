"""silent.py against brute force over all outcome sequences, against exact rational arithmetic and against Theorem 3 and Corollary 1"""
import itertools, random, sys
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
import silent as S, lm_core as L, population as P
rnd = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 7); w = dict.fromkeys(("majority", "population", "policy", "single", "rational", "engine"), 0.0); up = lambda k, x: w.__setitem__(k, max(w[k], abs(float(x))))
for _ in range(40):                                                                              # majority with ties: all outcomes of m items
    a = rnd.uniform(.05, .6); b = rnd.uniform(.05, .95 - a); m = rnd.choice([1, 3, 5]); s = g = 0
    for z in itertools.product((1, -1, 0), repeat=m):
        x = np.prod([a if y > 0 else b if y < 0 else 1 - a - b for y in z]); s += x * (sum(z) != 0); g += x * (sum(z) > 0)
    x = S.majority(a, b, m); up("majority", x[0] - s); up("majority", x[1] - g / s)
def one(z, y, sign): s, p, q, e = z; c = [s * p, s * (1 - p), 1 - s, q * (1 - e), q * e, 1 - q]; return c[y if sign > 0 else (1, 0, 2, 4, 3, 5)[y]]
def brute(Z, n, act=None, first=0, batch=0):
    """best error over all histories; act(history) forces an action, `batch` confirmations are fixed among the first `first` slots"""
    def V(h, a, b):
        if len(h) == n: return min(sum(a), sum(b)) / 2 / len(Z)
        go = lambda ys: sum(V(h + (y,), [x * one(z, y, 1) for x, z in zip(a, Z)], [x * one(z, y, -1) for x, z in zip(b, Z)]) for y in ys)
        if len(h) < first: return go((3, 4, 5) if len(h) < batch else (0, 1, 2))
        if act is not None: return go((3, 4, 5) if act(h) else (0, 1, 2))
        return min(go((0, 1, 2)), go((3, 4, 5)))
    return V((), [1.] * len(Z), [1.] * len(Z))
law = lambda: (rnd.choice([1., rnd.uniform(.2, .99)]), rnd.uniform(.45, .92), rnd.uniform(.05, .9), rnd.uniform(.02, .55))
for _ in range(10):
    Z = [law() for _ in range(3)]; n = rnd.choice([2, 3, 4]); D = S.learn(Z, n); seen = lambda ys: (lambda h: any(y in ys for y in h))
    up("population", D["adaptive"]["error"] - brute(Z, n)); up("population", D["fixed"]["error"] - min(brute(Z, n, None, n, k) for k in range(n + 1)))
    up("population", D["last_two"]["error"] - min(brute(Z, n, None, n - 2, k) for k in range(n - 1))); up("population", D["waiting"]["error"] - min(brute(Z, n, seen((0, 1))), brute(Z, n, lambda h: not seen((3, 4))(h))))
    x = S.evaluate(D, Z).mean(0)
    for i, k in enumerate(S.NAMES): up("policy", x[i] - D[k]["error"])
def rational(s, p, q, e, n):
    lam, mu = p / (1 - p), (1 - e) / e; mn = lambda i, j: min(lam ** i * mu ** j, F(1))
    @lru_cache(None)
    def g(t, i, j): return mn(i, j) if t == 0 else min(N(t, i, j), E(t, i, j))
    N = lambda t, i, j: s * ((1 - p) * g(t - 1, i + 1, j) + p * g(t - 1, i - 1, j)) + (1 - s) * g(t - 1, i, j)
    E = lambda t, i, j: q * (e * g(t - 1, i, j + 1) + (1 - e) * g(t - 1, i, j - 1)) + (1 - q) * g(t - 1, i, j)
    @lru_cache(None)
    def f(m, k, i, j):
        if m: return s * ((1 - p) * f(m - 1, k, i + 1, j) + p * f(m - 1, k, i - 1, j)) + (1 - s) * f(m - 1, k, i, j)
        return q * (e * f(0, k - 1, i, j + 1) + (1 - e) * f(0, k - 1, i, j - 1)) + (1 - q) * f(0, k - 1, i, j) if k else mn(i, j)
    @lru_cache(None)
    def wt(t, a): return mn(0, 0) if t == 0 else (1 - a[0]) * wt(t - 1, a) + a[0] * (a[1](t - 1))
    after = (lambda t: (1 - p) * f(0, t, 1, 0) + p * f(0, t, -1, 0)) if e < 1 - p else (lambda t: e * f(t, 0, 0, 1) + (1 - e) * f(t, 0, 0, -1)); return g(n, 0, 0) / 2, min(f(m, n - m, 0, 0) for m in range(n + 1)) / 2, wt(n, ((s if e < 1 - p else q), after)) / 2
count = {}
for _ in range(400):                                                                             # one law: double precision against rational arithmetic, and the two statements of the paper
    s, p, q, e = F(rnd.choice([100, rnd.randint(5, 99)]), 100), F(rnd.randint(52, 97), 100), F(rnd.randint(1, 100), 100), F(rnd.randint(1, 98), 200); n = rnd.randint(2, 7); z = tuple(map(float, (s, p, q, e))); a, f, t = rational(s, p, q, e, n); x = S.errors(*z, n)
    up("rational", x["adaptive"] - a); up("rational", x["fixed"] - f); up("rational", x["waiting"] - t); name, ratio = S.verdict(*z); count[name] = count.get(name, 0) + 1
    if ratio is not None and abs(ratio - 1) < 1e-9: continue
    if name in ("one instrument dominates", "fixed schedule is optimal"): assert a == f, (s, p, q, e, n)
    if name == "waiting for one report is optimal": assert a == t < f, (s, p, q, e, n)
    if name == "feedback helps beyond waiting": assert a < f, (s, p, q, e, n)
    if name == "feedback helps" and n in (4, 6): assert a < f, (s, p, q, e, n)
    if n <= 5: D = S.learn([z], n); [up("single", D[k]["error"] - x[k]) for k in ("adaptive", "fixed", "last_two")]; up("single", max(D["waiting"]["error"] - x["waiting"], 0))          # the learned rule is the better of the two
for _ in range(20):                                                                              # votes that always arrive: the frozen engine
    p, q, e = rnd.uniform(.53, .9), rnd.uniform(.02, .7), rnd.uniform(.01, .45); n = rnd.choice([4, 6, 8]); d = P.learn([dict(p1=p, q=q, e=e)], 1, n); x = S.errors(1., p, q, e, n); up("engine", x["adaptive"] - d["adaptive_error"]); up("engine", x["fixed"] - d["fixed_errors"].min())
print("largest differences", {k: "%.1e" % x for k, x in w.items()}, "| verdicts", count); assert max(w.values()) < 1e-11; print("PASS")
