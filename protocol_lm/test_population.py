"""population.py against brute force over all outcome sequences and, for one pair, against the engine of the paper"""
import itertools, random
import numpy as np
import lm_core as L, population as P
rnd = random.Random(4); w = [0, 0, 0]
def brute(Z, n, fixed=None):
    def w1(h, z, s):
        p, q, e = z; c = [p, 1 - p, q * (1 - e), q * e, 1 - q]
        if s < 0: c = [c[1], c[0], c[3], c[2], c[4]]
        return float(np.prod([c[y] for y in h])) if h else 1.0
    def V(h):
        if len(h) == n: return min(sum(w1(h, z, 1) for z in Z), sum(w1(h, z, -1) for z in Z)) / 2 / len(Z)
        a = lambda ys: sum(V(h + (y,)) for y in ys)
        return min(a((0, 1)), a((2, 3, 4))) if fixed is None else a((2, 3, 4) if len(h) < fixed else (0, 1))
    return V(())
for _ in range(12):
    rows = [dict(p1=rnd.uniform(.4, .9), q=rnd.uniform(.05, .6), e=rnd.uniform(.02, .6)) for _ in range(3)]; Z = [(r["p1"], r["q"], r["e"]) for r in rows]; n = rnd.choice([2, 3, 4]); d = P.learn(rows, 1, n)
    w[0] = max(w[0], abs(d["adaptive_error"] - brute(Z, n)), *[abs(d["fixed_errors"][k] - brute(Z, n, k)) for k in range(n + 1)]); x = P.evaluate(d, rows).mean(0)
    w[1] = max(w[1], abs(x[0] - d["adaptive_error"]), abs(x[1] - d["fixed_errors"].min()))
for _ in range(20):                                              # one pair: the model of the paper
    p, q, e = rnd.uniform(.53, .9), rnd.uniform(.02, .7), rnd.uniform(.01, .45); n = rnd.choice([4, 6, 8]); d = P.learn([dict(p1=p, q=q, e=e)], 1, n)
    use, W, k = L.design(p, q, e, n); a = L.propagate(use, W, n, [p], [q], [e], np.log(p / (1 - p)), np.log((1 - e) / e))[0]; w[2] = max(w[2], abs(a - d["adaptive_error"]), abs(L.fixed_errors(p, q, e, n) - d["fixed_errors"]).max())
print("against brute force %.1e | own evaluation %.1e | against the engine of the paper %.1e" % tuple(w)); assert max(w) < 1e-11
import designs as D                                             # the interval over models against a plain loop
rng = np.random.default_rng(1); M = list("abcde"); pairs = [(x, y) for i, x in enumerate(M) for y in M[i + 1:]]; val = rng.normal(size=(10, 2)); got = np.array(D.dyadic(val, pairs, M, 400, 9)); r = np.random.default_rng(9).multinomial(5, np.full(5, .2), size=400); z = []
for w in r:
    c = dict(zip(M, w)); s = sum(c[a] * c[b] for a, b in pairs)
    if s: z.append(sum(c[a] * c[b] * v for (a, b), v in zip(pairs, val)) / s)
assert abs(np.quantile(z, [.025, .975], axis=0) - got).max() < 1e-12 and abs(np.array(D.dyadic(val[:, 0], pairs, M, 400, 9)) - got[:, 0]).max() < 1e-12; print("interval over models: same as a plain loop")
