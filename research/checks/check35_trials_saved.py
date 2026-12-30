"""Corollary 2 (Supplementary Note 8): how many trials does feedback save?  m_n is the smallest number of additional trials with which the best fixed design has at most the error of the
best adaptive design with n trials.
limit   the two-plan example of Theorem 3 (a vote and a perfect confirmation of equal affinity A) at horizons up to 2^20: m_n, and m_n log(1/A)/n^(1/3) against {3 pi^2 arcosh^2(1/A)/8}^(1/3)
fallible a vote and a confirmation that errs with probability e > 0, at horizons up to 256, among them pairs of equal affinity: m_n and its growth relative to log n
random  random laws of two instruments at n = 2..12, half of them with votes that can be silent: distribution of m_n where feedback helps
        every m_n is also compared with the proved bound m_n <= n (n uses of each instrument reproduce every adaptive design)
exact   the same numbers in rational arithmetic from the definitions: the two-plan example with A = 4/5 up to 48 episodes, random laws of two instruments with at most 5 trials, and for these laws the
        bound m <= j for designs whose last j trials alone react
usage: python check35_trials_saved.py limit | fallible | exact | random [DRAWS [SEED]] | all        (`all` writes check35_trials_saved.json; about one minute on 6 cores)"""
import json, math, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")                                                     # the script runs its own processes
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REL = 1e-11

def extra(ad, fixed, n):
    """smallest m with fixed[n+m] <= ad[n], up to rounding"""
    m = 0
    while fixed[n + m] > ad[n] * (1 + REL): m += 1
    return m

# ---------------------------------------------------------------- the two-plan example
def limit(A, tops):
    h = math.acosh(1 / A); S = int(60 / h) + 40; n1 = max(tops); C = (3 * math.pi ** 2 * h * h / 8) ** (1 / 3); lA = -math.log(A)
    S = max(S, int(1.4 * C * n1 ** (1 / 3) / h) + 40)                                                  # beyond the moving boundary it is optimal to stop
    V = np.exp(-h * np.arange(S + 1)); pay = V.copy(); v = {}
    for t in range(1, n1 + 1):
        W = V.copy(); W[1:-1] = (V[:-2] + V[2:]) / 2; W[0] = V[1]; V = np.minimum(pay, W)
        if t in tops: assert V[-2] == pay[-2]; v[t] = float(V[0])
    def logfix(N):                                                                                     # log of the best fixed error times 2/A^N: the largest odd number of votes
        k = N if N % 2 else N - 1; j = np.arange(0, min((k - 1) // 2, int(60 / h) + 5) + 1); s = 2 * j + 1
        lg = math.lgamma; t = np.array([lg(k + 1) - lg((k + x) / 2 + 1) - lg((k - x) / 2 + 1) - k * math.log(2) for x in s.tolist()]) + math.log(2) - h * s
        return float(t.max() + math.log(np.exp(t - t.max()).sum()))
    out = []
    for n in tops:
        m = 0
        while -m * lA + logfix(n + m) > math.log(v[n]) + REL: m += 1
        out.append(dict(n=n, saved=m, per_cent=round(100 * m / n, 3), scaled=round(m * lA / n ** (1 / 3), 3)))
    return dict(A=A, bound=round(C, 4), rows=out)

# ---------------------------------------------------------------- two instruments with laws (s, p) and (q, e)
def walk(a, x, N):
    """rows k = 0..N: distribution of (reports for the wrong sign) - (reports for the right sign) after k uses, on -N..N"""
    P = np.zeros((N + 1, 2 * N + 1)); P[0, N] = 1
    for k in range(N):
        P[k + 1] = (1 - a) * P[k]; P[k + 1, 1:] += a * x * P[k, :-1]; P[k + 1, :-1] += a * (1 - x) * P[k, 1:]
    return P

def errors(s, p, q, e, n, more):
    """adaptive errors for 0..n trials and best fixed errors for 0..n+more trials (each times two)"""
    N = n + more; r = 1 - p; I = np.arange(-N, N + 1); L = I[:, None] * math.log(p / r) + I[None, :] * math.log((1 - e) / e); g = np.exp(np.clip(np.minimum(L, 0), -700, 0))
    K = walk(s, r, N) @ g @ walk(q, e, N).T; fixed = [min(K[k, M - k] for k in range(M + 1)) for M in range(N + 1)]
    ad = [1.]; f = g
    for _ in range(n):
        v = (1 - s) * f; v[1:-1] += s * (r * f[2:] + p * f[:-2]); c = (1 - q) * f; c[:, 1:-1] += q * (e * f[:, 2:] + (1 - e) * f[:, :-2]); f = np.minimum(v, c); ad.append(float(f[N, N]))
    return ad, fixed

def fallible(arg):
    name, p, q, e = arg; n = 256; more = 40; ad, fx = errors(1., p, q, e, n, more); r = 1 - p; A = max(2 * math.sqrt(p * r), 0); B = 1 - q + 2 * q * math.sqrt(e * (1 - e))
    hs = [8, 16, 32, 64, 128, 256]; return dict(name=name, p=p, q=q, e=e, affinities=[round(A, 4), round(B, 4)], saved={h: extra(ad, fx, h) for h in hs}, largest=max(extra(ad, fx, h) for h in range(2, n + 1)),
        log_ratio={h: round(math.log(fx[h] / ad[h]), 4) for h in hs})

def rand(draws, seed):
    rng = np.random.default_rng(seed); top = 12; H = {}
    for i in range(draws):
        p = rng.uniform(.51, .97); e = float(np.exp(rng.uniform(math.log(1e-4), math.log(1 - p)))) if rng.random() < .5 else rng.uniform(.001, 1) * (1 - p); s = 1. if i % 2 else rng.uniform(.05, .99); q = rng.uniform(.02, 1) * min(1, s * (2 * p - 1) / (1 - 2 * e))
        ad, fx = errors(s, p, q, e, top, top)
        for n in range(2, top + 1):
            if fx[n] - ad[n] <= 1e-11 * fx[n]: continue
            m = extra(ad, fx, n); assert m <= n; key = ("always" if s == 1 else "silent", n); H.setdefault(key, {}); H[key][m] = H[key].get(m, 0) + 1
    return H

def random_laws(draws=6000, seed=1):
    k = 6
    with ProcessPoolExecutor(k) as pool: R = list(pool.map(rand, [draws // k] * k, range(seed, seed + k)))
    T = {}
    for H in R:
        for key, c in H.items():
            for m, x in c.items(): T.setdefault(key, {}); T[key][m] = T[key].get(m, 0) + x
    out = {}
    for kind in ("always", "silent"):
        out[kind] = {n: {m: T[kind, n][m] for m in sorted(T[kind, n])} for n in range(2, 13) if (kind, n) in T}
        for n, c in out[kind].items(): print("votes that %s report, n = %2d: feedback helps in %5d laws; additional trials needed by the fixed design: %s" % ("always" if kind == "always" else "do not always", n, sum(c.values()), c))
        tot = sum(sum(c.values()) for c in out[kind].values()); one = sum(c.get(1, 0) for c in out[kind].values()); print("   total %d strict gains, one more trial suffices in %.1f%%, largest number needed %d" % (tot, 100 * one / tot, max(max(c) for c in out[kind].values())))
    return dict(draws=draws, seed=seed, counts=out)

def exact_example(top=48):
    from fractions import Fraction as F
    A = F(4, 5); w = lambda j: F(1, 2 ** abs(j)); V = {j: w(j) for j in range(-top - 1, top + 2)}; ad = [V[0]]                       # likelihood ratio of a vote: (1+3/5)/(1-3/5) = 4 = exp(2 log 2)
    for t in range(1, top + 1): V = {j: min(w(j), (V[j - 1] + V[j + 1]) / 2) for j in range(-top - 1 + t, top + 2 - t)}; ad.append(V[0])
    walk = {0: F(1)}; fac = [F(1)]
    for t in range(1, 2 * top + 1):
        new = {}
        for j, x in walk.items(): new[j - 1] = new.get(j - 1, 0) + x / 2; new[j + 1] = new.get(j + 1, 0) + x / 2
        walk = new; fac.append(sum(x * w(j) for j, x in walk.items()))
    best = [min(fac[:t + 1]) for t in range(2 * top + 1)]; out = {n: next(m for m in range(n + 1) if A ** m * best[n + m] <= ad[n]) for n in range(1, top + 1)}
    f = {x["n"]: x["saved"] for x in limit(.8, list(range(1, top + 1)))["rows"]}; assert f == out; return out

def exact_laws(arg):
    from fractions import Fraction as F
    from functools import lru_cache
    import random
    draws, seed = arg; rng = random.Random(seed); c = 0; big = 0
    for i in range(draws):
        n = rng.randint(2, 5); r = F(rng.randint(5, 48), 100); p = 1 - r; e = r * F(rng.randint(1, 99), 100); s = F(1) if i % 2 else F(rng.randint(10, 99), 100); q = min(F(1), s * (p - r) / (1 - 2 * e)) * F(rng.randint(5, 99), 100); lam, mu = p / r, (1 - e) / e
        end = lru_cache(None)(lambda a, b: min(lam ** a * mu ** b, F(1))); N = lambda f, a, b: s * (r * f(a + 1, b) + p * f(a - 1, b)) + (1 - s) * f(a, b); E = lambda f, a, b: q * (e * f(a, b + 1) + (1 - e) * f(a, b - 1)) + (1 - q) * f(a, b)
        @lru_cache(None)
        def g(t, a, b): return end(a, b) if t == 0 else min(N(lambda x, y: g(t - 1, x, y), a, b), E(lambda x, y: g(t - 1, x, y), a, b))
        @lru_cache(None)
        def f(m, k, j, a, b): return N(lambda x, y: f(m - 1, k, j, x, y), a, b) if m else E(lambda x, y: f(0, k - 1, j, x, y), a, b) if k else g(j, a, b)      # m votes, k confirmations, then j trials that react
        fixed = [min(f(m, M - m, 0, 0, 0) for m in range(M + 1)) for M in range(n + 4)]; ad = g(n, 0, 0)
        for j in range(1, min(n, 3) + 1): assert fixed[n + j] <= min(f(m, n - j - m, j, 0, 0) for m in range(n - j + 1))              # part (a) of the corollary
        fl_ad, fl_fx = errors(*(float(x) for x in (s, p, q, e)), n, 3); assert abs(fl_ad[n] - float(ad)) < 1e-12 and max(abs(x - float(y)) for x, y in zip(fl_fx, fixed)) < 1e-12
        if ad < fixed[n]: m = next(m for m in range(4) if fixed[n + m] <= ad); assert m == extra(fl_ad, fl_fx, n); c += 1; big = max(big, m)
    return c, big

def exact():
    out = exact_example(); print("two-plan example, A = 4/5, rational arithmetic, n = 1..48: m_n =", " ".join(str(out[n]) for n in sorted(out)))
    with ProcessPoolExecutor(6) as pool: R = list(pool.map(exact_laws, [(60, s) for s in range(1, 7)]))
    print("random laws, rational arithmetic: %d strict gains with the same m_n as in floating point, largest %d; designs whose last j trials react never beat j additional trials" % (sum(a for a, _ in R), max(b for _, b in R))); return dict(example={str(k): v for k, v in out.items()}, strict=sum(a for a, _ in R), largest=max(b for _, b in R))

CASES = [("Fig. 1c,d", .75, .325, .1), ("equal affinity", .75, (1 - 2 * math.sqrt(.1875)) / (1 - 2 * math.sqrt(.0099)), .01), ("equal affinity", .6, (1 - 2 * math.sqrt(.24)) / (1 - 2 * math.sqrt(.001 * .999)), .001),
         ("equal affinity", .7, (1 - 2 * math.sqrt(.21)) / (1 - 2 * math.sqrt(1e-6)), 1e-6), ("calibrated family B", .592, .05, .119), ("rare", .7, .02, .01)]

def all_limits():
    jobs = [(.8, [8, 32, 96, 1000, 16000, 2 ** 20]), (.5, [8, 32, 96, 1000, 16000]), (.95, [8, 32, 96, 1000, 16000])]
    with ProcessPoolExecutor(3) as pool: R = list(pool.map(limit, *zip(*jobs)))
    for z in R:
        print("A = %.2f, limit of m_n log(1/A)/n^(1/3): %.4f" % (z["A"], z["bound"]))
        for x in z["rows"]: print("   n = %8d   m_n = %4d  (%.3f%% of n)   scaled %.3f" % (x["n"], x["saved"], x["per_cent"], x["scaled"])); assert x["scaled"] <= z["bound"]
    return R

def all_fallible():
    with ProcessPoolExecutor(6) as pool: R = list(pool.map(fallible, CASES))
    for z in R: print("%-20s p=%.3f q=%.4f e=%g  affinities %s  m_n %s  largest up to 256: %d\n%22slog of the error ratio %s" % (z["name"], z["p"], z["q"], z["e"], z["affinities"], z["saved"], z["largest"], "", z["log_ratio"]))
    return R

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"; res = {}
    if mode in ("limit", "all"): res["limit"] = all_limits()
    if mode in ("fallible", "all"): res["fallible"] = all_fallible()
    if mode in ("exact", "all"): res["exact"] = exact()
    if mode in ("random", "all"): res["random"] = random_laws(*(int(x) for x in sys.argv[2:4]))
    if mode == "all": json.dump(res, open(os.path.join(HERE, "check35_trials_saved.json"), "w", newline="\n"), indent=1)
    print("PASS")
