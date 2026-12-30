"""Supplementary Proposition 8.3: a finite certificate that a fixed design with m additional trials is at least as good as every adaptive design, for every number of trials.  Uses tools/every_horizon.py.
exact    p = 16/17, q = 1/5, e = 1/257: a flag outweighs exactly two votes and all quantities are rational.  Every condition of the proposition, the infinite sums included, is verified in rational arithmetic (independent code)
sample   every 20th of the 840 held-out triples and 24 random laws whose votes can tie: the certified m against the two-dimensional recursion of check 35 up to 72 trials (m is sufficient there), the lower bound (i) at the origin
         against the exact adaptive value, and the number m = m* - 1 against the recursion (how often is m the smallest possible number up to 63 trials?)
rounding the values V_J of the program against 40-digit arithmetic for four laws (needs mpmath)
all      all 840 triples (some minutes on several cores, longest for the nearly tied ones); writes check41_every_horizon.json
usage: python check41_every_horizon.py exact | sample | rounding | all [OUT.json]"""
import json, math, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "tools")]
import every_horizon as E
from check29_critical_availability import critical
from check32_silent_votes import heldout
from check35_trials_saved import errors, extra

def exact(J=10, m=1):
    p, q, e = F(16, 17), F(1, 5), F(1, 257); r = 1 - p; c1, c2 = F(4, 17), q * F(16, 257); assert c1 ** 2 == p * r and c2 ** 2 == q * q * e * (1 - e) and q < critical(p, e, math)[0]     # evidence: log 4 and 2 log 4
    b = math.log(4); z = E.below(1., b, float(q), 2 * b * (1 - 1e-12), J, .8, 20., rates=[1.5]); assert z and (z["num"], z["den"]) == (2, 1); X = (J + 1) * 2; alpha = F(float(z["weight"][0]))
    D = lambda i: F(float(z["D"][abs(i)])) if abs(i) <= X else alpha * F(1, 8) ** abs(i); W = 6 * J + 20                                              # D: rational numbers up to X, then alpha exp(-3|x|/2)
    T1 = lambda f: {i: c1 * (f[i + 1] + f[i - 1]) for i in f if i + 1 in f and i - 1 in f}; T2 = lambda f: {i: (1 - q) * f[i] + c2 * (f[i + 2] + f[i - 2]) for i in f if i + 2 in f and i - 2 in f}
    low = lambda f, g: {i: min(f[i], g[i]) for i in f if i in g}; V0 = {i: F(1, 4) ** abs(i) for i in range(-W, W + 1)}; V = V0; adaptive = [V0[0]]
    for _ in range(J): V = low(T1(V), T2(V)); adaptive.append(V[0])
    assert all(V[i] == F(1, 4) ** abs(i) for i in V if abs(i) >= 2 * J); assert all(D(i) >= 0 for i in range(X + 5)) and alpha >= 0
    L = {i: V[i] - D(i) for i in V}; a, b2 = T1(L), T2(L); assert all(a[i] <= b2[i] for i in b2 if abs(i) <= X + 2 and i in a)                       # T1 L <= T2 L; beyond X + 2 both sides are explicit:
    phi1, phi2 = c1 * (8 + F(1, 8)), 1 - q + c2 * (64 + F(1, 64)); assert phi1 > phi2 and c1 * (4 + F(1, 4)) == 1 and 1 - q + c2 * (16 + F(1, 16)) == 1    # factors of exp(-3|x|/2) and of exp(-|x|)
    def fixed(N, k):                                                                                                                                  # twice the error of N trials, k of them confirmations, from every state
        f = V0
        for t in range(N): f = T2(f) if t < k else T1(f)
        return f
    best = lambda N: min(fixed(N, k)[0] for k in range(N + 1)); early = [best(n + m) <= adaptive[n] for n in range(1, J)]; helps = [best(n) > adaptive[n] for n in range(1, J + 1)]; assert all(early) and any(helps)
    used = []
    for c in (0, 1):
        for k in range(J + m + 1):
            f = fixed(J + m, k); top = max(X, J + m + k) + 2; S, ok = F(0), True
            for i in range(0, top + 1):
                if i % 2 == c: S += (1 if i == 0 else 2) * (L[i] - f[i]); ok &= S >= 0
            first = top + 1 + (top + 1 - c) % 2; assert f[first] == F(1, 4) ** first; ok &= S - 2 * alpha * F(1, 8) ** first / (1 - F(1, 64)) >= 0            # beyond the last point L - f = -alpha exp(-3|x|/2)
            if ok: used.append(k); break
        else: raise AssertionError("no fixed design passes")
    print("exact: with p = 16/17, q = 1/5, e = 1/257 %d additional trial is enough at every horizon (J = %d, %s confirmations in the fixed designs); feedback helps at %d of the first %d horizons" % (m, J, used, sum(helps), J)); return dict(J=J, m=m, confirmations=used)

def triples(): return [(p, q, e, 1.) for p, q, e in heldout() if e < 1 - p and q * (1 - 2 * e) < 2 * p - 1 and q < critical(p, e, math)[0]]
def compare(z, top=72):
    p, q, e, s = z; r = dict(E.trials(*z, limit=8.), ordered=E.ordered(*z)); ad, fx = errors(s, p, q, e, top, 8); need = [extra(ad, fx, n) for n in range(1, top + 1)]
    if r["m"] is not None: assert all(fx[n + r["m"]] <= ad[n] * (1 + 1e-10) for n in range(1, top + 1)), z
    assert r["largest_seen"] == max(need[:63]), (z, r["largest_seen"], max(need[:63])); return dict(r, direct=max(need))
def lower(z, J=16, more=48):
    """V_{J+k}(0) >= T1^k L(0), with the adaptive value from the two-dimensional recursion"""
    p, q, e, s = z; bN, bE = .5 * math.log(p / (1 - p)), .5 * math.log((1 - e) / e); law = (s, bN, q, bE) if E.affinity(s, bN, 0.) < E.affinity(q, bE, 0.) else (q, bE, s, bN); b = E.below(*law, J, .8, 10.)
    if b is None: return None
    ad, _ = errors(s, p, q, e, J + more, 1); den, M = b["den"], b["M"]; i = np.arange(M // den + more + 3); x = i * law[1]; f = np.where(i * den <= M, (b["V"] - b["D"])[np.minimum(i * den, M)], np.exp(-x) - np.exp(-np.outer(x, b["rates"])) @ b["weight"]); c = law[0] / (2 * math.cosh(law[1])); share = []
    for k in range(more + 1):
        assert f[0] <= ad[J + k] * (1 + 1e-10), (z, k); share.append(f[0] / ad[J + k]); f = np.concatenate([[(1 - law[0]) * f[0] + 2 * c * f[1]], (1 - law[0]) * f[1:-1] + c * (f[2:] + f[:-2])])
    return share[-1]
def rounding(a):
    import mpmath as mp
    mp.mp.dps = 40; p, q, e, s, J = a; l = ((s, .5 * math.log(p / (1 - p))), (q, .5 * math.log((1 - e) / e))); l = l if E.affinity(*l[0], 0.) < E.affinity(*l[1], 0.) else l[::-1]; (s1, b1), (s2, b2) = l; num, den = E.lattice(s1, b1, s2, b2, .8)
    h = max(num, den); M = (J + 2) * h; c2 = b1 * num / den; i = np.arange(M + 1); V = np.exp(-(b1 / den) * np.arange(M + h + 1)); T = lambda s, k, b: (1 - s) * V[i] + s / (2 * math.cosh(b)) * (V[i + k] + V[np.abs(i - k)])
    for _ in range(J): V[:M + 1] = np.minimum(T(s1, den, b1), T(s2, num, c2))
    B = mp.mpf(b1); u = [(mp.mpf(x), k, mp.mpf(x) / (2 * mp.cosh(B * k / den))) for x, k in ((s1, den), (s2, num))]; r = mp.exp(-B / den); W = [mp.mpf(1)]
    for _ in range(M + h): W.append(W[-1] * r)
    for _ in range(J): W = [min((1 - x) * W[j] + c * (W[j + k] + W[abs(j - k)]) for x, k, c in u) for j in range(M + 1)] + W[M + 1:]
    return float(max(abs(mp.mpf(float(v)) / w - 1) for v, w in zip(V, W)))
def random_laws(n, seed=41):
    r = np.random.default_rng(seed); Z = []
    while len(Z) < n:
        s, p = r.uniform(.3, .95), r.uniform(.55, .9); e = r.uniform(.01, 1 - p); q = r.uniform(.05, .95) * s * (2 * p - 1) / (1 - 2 * e)
        if q < s: Z.append((float(p), float(q), float(e), float(s)))
    return Z
if __name__ == "__main__":
    what = sys.argv[1]; t = time.time()
    if what == "exact": exact()
    if what == "sample":
        T = triples(); assert len(T) == 840; Z = T[::20] + random_laws(24)
        with ProcessPoolExecutor(6) as pool: R, S = list(pool.map(compare, Z, chunksize=2)), [x for x in pool.map(lower, Z, chunksize=2)]
        print("held-out triples", E.summary(R[:42])); print("random laws with ties", E.summary(R[42:])); S = [x for x in S if x is not None]; print("lower bound (i) after 48 further trials: %d laws, smallest share of the adaptive value %.6f, median %.9f" % (len(S), min(S), float(np.median(S))))
    if what == "rounding":
        with ProcessPoolExecutor(4) as pool: X = list(pool.map(rounding, [(.7, .2, .05, 1., 64), (.75, .2, 1e-6, .6, 64), (32 / 35, 4 / 23, 1 / 47, 1., 64), (.65, .1, .02, .9, 32)]))
        print("largest relative rounding errors of V_J", ["%.1e" % x for x in X]); assert max(X) < 5e-14
    if what == "all":
        out = dict(E.summary(E.many(triples(), workers=6)), exact=exact(), seconds=round(time.time() - t)); json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "check41_every_horizon.json"), "w"), indent=1); print(json.dumps(out))
    print("PASS check 41 %s, %.0f s" % (what, time.time() - t))
