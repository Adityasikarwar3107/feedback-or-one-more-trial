"""Check 22: exact finite certificates that a precommitted schedule is optimal at EVERY horizon.

D_t(x) is the advantage of a confirmation over a vote at likelihood ratio x>0 with t trials left (Supplementary Note 19).
It obeys D_{t+1}=F(D_t) with F(f)=U f_+ - T f_-, which is monotone and positively homogeneous.  Therefore, if
    D_{s+k}(x) >= kappa*D_s(x) for all x>0, for one kappa>=0,                                   (*)
then {D_t>=0} is contained in {D_{t+k}>=0} for every t>=s.  If moreover D_t(lam*mu^j)>=0 for every integer j and every t<s+k,
Lemma 19.4 gives that E^{n-1}N attains the adaptive optimum at every horizon n.
D_t is piecewise linear in x with compact support, so (*) is decided at finitely many breakpoints.  Everything below is exact
(fractions, no tolerance).  It was written before Proposition 19.10 was proved and certifies each listed triple by itself.

usage: python check22_all_horizon_certificate.py grid heldout|development|twovote   or   random SEED SECONDS
"""
import csv, json, os, random, sys, time
from bisect import bisect_right
from collections import Counter
from fractions import Fraction as Fr
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")

class PL:
    """continuous piecewise linear function, zero outside its breakpoints"""
    def __init__(s, X, Y): assert Y[0] == 0 == Y[-1]; s.X, s.Y = X, Y
    def __call__(s, x):
        X, Y = s.X, s.Y
        if x <= X[0] or x >= X[-1]: return Fr(0)
        i = bisect_right(X, x) - 1
        return Y[i] if X[i] == x else Y[i] + (Y[i+1] - Y[i]) * (x - X[i]) / (X[i+1] - X[i])
    def zeros(s):
        X, Y = s.X, s.Y
        return [X[i] + (X[i+1] - X[i]) * (-Y[i]) / (Y[i+1] - Y[i]) for i in range(len(X) - 1) if Y[i] * Y[i+1] < 0]

def first(p, q, e):
    r = 1 - p; lam, mu = p / r, (1 - e) / e; root = (p - q * (1 - e)) / (r - q * e)
    def d(x):
        rho = max(x, 1 / x); return min(Fr(1), x) * (q * max((1 - e) - e * rho, 0) - max(p - r * rho, 0))
    X = [1 / mu, 1 / lam, 1 / root, Fr(1), root, lam, mu]; return PL(X, [d(x) for x in X])

def step(f, p, q, e):
    r = 1 - p; lam, mu = p / r, (1 - e) / e; XZ = sorted(set(f.X) | set(f.zeros())); V = [f(x) for x in XZ]
    P, N = PL(XZ, [max(v, 0) for v in V]), PL(XZ, [max(-v, 0) for v in V]); B = set()
    for x in XZ: B |= {x, x * mu, x / mu, x * lam, x / lam}
    X, Y = [], []
    for x in sorted(B):
        y = q*e*P(x*mu) + q*(1-e)*P(x/mu) + (1-q)*P(x) - r*N(x*lam) - p*N(x/lam)
        while len(X) > 1 and (Y[-1] - Y[-2]) * (x - X[-1]) == (y - Y[-1]) * (X[-1] - X[-2]): X.pop(); Y.pop()
        X.append(x); Y.append(y)
    return PL(X, Y)

def dominated_by_multiple(f, g):
    """is there kappa>=0 with g>=kappa*f everywhere?  Between common breakpoints both are linear, so breakpoints decide."""
    lo, hi = Fr(0), None
    for x in sorted(set(f.X) | set(g.X)):
        a, b = f(x), g(x)
        if a < 0: lo = max(lo, b / a)
        elif a > 0: hi = b / a if hi is None else min(hi, b / a)
        elif b < 0: return None
    return lo if hi is None or lo <= hi else None

def row_one(f, lam, mu):
    x, ok = lam, f(lam) >= 0
    while x < f.X[-1]: x *= mu; ok &= f(x) >= 0
    x = lam
    while x > f.X[0]: x /= mu; ok &= f(x) >= 0
    return ok

def certificate(p, q, e, last=6):
    """returns (s,k,kappa) or None"""
    r = 1 - p; lam, mu = p / r, (1 - e) / e; D = [None, first(p, q, e)]
    for t in range(1, last + 1):
        if not row_one(D[t], lam, mu): return None
        for k in range(1, min(t, 4)):          # compare D_t with D_{t-k}
            kap = dominated_by_multiple(D[t-k], D[t])
            if kap is not None: return t - k, k, kap
        if t < last: D.append(step(D[t], p, q, e))
    return None

def neither(p, q, e): return e < 1 - p and q * (1 - 2 * e) < 2 * p - 1
def c123(p, q, e):
    r = 1 - p; lam, mu = p / r, (1 - e) / e; f = first(p, q, e); g = step(f, p, q, e)
    return g(lam) >= 0, f(lam / mu) >= 0, g(lam / mu) >= 0

if __name__ == "__main__":
    t0 = time.time(); C, bad, n = Counter(), [], 0
    if sys.argv[1] == "grid":
        name = sys.argv[2]
        if name == "heldout": T = sorted({tuple(Fr(z[k]) for k in "pqe") for z in csv.DictReader(open(f"{ROOT}/protocol/heldout_threshold_grid.csv"))})
        elif name == "development": T = [(Fr(a, 20), Fr(i, 20), Fr(j, 50)) for a in (12, 14, 15, 16, 18) for i in range(1, 20) for j in range(1, 25)]
        else: T = [(Fr(a, 20), Fr(i, 40), None) for a in range(11, 20) for i in range(1, 41)]
        for p, q, e in T:
            if e is None: r = 1 - p; e = r * r / (p * p + r * r)
            if not neither(p, q, e): C["dominated"] += 1; continue
            if not all(c123(p, q, e)): C["C1-C3 fail (feedback helps)"] += 1; continue
            n += 1; c = certificate(p, q, e)
            if c is None: bad.append([str(p), str(q), str(e)]); continue
            C[f"certified s={c[0]} k={c[1]}"] += 1
        out = f"check22_grid_{name}.json"; info = dict(grid=name, triples=len(T))
    else:
        rnd = random.Random(int(sys.argv[2])); limit = float(sys.argv[3])
        while time.time() - t0 < limit:
            p = Fr(rnd.randint(502, 990), 1000); h = 1 + min(rnd.expovariate(.8), 5) + .003; lam = float(p / (1 - p)); e = Fr(1 / (1 + lam ** h)).limit_denominator(10 ** 5)
            if e == 0 or not e < 1 - p: continue
            top = (2 * p - 1) / (1 - 2 * e); lo, hi = Fr(0), top          # smallest availability meeting C1-C3, by bisection
            for _ in range(24):
                m = (lo + hi) / 2
                if all(c123(p, m, e)): hi = m
                else: lo = m
            if hi == top: continue
            q = (hi + (top - hi) * Fr(rnd.choice([0, 1, 10, 100, rnd.randint(100, 9999)]), 10000)).limit_denominator(10 ** 7)
            if not neither(p, q, e) or not all(c123(p, q, e)): continue
            n += 1; c = certificate(p, q, e)
            if c is None: bad.append([str(p), str(q), str(e)]); continue
            C[f"certified s={c[0]} k={c[1]}"] += 1
        out = f"check22_random_{sys.argv[2]}.json"; info = dict(seed=int(sys.argv[2]), seconds=limit)
    info.update(tested=n, not_certified=len(bad), examples=bad[:20], counts=dict(sorted(C.items())))
    json.dump(info, open(os.path.join(HERE, out), "w"), indent=1); print(json.dumps(info))
