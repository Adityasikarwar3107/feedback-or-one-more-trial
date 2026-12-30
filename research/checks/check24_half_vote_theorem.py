"""Check 24: Supplementary Lemma 19.9, the part on half a vote.

Notation: tau=u/2, H=h-1, c=log(rho*)/log(lam) in (0,1) is the evidence, in votes, at which one vote and one confirmation reduce the
error equally.  S=sinh(tau(h-c)), b=sinh(tau(1-c))/S.  In units of 2(pr)^{t/2} and after division by sqrt(x), D_1 becomes f_1.
(A) identities behind the proof, by symbolic expansion in exponentials (sympy) - exact;
(B) exact rational tests of the statements on random triples:
    B1  C2 <=> rho*lam<=mu ;  B2  under C2: D_2(mu/rho*)>=0 <=> rho*^3<=mu ;
    B3  rho*^2<=lam and rho*lam<=mu  =>  D_2>=0 on the whole half line (so a tie at every horizon) ;
    B4  mu^2<=lam^3 and C2 => rho*^2<=lam (so C2 alone decides) ;  B5 adaptive = best fixed by direct Bellman recursion at n<=8.
usage: python check24_half_vote_theorem.py symbolic OUT | random SEED SECONDS OUT | bellman SEED SECONDS OUT
"""
import json, random, sys, time
from fractions import Fraction as Fr
from check22_all_horizon_certificate import first, step, neither
from check23_explicit_region import points, closed

def symbolic():
    import sympy as sp
    A, B, C = sp.symbols("A B C", positive=True)              # A=e^{tau}, B=e^{tau H}, C=e^{tau c}
    sh = lambda a, h, c: (A**a * B**h * C**c - A**-a * B**-h * C**-c) / 2
    ch = lambda a, h, c: (A**a * B**h * C**c + A**-a * B**-h * C**-c) / 2
    S = sh(1, 1, -1); b = sh(1, 0, -1) / S; H = sh(0, 1, 0); g = 2 * (ch(1, 0, 0) - b * ch(1, 1, 0)); Z = sp.symbols("Z", positive=True)
    shz = lambda a, h, c, z: (A**a * B**h * C**c * Z**z - A**-a * B**-h * C**-c * Z**-z) / 2
    zero = {
     "g = 2 sinh H cosh c / S": g - 2 * H * ch(0, 0, 1) / S,
     "f1(z) = sinh H sinh(z-c)/S on [0,1]": b * shz(1, 1, 0, -1) - shz(1, 0, 0, -1) - H * shz(0, 0, -1, 1) / S,
     "f2(1) for h<=2": (g * b * H + b * (b * sh(1, 0, 0) - sh(1, -1, 0)) - (sh(1, 0, 0) - b * sh(1, 1, 0))) - H / S**2 * (H * sh(1, 0, -2) + 2 * sh(1, 0, -1) * sh(0, 1, -1)),
     "f2(1) for h>=2": (g * b * H + b * b * sh(1, 0, 0) - (sh(1, 0, 0) - b * sh(1, 1, 0))) - (H / S**2 * (H * sh(1, 0, -2) + sh(1, 0, -1) * sh(0, 1, -1)) + b * b * sh(1, 0, 0)),
     "f2(h-c)": (g * b * sh(0, 0, 1) - (sh(1, -1, 1) - b * sh(1, 0, 1))) - H / S**2 * (sh(1, 0, -1) * sh(0, 0, 2) - S * sh(0, -1, 2)),
     "f2(h-c) factorised": sh(1, 0, -1) * sh(0, 0, 2) - S * sh(0, -1, 2) - (ch(1, 2, -3) - ch(1, 0, -3)) / 2,
     "  = sinh(H) sinh(h-3c)": (ch(1, 2, -3) - ch(1, 0, -3)) / 2 - H * sh(1, 1, -3),
     "f2(c)": (b * b * sh(0, 0, 1) - (sh(0, 0, 1) - b * sh(0, 1, 1))) - (sh(1, 0, -1) * sh(0, 1, 1) * S - sh(0, 0, 1) * H * sh(2, 1, -2)) / S**2,
    }
    return {k: bool(sp.simplify(sp.together(v)) == 0) for k, v in zero.items()}

def draw(rnd, small=False):
    den = rnd.choice([20, 50, 100, 1000]) if not small else rnd.choice([10, 20, 30])
    p = Fr(rnd.randint(den // 2 + 1, den - 1), den); lam = float(p / (1 - p)); h = 1 + rnd.choice([rnd.uniform(0, .55), rnd.uniform(0, 1), rnd.uniform(0, 3)]) + .002
    if lam ** h > 1e6: return None
    e = Fr(1 / (1 + lam ** h)).limit_denominator(10 ** 5 if not small else 200)
    if not 0 < e < 1 - p: return None
    top = (2 * p - 1) / (1 - 2 * e); return p, (top * Fr(rnd.randint(1, 999), 1000)).limit_denominator(10 ** 5 if not small else 200), e

def bellman(p, q, e, N):
    """adaptive optimum and best fixed count by direct recursion on posterior masses, for n=1..N (no use of D_t)"""
    from functools import lru_cache
    from math import comb
    r = 1 - p; lam, mu = p / r, (1 - e) / e
    @lru_cache(None)
    def g(t, i, j):
        x = lam ** i * mu ** j
        if t == 0: return min(x, Fr(1))
        return min(r * g(t-1, i+1, j) + p * g(t-1, i-1, j), q*e * g(t-1, i, j+1) + q*(1-e) * g(t-1, i, j-1) + (1-q) * g(t-1, i, j))
    @lru_cache(None)
    def fx(k, m, i, j):
        if k: return q*e * fx(k-1, m, i, j+1) + q*(1-e) * fx(k-1, m, i, j-1) + (1-q) * fx(k-1, m, i, j)
        if m: return r * fx(0, m-1, i+1, j) + p * fx(0, m-1, i-1, j)
        return min(lam ** i * mu ** j, Fr(1))
    return [(g(n, 0, 0), [fx(k, n-k, 0, 0) for k in range(n+1)]) for n in range(1, N+1)]

if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time()
    if mode == "symbolic": out = symbolic(); out["all"] = all(out.values()); dst = sys.argv[2]
    else:
        rnd = random.Random(int(sys.argv[2])); lim = float(sys.argv[3]); dst = sys.argv[4]; n = 0; C = dict(B1=0, B2=0, B3=0, B4=0, B5=0); fail = dict(C); hyp = low = 0
        while time.time() - t0 < lim:
            z = draw(rnd, mode == "bellman")
            if z is None or z[1] <= 0 or not neither(*z): continue
            p, q, e = z; lam, mu, rho = points(p, q, e); f = first(p, q, e); c2 = f(lam / mu) >= 0; half = rho * rho <= lam and rho * lam <= mu
            if mode == "random":
                n += 1; C["B1"] += 1; fail["B1"] += c2 != (rho * lam <= mu)
                if c2:
                    C["B2"] += 1; fail["B2"] += (closed(p, q, e)[2] >= 0) != (rho ** 3 <= mu)
                    if mu * mu <= lam ** 3: C["B4"] += 1; fail["B4"] += rho * rho > lam
                if half: C["B3"] += 1; fail["B3"] += min(step(f, p, q, e).Y) < 0
            else:
                lowh = mu * mu <= lam ** 3
                if not (half or lowh): continue
                n += 1; V = bellman(p, q, e, 8)
                for m, (a, F) in enumerate(V, 1):
                    C["B5"] += 1
                    if half: fail["B5"] += a != F[m-1] or a != min(F); hyp += 1
                    elif m >= 4 and m % 2 == 0: fail["B5"] += not a < min(F); low += 1
        out = dict(mode=mode, seed=int(sys.argv[2]), triples=n, checks=C, failures=fail, ties_predicted_by_half_vote=hyp, strict_predicted_at_low_h=low)
    json.dump(out, open(dst, "w"), indent=1); print(json.dumps(out))
