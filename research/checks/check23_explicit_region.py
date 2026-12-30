"""Check 23: explicit region in which a precommitted schedule is optimal at every horizon.

Claim (Supplementary Note 19): if neither instrument dominates and C2 holds, then D_2(x)>=0 for every x>0 exactly when
D_2>=0 at the three points x = lam, rho*, mu/rho*, where rho* = (p-q(1-e))/(r-qe) is the zero of D_1 above one.
Once D_2>=0 on the half line, D_t>=0 there for every t>=2, so E^{n-1}N is optimal at every horizon.
Also checked: the closed forms of the three values, and where the explicit region leaves a gap below C1-C3.
Exact fractions, no tolerance.   usage: python check23_explicit_region.py SEED SECONDS OUT.json   |   gap OUT.json
"""
import json, random, sys, time
from fractions import Fraction as Fr
from check22_all_horizon_certificate import first, step, neither, c123

def points(p, q, e):
    r = 1 - p; lam, mu = p / r, (1 - e) / e; rho = (p - q * (1 - e)) / (r - q * e); return lam, mu, rho

def d(x, p, q, e):
    r = 1 - p; rho = max(x, 1 / x); return min(Fr(1), x) * (q * max((1 - e) - e * rho, 0) - max(p - r * rho, 0))

def closed(p, q, e):
    """closed forms of D_2 at lam, rho*, mu/rho* (valid under C2)"""
    r = 1 - p; lam, mu, rho = points(p, q, e); pos = lambda a: max(a, 0)
    a = q * (1 - e) * pos(d(lam / mu, p, q, e)) + q * (1 - q) * ((1 - e) - e * lam) - p * ((p - r) - q * (1 - 2 * e))
    b = q * (1 - e) * pos(d(rho / mu, p, q, e)) - p * (r - q * e) * pos(rho * rho / lam - 1)
    x = mu / rho; y = x / lam        # y>=1 because C2 gives rho*lam<=mu; the vote neighbour is negative while y<rho
    c = (1 - q) * d(x, p, q, e) - p * (r - q * e) * pos(rho - y)
    return a, b, c

def draw(rnd):
    p = Fr(rnd.randint(501, 995), 1000); lam = float(p / (1 - p)); h = 1 + (rnd.uniform(0, 1) if rnd.random() < .5 else rnd.expovariate(.5)) + .002
    x = lam ** h
    if x > 1e7: return None
    e = Fr(1 / (1 + x)).limit_denominator(10 ** 6)
    if not 0 < e < 1 - p: return None
    top = (2 * p - 1) / (1 - 2 * e); return p, (top * Fr(rnd.randint(1, 9999), 10000)).limit_denominator(10 ** 6), e

if __name__ == "__main__" and sys.argv[1] != "gap":
    rnd = random.Random(int(sys.argv[1])); t0 = time.time(); n = yes = bad = badform = c3bad = deeper = 0; low = 0; ex = []
    while time.time() - t0 < float(sys.argv[2]):
        z = draw(rnd)
        if z is None: continue
        p, q, e = z
        if not neither(p, q, e): continue
        lam, mu, rho = points(p, q, e); f = first(p, q, e)
        if f(lam / mu) < 0: continue                                  # C2
        n += 1; low += mu < lam * lam; g = step(f, p, q, e); v = [g(lam), g(rho), g(mu / rho)]
        whole = min(g.Y) >= 0; three = min(v) >= 0; yes += three
        if whole != three: bad += 1; ex.append([str(p), str(q), str(e)])
        if tuple(v) != closed(p, q, e): badform += 1; ex.append(["form", str(p), str(q), str(e)])
        if three:
            c3bad += not all(c123(p, q, e))                            # the explicit region must lie inside C1-C3
            if yes % 10 == 0:
                k = g
                for _ in range(3): k = step(k, p, q, e); deeper += min(k.Y) < 0
    out = dict(seed=int(sys.argv[1]), triples_with_C2=n, h_below_2=low, explicit_region=yes, equivalence_failures=bad, closed_form_failures=badform,
               outside_C1_C3=c3bad, negative_values_at_t3_to_t5=deeper, examples=ex[:10])
    json.dump(out, open(sys.argv[3], "w"), indent=1); print(json.dumps(out))
elif __name__ == "__main__":
    # share of the C1-C3 interval of q that the explicit region leaves undecided, on a grid of (p,h)
    rows = []
    for a in (55, 60, 65, 70, 75, 80, 85, 90, 95):
        p = Fr(a, 100); lam = float(p / (1 - p))
        for h in (1.05, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.25, 2.5, 3, 3.5, 4, 5, 6):
            e = Fr(1 / (1 + lam ** h)).limit_denominator(10 ** 6)
            if not 0 < e < 1 - p: continue
            top = (2 * p - 1) / (1 - 2 * e)
            def edge(test):
                lo, hi = Fr(0), top
                for _ in range(26):
                    m = (lo + hi) / 2
                    if test(m): hi = m
                    else: lo = m
                return hi
            def explicit(q):
                f = first(p, q, e); lam_, mu, rho = points(p, q, e)
                if f(lam_ / mu) < 0: return False
                return min(closed(p, q, e)) >= 0
            q0, q1 = edge(lambda q: all(c123(p, q, e))), edge(explicit)
            rows.append((a / 100, h, float(q0), float(q1), float(top), float((q1 - q0) / (top - q0)) if top > q0 else 0.0))
    s = sorted(x[-1] for x in rows); out = dict(rows=len(rows), no_gap=sum(x[3] - x[2] < 1e-6 for x in rows), median_share=s[len(s) // 2], mean_share=sum(s) / len(s), max_share=s[-1],
        max_width_q=max(x[3] - x[2] for x in rows), table=rows)
    json.dump(out, open(sys.argv[2], "w"), indent=1); print({k: v for k, v in out.items() if k != "table"})
    for x in rows:
        if x[0] in (.6, .75, .9): print(*("%.4f" % y for y in x))
