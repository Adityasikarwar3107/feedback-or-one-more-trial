"""Check 25: the half-vote / two-thirds-vote rule (Supplementary Lemma 19.9; Theorem 3d of the Article).
c=log(rho*)/log(lam).  (i) c<=1/2 and c<=h-1 => tie at every horizon.  (ii) c>=2/3 => C1 fails; c>h-1 <=> C2 fails => strict gain at every
even n>=4.  Exact tests: c>=2/3 <=> rho*^3>=lam^2.  Also: symbolic identities for (ii), sharpness of both constants, and grid counts.
usage: random SEED SECONDS OUT | symbolic OUT | sharp OUT | grids OUT
"""
import csv, json, math, os, random, sys, time
from fractions import Fraction as Fr
from check22_all_horizon_certificate import first, step, neither, c123, certificate
from check23_explicit_region import points, closed
from check24_half_vote_theorem import draw
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
mode = sys.argv[1]
if mode == "symbolic":
    import sympy as sp
    A, B, C = sp.symbols("A B C", positive=True)
    sh = lambda a, h, c: (A**a * B**h * C**c - 1 / (A**a * B**h * C**c)) / 2
    ch = lambda a, h, c: (A**a * B**h * C**c + 1 / (A**a * B**h * C**c)) / 2
    H, d = sh(0, 1, 0), sh(1, 0, -1)
    # h>=2: S^2 f2(1) = 2 sinh^2 H sinh d cosh c + sinh^2 d sinh 1 - sinh H sinh c sinh(H+d),  d=1-c
    lhs = 2 * H**2 * d * ch(0, 0, 1) + d**2 * sh(1, 0, 0) - H * sh(0, 0, 1) * sh(1, 1, -1)
    rhs = -H * (H * sh(-1, 0, 2) - d * sh(0, 1, -1)) + d**2 * sh(1, 0, 0)
    old = H * (H * sh(1, 0, -2) + d * sh(0, 1, -1)) + d**2 * sh(1, 0, 0)
    out = {"C1 numerator for h>=2": bool(sp.simplify(lhs - rhs) == 0), "same as check 24": bool(sp.simplify(lhs - old) == 0)}
elif mode == "random":
    rnd = random.Random(int(sys.argv[2])); t0 = time.time(); n = hi = lo = 0; bad = dict(two_thirds=0, half=0)
    while time.time() - t0 < float(sys.argv[3]):
        z = draw(rnd)
        if z is None or z[1] <= 0 or not neither(*z): continue
        p, q, e = z; lam, mu, rho = points(p, q, e); n += 1
        if rho ** 3 >= lam ** 2: hi += 1; bad["two_thirds"] += step(first(p, q, e), p, q, e)(lam) >= 0
        if rho * rho <= lam and rho * lam <= mu: lo += 1; bad["half"] += min(step(first(p, q, e), p, q, e).Y) < 0
    out = dict(seed=int(sys.argv[2]), triples=n, c_at_least_two_thirds=hi, half_vote=lo, failures=bad)
elif mode == "sharp":
    # boundary value of c for C1 (h>=2 or h<2), by bisection in 60-digit arithmetic; -> 1/2 as p->1 and -> 2/3 as p->1/2, h->infinity
    import mpmath as mp; mp.mp.dps = 60
    def C1(t, h, c):
        sh = lambda x: mp.sinh(t * x); H = h - 1; v = sh(H) * (sh(H) * sh(1 - 2*c) + sh(1 - c) * sh(H - c))
        return v + sh(1 - c)**2 * sh(1) if h >= 2 else v + sh(H) * sh(1 - c) * sh(H - c)
    rows = []
    for t in ("0.001", "0.1", "1", "4", "16", "64"):
        for h in ("1.6", "2", "3", "10", "1000"):
            t_, h_ = mp.mpf(t), mp.mpf(h); a, b = mp.mpf("0.5"), min(mp.mpf(1), h_ - 1)
            for _ in range(120):
                m = (a + b) / 2
                if C1(t_, h_, m) >= 0: a = m
                else: b = m
            rows.append((t, h, float(a)))
    out = dict(boundary_c_of_C1=rows, largest=max(x[2] for x in rows), smallest=min(x[2] for x in rows))
else:
    out = {}
    H = sorted({tuple(Fr(z[k]) for k in "pqe") for z in csv.DictReader(open(f"{ROOT}/protocol/heldout_threshold_grid.csv"))})
    D = [(Fr(a, 20), Fr(i, 20), Fr(j, 50)) for a in (12, 14, 15, 16, 18) for i in range(1, 20) for j in range(1, 25)]
    for name, T in (("heldout", H), ("development", D)):
        k = dict(neither=0, half_vote=0, two_thirds_or_C2=0, middle_gain=0, middle_explicit_tie=0, middle_certificate_tie=0, uncertified=0, errors=0)
        for p, q, e in T:
            if not neither(p, q, e): continue
            k["neither"] += 1; lam, mu, rho = points(p, q, e); c = c123(p, q, e)
            if rho * rho <= lam and rho * lam <= mu: k["half_vote"] += 1; k["errors"] += not all(c)
            elif rho ** 3 >= lam ** 2 or rho * lam > mu: k["two_thirds_or_C2"] += 1; k["errors"] += all(c)
            elif not all(c): k["middle_gain"] += 1
            elif min(closed(p, q, e)) >= 0: k["middle_explicit_tie"] += 1
            elif certificate(p, q, e): k["middle_certificate_tie"] += 1
            else: k["uncertified"] += 1
        out[name] = k
json.dump(out, open(sys.argv[-1], "w"), indent=1); print(json.dumps(out))
