"""Exploration 3 (development): stress the conjecture 'E^{n-1}N optimal for all n>=3
iff conditions (i),(ii)' right at the boundary q ~ q*, for evidence ratios h near
integers and half-integers where lattice near-coincidences could create extra
conditions at longer horizons.

For each (p, h): e := rational approx of 1/(1+lam^h); q := q* + delta for
delta in DELTAS (rationalised).  Report the first horizon n<=NMAX at which
E^{n-1}N stops being adaptive-optimal (None = optimal for all tested n).

usage: python boundary_probe.py <out.csv> [NMAX]
"""
import csv, sys, os, math, time
from fractions import Fraction as F
sys.path.insert(0, os.path.dirname(__file__))
from exact_solver import Model
from two_vote_threshold import e_last_n_optimal, qstar_float, qdom, phi, q1

NMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 10
PS = [F(11, 20), F(3, 5), F(7, 10), F(4, 5), F(9, 10)]
HS = [1.05, 1.2, 1.35, 1.45, 1.5, 1.55, 1.7, 1.9, 1.97, 2.0, 2.03, 2.1, 2.3, 2.5, 2.9, 2.97, 3.0, 3.03, 3.5, 4.03, 5.0]
DELTAS = [-1e-3, 1e-4, 1e-3, 1e-2]

t0 = time.time()
rows = []
for p in PS:
    lam = float(p / (1 - p))
    for h in HS:
        e = F(1 / (1 + lam ** h)).limit_denominator(400)
        if not (0 < e < 1 - p):
            continue
        qs = qstar_float(p, e)
        qd = float(qdom(p, e))
        for d in DELTAS:
            qf = qs + d
            if not (0 < qf < min(qd, 1)):
                continue
            q = F(qf).limit_denominator(100000)
            m = Model(p, q, e)
            if m.regime() != 'neither':
                continue
            pred = e_last_n_optimal(p, q, e)
            first_fail = None
            for n in range(3, NMAX + 1):
                if m.fixed_from(1, n - 1) != m.adaptive(n):
                    first_fail = n
                    break
            hh = math.log(float(m.mu)) / math.log(float(m.lam))
            rows.append(dict(p=p, e=e, q=q, h=round(hh, 4), qstar=round(qs, 6), delta=d, pred_opt=int(pred),
                             first_fail=first_fail, phi=float(phi(p, q, e)), q_minus_q1=float(q - q1(p, e))))
with open(sys.argv[1], 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
bad = [r for r in rows if (r['pred_opt'] == 1) != (r['first_fail'] is None)]
late = [r for r in rows if r['first_fail'] not in (None, 3)]
print('cases', len(rows), 'time %.1fs' % (time.time() - t0))
print('prediction mismatches:', len(bad))
for r in bad[:30]:
    print('  ', r)
print('cases whose first failure is later than n=3:', len(late))
for r in late[:30]:
    print('  ', r)
