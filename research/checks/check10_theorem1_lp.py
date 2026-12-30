"""Check 10: Theorem 1 (history-dependent flag error up to the ceiling has the same minimax W as the constant ceiling)
tested against the full adversary by the sequence-form LP of check02 (nature chooses the flip rate in [0, e] at every
history, sign-dependent, observing actions but not private coins), for both design classes, versus the exact
constant-ceiling Bayes values of exact_solver.py.  Floating point (HiGHS); tolerance 1e-8.

usage: python check10_theorem1_lp.py <out.json> [n_triples_n4] [n_triples_n5] [seed]
"""
import json, os, random, sys, time
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import check02_relaxed_budget_lp as L
from exact_solver import Model

OUT = sys.argv[1]
N4 = int(sys.argv[2]) if len(sys.argv) > 2 else 16
N5 = int(sys.argv[3]) if len(sys.argv) > 3 else 6
rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 10)


def solveW(fixed, n, e):
    idx, Aeq, beq, Aub, bub, nv = L.build(float(e), fixed, n=n)
    c = np.zeros(nv); c[idx['W']] = 1
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * nv, method='highs',
                  options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    assert res.status == 0, res.message
    return res.fun


def draw():
    while True:
        p = F(rng.randint(55, 95), 100); r = 1 - p
        e = F(rng.randint(1, 499), 1000); q = F(rng.randint(5, 995), 1000)
        if e < r and q * (1 - 2 * e) < p - r:
            return p, q, e


cases = [(F(29, 32), F(579, 1000), F(1, 70)), (F(7, 10), F(3, 10), F(9, 58))]     # C3-band point, review anchor
cases += [draw() for _ in range(N4)]
rows, t0 = [], time.time()
for n, cs in ((4, cases), (5, cases[:N5])):
    for p, q, e in cs:
        L.p, L.q, L.e, L.r = float(p), float(q), float(e), 1 - float(p)
        m = Model(p, q, e)
        ad_x, fx_x = float(m.adaptive(n)) / 2, float(m.fixed(n)) / 2
        ad_lp, fx_lp = solveW(False, n, e), solveW(True, n, e)
        rows.append(dict(n=n, p=str(p), q=str(q), e=str(e), adaptive_lp=ad_lp, adaptive_exact=ad_x, fixed_lp=fx_lp,
                         fixed_exact=fx_x, ok=abs(ad_lp - ad_x) < 1e-8 and abs(fx_lp - fx_x) < 1e-8,
                         strict_gain=m.adaptive(n) < m.fixed(n)))
out = dict(rows=rows, n_cases=len(rows), all_ok=all(r['ok'] for r in rows),
           max_abs_diff=max(max(abs(r['adaptive_lp'] - r['adaptive_exact']), abs(r['fixed_lp'] - r['fixed_exact'])) for r in rows),
           strict_cases=sum(r['strict_gain'] for r in rows), seconds=round(time.time() - t0, 1))
json.dump(out, open(OUT, 'w'), indent=1)
print({k: v for k, v in out.items() if k != 'rows'})
