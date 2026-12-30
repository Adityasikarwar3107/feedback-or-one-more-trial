"""Check 05: Theorem 1 off the two-vote relation at n = 4. Minimax W under the full history-dependent flag
adversary (sequence-form LP of check02, floating point) versus the exact constant-ceiling Bayes value (exact_solver.py),
for both design classes. Includes a point in the thin band where only C3 fails (p=29/32, e=1/70, q=0.579)."""
import sys, os
from fractions import Fraction as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import check02_relaxed_budget_lp as L
from exact_solver import Model
cases = [(F(29, 32), F(579, 1000), F(1, 70)), (F(3, 4), F(1, 5), F(1, 20)), (F(3, 5), F(3, 10), F(1, 10)), (F(4, 5), F(1, 10), F(1, 50))]
print(' p      q      e     | adaptive LP W*  exact   | fixed LP W*   exact   | strict gain (exact)')
for p, q, e in cases:
    L.p, L.q, L.e, L.r = float(p), float(q), float(e), 1 - float(p)
    out = []
    for fixed in (False, True):
        out.append(L.solve(float(e), fixed, 'W') if False else None)
    # build/solve with n=4
    def solveW(fixed):
        idx, Aeq, beq, Aub, bub, nv = L.build(float(e), fixed, n=4)
        import numpy as np
        from scipy.optimize import linprog
        c = np.zeros(nv); c[idx['W']] = 1
        res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * nv, method='highs',
                      options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
        assert res.status == 0
        return res.fun
    m = Model(p, q, e)
    ad_x, fx_x = float(m.adaptive(4)) / 2, float(m.fixed(4)) / 2
    ad_lp, fx_lp = solveW(False), solveW(True)
    print('%.4f %.4f %.4f | %.10f %.10f | %.10f %.10f | %s' % (p, q, e, ad_lp, ad_x, fx_lp, fx_x, m.adaptive(4) < m.fixed(4)))
    assert abs(ad_lp - ad_x) < 1e-8 and abs(fx_lp - fx_x) < 1e-8
print('Theorem 1 confirmed numerically (|LP - exact| < 1e-8) for both classes at all cases.')
