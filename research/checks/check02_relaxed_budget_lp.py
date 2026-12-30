"""Check 02 (independent of 03_REVIEW/checks/reviewer_checks.py): three-trial frontier at
p = 7/10, q = 3/10 and ceilings X = e - 1e-4, e, e + 1e-4 with e = 9/58.

Sequence-form LP written from scratch.  W = worst error over signs and history-dependent flag
errors in [0, X] (nature sees actions, not the learner's private coins); P = worst-sign error with
perfect flags.  For each design class (adaptive / fixed schedule with an outcome-dependent final
decision) report:
  W*            = min W
  P_lex         = min P subject to W <= W* (+1e-10)      (tight common guarantee)
  P_relaxed     = min P subject to W <= 0.217             (relaxed common guarantee)
HiGHS floating point: an independent numerical check of the review's exact numbers, not a certificate.
"""
import itertools
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

p, q, e = 0.7, 0.3, 9 / 58
r = 1 - p
OUT = {'N': ('+', '-'), 'E': ('+', '-', '0')}


def K(a, o, s, x):
    if a == 'N':
        return p if o == s else r
    if o == '0':
        return 1 - q
    return q * (1 - x) if o == s else q * x


def build(X, fixed, n=3):
    nodes = {0: [()]}
    for d in range(1, n + 1):
        nodes[d] = [h + ((a, o),) for h in nodes[d - 1] for a in 'NE' for o in OUT[a]]
    idx = {}

    def var(k):
        if k not in idx:
            idx[k] = len(idx)
        return idx[k]
    internal = [h for d in range(n) for h in nodes[d]]
    leaves = nodes[n]
    for h in internal:
        for a in 'NE':
            var(('y', h, a))
    for h in leaves:
        for s in '+-':
            var(('d', h, s))
    for h in internal + leaves:
        for s in '+-':
            var(('z', h, s))
    if fixed:
        for L in range(1, n + 1):
            for sig in itertools.product('NE', repeat=L):
                var(('w', sig))
    var('W'); var('P')
    nv = len(idx)
    Aeq, beq, Aub, bub = [], [], [], []

    def row():
        return {}
    # realisation constraints
    rw = {idx[('y', (), 'N')]: 1, idx[('y', (), 'E')]: 1}; Aeq.append(rw); beq.append(1)
    for d in range(1, n):
        for h in nodes[d]:
            par, (a, o) = h[:-1], h[-1]
            rw = {idx[('y', h, 'N')]: 1, idx[('y', h, 'E')]: 1, idx[('y', par, a)]: -1}
            Aeq.append(rw); beq.append(0)
    for h in leaves:
        par, (a, o) = h[:-1], h[-1]
        rw = {idx[('d', h, '+')]: 1, idx[('d', h, '-')]: 1, idx[('y', par, a)]: -1}
        Aeq.append(rw); beq.append(0)
    if fixed:  # actions depend only on past actions
        for h in internal:
            sig = tuple(a for a, o in h)
            for a in 'NE':
                Aeq.append({idx[('y', h, a)]: 1, idx[('w', sig + (a,))]: -1}); beq.append(0)
        Aeq.append({idx[('w', ('N',))]: 1, idx[('w', ('E',))]: 1}); beq.append(1)
        for L in range(1, n):
            for sig in itertools.product('NE', repeat=L):
                Aeq.append({idx[('w', sig + ('N',))]: 1, idx[('w', sig + ('E',))]: 1, idx[('w', sig)]: -1}); beq.append(0)
    # leaves: z = wrong-decision weight
    for h in leaves:
        for s in '+-':
            o = '-' if s == '+' else '+'
            Aeq.append({idx[('z', h, s)]: 1, idx[('d', h, o)]: -1}); beq.append(0)
    # epigraph of the worst conditional law
    for h in internal:
        for s in '+-':
            for x in (0.0, X):
                rw = {idx[('z', h, s)]: -1}
                for a in 'NE':
                    for o in OUT[a]:
                        c = h + ((a, o),)
                        k = idx[('z', c, s)]
                        rw[k] = rw.get(k, 0) + K(a, o, s, x)
                Aub.append(rw); bub.append(0)
        pass
    for s in '+-':
        Aub.append({idx[('z', (), s)]: 1, idx['W']: -1}); bub.append(0)
    for s in '+-':
        rw = {idx['P']: -1}
        o_wrong = '-' if s == '+' else '+'
        for h in leaves:
            L0 = 1.0
            for a, o in h:
                L0 *= K(a, o, s, 0.0)
            k = idx[('d', h, o_wrong)]
            rw[k] = rw.get(k, 0) + L0
        Aub.append(rw); bub.append(0)

    def mat(rows):
        M = lil_matrix((len(rows), nv))
        for i, rw in enumerate(rows):
            for k, v in rw.items():
                M[i, k] = v
        return M.tocsr()
    return idx, mat(Aeq), np.array(beq, float), mat(Aub), np.array(bub, float), nv


def solve(X, fixed, objective, wcap=None):
    idx, Aeq, beq, Aub, bub, nv = build(X, fixed)
    c = np.zeros(nv); c[idx[objective]] = 1
    bounds = [(0, None)] * nv
    if wcap is not None:
        bounds[idx['W']] = (0, wcap)
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method='highs',
                  options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
    assert res.status == 0, res.message
    return res.fun


if __name__ == '__main__':
    print('ceiling offset | class | W* (%) | P at W* (%) | P at W<=21.7% (%)')
    rows = []
    for off in (-1e-4, 0.0, 1e-4):
        X = e + off
        out = {}
        for fixed in (True, False):
            W = solve(X, fixed, 'W')
            Pl = solve(X, fixed, 'P', wcap=W + 1e-10)
            Pr = solve(X, fixed, 'P', wcap=0.217)
            out[fixed] = (W, Pl, Pr)
            print('%+.4f | %-8s | %.5f | %.5f | %.5f' % (off, 'fixed' if fixed else 'adaptive', 100 * W, 100 * Pl, 100 * Pr))
        print('        relaxed-budget gain (pp): %.5f   tight-budget gain in P (pp): %.5f' %
              (100 * (out[True][2] - out[False][2]), 100 * (out[True][1] - out[False][1])))
