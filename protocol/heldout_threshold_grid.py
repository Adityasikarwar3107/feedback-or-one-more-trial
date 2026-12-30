"""FROZEN held-out parameter grid for the V9 feedback-threshold classification.

Written and hashed BEFORE any candidate classification rule was
fitted or evaluated.  At freeze time the only data inspected were the V8
development grid (p in {0.60,0.70,0.75,0.80,0.90}, q = i/20, e = j/50,
n in {4,6,8}) and its regime cross-tabulation (explore01).

Design choices, fixed in advance:
  * p values disjoint from the development grid, with denominators that are
    not multiples of 20:            13/23, 9/14, 15/22, 11/15, 7/9, 17/21, 13/15, 32/35
  * e NOT on the 1/50 grid:         e = j/47 for j = 1..23   (all < 1/2)
  * q NOT on the 1/20 grid:         q = i/23 for i = 1..22, plus q = 1
  * horizons, both parities:        n = 2,3,...,13
  * primary outcome per (p,q,e,n):  strict = [adaptive Bayes value < best fixed
    Bayes value], exact rational comparison, no tolerance.
  * A candidate rule is scored by exact agreement on every row: number of
    false positives (rule says strict, truth says tie) and false negatives.
    A rule is called a *classification* only if both are zero on every row;
    otherwise it is reported as a sufficient or necessary condition with its
    coverage.  The grid may be evaluated ONCE per frozen candidate statement;
    every evaluation is logged in the research log with the statement hash.
  * No row may be dropped after the fact.  Rows on special likelihood
    relations (e.g. mu = lam^k) are kept and flagged, not removed.

Run:  python heldout_threshold_grid.py            -> prints row count and digest
      python heldout_threshold_grid.py --write F  -> writes the CSV to F
"""
import hashlib, sys
from fractions import Fraction as F

P = [F(13, 23), F(9, 14), F(15, 22), F(11, 15), F(7, 9), F(17, 21), F(13, 15), F(32, 35)]
E = [F(j, 47) for j in range(1, 24)]
Q = [F(i, 23) for i in range(1, 23)] + [F(1)]
N = list(range(2, 14))


def rows():
    for p in P:
        for e in E:
            for q in Q:
                for n in N:
                    yield (p, q, e, n)


def text():
    lines = ['p,q,e,n']
    lines += ['%s,%s,%s,%d' % r for r in rows()]
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    t = text()
    print('rows', t.count('\n') - 1, 'triples', len(P) * len(E) * len(Q))
    print('sha256', hashlib.sha256(t.encode()).hexdigest())
    if len(sys.argv) == 3 and sys.argv[1] == '--write':
        with open(sys.argv[2], 'w', newline='\n') as f:
            f.write(t)
