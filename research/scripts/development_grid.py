"""Exploration 1: independently recompute the earlier table offgrid.csv and cross-tabulate
strict gains against Blackwell-dominance regimes.

usage: python development_grid.py <path-to-offgrid.csv> <out.csv>
"""
import csv, sys, time
from fractions import Fraction as F
from collections import Counter
sys.path.insert(0, __import__('os').path.dirname(__file__))
from exact_solver import Model

src, dst = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src, newline='')))
t0 = time.time()
out = []
mism = 0
tab = Counter()
for x in rows:
    p, q, e, n = F(x['p']), F(x['q']), F(x['e']), int(x['n'])
    m = Model(p, q, e)
    ad = m.adaptive(n)
    fx = m.fixed_all(n)
    fbest = min(fx)
    den = int(x['den'])
    # the earlier table stores numerators over den = 2*D^n ; ours are 2*error
    ok = (F(int(x['fixed']), den) * 2 == fbest) and (F(int(x['adaptive']), den) * 2 == ad)
    mism += (not ok)
    strict = int(ad < fbest)
    assert strict == int(x['strict'])
    reg = m.regime()
    lattice = int(x['lattice'])
    hnum = None
    kbest = [k for k, v in enumerate(fx) if v == fbest]
    out.append(dict(p=x['p'], q=x['q'], e=x['e'], n=n, regime=reg, lattice=lattice, strict=strict,
                    sufficient=x['sufficient'], kbest='|'.join(map(str, kbest)),
                    gap_pp=float(100 * (fbest - ad) / 2), fixed=float(fbest / 2), adaptive=float(ad / 2)))
    tab[(n, lattice, reg, strict)] += 1
with open(dst, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)
print('rows', len(rows), 'value mismatches with the earlier table:', mism, 'time %.1fs' % (time.time() - t0))
for k in sorted(tab):
    print(k, tab[k])
