"""Check 04 (descriptive, defined AFTER the held-out run; not the frozen primary metric).
Equal-cost resource comparison on the frozen held-out rows: for each strict row (p,q,e,n) with n+s <= 13,
does the best FIXED design still have larger error at horizon n+s than the ADAPTIVE design at n?
If so, feedback saves at least s trials at that target error.  Exact rational comparison."""
import csv, json
from fractions import Fraction as F
from collections import defaultdict, Counter
rows = list(csv.DictReader(open('research/results/heldout/heldout_rows.csv')))
fx = defaultdict(dict); ad = {}; strict = {}
for r in rows:
    k = (r['p'], r['q'], r['e']); n = int(r['n'])
    fx[k][n] = F(r['fixed_err']); ad[(k, n)] = F(r['adaptive_err']); strict[(k, n)] = r['truth'] == 'strict'
out = Counter(); tot = Counter(); ex = []
for (k, n), s in strict.items():
    if not s or n > 11:
        continue
    tot[n] += 1
    save = 0
    for d in (1, 2):
        if fx[k][n + d] > ad[(k, n)]:
            save = d
    out[(n, save)] += 1
    if save >= 1:
        ex.append((float(fx[k][n] - ad[(k, n)]) * 100, k, n, save))
print('strict held-out rows with n<=11, by n: saves 0 / >=1 / >=2 trials')
summ = {}
for n in sorted(tot):
    a, b, c = out[(n, 0)], out[(n, 1)], out[(n, 2)]
    summ[n] = dict(strict=tot[n], save0=a, save_ge1=b + c, save_ge2=c)
    print('  n=%2d strict %4d | 0: %4d | >=1: %4d | >=2: %3d' % (n, tot[n], a, b + c, c))
allrows = sum(tot.values()); ge1 = sum(v['save_ge1'] for v in summ.values()); ge2 = sum(v['save_ge2'] for v in summ.values())
print('total strict rows n<=11: %d; save >=1 trial: %d (%.1f%%); >=2 trials: %d' % (allrows, ge1, 100 * ge1 / allrows, ge2))
ex.sort(reverse=True)
print('largest-gain rows that save trials (gain pp, triple, n, trials saved):')
for z in ex[:6]: print('  %.3f %s n=%d saves>=%d' % z)
json.dump(dict(by_n=summ, total=allrows, save_ge1=ge1, save_ge2=ge2), open('research/checks/check04_trial_savings.json', 'w'), indent=1)
