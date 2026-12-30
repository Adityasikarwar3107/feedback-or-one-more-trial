"""Check 18: precision of the log-domain re-screen, and an independent full-depth recomputation of 30 of its draws.

Why.  In the log domain a value e^L is stored as L, so one rounding of L is a RELATIVE error of about |L| * 1.1e-16 in
the value.  The re-screen reached L = -14,930, where one rounding costs about 1e-12, and up to 1,500 steps accumulate.
The docstring of gpu_search_log.py says that every rounding error is about 1e-16; that is wrong for very small cells.  (The
script is kept byte-identical to the one that ran on Kaggle, so the correction stands here.)
This check measures the error against the flag tolerance 1e-10.

How.  Check18ExponentReference.java is a separate implementation: every cell is mantissa * 2^exponent, so its rounding
errors are about 1e-16 relative at any magnitude, nothing can underflow, and it computes only the diamond of cells that
can reach row 1.  It is
  (a) compared cell by cell with 128-bit mpmath (mp_row1) at T = 30 on three draws;
  (b) run to full depth on 6 draws at T = 1500 (the 2 with the smallest log-magnitude, 4 spread over the list) and 24
      at T = 400 (the 4 smallest, 20 spread), and compared with the Kaggle rows: exactly zero cells, judged cells and the
      logarithm of the smallest judged cell; it counts negative cells itself;
  (c) for the deepest draw at T = 1500 and the 4 deepest at T = 400, compared cell by cell on row 1 with the log-domain
      algorithm, re-implemented alongside.

usage: python -I check18_log_precision.py <log_extracted_dir> <work_dir> <out.json>      (needs Java 21 and mpmath; ~10 min)
"""
import csv, glob, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, WORK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
JAVA = ['java', '-Xmx1200m', os.path.join(HERE, 'Check18ExponentReference.java')]
THREADS = '3'
os.makedirs(WORK, exist_ok=True)


def mp_row1(p, q, e, T, prec=128):
    """D_t(1,j) / max(U(D)+, T(D)-) on the certificate cone in 128-bit arithmetic; None for exactly zero cells."""
    import mpmath as mp
    mp.mp.prec = prec
    P, Q, E = mp.mpf(p), mp.mpf(q), mp.mpf(e)
    R = 1 - P
    lam, mu, m = P / R, (1 - E) / E, T - 1
    D, S, out = {}, {}, {}
    for i in range(1 - m, 2 + m):
        for j in range(-m, m + 1):
            x = mp.power(lam, i) * mp.power(mu, j)
            rho, sc = max(x, 1 / x), min(x, mp.mpf(1))
            gE = sc * Q * max((1 - E) - E * rho, 0) if not (i == 0 and abs(j) == 1) else mp.mpf(0)
            gN = sc * max(P - R * rho, 0) if not (j == 0 and abs(i) == 1) else mp.mpf(0)
            D[i, j], S[i, j] = gE - gN, max(gE, gN)
    for t in range(1, T + 1):
        k = T - t
        if t > 1:
            nD, nS = {}, {}
            for i in range(1 - k, 2 + k):
                for j in range(-k, k + 1):
                    U = Q * E * max(D[i, j + 1], 0) + Q * (1 - E) * max(D[i, j - 1], 0) + (1 - Q) * max(D[i, j], 0)
                    V = R * max(-D[i + 1, j], 0) + P * max(-D[i - 1, j], 0)
                    nD[i, j], nS[i, j] = U - V, max(U, V)
            D, S = nD, nS
        for j in range(-k, k + 1):
            out[t, j] = None if S[1, j] == 0 else float(D[1, j] / S[1, j])
    return out


def java(lines, name, dump=False):
    a, b, d = (os.path.join(WORK, name + x) for x in ('_in.csv', '_out.csv', '_rows.csv'))
    open(a, 'w', newline='\n').write('\n'.join(lines) + '\n')
    subprocess.run(JAVA + [a, b, THREADS] + ([d] if dump else []), check=True)
    return list(csv.DictReader(open(b, newline=''))), (d if dump else None)


t0 = time.time()
rows = []
for f in sorted(glob.glob(os.path.join(SRC, 'gpu_search_log_part*.csv'))):
    rows += [r for r in csv.DictReader(open(f, newline='')) if r['orig_shard'] != '-1']
by = {T: sorted((r for r in rows if r['T'] == T), key=lambda r: float(r['min_log_scale'])) for T in ('400', '1500')}
order = {T: [r for r in rows if r['T'] == T] for T in by}                      # file order, for the spread picks


def spread(T, n, used):
    L = [r for r in order[T] if id(r) not in used]
    return [L[(2 * k + 1) * len(L) // (2 * n)] for k in range(n)]


deep, main = by['1500'][:2], by['400'][:4]
deep += spread('1500', 4, {id(r) for r in deep})
main += spread('400', 20, {id(r) for r in main})
out = dict(ok=True, reference_vs_mpmath=[], draws=[])

# (a) reference against mpmath
val = [by['400'][0], main[5], next(r for r in order['400'] if r['kind'] == 'c3band' and float(r['e']) > 0.02)]
_, d = java(['%d,30,%s,%s,%s,0' % (k, r['p'], r['q'], r['e']) for k, r in enumerate(val)], 'val', dump=True)
got = {}
for line in open(d):
    k, t, j, v = line.rstrip('\n').split(',')
    got[int(k), int(t), int(j)] = float(v) if v else None
for k, r in enumerate(val):
    ref = mp_row1(float(r['p']), float(r['q']), float(r['e']), 30)
    same = all((v is None) == (got[k, t, j] is None) for (t, j), v in ref.items())
    diff = max(abs(v - got[k, t, j]) for (t, j), v in ref.items() if v is not None and got[k, t, j] is not None)
    out['reference_vs_mpmath'].append(dict(kind=r['kind'], e=float(r['e']), T=30, cells=len(ref),
                                           zero_patterns_equal=same, max_abs_diff=diff, ok=same and diff < 1e-13))
    out['ok'] &= same and diff < 1e-13
print(json.dumps(out['reference_vs_mpmath']), flush=True)

# (b), (c) full-depth draws
pick = [(r, k < 4) for k, r in enumerate(main)] + [(r, k == 0) for k, r in enumerate(deep)]
res, _ = java(['%d,%s,%s,%s,%s,%d' % (k, r['T'], r['p'], r['q'], r['e'], lg) for k, (r, lg) in enumerate(pick)], 'full')
for (r, lg), s in zip(pick, res):
    x = dict(kind=r['kind'], T=int(r['T']), e=float(r['e']), zero_equal=s['zero_cells'] == r['zero_cells'],
             judged_equal=s['judged_cells'] == r['judged_cells'], judged_cells=int(s['judged_cells']),
             negative_cells=int(s['negative_cells']), smallest_rel=float(s['min_rel']), at=(int(s['min_t']), int(s['min_j'])),
             min_log_reference=float(s['min_log_scale']), min_log_kaggle=float(r['min_log_scale']),
             seconds=float(s['seconds']))
    x['log_error_deepest_cell'] = abs(x['min_log_reference'] - x['min_log_kaggle'])
    x['ok'] = x['zero_equal'] and x['judged_equal'] and x['negative_cells'] == 0 and x['log_error_deepest_cell'] < 1e-9
    if lg:
        x.update(log_vs_reference_max_abs_diff_rel=float(s['log_max_abs_diff']), log_zero_differences=int(s['log_zero_diff']),
                 log_sign_differences=int(s['log_sign_diff']), log_negative_cells=int(s['log_negative_cells']))
        x['ok'] &= (x['log_vs_reference_max_abs_diff_rel'] < 1e-10 and x['log_zero_differences'] == 0
                    and x['log_sign_differences'] == 0 and x['log_negative_cells'] == 0)
    out['draws'].append(x)
    out['ok'] &= x['ok']
for T in (400, 1500):
    D = [x for x in out['draws'] if x['T'] == T]
    c = [x['log_vs_reference_max_abs_diff_rel'] for x in D if 'log_vs_reference_max_abs_diff_rel' in x]
    out['summary_T%d' % T] = dict(draws=len(D), judged_cells=sum(x['judged_cells'] for x in D),
                                  negative_cells=sum(x['negative_cells'] for x in D),
                                  smallest_rel=min(x['smallest_rel'] for x in D),
                                  max_log_error_deepest_cell=max(x['log_error_deepest_cell'] for x in D),
                                  cellwise_compared_draws=len(c), cellwise_max_abs_diff_rel=max(c))
out['seconds'] = round(time.time() - t0, 1)
json.dump(out, open(OUT, 'w'), indent=1)
print('ALL OK' if out['ok'] else 'NOT OK', json.dumps({k: v for k, v in out.items() if k.startswith('summary')}))
