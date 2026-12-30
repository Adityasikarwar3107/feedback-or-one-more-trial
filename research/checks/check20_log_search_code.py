"""Check 20: the released log-domain code itself, cell by cell, against the independent recursion.

Check 18 compares the Kaggle rows with the independent recursion only through counts and the smallest cell; its
cell-by-cell comparison uses a re-implementation of the logarithmic algorithm inside the Java file.  Here the functions
of release/kaggle/gpu_search_log.py (_init, _terms, _split, _row: the code that ran on Kaggle, here on a CPU) are run on one
re-screened draw at T = 400, and every row-1 cell is compared with the row dump of Check18ExponentReference.java.

usage: python -B check20_log_search_code.py <log_extracted_dir> <work_dir> <out.json> <which>
  which = deepest : the T = 400 draw with the smallest log-magnitude
  which = tight   : the C3-band draw, among 2,000 spread over the list, with the smallest C3 margin (nearest to zero)
"""
import csv, glob, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'release', 'kaggle'))
import torch
import gpu_search_log as L

torch.set_num_threads(2)
SRC, WORK, OUT, WHICH = sys.argv[1:5]
os.makedirs(WORK, exist_ok=True)
t0 = time.time()
rows = []
for f in sorted(glob.glob(os.path.join(SRC, 'gpu_search_log_part*.csv'))):
    rows += [r for r in csv.DictReader(open(f, newline='')) if r['orig_shard'] != '-1' and r['T'] == '400']


def c3_margin(r):
    p, q, e = float(r['p']), float(r['q']), float(r['e'])
    rr = 1 - p
    lam, mu = p / rr, (1 - e) / e

    def d(x):
        rho, sc = max(x, 1 / x), min(x, 1.0)
        return sc * (q * max((1 - e) - e * rho, 0) - max(p - rr * rho, 0))
    U = q * e * max(d(lam), 0) + q * (1 - e) * max(d(lam / mu ** 2), 0) + (1 - q) * max(d(lam / mu), 0)
    V = rr * max(-d(lam ** 2 / mu), 0) + p * max(-d(1 / mu), 0)
    return (U - V) / max(U, V)


if WHICH == 'deepest':
    r = min(rows, key=lambda r: float(r['min_log_scale']))
else:
    band = [r for r in rows if r['kind'] == 'c3band']
    r = min(band[::max(1, len(band) // 2000)], key=c3_margin)
p, q, e, T = float(r['p']), float(r['q']), float(r['e']), 400
a, b, d = (os.path.join(WORK, WHICH + x) for x in ('_in.csv', '_out.csv', '_rows.csv'))
open(a, 'w', newline='\n').write('0,400,%s,%s,%s,0\n' % (r['p'], r['q'], r['e']))
subprocess.run(['java', '-Xmx800m', os.path.join(HERE, 'Check18ExponentReference.java'), a, b, '2', d], check=True,
               stdout=subprocess.DEVNULL)
ref = {}
for line in open(d):
    _, t, j, v = line.rstrip('\n').split(',')
    ref.setdefault(int(t), []).append(float(v) if v else None)             # j runs from -(T-t) to T-t in order

P, Q, E = (torch.tensor(v, dtype=torch.float64).view(1, 1, 1) for v in (p, q, e))
k = (torch.log(Q * E), torch.log(Q * (1.0 - E)), torch.log(1.0 - Q), torch.log(1.0 - P), torch.log(P))
A, B = L._init(torch, P, Q, E, T)
worst, zdiff, sdiff, judged, zeros, neg, minrel = 0.0, 0, 0, 0, 0, 0, 9.0
for t in range(1, T + 1):
    if t > 1:
        A, B = L._terms(torch, Lp, Ln, k)
    rel, zero, _ = L._row(torch, A, B, A.shape[1] // 2)
    rel, zero = rel[0].tolist(), zero[0].tolist()
    assert len(rel) == len(ref[t]) == 2 * (T - t) + 1
    for x, z, v in zip(rel, zero, ref[t]):
        if z != (v is None):
            zdiff += 1
        elif z:
            zeros += 1
        else:
            judged += 1
            worst = max(worst, abs(x - v))
            sdiff += (x > 0) != (v > 0) or (x < 0) != (v < 0)
            neg += x < 0
            minrel = min(minrel, x)
    if t < T:
        Lp, Ln = L._split(torch, A, B)
out = dict(which=WHICH, kind=r['kind'], p=p, q=q, e=e, T=T, min_log_scale_kaggle=float(r['min_log_scale']),
           zero_cells=zeros, judged_cells=judged, zero_differences=zdiff, sign_differences=sdiff, negative_cells=neg,
           smallest_rel=minrel, max_abs_diff_rel=worst, torch=torch.__version__, seconds=round(time.time() - t0, 1))
out['ok'] = (zdiff == 0 and sdiff == 0 and neg == 0 and worst < 1e-12 and zeros == int(r['zero_cells'])
             and judged == int(r['judged_cells']))
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps(out))
