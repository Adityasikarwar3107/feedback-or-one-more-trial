"""Check 19: where is the certificate tightest?  (an observation about the conjecture of Supplementary Note 19)

C1, C2 and C3 are D_2(1,0) >= 0, D_1(1,-1) >= 0 and D_2(1,-1) >= 0.  For each draw, Check18ExponentReference.java finds
the cell of the whole certificate cone (1 <= t <= T, |j| <= T-t) with the smallest relative advantage
D / max(U(D)+, T(D)-).  If the conjecture holds because the early cells are the hardest, that cell should always be one
of these three.  Only the "random" draws (q uniform where C1-C3 hold) test this: "boundary" and "c3band" draws are
placed just above the four-trial boundary, so one of the three cells is near zero there by construction.  The sample is
spread evenly over the draws of the float64 GPU run, separately for each kind of draw, so it is not limited to the draws
with underflow.  With N draws per kind, the picks for N = 100 are among those for N = 1,500.  This is evidence about where a violation would first appear, not a proof.

usage: python -I check19_tightest_cell.py <gpu_extracted_dir> <work_dir> <out.json> <T> <draws per kind> [kaggle T of the draws, default 400]
"""
import collections, csv, glob, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, WORK, OUT, T, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
TK = sys.argv[6] if len(sys.argv) > 6 else '400'
os.makedirs(WORK, exist_ok=True)
rows = []
for f in sorted(glob.glob(os.path.join(SRC, 'gpu_search_shard*.csv'))):
    rows += [r for r in csv.DictReader(open(f, newline='')) if r['kind'] != 'control' and r['T'] == TK]
pick = []
for kind in ('random', 'boundary', 'c3band'):
    L = [r for r in rows if r['kind'] == kind]
    pick += [L[(2 * k + 1) * len(L) // (2 * N)] for k in range(N)]
a, b = os.path.join(WORK, 'tight_T%d_in.csv' % T), os.path.join(WORK, 'tight_T%d_out.csv' % T)
open(a, 'w', newline='\n').write(''.join('%d,%d,%s,%s,%s,0\n' % (k, T, r['p'], r['q'], r['e']) for k, r in enumerate(pick)))
subprocess.run(['java', '-Xmx1200m', os.path.join(HERE, 'Check18ExponentReference.java'), a, b, '3'], check=True,
               stdout=subprocess.DEVNULL)
CELL = {(2, 0): 'C1', (1, -1): 'C2', (2, -1): 'C3'}
count = {k: collections.Counter() for k in ('random', 'boundary', 'c3band')}
other, neg, judged = [], 0, 0
for s in csv.DictReader(open(b, newline='')):
    r = pick[int(s['id'])]
    c = CELL.get((int(s['min_t']), int(s['min_j'])), 'other')
    count[r['kind']][c] += 1
    neg += int(s['negative_cells'])
    judged += int(s['judged_cells'])
    if c == 'other':
        other.append(dict(kind=r['kind'], p=r['p'], q=r['q'], e=r['e'], t=int(s['min_t']), j=int(s['min_j']), rel=float(s['min_rel'])))
out = dict(T=T, draws=len(pick), judged_cells=judged, negative_cells=neg, tightest_cell={k: dict(v) for k, v in count.items()},
           other_cells=other[:50], n_other=len(other))
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps(out)[:1800])
