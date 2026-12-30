"""Check 06: verify the downloaded outputs of Kaggle run kaggle_tpu_run, Version 1 (CPU, 4 cores).

usage: python -I check06_cpu_search_outputs.py <extracted_dir> <log_summary.json> <local protocol dir> <out.json>

The extracted files are treated as data only: nothing in <extracted_dir> is imported or executed.  Trusted code is
imported from this repository (release/kaggle/cpu_search.py and research/scripts/exact_solver.py).
  1. cpu_search_summary.json agrees with the summary read from the Kaggle log.
  2. Row-level: cpu_search_float.csv / cpu_search_exact.csv have the reported counts, no flag and no negative cell anywhere.
  3. Determinism: a sample of rows is regenerated from the seeds with the trusted code; parameters must match exactly.
  4. Independent exact re-check: for a sample of exact-mode points, D_t(1,j) = (N-first minus E-first Bellman value) is
     recomputed with research/scripts/exact_solver.py (a different recursion) and must be >= 0 on the certificate cone.
  5. Equal-cost re-run: numeric agreement of the Kaggle summaries and task tables with the local frozen results.
"""
import csv, json, os, random, sys, time, math
from fractions import Fraction as F

EX, LOGSUM, PROT, OUT = sys.argv[1:5]
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'release', 'kaggle'))
sys.path.insert(0, os.path.join(ROOT, 'research', 'scripts'))
import cpu_search as C          # trusted local copy (seed/worker env options added; defaults unchanged)
from exact_solver import Model           # independent exact Bellman solver

rep = {}
t0 = time.time()

# 1. summary versus log
summ = json.load(open(os.path.join(EX, 'cpu_search_summary.json')))
logs = json.load(open(LOGSUM))['conjecture_stress_test']
keys = ['seed', 'workers', 't_max', 'exact_t', 'exact_depth', 'rel_tol', 'float_draws', 'float_flags',
        'flags_exact_confirmed', 'flags_unresolved', 'flags_cleared_exactly', 'float_errors', 'exact_points',
        'exact_errors', 'exact_counterexamples', 'worst_float_rel']
rep['summary_matches_log'] = {k: (summ.get(k) == logs.get(k)) for k in keys}
assert all(rep['summary_matches_log'].values()), rep['summary_matches_log']

# 2. row level
fl = list(csv.DictReader(open(os.path.join(EX, 'cpu_search_float.csv'), newline='')))
ex = list(csv.DictReader(open(os.path.join(EX, 'cpu_search_exact.csv'), newline='')))
kinds = {}
for r in fl:
    kinds[r['kind']] = kinds.get(r['kind'], 0) + 1
hs = [float(r['h']) for r in ex if r['h']]
rep['float_rows'] = dict(rows=len(fl), unique_k=len({r['k'] for r in fl}), kinds=kinds,
                         flags=sum(int(r['float_flag']) for r in fl), errors=sum(r['kind'] == 'error' for r in fl),
                         min_worst_rel=min(float(r['worst_rel']) for r in fl if r['kind'] != 'error'),
                         nonempty_exact_field=sum(1 for r in fl if r['exact']))
rep['exact_rows'] = dict(rows=len(ex), unique_k=len({r['k'] for r in ex}),
                         unique_points=len({(r['p'], r['q'], r['e']) for r in ex}),
                         depths=sorted({r['depth'] for r in ex}),
                         negative_rows=sum(1 for r in ex if r['exact_negative'] != '[]'),
                         error_rows=sum(1 for r in ex if r['exact_negative'].startswith('error')),
                         h_min=min(hs), h_max=max(hs),
                         h_in_c3_band_1p72_2p00=sum(1 for h in hs if 1.72 < h < 2.0),
                         p_range=[min(float(F(r['p'])) for r in ex), max(float(F(r['p'])) for r in ex)])
assert rep['float_rows']['rows'] == summ['float_draws'] and rep['float_rows']['flags'] == 0
assert rep['exact_rows']['rows'] == summ['exact_points'] and rep['exact_rows']['negative_rows'] == 0

# 3. determinism: regenerate sampled rows from the seeds with the trusted code
rng = random.Random(606)
fl_by_k = {int(r['k']): r for r in fl}
ex_by_k = {int(r['k']): r for r in ex}
fk = rng.sample(sorted(fl_by_k), 40)
ek = rng.sample(sorted(ex_by_k), 40)
mism = []
for k in fk:
    g = random.Random(C.SEED * 1000003 + k)
    p, q, e, h = C.draw(g, k % 2 == 1)
    r = fl_by_k[k]
    if not (float(r['p']) == p and float(r['q']) == q and float(r['e']) == e):
        mism.append(('float', k))
for k in ek:
    g = random.Random(C.SEED * 7919 + k)
    while True:
        p, q, e, h = C.draw(g, boundary=True)
        P, Q, E = F(p).limit_denominator(10 ** 4), F(q).limit_denominator(10 ** 6), F(e).limit_denominator(10 ** 12)
        if C.exact_conditions(P, Q, E):
            break
    r = ex_by_k[k]
    if (str(P), str(Q), str(E)) != (r['p'], r['q'], r['e']):
        mism.append(('exact', k))
rep['determinism'] = dict(float_rows_checked=len(fk), exact_rows_checked=len(ek), mismatches=mism)
assert not mism, mism

# 4. independent exact re-check with core.Model (different recursion) on a sample of exact-mode points
DEPTH = int(os.environ.get('CHECK06_DEPTH', 14))
sample = rng.sample(sorted(ex_by_k), int(os.environ.get('CHECK06_N', 6)))
ind = []
for k in sample:
    r = ex_by_k[k]
    P, Q, E = F(r['p']), F(r['q']), F(r['e'])
    m = Model(P, Q, E)
    t1 = time.time()
    worst = None
    for t in range(1, DEPTH + 1):
        for j in range(-(DEPTH - t), DEPTH - t + 1):
            vn, ve = m.action_values(t, 1, j)
            d = vn - ve
            worst = d if worst is None or d < worst else worst
    ind.append(dict(k=k, p=r['p'], q=r['q'], e=r['e'], h=float(r['h']), depth=DEPTH, min_D_nonnegative=bool(worst >= 0),
                    seconds=round(time.time() - t1, 2)))
rep['independent_exact_recheck'] = ind
assert all(x['min_D_nonnegative'] for x in ind)


# 5. equal-cost re-run versus local frozen results
def leaves(a, b, path=''):
    out = []
    if isinstance(a, dict):
        for k in a:
            if k in b:
                out += leaves(a[k], b[k], path + '/' + str(k))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += leaves(x, y, path + '[%d]' % i)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if 'seconds' not in path:
            out.append((path, abs(a - b), a == b))
    return out


eq = {}
for fam, suff in (('A', ''), ('B', '_B')):
    kg = json.load(open(os.path.join(EX, 'heldout_summary%s.json' % suff)))
    lo = json.load(open(os.path.join(PROT, 'heldout_summary%s.json' % suff)))
    lv = leaves(kg, lo)
    kt = list(csv.DictReader(open(os.path.join(EX, 'heldout_tasks%s.csv' % suff), newline='')))
    lt = list(csv.DictReader(open(os.path.join(PROT, 'heldout_tasks%s.csv' % suff), newline='')))
    assert len(kt) == len(lt)
    dmax, nequal, ntot = 0.0, 0, 0
    for a, b in zip(kt, lt):
        for c in a:
            try:
                x, y = float(a[c]), float(b[c])
            except ValueError:                  # text column (e.g. regime): compare as strings
                nequal += (a[c] == b[c]); ntot += 1; continue
            if math.isnan(x) and math.isnan(y):
                nequal += 1; ntot += 1; continue
            dmax = max(dmax, abs(x - y)); nequal += (x == y); ntot += 1
    eq[fam] = dict(summary_numeric_leaves=len(lv), summary_identical_leaves=sum(1 for _, _, s in lv if s),
                   summary_max_abs_diff=max((d for _, d, _ in lv), default=0.0),
                   tasks_rows=len(kt), task_values=ntot, task_values_identical=nequal, task_max_abs_diff=dmax,
                   decision_kaggle=kg['primary']['decision'], decision_local=lo['primary']['decision'])
rep['equal_cost_rerun_vs_local'] = eq
rep['seconds'] = round(time.time() - t0, 1)
json.dump(rep, open(OUT, 'w'), indent=1)
print(json.dumps(rep, indent=1))
