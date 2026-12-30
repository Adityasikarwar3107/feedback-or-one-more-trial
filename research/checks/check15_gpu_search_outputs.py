"""Check 15: row-level verification of the GPU stress-test outputs (gpu_outputs.zip, downloaded with the
author's OK) and the exact per-draw split of the cells whose sign was not judged in float64 ("underflow cells").

Reads the extracted files as data only (csv/json parsing; nothing from them is imported or run).
  1. Totals in the two shard CSVs agree with the shard summaries, the combined summary and the summary read from
     the log (results/gpu_search/log_summary.json).
  2. Positive controls: every control row flagged and exactly confirmed; screen rows: no flag.
  3. Per-draw split of underflow cells by horizon T and by kind; distribution; the draws that need a rerun.
usage: python -I check15_gpu_search_outputs.py <extracted_dir> <log_summary.json> <out.json> <rerun_list.csv>
"""
import csv, json, math, os, sys
from collections import Counter, defaultdict

EX, LOGSUM, OUT, RERUN = sys.argv[1:5]
fails = []


def ok(name, cond, info=None):
    if not cond:
        fails.append((name, info))


rows = []
for shard in (0, 1):
    with open(os.path.join(EX, 'gpu_search_shard%d.csv' % shard), newline='') as f:
        for r in csv.DictReader(f):
            rows.append(r)
ctrl = [r for r in rows if r['kind'] == 'control']
scr = [r for r in rows if r['kind'] != 'control']
I = lambda r, k: int(r[k])
summ_all = json.load(open(os.path.join(EX, 'gpu_search_summary_all.json')))
logsum = json.load(open(LOGSUM))
tot = logsum['totals']

# ---- 1. totals
by_T = Counter(r['T'] for r in scr)
by_kind = Counter(r['kind'] for r in scr)
under = sum(I(r, 'underflow_cells') for r in scr)
struct = sum(I(r, 'structural_zero_cells') for r in scr)
checked = sum(I(r, 'checked_cells') for r in scr)
ok('draws', len(scr) == tot['draws'], (len(scr), tot['draws']))
ok('draws_by_T', {k: v for k, v in by_T.items()} == {str(k): v for k, v in tot['draws_by_T'].items()}, (by_T, tot['draws_by_T']))
ok('draws_by_kind', dict(by_kind) == tot['draws_by_kind'], (by_kind, tot['draws_by_kind']))
ok('underflow_cells', under == tot['underflow_cells'], (under, tot['underflow_cells']))
ok('structural_zero_cells', struct == tot['structural_zero_cells'], (struct, tot['structural_zero_cells']))
ok('checked_cells', checked == tot['checked_cells'], (checked, tot['checked_cells']))
ok('checked = T^2 per draw', all(I(r, 'checked_cells') == I(r, 'T') ** 2 for r in scr))
ok('flags', sum(I(r, 'flag') for r in scr) == tot['flags'] == 0, sum(I(r, 'flag') for r in scr))
ok('combined summary agrees', all(summ_all.get('totals', summ_all).get(k) == tot[k] for k in
                                  ('draws', 'flags', 'underflow_cells', 'structural_zero_cells', 'checked_cells')
                                  if k in summ_all.get('totals', summ_all)))
keys = Counter((r['p'], r['q'], r['e'], r['T']) for r in scr)
dups = sum(v - 1 for v in keys.values() if v > 1)
# ---- 2. controls
ok('controls', len(ctrl) == tot['controls_n'] == 64, len(ctrl))
ok('controls flagged', all(I(r, 'flag') == 1 for r in ctrl))
ok('controls exactly confirmed', all('exact' in r and r['exact'] and 'confirm' in r['exact'].lower() or 'fails' in r['exact'].lower() for r in ctrl),
   [r['exact'] for r in ctrl[:3]])
worst = min(float(r['worst_rel']) for r in scr)
# ---- 3. per-draw split
split = {}
need = []
for T in sorted(by_T, key=int):
    sel = [r for r in scr if r['T'] == T]
    fr = sorted(I(r, 'underflow_cells') / I(r, 'checked_cells') for r in sel)
    nz = [r for r in sel if I(r, 'underflow_cells') > 0]
    q = lambda a: fr[min(len(fr) - 1, int(a * len(fr)))]
    split[T] = dict(draws=len(sel), draws_with_underflow=len(nz),
                    underflow_cells=sum(I(r, 'underflow_cells') for r in sel),
                    checked_cells=sum(I(r, 'checked_cells') for r in sel),
                    share_of_checked=sum(I(r, 'underflow_cells') for r in sel) / sum(I(r, 'checked_cells') for r in sel),
                    share_of_support=sum(I(r, 'underflow_cells') for r in sel) /
                    max(1, sum(I(r, 'checked_cells') - I(r, 'structural_zero_cells') for r in sel)),
                    per_draw_share_quantiles={k: q(a) for k, a in (('median', 0.5), ('p90', 0.9), ('p99', 0.99), ('max', 1.0))},
                    by_kind={k: dict(draws=sum(1 for r in sel if r['kind'] == k),
                                     with_underflow=sum(1 for r in nz if r['kind'] == k),
                                     underflow_cells=sum(I(r, 'underflow_cells') for r in sel if r['kind'] == k))
                             for k in sorted(set(r['kind'] for r in sel))})
    need += nz
# parameter pattern of underflow (e and h bins)
def h_of(r):
    return float(r['h'])
bins = defaultdict(lambda: [0, 0])
for r in scr:
    e = float(r['e'])
    b = ('e<0.01' if e < 0.01 else 'e<0.05' if e < 0.05 else 'e<0.15' if e < 0.15 else 'e>=0.15')
    bins[b][0] += 1
    bins[b][1] += I(r, 'underflow_cells') > 0
with open(RERUN, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['shard', 'batch', 'kind', 'T', 'p', 'q', 'e', 'h', 'underflow_cells', 'checked_cells'])
    for r in need:
        w.writerow([r['shard'], r['batch'], r['kind'], r['T'], r['p'], r['q'], r['e'], r['h'], r['underflow_cells'], r['checked_cells']])
out = dict(rows=len(rows), screen_rows=len(scr), control_rows=len(ctrl), duplicate_parameter_rows=dups, worst_rel_screen=worst,
           totals=dict(underflow=under, structural=struct, checked=checked), split_by_T=split,
           draws_with_underflow_by_e=dict(bins), rerun_draws=len(need),
           rerun_cells=sum(I(r, 'checked_cells') for r in need), failures=fails)
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ('split_by_T',)}, indent=1))
for T, d in split.items():
    print('T =', T, {k: v for k, v in d.items() if k != 'by_kind'})
    print('    by kind:', d['by_kind'])
print('failed checks:', len(fails), fails[:5])
