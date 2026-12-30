"""Check 16: validate the log-domain re-screen (release/kaggle/gpu_search_log.py) before it runs on Kaggle.

  1. Built-in self-check of gpu_search_log.py: agreement with the float64 screen on draws without underflow, agreement with
     an independent mpmath reference (128-bit, unbounded exponent) at T = 84 on the smallest-e draw of the rerun list,
     whose float64 screen does underflow there, and flagged positive controls.
  2. mpmath agreement, cell by cell, on six more rerun draws: three spread over e at T = 40 and three of the smallest e
     at T = 84, where the float64 screen leaves cells unjudged.
  3. Exact rationals: on two draws at T = 14 the zero pattern equals the exact zero pattern (core.Model advantage).
  4. One rerun draw at its own horizon T = 400 on the CPU: no flag, judged + zero = T^2, the originally judged cells are
     still judged, and the run time of the log-domain screen against the float64 screen (for the Kaggle plan).
usage: python -B check16_log_domain_validation.py <rerun_underflow_draws.csv> <gpu_search_shard0.csv> <out.json>
"""
import csv, json, os, random, sys, time
from fractions import Fraction as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'release', 'kaggle'))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import gpu_search_log as L
import gpu_search as G
from exact_solver import Model
import torch

RERUN, SHARD0, OUT = sys.argv[1:4]
rows = list(csv.DictReader(open(RERUN, newline='')))
out = {}
t0 = time.time()
# 1. built-in self-check
sc = L.self_check(torch, 'cpu', random.Random(16), rows)
out['self_check'] = dict(ok=sc['ok'], mp=sc['mp_agree'], float_ok=all(r['ok'] for r in sc['float_agree']),
                         n_float=len(sc['float_agree']))
print('1. self-check ok:', sc['ok'], '| mp:', sc['mp_agree'])
# 2. mpmath on three draws spread over e (T = 40) and three of the smallest e (T = 84, float64 underflows)
by_e = sorted(rows, key=lambda r: float(r['e']))
spread = [by_e[int(f * (len(by_e) - 1))] for f in (0.25, 0.5, 0.95)]
smallest = [by_e[k] for k in (2, 3, 4)]               # float64 underflows for these already at T = 84
picks = spread
res2 = []
for r, T in [(x, 40) for x in spread] + [(x, 84) for x in smallest]:
    p, q, e = float(r['p']), float(r['q']), float(r['e'])
    ref = L.mp_row1(p, q, e, T)
    got = L.log_row1_trace(torch, p, q, e, T)
    diff = max((abs(ref[k] - got[k]) for k in ref if ref[k] is not None and got[k] is not None), default=0.0)
    pattern = all((ref[k] is None) == (got[k] is None) for k in ref)
    fu = L.float_underflow_cells(torch, p, q, e, T)
    neg = sum(1 for v in ref.values() if v is not None and v < -L.REL_TOL)
    res2.append(dict(e=e, T=T, cells=len(ref), zero=sum(v is None for v in ref.values()), float_underflow=fu,
                     max_abs_diff=diff, zero_pattern_equal=pattern, mp_negative_cells=neg))
out['mp_more'] = res2
print('2. mpmath, 6 draws:', [(x['T'], '%.3g' % x['e'], x['float_underflow'], x['max_abs_diff'], x['zero_pattern_equal']) for x in res2])
# 3. exact zero pattern against rational arithmetic (core.Model action values) at T = 14
res3 = []
for r in picks[:2]:
    p, q, e = float(r['p']), float(r['q']), float(r['e'])
    P, Q, E = F(p).limit_denominator(10 ** 6), F(q).limit_denominator(10 ** 12), F(e).limit_denominator(10 ** 15)
    m = Model(P, Q, E)
    T = 14
    got = L.log_row1_trace(torch, float(P), float(Q), float(E), T)
    agree = True
    for (t, j), v in got.items():
        vn, ve = m.action_values(t, 1, j)
        d = vn - ve
        exact_zero = (d == 0) and (vn == ve)
        if v is None and d != 0:
            agree = False
        if v is not None and d != 0 and (v < 0) != (d < 0):
            agree = False
    res3.append(dict(p=str(P), q=str(Q), e=str(E), T=T, sign_and_zero_agree=agree))
out['exact_pattern'] = res3
print('3. exact pattern:', res3)
# 4. one rerun draw at T = 400 on the CPU, with timing
orig = {}
for rr in csv.DictReader(open(SHARD0, newline='')):
    orig[(rr['p'], rr['q'], rr['e'], rr['T'])] = rr
r400 = next(r for r in rows if r['T'] == '400' and r['shard'] == '0')
p, q, e = float(r400['p']), float(r400['q']), float(r400['e'])
o = orig[(r400['p'], r400['q'], r400['e'], '400')]
ta = time.time()
wf, tf, jf, uf, sf, chk = G.screen_batch(torch, 'cpu', [(p, q, e)], 400)
tfl = time.time() - ta
tb = time.time()
wl, tl, jl, zl, jdl, ml = L.screen_batch_log(torch, 'cpu', [(p, q, e)], 400)
tlog = time.time() - tb
originally_judged = int(o['checked_cells']) - int(o['structural_zero_cells']) - int(o['underflow_cells'])
out['T400'] = dict(p=p, q=q, e=e, worst_float=wf[0], worst_log=wl[0], flag_log=wl[0] < -L.REL_TOL,
                   float_underflow=uf[0], float_structural=sf[0], orig_underflow=int(o['underflow_cells']),
                   orig_structural=int(o['structural_zero_cells']), zero_log=zl[0], judged_log=jdl[0],
                   judged_plus_zero_equals_T2=zl[0] + jdl[0] == 400 * 400, originally_judged=originally_judged,
                   still_judged=jdl[0] >= originally_judged, min_log_scale=ml[0], seconds_float=round(tfl, 2),
                   seconds_log=round(tlog, 2), ratio=round(tlog / tfl, 2))
print('4. T=400 draw:', out['T400'])
out['all_ok'] = bool(sc['ok'] and all(x['max_abs_diff'] <= 1e-9 and x['zero_pattern_equal'] and x['mp_negative_cells'] == 0
                                      for x in res2) and all(x['float_underflow'] > 0 for x in res2[3:]) and all(x['sign_and_zero_agree'] for x in res3)
                     and not out['T400']['flag_log'] and out['T400']['judged_plus_zero_equals_T2']
                     and out['T400']['still_judged'] and out['T400']['float_underflow'] == out['T400']['orig_underflow'])
out['seconds'] = round(time.time() - t0, 1)
json.dump(out, open(OUT, 'w'), indent=1)
print('ALL OK:', out['all_ok'], '| seconds', out['seconds'])
