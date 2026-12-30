"""Check 14: the sufficient condition of Supplementary Note 17 with h > 3/2 relaxed to h > 1.

R  :=  e < r  and  (1-q)/2 + q e > r  and  C(q,e) > b3,
       C(q,e) = r(1-q)^2 + 2q(1-q)e + q^2{e^2 + 2re(1-e)},   b3 = 3r^2 - 2r^3.

Claim (a corollary of Theorem 2, Supplementary Note 19):
  (i)   e < r  <=>  h > 1;   (1-q)/2 + q e > r  <=>  q(1-2e) < p - r;  so the first two clauses say "neither dominates".
  (ii)  for e < r:  b3 = error of N^3,  C(q,e) = error of N E^2 (= E^2 N), and, per unit of r,
        b3 = r T^2 g0(1,0),  C = r U^2 g0(1,0)  (reflection: T F(0,0) = 2r F(1,0) for symmetric F).
  (iii) hence R  =>  E^2 N is strictly worse than N^3 at n = 3  =>  C1 or C2 fails (Lemma 19.4)
        =>  strict gain at every even n >= 4 and at odd n > (h+1)/(h-1) (Theorem 2d).
  (iv)  e < r and C > b3  =>  (1-q)/2 + q e > r   (if E dominated N, E^2 N could not lose to N^3).
Everything is exact (Fractions) and every optimal value comes from the Bellman recursion of exact_solver.py.

usage: python check14_relaxed_condition.py <development_grid.csv> <heldout_rows.csv> <out.json> [n_random] [seed]
"""
import csv, json, math, os, random, sys, time
from fractions import Fraction as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
from exact_solver import Model

DEV, HO, OUT = sys.argv[1:4]
NRAND = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
rng = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 1414)
fails, counts = {}, {}


def ok(name, cond, info=None):
    counts[name] = counts.get(name, 0) + 1
    if not cond:
        fails.setdefault(name, []).append(info)


def Cfun(q, e, r):
    return r * (1 - q) ** 2 + 2 * q * (1 - q) * e + q * q * (e * e + 2 * r * e * (1 - e))


def parts(p, q, e):
    r = 1 - p
    b3 = 3 * r * r - 2 * r ** 3
    A1, B, Cc = e < r, (1 - q) / 2 + q * e > r, Cfun(q, e, r) > b3
    return dict(A1=A1, B=B, Cc=Cc, R=A1 and B and Cc, R_v8=A1 and B and Cc and (((1 - e) / e) ** 2 > (p / r) ** 3))


def bellman_conditions(m):
    D = lambda t, i, j: (lambda v: v[0] - v[1])(m.action_values(t, i, j))   # N-first minus E-first; >= 0: E at least as good
    return dict(C1=D(2, 1, 0) >= 0, C2=D(1, 1, -1) >= 0, C3=D(2, 1, -1) >= 0)


def h_of(p, e):
    return math.log(float((1 - e) / e)) / math.log(float(p / (1 - p)))


t0 = time.time()
# ------------------------------------------------------------------ (i), (ii), (iii), (iv) on random rationals
nR = 0
for _ in range(NRAND):
    p = F(rng.randint(510, 990), 1000); r = 1 - p
    q = F(rng.randint(1, 1000), 1000); e = F(rng.randint(1, 499), 1000)
    if rng.random() < 0.15:                       # boundary draws: e = r exactly, or q(1-2e) = p - r exactly
        e = r if rng.random() < 0.5 and r < F(1, 2) else e
        if e < F(1, 2) and rng.random() < 0.5 and 0 < (p - r) / (1 - 2 * e) <= 1:
            q = (p - r) / (1 - 2 * e)
    m = Model(p, q, e)
    f = parts(p, q, e)
    ok('i_A1_iff_h_gt_1', f['A1'] == (m.mu > m.lam))
    ok('i_B_iff_q(1-2e)<p-r', f['B'] == (q * (1 - 2 * e) < p - r))
    ok('i_neither_iff_A1_and_B', (m.regime() == 'neither') == (f['A1'] and f['B']))
    ok('ii_b3_is_error_of_NNN', m.fixed_from(3, 0) / 2 == 3 * r * r - 2 * r ** 3)
    ok('ii_reflection_T', m.fixed_from(3, 0) == 2 * r * m.fixed_from(2, 0, 1, 0))
    ok('ii_reflection_U', m.fixed_from(1, 2) == 2 * r * m.fixed_from(0, 2, 1, 0))
    if f['A1']:
        ok('ii_C_is_error_of_NEE_when_e<r', m.fixed_from(1, 2) / 2 == Cfun(q, e, r), (str(p), str(q), str(e)))
        ok('ii_Cc_iff_UUg0(1,0)>TTg0(1,0)', f['Cc'] == (m.fixed_from(0, 2, 1, 0) > m.fixed_from(2, 0, 1, 0)))
        if f['Cc']:
            ok('iv_A1_and_Cc_implies_B', f['B'], (str(p), str(q), str(e)))
    if f['R']:
        nR += 1
        c = bellman_conditions(m)
        ok('iii_R_implies_not(C1 and C2)', not (c['C1'] and c['C2']), (str(p), str(q), str(e)))
        ok('iii_R_implies_E2N_suboptimal_n3', m.adaptive(3) < m.fixed_from(1, 2))
        for n in ((4, 5, 6) if nR <= 400 else (4,)):
            g = m.adaptive(n) < m.fixed(n)
            if n % 2 == 0:
                ok('iii_R_implies_gain_even_n', g, (str(p), str(q), str(e), n))
            elif n > (h_of(p, e) + 1) / (h_of(p, e) - 1):
                ok('iii_R_implies_gain_odd_n_beyond_threshold', g, (str(p), str(q), str(e), n))
# ------------------------------------------------------------------ development grid (n = 4, 6, 8; non-lattice)
dev = {}
for row in csv.DictReader(open(DEV, newline='')):
    if row['lattice'] != '0':
        continue
    key = (row['p'], row['q'], row['e'])
    dev.setdefault(key, {})[int(row['n'])] = row['strict'] == '1'
strict_sets = {n: {k for k, v in dev.items() if v[n]} for n in (4, 6, 8)}
ok('dev_same_strict_set_at_4_6_8', strict_sets[4] == strict_sets[6] == strict_sets[8])
dev_out = {}
c1fail = c2only = c3only = 0
missed = []
for k in sorted(dev):
    p, q, e = (F(x) for x in k)
    f = parts(p, q, e)
    if k in strict_sets[4]:
        m = Model(p, q, e)
        c = bellman_conditions(m)
        c1fail += not c['C1']
        c2only += c['C1'] and not c['C2']
        c3only += c['C1'] and c['C2'] and not c['C3']
        if not f['R']:
            missed.append(dict(p=k[0], q=k[1], e=k[2], h=round(h_of(p, e), 4), C1=c['C1'], C2=c['C2'], C3=c['C3']))
    for n in (4, 6, 8):
        s = dev[k][n]
        d = dev_out.setdefault(n, dict(strict=0, R_and_strict=0, R_not_strict=0, v8_and_strict=0, v8_not_strict=0))
        d['strict'] += s
        d['R_and_strict'] += f['R'] and s
        d['R_not_strict'] += f['R'] and not s
        d['v8_and_strict'] += f['R_v8'] and s
        d['v8_not_strict'] += f['R_v8'] and not s
for n in (4, 6, 8):
    ok('dev_R_never_false_positive', dev_out[n]['R_not_strict'] == 0, n)
# independent Bellman recheck of the dev grid's strict label on every R triple, n = 4, 6, 8
for k in sorted(dev):
    p, q, e = (F(x) for x in k)
    if parts(p, q, e)['R']:
        m = Model(p, q, e)
        for n in (4, 6, 8):
            ok('dev_R_rows_bellman_strict', m.adaptive(n) < m.fixed(n), (k, n))
# ------------------------------------------------------------------ frozen held-out grid (read only)
ho = {}
for row in csv.DictReader(open(HO, newline='')):
    if row['regime'] != 'neither':
        continue
    n = int(row['n'])
    p, q, e = F(row['p']), F(row['q']), F(row['e'])
    f = parts(p, q, e)
    d = ho.setdefault(n, dict(strict=0, R_and_strict=0, R_and_tie=0, R_and_tie_beyond_odd_threshold=0))
    s = row['truth'] == 'strict'
    d['strict'] += s
    d['R_and_strict'] += f['R'] and s
    if f['R'] and not s:
        d['R_and_tie'] += 1
        if n % 2 == 1 and n > (h_of(p, e) + 1) / (h_of(p, e) - 1):
            d['R_and_tie_beyond_odd_threshold'] += 1
for n, d in ho.items():
    if n >= 4 and n % 2 == 0:
        ok('heldout_R_never_tie_at_even_n', d['R_and_tie'] == 0, n)
    if n >= 5 and n % 2 == 1:
        ok('heldout_R_never_tie_beyond_odd_threshold', d['R_and_tie_beyond_odd_threshold'] == 0, n)

out = dict(random_draws=NRAND, random_R_draws=nR, checks={k: dict(n=v, failed=len(fails.get(k, []))) for k, v in counts.items()},
           failures={k: v[:5] for k, v in fails.items()}, dev=dev_out,
           dev_strict_breakdown_bellman=dict(C1_fails=c1fail, only_C2_fails=c2only, only_C3_fails=c3only),
           dev_missed_by_R=dict(count=len(missed), C1_fails=sum(not z['C1'] for z in missed),
                                only_C2_fails=sum(z['C1'] and not z['C2'] for z in missed), rows=missed),
           heldout=dict(sorted(ho.items())), seconds=round(time.time() - t0, 1))
json.dump(out, open(OUT, 'w'), indent=1, default=str)
for k, v in out['checks'].items():
    print(f"{k:48s} n={v['n']:6d} failed={v['failed']}")
print('dev:', dev_out)
print('dev strict breakdown (Bellman):', out['dev_strict_breakdown_bellman'])
print('missed by R:', {k: v for k, v in out['dev_missed_by_R'].items() if k != 'rows'})
print('held-out (neither):', {n: d for n, d in sorted(ho.items())})
print('failed kinds:', len(fails), '| seconds', out['seconds'])
