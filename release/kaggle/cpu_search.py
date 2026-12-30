"""Parallel, time-budgeted stress test of the conjecture (Supplementary Note 19), for a Kaggle TPU-VM host CPU.
Uses every CPU core (multiprocessing). The TPU chip itself is not used: the check needs float64 / exact arithmetic.
Phase 1 (float screen, 40% of the budget): random and boundary draws, D_t(1,j) for t <= C2_T_MAX, relative to the
two subtracted terms; every flag is re-checked exactly up to C2_EXACT_T (deeper flags are reported as 'unresolved').
Phase 2 (exact mode, remaining budget): boundary points checked entirely in rational arithmetic to C2_EXACT_DEPTH.
Outputs (written incrementally): cpu_search_float.csv, cpu_search_exact.csv, cpu_search_summary.json, cpu_search_progress.json.
"""
import csv, json, math, os, random, sys, time, platform
import multiprocessing as mp
from fractions import Fraction as F
import numpy as np

SEED = int(os.environ.get('C2_SEED', 0x1352963))   # default = the seed of the first Kaggle run (Version 1)
T_MAX = int(os.environ.get('C2_T_MAX', 120))
EXACT_T = int(os.environ.get('C2_EXACT_T', 20))
EXACT_DEPTH = int(os.environ.get('C2_EXACT_DEPTH', 20))
BUDGET = float(os.environ.get('C2_TIME_BUDGET', 7.0 * 3600))   # seconds for both phases together
FLOAT_SHARE = float(os.environ.get('C2_FLOAT_SHARE', 0.4))
REL_TOL = 1e-10
START = time.time()


def d_one(x, p, q, e):
    r = 1 - p; sc = min(1.0, x); rho = max(x, 1.0 / x)
    return sc * (q * max((1 - e) - e * rho, 0.0) - max(p - r * rho, 0.0))


def conditions(p, q, e):
    r = 1 - p; lam = p / r; mu = (1 - e) / e
    neither = e < r and q * (1 - 2 * e) < p - r
    pos = lambda x: max(d_one(x, p, q, e), 0.0); neg = lambda x: max(-d_one(x, p, q, e), 0.0)
    c2 = d_one(lam / mu, p, q, e) >= -1e-15
    c1 = q * e * pos(lam * mu) + q * (1 - e) * pos(lam / mu) + (1 - q) * pos(lam) - r * neg(lam ** 2) - p * neg(1.0) >= -1e-15
    c3 = q * e * pos(lam) + q * (1 - e) * pos(lam / mu ** 2) + (1 - q) * pos(lam / mu) - r * neg(lam ** 2 / mu) - p * neg(1 / mu) >= -1e-15
    return neither, c1, c2, c3


def exact_conditions(p, q, e):
    p, q, e = F(p), F(q), F(e)
    if not (F(1, 2) < p < 1 and 0 < q <= 1 and 0 < e < F(1, 2)):
        return False
    r = 1 - p; lam = p / r; mu = (1 - e) / e
    def d(x):
        rho, sc = (x, F(1)) if x >= 1 else (1 / x, x)
        return sc * (q * max((1 - e) - e * rho, 0) - max(p - r * rho, 0))
    P = lambda x: max(d(x), 0); N = lambda x: max(-d(x), 0)
    neither = e < r and q * (1 - 2 * e) < p - r
    c2 = d(lam / mu) >= 0
    c1 = q * e * P(lam * mu) + q * (1 - e) * P(lam / mu) + (1 - q) * P(lam) - r * N(lam ** 2) - p * N(F(1)) >= 0
    c3 = q * e * P(lam) + q * (1 - e) * P(lam / mu ** 2) + (1 - q) * P(lam / mu) - r * N(lam ** 2 / mu) - p * N(1 / mu) >= 0
    return neither and c1 and c2 and c3


def field_min_row1(p, q, e, T):
    r = 1 - p; lam = p / r; mu = (1 - e) / e
    R, S = T + 1, 2 * T + 1
    I = np.arange(-R, R + 1)[:, None].astype(np.float64); J = np.arange(-S, S + 1)[None, :].astype(np.float64)
    s = I * math.log(lam) + J * math.log(mu)
    rho = np.exp(np.minimum(np.abs(s), 700.0)); sc = np.exp(np.minimum(s, 0.0))
    gE = sc * q * np.maximum((1 - e) - e * rho, 0); gN = sc * np.maximum(p - r * rho, 0)
    D = gE - gN; SCALE = np.maximum(gE, gN)
    worst, where = 1.0, None
    for t in range(1, T + 1):
        if t > 1:
            pos = np.maximum(D, 0); neg = np.maximum(-D, 0)
            Up = (1 - q) * pos; Up[:, :-1] += q * e * pos[:, 1:]; Up[:, 1:] += q * (1 - e) * pos[:, :-1]
            Tn = np.zeros_like(D); Tn[:-1, :] += r * neg[1:, :]; Tn[1:, :] += p * neg[:-1, :]
            D = Up - Tn; SCALE = np.maximum(Up, Tn)
        jmax = T - t
        row = D[R + 1, S - jmax:S + jmax + 1]; srow = SCALE[R + 1, S - jmax:S + jmax + 1]
        rel = np.where(srow > 0, row / np.maximum(srow, 1e-300), 0.0)
        k = int(np.argmin(rel))
        if rel[k] < worst:
            worst, where = float(rel[k]), (t, k - jmax)
    return worst, where


def exact_row1(p, q, e, T):
    p, q, e = F(p), F(q), F(e); r = 1 - p; lam = p / r; mu = (1 - e) / e
    memo = {}
    def D(t, i, j):
        k = (t, i, j)
        if k in memo: return memo[k]
        if t == 1:
            x = lam ** i * mu ** j
            rho, sc = (x, F(1)) if x >= 1 else (1 / x, x)
            v = sc * (q * max((1 - e) - e * rho, 0) - max(p - r * rho, 0))
        else:
            P = lambda a, b: max(D(t - 1, a, b), 0); N = lambda a, b: max(-D(t - 1, a, b), 0)
            v = q * e * P(i, j + 1) + q * (1 - e) * P(i, j - 1) + (1 - q) * P(i, j) - r * N(i + 1, j) - p * N(i - 1, j)
        memo[k] = v
        return v
    sys.setrecursionlimit(100000)
    return [(t, j) for t in range(1, T + 1) for j in range(-(T - t), T - t + 1) if D(t, 1, j) < 0]


def draw(rng, boundary):
    while True:
        p = rng.uniform(0.52, 0.97); r = 1 - p; lam = p / r
        h = rng.choice([rng.uniform(1.02, 6.0), rng.choice([1.5, 2, 2.5, 3, 4 / 3, 5 / 3, 7 / 4, 5 / 2]) + rng.uniform(-0.08, 0.08)])
        if h <= 1.01: continue
        e = 1 / (1 + lam ** h); qd = (p - r) / (1 - 2 * e)
        if boundary:
            lo, hi = 1e-6, min(qd, 1.0) * (1 - 1e-9)
            ok = lambda qq: all(conditions(p, qq, e)[1:])
            if not ok(hi) or ok(lo): continue
            for _ in range(55):
                mid = (lo + hi) / 2
                if ok(mid): hi = mid
                else: lo = mid
            q = hi + rng.choice([1e-9, 1e-7, 1e-5, 1e-3]) * (qd - hi)
        else:
            q = rng.uniform(0.005, min(qd, 0.999))
        nb, c1, c2, c3 = conditions(p, q, e)
        if nb and c1 and c2 and c3:
            return p, q, e, h


def job_float(k):
    try:
        return _job_float(k)
    except Exception as ex:          # never let one draw stop an unattended run
        return dict(k=k, kind='error', p='', q='', e='', h='', worst_rel=0.0, t='', j='', float_flag=0, exact='error: %r' % (ex,))


def _job_float(k):
    rng = random.Random(SEED * 1000003 + k)
    boundary = k % 2 == 1
    p, q, e, h = draw(rng, boundary)
    worst, where = field_min_row1(p, q, e, T_MAX)
    rec = dict(k=k, kind='boundary' if boundary else 'random', p=p, q=q, e=e, h=h, worst_rel=worst,
               t=where[0] if where else '', j=where[1] if where else '', float_flag=0, exact='')
    if worst < -REL_TOL:
        rec['float_flag'] = 1
        P, Q, E = F(p).limit_denominator(10 ** 6), F(q).limit_denominator(10 ** 12), F(e).limit_denominator(10 ** 15)
        if where and where[0] > EXACT_T:
            rec['exact'] = 'unresolved: t=%d beyond exact depth %d' % (where[0], EXACT_T)
        elif not exact_conditions(P, Q, E):
            rec['exact'] = 'rationalised point fails C1-C3 exactly'
        else:
            rec['exact'] = str(exact_row1(P, Q, E, min(EXACT_T, T_MAX)))
    return rec


def job_exact(k):
    try:
        return _job_exact(k)
    except Exception as ex:
        return dict(k=k, p='', q='', e='', h='', depth=EXACT_DEPTH, exact_negative='error: %r' % (ex,))


def _job_exact(k):
    rng = random.Random(SEED * 7919 + k)
    while True:
        p, q, e, h = draw(rng, boundary=True)
        P, Q, E = F(p).limit_denominator(10 ** 4), F(q).limit_denominator(10 ** 6), F(e).limit_denominator(10 ** 12)
        if exact_conditions(P, Q, E):
            break
    bad = exact_row1(P, Q, E, EXACT_DEPTH)
    return dict(k=k, p=str(P), q=str(Q), e=str(E), h=h, depth=EXACT_DEPTH, exact_negative=str(bad))


def run_phase(name, fn, deadline, fields, path, workers):
    n = 0; out = []
    with open(path, 'w', newline='') as f, mp.Pool(workers) as pool:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for rec in pool.imap_unordered(fn, range(10 ** 9), chunksize=1):
            w.writerow(rec); f.flush(); out.append(rec); n += 1
            if n % 200 == 0:
                json.dump(dict(phase=name, done=n, elapsed=round(time.time() - START)), open('cpu_search_progress.json', 'w'))
            if time.time() > deadline:
                pool.terminate()
                break
    return out


def main():
    workers = int(os.environ.get('C2_WORKERS', max(1, (os.cpu_count() or 2) - 1)))
    print('cpu_count', os.cpu_count(), 'workers', workers, 'budget_s', BUDGET, 'T_MAX', T_MAX, 'EXACT_DEPTH', EXACT_DEPTH, flush=True)
    d1 = START + FLOAT_SHARE * BUDGET
    fl = run_phase('float', job_float, d1, ['k', 'kind', 'p', 'q', 'e', 'h', 'worst_rel', 't', 'j', 'float_flag', 'exact'], 'cpu_search_float.csv', workers)
    print('float phase done:', len(fl), 'draws', flush=True)
    ex = run_phase('exact', job_exact, START + BUDGET, ['k', 'p', 'q', 'e', 'h', 'depth', 'exact_negative'], 'cpu_search_exact.csv', workers)
    summ = dict(seed=SEED, cpu_count=os.cpu_count(), workers=workers, budget_s=BUDGET, t_max=T_MAX, exact_t=EXACT_T,
                exact_depth=EXACT_DEPTH, rel_tol=REL_TOL, python=sys.version, numpy=np.__version__, platform=platform.platform(),
                float_draws=len(fl), float_flags=sum(r['float_flag'] for r in fl),
                flags_exact_confirmed=sum(1 for r in fl if str(r['exact']).startswith('[(')),
                flags_unresolved=sum(1 for r in fl if str(r['exact']).startswith('unresolved')),
                flags_cleared_exactly=sum(1 for r in fl if r['exact'] == '[]'),
                float_errors=sum(1 for r in fl if r['kind'] == 'error'),
                exact_points=len(ex), exact_errors=sum(1 for r in ex if str(r['exact_negative']).startswith('error')),
                exact_counterexamples=sum(1 for r in ex if str(r['exact_negative']).startswith('[(')),
                worst_float_rel=min((r['worst_rel'] for r in fl if r['kind'] != 'error'), default=None), seconds=round(time.time() - START, 1))
    json.dump(summ, open('cpu_search_summary.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == '__main__':
    main()
