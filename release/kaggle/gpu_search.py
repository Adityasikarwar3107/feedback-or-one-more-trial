"""GPU-batched stress test of the conjecture (Supplementary Note 19).

Conjecture: if neither instrument dominates and C1-C3 hold, then D_t(1,j) >= 0 for all t >= 1 and all j, so
E^{n-1}N attains the adaptive optimum at every horizon.  By Lemma 19.4 the certificate for horizon n = T+1 is
D_t(1,j) >= 0 for 1 <= t <= T and |j| <= T - t.  This script checks exactly that set of cells, in float64, for
batches of parameter draws, on a GPU through PyTorch (or on the CPU if no GPU is present).

Method
  * Shrinking light cone: D_t is needed only on the square |i-1| <= T-t, |j| <= T-t, so each step computes the
    interior of the previous array (two cells smaller per side).  No boundary cell is ever used.
  * After each step every batch member is divided by its own max |D|.  The recursion D_t = U(D_{t-1})_+ - T(D_{t-1})_-
    is positively homogeneous, so signs and the relative test below are unchanged; this only prevents underflow.
  * A cell is flagged when D < -REL_TOL * max(U(D_{t-1})_+, T(D_{t-1})_-) at that cell.  Cells where both terms are
    zero in float64 are split into structural zeros (outside the support of D_t, so exactly zero) and underflow cells
    (inside the support; not judged in float64 and reported as unresolved).
  * Every flag with t <= EXACT_T is re-checked in exact rational arithmetic (cpu_search.exact_row1); deeper flags
    are reported as unresolved.
  * Positive controls: draws just below the four-trial boundary (one of C1-C3 fails), for which Theorem 3 guarantees
    a negative D_t(1,j) with t <= 2.  All must be flagged and exactly confirmed, otherwise the run reports failure.
  * Self-check: before the run, 16 draws are compared with the independent full-grid NumPy reference
    cpu_search.field_min_row1.

Environment (all optional): C2G_SEED, C2G_TIME_BUDGET (s), C2G_T_MAIN, C2G_B_MAIN, C2G_T_DEEP, C2G_B_DEEP,
C2G_DEEP_EVERY, C2G_EXACT_T, C2G_SHARD, C2G_NSHARDS, C2G_N_CONTROLS, C2G_OUT.
Outputs: <OUT>.csv (one row per draw), <OUT>_summary.json.
"""
import csv, json, math, os, random, sys, time, platform
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpu_search as C

SEED = int(os.environ.get('C2G_SEED', 0x1352964))
BUDGET = float(os.environ.get('C2G_TIME_BUDGET', 600))
T_MAIN = int(os.environ.get('C2G_T_MAIN', 400))
B_MAIN = int(os.environ.get('C2G_B_MAIN', 128))
T_DEEP = int(os.environ.get('C2G_T_DEEP', 1500))
B_DEEP = int(os.environ.get('C2G_B_DEEP', 8))
DEEP_EVERY = int(os.environ.get('C2G_DEEP_EVERY', 8))
EXACT_T = int(os.environ.get('C2G_EXACT_T', 20))
SHARD = int(os.environ.get('C2G_SHARD', 0))
NSHARDS = int(os.environ.get('C2G_NSHARDS', 1))
N_CONTROLS = int(os.environ.get('C2G_N_CONTROLS', 32))
OUT = os.environ.get('C2G_OUT', 'gpu_search_shard%d' % SHARD)
REL_TOL = 1e-10
START = time.time()
H_RATIONALS = [1.5, 2.0, 2.5, 3.0, 4 / 3, 5 / 3, 7 / 4, 5 / 2, 7 / 3, 7 / 5, 9 / 5, 9 / 4]
KINDS, WEIGHTS = ['random', 'boundary', 'c3band'], [0.45, 0.35, 0.20]
FIELDS = ['kind', 'shard', 'batch', 'T', 'p', 'q', 'e', 'h', 'worst_rel', 't', 'j', 'underflow_cells',
          'structural_zero_cells', 'checked_cells', 'flag', 'exact']


# ------------------------------------------------------------------ parameter draws
def place_boundary(p, e):
    """smallest q (bisection) at which C1-C3 hold, and the dominance limit qd; None if no such boundary."""
    r = 1 - p
    qd = (p - r) / (1 - 2 * e)
    lo, hi = 1e-7, min(qd, 1.0) * (1 - 1e-9)
    ok = lambda qq: all(C.conditions(p, qq, e)[1:])
    if not ok(hi) or ok(lo):
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi, qd


def draw_kind(rng, kind):
    while True:
        p = rng.uniform(0.52, 0.97)
        r = 1 - p
        lam = p / r
        if kind == 'c3band':
            h = rng.uniform(1.72, 2.0)
        elif rng.random() < 0.5:
            h = rng.uniform(1.02, 6.0)
        else:
            h = rng.choice(H_RATIONALS) + rng.uniform(-0.05, 0.05)
        if h <= 1.01:
            continue
        e = 1 / (1 + lam ** h)
        if not (0 < e < r):
            continue
        if kind == 'random':
            qd = (p - r) / (1 - 2 * e)
            q = rng.uniform(0.002, min(qd, 0.999))
        else:
            b = place_boundary(p, e)
            if b is None:
                continue
            qb, qd = b
            if kind == 'control':
                q = qb * (1 - rng.choice([1e-3, 1e-2, 5e-2]))
            else:
                q = qb + rng.choice([1e-9, 1e-7, 1e-5, 1e-3, 1e-2]) * (qd - qb)
        nb, c1, c2, c3 = C.conditions(p, q, e)
        if not nb:
            continue
        if kind == 'control':
            if c1 and c2 and c3:
                continue
        elif not (c1 and c2 and c3):
            continue
        return kind, p, q, e, h


# ------------------------------------------------------------------ batched screen (PyTorch)
def backend():
    try:
        import torch
    except Exception:
        return None, 'none'
    return torch, ('cuda' if torch.cuda.is_available() else 'cpu')


def screen_batch(torch, dev, params, T):
    """worst relative value of D_t(1,j) over 1<=t<=T, |j|<=T-t, per draw, with its (t, j), zero-scale count."""
    B = len(params)
    f64 = torch.float64
    P = torch.tensor([a for a, b, c in params], dtype=f64, device=dev).view(B, 1, 1)
    Q = torch.tensor([b for a, b, c in params], dtype=f64, device=dev).view(B, 1, 1)
    E = torch.tensor([c for a, b, c in params], dtype=f64, device=dev).view(B, 1, 1)
    R = 1.0 - P
    lu = torch.log(P / R)
    lv = torch.log((1.0 - E) / E)
    m = T - 1
    ii = torch.arange(1 - m, 2 + m, dtype=f64, device=dev).view(1, -1, 1)
    jj = torch.arange(-m, m + 1, dtype=f64, device=dev).view(1, 1, -1)
    s = ii * lu + jj * lv
    rho = torch.exp(torch.clamp(s.abs(), max=700.0))
    sc = torch.exp(torch.clamp(s, max=0.0))
    del s
    gE = sc * Q * torch.clamp((1.0 - E) - E * rho, min=0.0)
    gN = sc * torch.clamp(P - R * rho, min=0.0)
    del rho, sc
    D = gE - gN
    S = torch.maximum(gE, gN)
    del gE, gN
    Z = D != 0           # support: D_t can be nonzero only within the 5-point dilation of the support of D_{t-1}
    qe, q1e, q0 = Q * E, Q * (1.0 - E), 1.0 - Q
    worst = torch.ones(B, dtype=f64, device=dev)
    wt = torch.zeros(B, dtype=torch.int64, device=dev)
    wj = torch.zeros(B, dtype=torch.int64, device=dev)
    under = torch.zeros(B, dtype=torch.int64, device=dev)
    struct0 = torch.zeros(B, dtype=torch.int64, device=dev)
    checked = 0
    for t in range(1, T + 1):
        if t > 1:
            pos = torch.clamp(D, min=0.0)
            neg = pos - D
            Up = q0 * pos[:, 1:-1, 1:-1]
            Up.addcmul_(pos[:, 1:-1, 2:], qe)
            Up.addcmul_(pos[:, 1:-1, :-2], q1e)
            Tn = R * neg[:, 2:, 1:-1]
            Tn.addcmul_(neg[:, :-2, 1:-1], P)
            del pos, neg
            S = torch.maximum(Up, Tn)
            D = Up.sub_(Tn)
            del Up, Tn
            mx = D.abs().amax(dim=(1, 2), keepdim=True)
            mx = torch.where(mx > 0, mx, torch.ones_like(mx))
            D.div_(mx)
            S.div_(mx)
            Z = Z[:, 1:-1, 1:-1] | Z[:, 1:-1, 2:] | Z[:, 1:-1, :-2] | Z[:, 2:, 1:-1] | Z[:, :-2, 1:-1]
        c = D.shape[1] // 2
        row, srow, zrow = D[:, c, :], S[:, c, :], Z[:, c, :]
        okS = srow > 0
        rel = torch.where(okS, row / torch.where(okS, srow, torch.ones_like(srow)), torch.zeros_like(row))
        under += (~okS & zrow).sum(dim=1)          # inside the support but both terms are zero in float64
        struct0 += (~okS & ~zrow).sum(dim=1)       # outside the support: exactly zero in exact arithmetic
        checked += row.shape[1]
        vmin, arg = rel.min(dim=1)
        better = vmin < worst
        worst = torch.where(better, vmin, worst)
        wt = torch.where(better, torch.full_like(wt, t), wt)
        wj = torch.where(better, arg - c, wj)
    return (worst.cpu().tolist(), wt.cpu().tolist(), wj.cpu().tolist(), under.cpu().tolist(),
            struct0.cpu().tolist(), checked)


# ------------------------------------------------------------------ exact follow-up of flags
def rationalise(p, q, e):
    return F(p).limit_denominator(10 ** 6), F(q).limit_denominator(10 ** 12), F(e).limit_denominator(10 ** 15)


def exact_followup(p, q, e, t_flag, j_flag, control):
    """exact re-check; exact_row1(.., T) covers cell (t, 1, j) iff |j| <= T - t, so use depth t_flag + |j_flag|."""
    P, Q, E = rationalise(p, q, e)
    holds = C.exact_conditions(P, Q, E)
    if control:
        if holds:
            return 'control: rationalised point satisfies C1-C3 exactly'
        bad = C.exact_row1(P, Q, E, 3)          # the four-trial certificate: contains every cell named by C1-C3
        return 'control confirmed %s' % (bad[:4],) if bad else 'control NOT confirmed exactly'
    if not holds:
        return 'rationalised point fails C1-C3 exactly'
    depth = t_flag + abs(j_flag)
    if depth > EXACT_T:
        return 'unresolved: cell (t=%d, j=%d) beyond exact depth %d' % (t_flag, j_flag, EXACT_T)
    bad = C.exact_row1(P, Q, E, depth)
    return 'EXACT COUNTEREXAMPLE %s' % (bad[:8],) if bad else 'cleared exactly'


# ------------------------------------------------------------------ driver
def self_check(torch, dev, rng, T=24, kinds=None):
    kinds = kinds or ['random'] * 4 + ['boundary'] * 2 + ['c3band'] * 2 + ['control'] * 8
    draws = [draw_kind(rng, k) for k in kinds]
    worst, wt, wj, under, st0, _ = screen_batch(torch, dev, [(p, q, e) for _, p, q, e, _ in draws], T)
    rows, ok = [], True
    for (kind, p, q, e, h), w, t in zip(draws, worst, wt):
        wr, where = C.field_min_row1(p, q, e, T)
        fr, fg = wr < -REL_TOL, w < -REL_TOL
        agree = (fr == fg) and abs(w - wr) <= 1e-9 * max(1.0, abs(wr)) and (not fg or where[0] == t)
        ok &= agree and (fg == (kind == 'control'))
        rows.append(dict(kind=kind, worst_gpu=w, worst_ref=wr, t_gpu=t, t_ref=where[0] if where else None, agree=agree))
    return dict(ok=bool(ok), T=T, rows=rows)


def main():
    torch, dev = backend()
    if torch is None:
        raise SystemExit('PyTorch is required for gpu_search.py')
    info = dict(seed=SEED, shard=SHARD, nshards=NSHARDS, device=dev, torch=torch.__version__,
                cuda=getattr(torch.version, 'cuda', None),
                gpu=(torch.cuda.get_device_name(0) if dev == 'cuda' else None), python=sys.version.split()[0],
                platform=platform.platform(), budget_s=BUDGET, t_main=T_MAIN, b_main=B_MAIN, t_deep=T_DEEP,
                b_deep=B_DEEP, deep_every=DEEP_EVERY, exact_t=EXACT_T, rel_tol=REL_TOL)
    print(json.dumps(info), flush=True)
    deadline = START + BUDGET
    rng = random.Random(SEED * 1000003 + SHARD)
    summ = dict(info, self_check=None, controls=None, draws=0, draws_by_T={}, draws_by_kind={}, flags=0,
                exact_counterexamples=0, cleared_exactly=0, unresolved=0, rationalised_fail=0,
                underflow_cells=0, structural_zero_cells=0, checked_cells=0, worst_rel=None, seconds_by_T={}, errors=[])

    def dump():
        summ['seconds'] = round(time.time() - START, 1)
        json.dump(summ, open(OUT + '_summary.json', 'w'), indent=1)

    sc = self_check(torch, dev, rng)
    sc2 = self_check(torch, dev, rng, T=64, kinds=['boundary', 'c3band', 'random', 'control'])
    sc = dict(ok=sc['ok'] and sc2['ok'], T24=sc, T64=sc2)
    summ['self_check'] = sc
    print('self-check ok:', sc['ok'], flush=True)
    if not sc['ok']:
        summ['errors'].append('self-check failed; GPU results not trusted, run stopped')
        dump()
        sys.exit(2)

    f = open(OUT + '.csv', 'w', newline='')
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    ctrl = [draw_kind(rng, 'control') for _ in range(N_CONTROLS)]
    worst, wt, wj, under, st0, chk = screen_batch(torch, dev, [(p, q, e) for _, p, q, e, _ in ctrl], 12)
    n_flag = n_conf = 0
    for (kind, p, q, e, h), wv, t, j, z, z0 in zip(ctrl, worst, wt, wj, under, st0):
        fl = wv < -REL_TOL
        ex = exact_followup(p, q, e, t, j, True) if fl else 'control NOT flagged'
        n_flag += fl
        n_conf += ex.startswith('control confirmed')
        w.writerow(dict(kind=kind, shard=SHARD, batch=-1, T=12, p=repr(p), q=repr(q), e=repr(e), h=repr(h),
                        worst_rel=repr(wv), t=t, j=j, underflow_cells=z, structural_zero_cells=z0, checked_cells=chk,
                        flag=int(fl), exact=ex))
    summ['controls'] = dict(n=len(ctrl), flagged=n_flag, exact_confirmed=n_conf)
    print('controls flagged %d/%d, exactly confirmed %d' % (n_flag, len(ctrl), n_conf), flush=True)
    if n_flag != len(ctrl) or n_conf != len(ctrl):
        summ['errors'].append('positive controls not all detected; run stopped')
        dump()
        sys.exit(3)

    est = {}
    raw_secs = {}
    batch = 0
    while True:
        deep = DEEP_EVERY > 0 and batch % DEEP_EVERY == DEEP_EVERY - 1
        T, B = (T_DEEP, B_DEEP) if deep else (T_MAIN, B_MAIN)
        now = time.time()
        if now + est.get(T, 0.0) > deadline:
            if deep and now + est.get(T_MAIN, 0.0) <= deadline:
                batch += 1
                continue
            break
        draws = [draw_kind(rng, rng.choices(KINDS, WEIGHTS)[0]) for _ in range(B)]
        t0 = time.time()
        try:
            worst, wt, wj, under, st0, chk = screen_batch(torch, dev, [(p, q, e) for _, p, q, e, _ in draws], T)
        except RuntimeError as ex:          # e.g. CUDA out of memory: halve the batch for this horizon
            summ['errors'].append('batch %d T=%d B=%d: %s' % (batch, T, B, str(ex)[:200]))
            if dev == 'cuda':
                torch.cuda.empty_cache()
            if deep:
                B_half = max(1, B // 2)
                globals()['B_DEEP'] = B_half
            else:
                globals()['B_MAIN'] = max(1, B // 2)
            batch += 1
            continue
        dt = time.time() - t0
        est[T] = dt if T not in est else 0.7 * est[T] + 0.3 * dt
        raw_secs[str(T)] = raw_secs.get(str(T), 0.0) + dt
        summ['seconds_by_T'] = {k: round(v, 2) for k, v in raw_secs.items()}
        for (kind, p, q, e, h), wv, t, j, z, z0 in zip(draws, worst, wt, wj, under, st0):
            fl = wv < -REL_TOL
            ex = exact_followup(p, q, e, t, j, False) if fl else ''
            summ['draws'] += 1
            summ['draws_by_T'][str(T)] = summ['draws_by_T'].get(str(T), 0) + 1
            summ['draws_by_kind'][kind] = summ['draws_by_kind'].get(kind, 0) + 1
            summ['underflow_cells'] += z
            summ['structural_zero_cells'] += z0
            summ['checked_cells'] += chk
            summ['worst_rel'] = wv if summ['worst_rel'] is None else min(summ['worst_rel'], wv)
            if fl:
                summ['flags'] += 1
                summ['exact_counterexamples'] += ex.startswith('EXACT COUNTEREXAMPLE')
                summ['cleared_exactly'] += ex == 'cleared exactly'
                summ['unresolved'] += ex.startswith('unresolved')
                summ['rationalised_fail'] += ex.startswith('rationalised')
            w.writerow(dict(kind=kind, shard=SHARD, batch=batch, T=T, p=repr(p), q=repr(q), e=repr(e), h=repr(h),
                            worst_rel=repr(wv), t=t, j=j, underflow_cells=z, structural_zero_cells=z0, checked_cells=chk,
                        flag=int(fl), exact=ex))
        f.flush()
        batch += 1
        if batch % 10 == 0:
            dump()
            print('batch %d draws %d flags %d elapsed %.0fs' % (batch, summ['draws'], summ['flags'],
                                                                  time.time() - START), flush=True)
    f.close()
    dump()
    print(json.dumps({k: v for k, v in summ.items() if k not in ('self_check',)}, indent=1), flush=True)


if __name__ == '__main__':
    main()
