"""Log-domain re-screen of the draws whose float64 GPU screen (gpu_search.py) left certificate cells unjudged.

Same certificate as gpu_search.py: for horizon T+1 the cells D_t(1,j), 1 <= t <= T, |j| <= T-t (Supplementary Lemma 19.4),
computed on the same shrinking light cone with the advantage recursion D_t = U(D_{t-1})_+ - T(D_{t-1})_-.

Difference: every cell is stored as the logarithms of its positive and of its negative part (Lp, Ln; -inf where the
part is zero), so no value can underflow, whatever the dynamic range.  A cell is zero only if it is zero in exact
arithmetic: outside the support, or a sum of terms that are all exactly zero.  The relative test is the one of
gpu_search.py: a cell is flagged when D < -REL_TOL * max(U(D)+, T(D)-), i.e. expm1(A - B) < -REL_TOL with A = log U(D)+
and B = log T(D)- when B > A.  Every float64 rounding error is relative (about 1e-16 per operation), so the test is
as reliable for a cell of size 1e-3000 as for one of size 1.

Input: a CSV of draws (columns shard, batch, kind, T, p, q, e, h, underflow_cells, checked_cells), as written by
research/checks/check15_gpu_search_outputs.py.  Environment: C2L_DRAWS (path), C2L_TSET (comma list of horizons to run, e.g.
"1500"), C2L_PART / C2L_NPARTS (split the selected rows), C2L_B400 / C2L_B1500 (batch sizes), C2L_TIME_BUDGET (s),
C2L_OUT (output prefix), C2L_N_CONTROLS, C2L_DEEP_FIRST (1: T = 1500 rows first), C2L_SKIP (skip the first rows of
this part's ordered selection, to continue an earlier session), C2L_MAX_ROWS (smoke tests).
Outputs: <OUT>.csv (one row per draw), <OUT>_summary.json.
"""
import csv, json, math, os, random, sys, time, platform

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gpu_search as G                 # draws, float screen (for the self-check), exact follow-up of flags
C = G.C
REL_TOL = G.REL_TOL

DRAWS = os.environ.get('C2L_DRAWS', 'rerun_underflow_draws.csv')
TSET = [int(x) for x in os.environ.get('C2L_TSET', '400,1500').split(',') if x]
PART = int(os.environ.get('C2L_PART', 0))
NPARTS = int(os.environ.get('C2L_NPARTS', 1))
BATCH = {400: int(os.environ.get('C2L_B400', 64)), 1500: int(os.environ.get('C2L_B1500', 4))}
BUDGET = float(os.environ.get('C2L_TIME_BUDGET', 600))
OUT = os.environ.get('C2L_OUT', 'gpu_search_log_part%d' % PART)
N_CONTROLS = int(os.environ.get('C2L_N_CONTROLS', 32))
N_MP = int(os.environ.get('C2L_N_MP', 1))
DEEP_FIRST = os.environ.get('C2L_DEEP_FIRST', '1') == '1'
MAX_ROWS = int(os.environ.get('C2L_MAX_ROWS', 0))
SKIP = int(os.environ.get('C2L_SKIP', 0))
START = time.time()
FIELDS = ['orig_shard', 'orig_batch', 'kind', 'T', 'p', 'q', 'e', 'h', 'worst_rel', 't', 'j', 'zero_cells',
          'judged_cells', 'checked_cells', 'orig_underflow_cells', 'min_log_scale', 'flag', 'exact']
NEG_INF = float('-inf')


def backend():
    try:
        import torch
    except Exception:
        return None, 'none'
    return torch, ('cuda' if torch.cuda.is_available() else 'cpu')


def _init(torch, P, Q, E, T):
    """log of the two terms of D_1 = d(x) on the square |i-1| <= T-1, |j| <= T-1 (A: confirmation, B: vote)."""
    f64 = torch.float64
    dev = P.device
    R = 1.0 - P
    lu = torch.log(P / R)
    lv = torch.log((1.0 - E) / E)
    m = T - 1
    ii = torch.arange(1 - m, 2 + m, dtype=f64, device=dev).view(1, -1, 1)
    jj = torch.arange(-m, m + 1, dtype=f64, device=dev).view(1, 1, -1)
    s = ii * lu + jj * lv                                  # log x
    a = s.abs()
    rho = torch.exp(torch.minimum(a, lv))                  # only used where a < v (E part) or a < u (N part)
    lsc = torch.clamp(s, max=0.0)                          # log min(1, x)
    bE = (1.0 - E) - E * rho
    bN = P - R * rho
    A = torch.where((a < lv) & (bE > 0), lsc + torch.log(Q) + torch.log(torch.clamp(bE, min=1e-300)),
                    torch.full_like(s, NEG_INF))
    B = torch.where((a < lu) & (bN > 0), lsc + torch.log(torch.clamp(bN, min=1e-300)), torch.full_like(s, NEG_INF))
    return A, B


def _terms(torch, Lp, Ln, k):
    """log U(D)+ and log T(D)- on the interior of the previous square; k = (lqe, lq1e, lq0, lr, lp)."""
    lqe, lq1e, lq0, lr, lp = k
    A = torch.logaddexp(torch.logaddexp(Lp[:, 1:-1, 2:] + lqe, Lp[:, 1:-1, :-2] + lq1e), Lp[:, 1:-1, 1:-1] + lq0)
    B = torch.logaddexp(Ln[:, 2:, 1:-1] + lr, Ln[:, :-2, 1:-1] + lp)
    return A, B


def _split(torch, A, B):
    """log of the positive and of the negative part of e^A - e^B (-inf where zero); NaN-free."""
    d = A - B                                            # NaN where both are -inf
    L = torch.maximum(A, B) + torch.log(-torch.expm1(-d.abs()))
    Lp = torch.where(d > 0, L, torch.full_like(L, NEG_INF))
    Ln = torch.where(d < 0, L, torch.full_like(L, NEG_INF))
    return Lp, Ln


def _row(torch, A, B, c):
    """relative values and exact-zero mask of the centre row (row i = 1)."""
    a, b = A[:, c, :], B[:, c, :]
    d = a - b
    rel = torch.where(d > 0, -torch.expm1(-d), torch.where(d < 0, torch.expm1(d), torch.zeros_like(d)))
    zero = torch.isneginf(a) & torch.isneginf(b)
    return rel, zero, torch.maximum(a, b)


def screen_batch_log(torch, dev, params, T):
    """per draw: worst relative value of D_t(1,j) over 1<=t<=T, |j|<=T-t, its (t, j), number of exactly zero cells,
    number of judged cells, and the smallest log-magnitude among judged row-1 cells (a diagnostic of the range)."""
    B = len(params)
    f64 = torch.float64
    P = torch.tensor([a for a, b, c in params], dtype=f64, device=dev).view(B, 1, 1)
    Q = torch.tensor([b for a, b, c in params], dtype=f64, device=dev).view(B, 1, 1)
    E = torch.tensor([c for a, b, c in params], dtype=f64, device=dev).view(B, 1, 1)
    R = 1.0 - P
    k = (torch.log(Q * E), torch.log(Q * (1.0 - E)), torch.log(1.0 - Q), torch.log(R), torch.log(P))
    A, Bt = _init(torch, P, Q, E, T)
    worst = torch.ones(B, dtype=f64, device=dev)
    wt = torch.zeros(B, dtype=torch.int64, device=dev)
    wj = torch.zeros(B, dtype=torch.int64, device=dev)
    zeros = torch.zeros(B, dtype=torch.int64, device=dev)
    judged = torch.zeros(B, dtype=torch.int64, device=dev)
    minlog = torch.full((B,), float('inf'), dtype=f64, device=dev)
    for t in range(1, T + 1):
        if t > 1:
            A, Bt = _terms(torch, Lp, Ln, k)
            del Lp, Ln
        c = A.shape[1] // 2
        rrow, zrow, big = _row(torch, A, Bt, c)
        if t < T:
            Lp, Ln = _split(torch, A, Bt)
        del A, Bt
        zeros += zrow.sum(dim=1)
        judged += (~zrow).sum(dim=1)
        minlog = torch.minimum(minlog, torch.where(zrow, torch.full_like(big, float('inf')), big).amin(dim=1))
        vmin, arg = rrow.min(dim=1)
        better = vmin < worst
        worst = torch.where(better, vmin, worst)
        wt = torch.where(better, torch.full_like(wt, t), wt)
        wj = torch.where(better, arg - c, wj)
    return (worst.cpu().tolist(), wt.cpu().tolist(), wj.cpu().tolist(), zeros.cpu().tolist(), judged.cpu().tolist(),
            minlog.cpu().tolist())


# ------------------------------------------------------------------ independent high-precision reference (mpmath)
def mp_row1(p, q, e, T, prec=128):
    """relative values of D_t(1,j) for 1<=t<=T, |j|<=T-t with mpmath (unbounded exponent range), as a dict
    {(t, j): rel}, rel = D / max(U(D)+, T(D)-) and None for exactly zero cells.  Independent of the code above."""
    import mpmath as mp
    mp.mp.prec = prec
    P, Q, E = mp.mpf(p), mp.mpf(q), mp.mpf(e)
    R = 1 - P
    lam, mu = P / R, (1 - E) / E
    m = T - 1
    D, S = {}, {}
    for i in range(1 - m, 2 + m):
        for j in range(-m, m + 1):
            x = mp.power(lam, i) * mp.power(mu, j)
            rho = max(x, 1 / x)
            sc = min(x, mp.mpf(1))
            gE = sc * Q * max((1 - E) - E * rho, 0)
            gN = sc * max(P - R * rho, 0)
            D[(i, j)], S[(i, j)] = gE - gN, max(gE, gN)
    out = {}
    for t in range(1, T + 1):
        if t > 1:
            k = T - t
            newD, newS = {}, {}
            for i in range(1 - k, 2 + k):
                for j in range(-k, k + 1):
                    pos = lambda a, b: max(D[(a, b)], 0)
                    neg = lambda a, b: max(-D[(a, b)], 0)
                    U = Q * E * pos(i, j + 1) + Q * (1 - E) * pos(i, j - 1) + (1 - Q) * pos(i, j)
                    Tn = R * neg(i + 1, j) + P * neg(i - 1, j)
                    newD[(i, j)], newS[(i, j)] = U - Tn, max(U, Tn)
            D, S = newD, newS
        k = T - t
        for j in range(-k, k + 1):
            sv = S[(1, j)]
            out[(t, j)] = None if sv == 0 else float(D[(1, j)] / sv)
    return out


def log_row1_trace(torch, p, q, e, T, dev='cpu'):
    """same quantity as mp_row1 from the log-domain recursion (one draw, on device dev), using the helpers of the
    screen, so that on a GPU the self-check tests the GPU arithmetic."""
    f64 = torch.float64
    P, Q, E = (torch.tensor(v, dtype=f64, device=dev).view(1, 1, 1) for v in (p, q, e))
    R = 1.0 - P
    k = (torch.log(Q * E), torch.log(Q * (1.0 - E)), torch.log(1.0 - Q), torch.log(R), torch.log(P))
    A, Bt = _init(torch, P, Q, E, T)
    out = {}
    for t in range(1, T + 1):
        if t > 1:
            A, Bt = _terms(torch, Lp, Ln, k)
        c = A.shape[1] // 2
        rel, zero, _ = _row(torch, A, Bt, c)
        Lp, Ln = _split(torch, A, Bt)
        rel, zero = rel.cpu(), zero.cpu()
        kk = T - t
        for j in range(-kk, kk + 1):
            out[(t, j)] = None if bool(zero[0, j + kk]) else float(rel[0, j + kk])
    return out


def float_underflow_cells(torch, p, q, e, T):
    """number of row-1 cells that the float64 screen of gpu_search.py leaves unjudged for this draw."""
    _, _, _, under, _, _ = G.screen_batch(torch, 'cpu', [(p, q, e)], T)
    return under[0]


# ------------------------------------------------------------------ driver
def self_check(torch, dev, rng, draws_rows):
    """(1) agreement with the float64 screen where it has no underflow; (2) agreement with an independent mpmath
    reference on rerun draws whose float64 screen does underflow; (3) positive controls are flagged."""
    rep = dict(float_agree=[], mp_agree=[], ok=True)
    kinds = ['random'] * 4 + ['boundary'] * 2 + ['c3band'] * 2 + ['control'] * 4
    draws = [G.draw_kind(rng, k) for k in kinds]
    T = 24
    wf, tf, jf, under, _, _ = G.screen_batch(torch, dev, [(p, q, e) for _, p, q, e, _ in draws], T)
    wl, tl, jl, z, jd, _ = screen_batch_log(torch, dev, [(p, q, e) for _, p, q, e, _ in draws], T)
    for (kind, p, q, e, h), a, b, ta, tb, u in zip(draws, wf, wl, tf, tl, under):
        same = (abs(a - b) <= 1e-9 * max(1.0, abs(a))) if u == 0 else True
        same &= ((a < -REL_TOL) == (b < -REL_TOL)) and ((b < -REL_TOL) == (kind == 'control'))
        rep['float_agree'].append(dict(kind=kind, worst_float=a, worst_log=b, float_underflow=u, ok=bool(same)))
        rep['ok'] &= bool(same)
    # mpmath reference on the two smallest-e rerun draws (cheap horizon, but deep enough for float64 to underflow)
    small = sorted(draws_rows, key=lambda r: float(r['e']))[:N_MP]
    for r in small:
        p, q, e = float(r['p']), float(r['q']), float(r['e'])
        Tm = 84
        ref = mp_row1(p, q, e, Tm)
        got = log_row1_trace(torch, p, q, e, Tm, dev)
        worst_diff = 0.0
        agree = True
        for key, v in ref.items():
            g = got[key]
            if (v is None) != (g is None):
                agree = False
                continue
            if v is not None:
                worst_diff = max(worst_diff, abs(v - g))
                agree &= abs(v - g) <= 1e-9
        fu = float_underflow_cells(torch, p, q, e, Tm)
        rep['mp_agree'].append(dict(e=e, T=Tm, device=dev, cells=len(ref), zero=sum(v is None for v in ref.values()),
                                    float_underflow_cells=fu, max_abs_diff=worst_diff, ok=bool(agree and fu > 0)))
        rep['ok'] &= bool(agree and fu > 0)
    return rep


def main():
    torch, dev = backend()
    if torch is None:
        raise SystemExit('PyTorch is required')
    rows = list(csv.DictReader(open(DRAWS, newline='')))
    sel = [r for r in rows if int(r['T']) in TSET]
    sel = [r for k, r in enumerate(sel) if k % NPARTS == PART]
    if DEEP_FIRST:
        sel.sort(key=lambda r: -int(r['T']))           # stable: deep rows first, original order within each horizon
    sel = sel[SKIP:]
    if MAX_ROWS:
        sel = sel[:MAX_ROWS]
    info = dict(part=PART, nparts=NPARTS, tset=TSET, device=dev, torch=torch.__version__,
                cuda=getattr(torch.version, 'cuda', None), gpu=(torch.cuda.get_device_name(0) if dev == 'cuda' else None),
                python=sys.version.split()[0], platform=platform.platform(), budget_s=BUDGET, batch=dict(BATCH), skip=SKIP,
                rel_tol=REL_TOL, exact_t=G.EXACT_T, rows_selected=len(sel),
                rows_selected_by_T={str(T): sum(1 for r in sel if int(r['T']) == T) for T in TSET},
                crc_match_selected=sum(int(r.get('crc_match', 1)) for r in sel))
    print(json.dumps(info), flush=True)
    deadline = START + BUDGET
    rng = random.Random(0x1352966 * 1000003 + PART)
    summ = dict(info, self_check=None, controls=None, draws=0, draws_by_T={}, flags=0, exact_counterexamples=0,
                cleared_exactly=0, unresolved=0, rationalised_fail=0, zero_cells=0, judged_cells=0, checked_cells=0,
                orig_underflow_cells=0, worst_rel=None, min_log_scale=None, seconds_by_T={}, errors=[], completed=False)

    def dump():
        summ['seconds'] = round(time.time() - START, 1)
        if dev == 'cuda':
            summ['gpu_peak_mem_gb'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        json.dump(summ, open(OUT + '_summary.json', 'w'), indent=1)

    sc = self_check(torch, dev, rng, rows)          # the smallest-e rows of the whole list, whatever the selection
    summ['self_check'] = sc
    print('self-check ok:', sc['ok'], json.dumps(sc['mp_agree']), flush=True)
    if not sc['ok']:
        summ['errors'].append('self-check failed; run stopped')
        dump()
        sys.exit(2)
    f = open(OUT + '.csv', 'w', newline='')
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    ctrl = [G.draw_kind(rng, 'control') for _ in range(N_CONTROLS)]
    worst, wt, wj, z, jd, ml = screen_batch_log(torch, dev, [(p, q, e) for _, p, q, e, _ in ctrl], 12)
    n_flag = n_conf = 0
    for (kind, p, q, e, h), wv, t, j, zz, jj_, mm in zip(ctrl, worst, wt, wj, z, jd, ml):
        fl = wv < -REL_TOL
        ex = G.exact_followup(p, q, e, t, j, True) if fl else 'control NOT flagged'
        n_flag += fl
        n_conf += ex.startswith('control confirmed')
        w.writerow(dict(orig_shard=-1, orig_batch=-1, kind=kind, T=12, p=repr(p), q=repr(q), e=repr(e), h=repr(h),
                        worst_rel=repr(wv), t=t, j=j, zero_cells=zz, judged_cells=jj_, checked_cells=144,
                        orig_underflow_cells='', min_log_scale=repr(mm), flag=int(fl), exact=ex))
    summ['controls'] = dict(n=len(ctrl), flagged=n_flag, exact_confirmed=n_conf)
    print('controls flagged %d/%d, exactly confirmed %d' % (n_flag, len(ctrl), n_conf), flush=True)
    if n_flag != len(ctrl) or n_conf != len(ctrl):
        summ['errors'].append('positive controls not all detected; run stopped')
        dump()
        sys.exit(3)
    raw = {}
    k = 0
    while k < len(sel):
        T = int(sel[k]['T'])
        B = BATCH.get(T, 4)
        chunk = []
        while k < len(sel) and len(chunk) < B and int(sel[k]['T']) == T:
            chunk.append(sel[k])
            k += 1
        if time.time() + raw.get('est%d' % T, 0.0) > deadline:
            summ['errors'].append('time budget reached with %d of %d rows done' % (summ['draws'], len(sel)))
            break
        params = [(float(r['p']), float(r['q']), float(r['e'])) for r in chunk]
        t0 = time.time()
        try:
            worst, wt, wj, z, jd, ml = screen_batch_log(torch, dev, params, T)
        except RuntimeError as ex:
            summ['errors'].append('T=%d B=%d: %s' % (T, len(chunk), str(ex)[:200]))
            if dev == 'cuda':
                torch.cuda.empty_cache()
            BATCH[T] = max(1, len(chunk) // 2)
            k -= len(chunk)
            continue
        dt = time.time() - t0
        raw['est%d' % T] = dt if ('est%d' % T) not in raw else 0.7 * raw['est%d' % T] + 0.3 * dt
        raw[str(T)] = raw.get(str(T), 0.0) + dt
        summ['seconds_by_T'] = {kk: round(v, 1) for kk, v in raw.items() if not kk.startswith('est')}
        for r, (p, q, e), wv, t, j, zz, jj_, mm in zip(chunk, params, worst, wt, wj, z, jd, ml):
            fl = wv < -REL_TOL
            ex = G.exact_followup(p, q, e, t, j, False) if fl else ''
            summ['draws'] += 1
            summ['draws_by_T'][str(T)] = summ['draws_by_T'].get(str(T), 0) + 1
            summ['zero_cells'] += zz
            summ['judged_cells'] += jj_
            summ['checked_cells'] += T * T
            summ['orig_underflow_cells'] += int(r['underflow_cells'] or 0)
            summ['worst_rel'] = wv if summ['worst_rel'] is None else min(summ['worst_rel'], wv)
            summ['min_log_scale'] = mm if summ['min_log_scale'] is None else min(summ['min_log_scale'], mm)
            if fl:
                summ['flags'] += 1
                summ['exact_counterexamples'] += ex.startswith('EXACT COUNTEREXAMPLE')
                summ['cleared_exactly'] += ex == 'cleared exactly'
                summ['unresolved'] += ex.startswith('unresolved')
                summ['rationalised_fail'] += ex.startswith('rationalised')
            w.writerow(dict(orig_shard=r['shard'], orig_batch=r['batch'], kind=r['kind'], T=T, p=r['p'], q=r['q'],
                            e=r['e'], h=r['h'], worst_rel=repr(wv), t=t, j=j, zero_cells=zz, judged_cells=jj_,
                            checked_cells=T * T, orig_underflow_cells=r['underflow_cells'], min_log_scale=repr(mm),
                            flag=int(fl), exact=ex))
        f.flush()
        if summ['draws'] % (B * 20) < B:
            dump()
            print('rows %d/%d flags %d elapsed %.0fs' % (summ['draws'], len(sel), summ['flags'], time.time() - START),
                  flush=True)
    f.close()
    summ['completed'] = summ['draws'] == len(sel)
    dump()
    print(json.dumps({kk: v for kk, v in summ.items() if kk != 'self_check'}, indent=1), flush=True)


if __name__ == '__main__':
    main()
