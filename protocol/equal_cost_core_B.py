"""FAMILY B (designed AFTER family A's development and held-out results were seen; frozen before any
family-B run).  Changes from family A: confirmation batch K=25 and finishing probability q=0.05 (the low-availability,
strong-flag regime in which Theorem 3 predicts gains), new seeds 111/212/313, and an explicit exact-tie tolerance in the
decision rule.  Everything else is identical.

Preregistered equal-cost test of feedback on synthetic policy-ranking tasks with exact ground truth.

Stages (run in this order, each once):
  python equal_cost_core.py dev      -> dev_calibration.json   (calibration + power planning, development tasks only)
  python equal_cost_core.py heldout  -> heldout_tasks.csv, heldout_summary.json  (refuses to run without the frozen hash)

Task family (fixed before any run): random tabular MDPs ("Garnet" style).  S=20 states, A=3 actions, each (s,a)
moves to 3 random successor states with Dirichlet(1,1,1) weights; Bernoulli rewards with means ~ Beta(2,2);
horizon H=10 from state 0.  Two stationary stochastic policies with softmax(N(0,1)) logits.  Exact values by
dynamic programming; ground truth is the sign of V_A - V_B; tasks with |V_A - V_B| < 0.5 are redrawn.
Instruments (equal cost, one slot each):
  N  one episode of each policy; vote for the larger return, fair coin on ties.  Accuracy p_task is exact.
  E  a batch of K=9 paired episodes that finishes within the slot with probability q=0.2; if it finishes it reports
     the sign of the summed return difference (fair coin on ties).  Its error e_task is exact (convolution).
Calibration (development tasks only): p_hat = 10th percentile of p_task, e_bar = 90th percentile of e_task.  By the
general form of Theorem 1 (Supplementary Note 13) the nominal designs below are minimax for every task whose vote
accuracy is at least p_hat and whose flag error is at most e_bar ('in class'); other tasks violate the assumptions.
Designs (identical information; all decide by the sign of their nominal log odds with fair ties):
  ADAPT   Bellman-optimal adaptive design for the calibrated (p_hat, q, e_bar)   [ties in action -> N]
  FIXED   best fixed schedule for the same parameters                             [ties in count -> fewer E]
  GREEDY  one-step look-ahead;   ALL_N;   ALL_E;   ORACLE = ADAPT built from the task's true (p_task, e_task),
          reported separately because it uses knowledge no deployable method has.
Every design's misranking probability on every task is computed EXACTLY (no simulation noise).
Primary metric: mean over held-out tasks of [err_FIXED - err_ADAPT] at n = 8 slots, in percentage points (pp),
with a 95% percentile bootstrap interval over tasks (10,000 resamples, seed 303).
Decision rule (frozen): minimal meaningful effect MME = 0.5 pp.
  'meaningful benefit'        lower bound >= MME
  'positive, below MME'       0 < lower bound < MME
  'no meaningful difference'  interval inside (-MME, MME)
  'fixed better'              upper bound < 0
  'inconclusive'              otherwise
"""
import csv, hashlib, json, math, os, sys, time
from collections import defaultdict
import numpy as np

GEN = dict(S=20, A=3, B=3, H=10, K=25, q=0.05, margin=0.5)
SEEDS = dict(dev=111, heldout=212, boot=313)
N_LIST, N_PRIMARY = [4, 6, 8, 12], 8
MME_PP = 0.5
N_DEV_CAL, N_DEV_POWER = 60, 60
N_TEST_DEFAULT, N_TEST_MAX, HALF_WIDTH_TARGET_PP = 600, 1200, 0.25
CEIL_QUANTILE = 0.9      # flag-error ceiling e_bar: 90th percentile of e_task on calibration tasks
P_QUANTILE = 0.1         # vote-accuracy floor p_hat: 10th percentile of p_task on calibration tasks
BOOT = 10000
TIE = 1e-12
HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ task generation and exact truth
def make_task(rng):
    S, A, B, H = GEN['S'], GEN['A'], GEN['B'], GEN['H']
    while True:
        P = np.zeros((S, A, S))
        for s in range(S):
            for a in range(A):
                idx = rng.choice(S, B, replace=False)
                P[s, a, idx] = rng.dirichlet(np.ones(B))
        Rm = rng.beta(2, 2, size=(S, A))
        pis = []
        for _ in range(2):
            z = rng.normal(size=(S, A))
            w = np.exp(z - z.max(1, keepdims=True))
            pis.append(w / w.sum(1, keepdims=True))
        dA, dB = return_dist(P, Rm, pis[0], H), return_dist(P, Rm, pis[1], H)
        vA, vB = float(np.dot(np.arange(H + 1), dA)), float(np.dot(np.arange(H + 1), dB))
        if abs(vA - vB) >= GEN['margin']:
            return dict(vA=vA, vB=vB, dA=dA, dB=dB)


def return_dist(P, Rm, pi, H):
    S = P.shape[0]
    T1 = np.einsum('sa,sat->st', pi * Rm, P)
    T0 = np.einsum('sa,sat->st', pi * (1 - Rm), P)
    D = np.zeros((S, H + 1)); D[0, 0] = 1.0
    for _ in range(H):
        ND = T0.T @ D
        ND[:, 1:] += (T1.T @ D)[:, :-1]
        D = ND
    return D.sum(0)


def instrument_accuracy(task):
    """exact vote accuracy p and confirmation error e (relative to the truly better policy)."""
    H, K = GEN['H'], GEN['K']
    diff = np.convolve(task['dA'], task['dB'][::-1])           # support -H..H for R_A - R_B
    sgn = 1 if task['vA'] > task['vB'] else -1
    mid = H
    up, eq, dn = diff[mid + 1:].sum(), diff[mid], diff[:mid].sum()
    p = (up if sgn > 0 else dn) + eq / 2
    tot = np.array([1.0])
    for _ in range(K):
        tot = np.convolve(tot, diff)
    mid = K * H
    up, eq, dn = tot[mid + 1:].sum(), tot[mid], tot[:mid].sum()
    e = (dn if sgn > 0 else up) + eq / 2
    return float(p), float(e)


# ------------------------------------------------------------------ nominal designs on the lattice
def advantage_tables(p, q, e, n):
    """D_t on a window big enough for horizon n; returns dict t -> array indexed [i+W, j+W]."""
    r = 1 - p; lam = p / r; mu = (1 - e) / e
    W = n + 2
    I = np.arange(-W, W + 1)[:, None].astype(float)
    J = np.arange(-W, W + 1)[None, :].astype(float)
    s = I * math.log(lam) + J * math.log(mu)
    rho = np.exp(np.minimum(np.abs(s), 700.0)); sc = np.exp(np.minimum(s, 0.0))
    D = sc * (q * np.maximum((1 - e) - e * rho, 0) - np.maximum(p - r * rho, 0))
    out = {1: D}
    for t in range(2, n + 1):
        pos, neg = np.maximum(D, 0), np.maximum(-D, 0)
        Up = (1 - q) * pos; Up[:, :-1] += q * e * pos[:, 1:]; Up[:, 1:] += q * (1 - e) * pos[:, :-1]
        Tn = np.zeros_like(D); Tn[:-1, :] += r * neg[1:, :]; Tn[1:, :] += p * neg[:-1, :]
        D = Up - Tn
        out[t] = D
    return out, W, sc


def best_fixed_count(p, q, e, n):
    r = 1 - p; u = math.log(p / r); v = math.log((1 - e) / e)
    best = None
    for k in range(n + 1):
        m = n - k
        err = 0.0
        for a in range(m + 1):                       # a positive votes
            pa = math.comb(m, a) * p ** a * r ** (m - a); i = 2 * a - m
            for b in range(k + 1):                   # b flags, c of them positive
                pb = math.comb(k, b) * q ** b * (1 - q) ** (k - b)
                for c in range(b + 1):
                    pc = math.comb(b, c) * (1 - e) ** c * e ** (b - c); j = 2 * c - b
                    L = i * u + j * v
                    err += pa * pb * pc * (1.0 if L < -TIE else 0.5 if abs(L) <= TIE else 0.0)
        if best is None or err < best[1] - 1e-15:
            best = (k, err)
    return best[0]


def make_designs(p, q, e, n):
    tabs, W, sc = advantage_tables(p, q, e, n)
    k_fix = best_fixed_count(p, q, e, n)
    def adapt(t, i, j):
        return 'E' if tabs[t][i + W, j + W] > TIE * sc[i + W, j + W] else 'N'
    def greedy(t, i, j):
        return 'E' if tabs[1][i + W, j + W] > TIE * sc[i + W, j + W] else 'N'
    def fixed(t, i, j):
        return 'E' if (n - t) < k_fix else 'N'
    return dict(ADAPT=adapt, FIXED=fixed, GREEDY=greedy, ALL_N=lambda t, i, j: 'N', ALL_E=lambda t, i, j: 'E'), k_fix


def exact_error(policy, n, p_true, q, e_true, u_hat, v_hat):
    dist = {(0, 0): 1.0}
    for step in range(n):
        t = n - step
        new = defaultdict(float)
        for (i, j), m in dist.items():
            if policy(t, i, j) == 'N':
                new[(i + 1, j)] += m * p_true; new[(i - 1, j)] += m * (1 - p_true)
            else:
                new[(i, j + 1)] += m * q * (1 - e_true); new[(i, j - 1)] += m * q * e_true
                new[(i, j)] += m * (1 - q)
        dist = new
    err = 0.0
    for (i, j), m in dist.items():
        L = i * u_hat + j * v_hat
        err += m if L < -TIE else (m / 2 if abs(L) <= TIE else 0.0)
    return err


def evaluate_tasks(tasks, p_hat, e_bar, n_list):
    q = GEN['q']
    rows = []
    designs = {n: make_designs(p_hat, q, e_bar, n) for n in n_list}
    u_hat, v_hat = math.log(p_hat / (1 - p_hat)), math.log((1 - e_bar) / e_bar)
    for idx, (pt, et) in enumerate(tasks):
        row = dict(task=idx, p_task=pt, e_task=et, regime=('N_dominates' if et >= 1 - pt else
                   'E_dominates' if q * (1 - 2 * et) >= 2 * pt - 1 else 'neither'), violates_ceiling=int(et > e_bar),
                   in_class=int(pt >= p_hat and et <= e_bar))
        for n in n_list:
            dsg, kf = designs[n]
            for name, pol in dsg.items():
                row['%s_n%d' % (name, n)] = exact_error(pol, n, pt, q, et, u_hat, v_hat)
            if 0 < et < 0.5 and 0.5 < pt < 1:
                odsg, _ = make_designs(pt, q, et, n)
                row['ORACLE_n%d' % n] = exact_error(odsg['ADAPT'], n, pt, q, et,
                                                    math.log(pt / (1 - pt)), math.log((1 - et) / et))
            else:
                row['ORACLE_n%d' % n] = float('nan')
            row['kfix_n%d' % n] = kf
        rows.append(row)
    return rows


def draw_tasks(seed, count):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        t = make_task(rng)
        out.append(instrument_accuracy(t))
    return out


def bootstrap_ci(x, seed, B=BOOT):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    means = x[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


TIE_PP = 1e-9   # family B: differences below 1e-9 pp are exact ties (family A's literal rule lacked this)

def decide(lo, hi):
    if abs(lo) <= TIE_PP and abs(hi) <= TIE_PP: return 'no difference (exact ties)'
    if lo >= MME_PP: return 'meaningful benefit'
    if lo > 0: return 'positive, below MME'
    if lo > -MME_PP and hi < MME_PP: return 'no meaningful difference'
    if hi < 0: return 'fixed better'
    return 'inconclusive'


def file_sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def stage_dev():
    t0 = time.time()
    tasks = draw_tasks(SEEDS['dev'], N_DEV_CAL + N_DEV_POWER)
    cal, pw = tasks[:N_DEV_CAL], tasks[N_DEV_CAL:]
    p_hat = float(np.quantile([p for p, e in cal], P_QUANTILE))
    e_bar = float(np.quantile([e for p, e in cal], CEIL_QUANTILE))
    e_bar = min(max(e_bar, 1e-6), 0.49)
    rows = evaluate_tasks(pw, p_hat, e_bar, [N_PRIMARY])
    d = np.array([100 * (r['FIXED_n%d' % N_PRIMARY] - r['ADAPT_n%d' % N_PRIMARY]) for r in rows])
    sd = float(d.std(ddof=1)) if len(d) > 1 else float('nan')
    hw = 1.96 * sd / math.sqrt(N_TEST_DEFAULT)
    n_test = N_TEST_DEFAULT if hw <= HALF_WIDTH_TARGET_PP else N_TEST_MAX
    out = dict(p_hat=p_hat, e_bar=e_bar, q=GEN['q'], dev_power_sd_pp=sd, projected_half_width_pp=hw, n_test=n_test,
               dev_power_mean_pp=float(d.mean()), seconds=round(time.time() - t0, 2),
               core_sha256=file_sha(os.path.abspath(__file__)))
    json.dump(out, open(os.path.join(HERE, 'dev_calibration_B.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


def stage_heldout():
    frozen = open(os.path.join(HERE, 'equal_cost_B.FREEZE.sha256')).read()
    me = file_sha(os.path.abspath(__file__))
    assert me in frozen, 'core file changed after freezing; refusing to run'
    cal = json.load(open(os.path.join(HERE, 'dev_calibration_B.json')))
    assert cal['core_sha256'] == me
    assert not os.path.exists(os.path.join(HERE, 'heldout_summary_B.json')), 'held-out stage already run once'
    t0 = time.time()
    tasks = draw_tasks(SEEDS['heldout'], cal['n_test'])
    rows = evaluate_tasks(tasks, cal['p_hat'], cal['e_bar'], N_LIST)
    with open(os.path.join(HERE, 'heldout_tasks_B.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = dict(calibration=cal, n_tasks=len(rows), mme_pp=MME_PP, by_n={})
    for n in N_LIST:
        d = [100 * (r['FIXED_n%d' % n] - r['ADAPT_n%d' % n]) for r in rows]
        lo, hi = bootstrap_ci(d, SEEDS['boot'] + n)
        g = [100 * (r['GREEDY_n%d' % n] - r['ADAPT_n%d' % n]) for r in rows]
        o = [100 * (r['ADAPT_n%d' % n] - r['ORACLE_n%d' % n]) for r in rows if not math.isnan(r['ORACLE_n%d' % n])]
        summ['by_n'][n] = dict(
            mean_fixed_minus_adapt_pp=float(np.mean(d)), ci95=[lo, hi], decision=decide(lo, hi),
            adapt_wins=sum(x > 1e-12 for x in d), ties=sum(abs(x) <= 1e-12 for x in d), adapt_losses=sum(x < -1e-12 for x in d),
            max_gain_pp=float(np.max(d)), min_gain_pp=float(np.min(d)),
            mean_err_pct={k: float(100 * np.mean([r['%s_n%d' % (k, n)] for r in rows])) for k in ('ADAPT', 'FIXED', 'GREEDY', 'ALL_N', 'ALL_E')},
            mean_greedy_minus_adapt_pp=float(np.mean(g)), mean_adapt_minus_oracle_pp=float(np.mean(o)) if o else None,
            kfix=rows[0]['kfix_n%d' % n])
    summ['primary'] = dict(n=N_PRIMARY, **summ['by_n'][N_PRIMARY])
    summ['regimes'] = {k: sum(r['regime'] == k for r in rows) for k in ('N_dominates', 'E_dominates', 'neither')}
    summ['ceiling_violations'] = sum(r['violates_ceiling'] for r in rows)
    summ['in_class'] = sum(r['in_class'] for r in rows)
    for cls in (1, 0):
        d = [100 * (r['FIXED_n%d' % N_PRIMARY] - r['ADAPT_n%d' % N_PRIMARY]) for r in rows if r['in_class'] == cls]
        if len(d) > 1:
            lo, hi = bootstrap_ci(d, SEEDS['boot'] + 100 + cls)
            summ['secondary_in_class_%d' % cls] = dict(n_tasks=len(d), mean_pp=float(np.mean(d)), ci95=[lo, hi])
    summ['seconds'] = round(time.time() - t0, 2)
    json.dump(summ, open(os.path.join(HERE, 'heldout_summary_B.json'), 'w'), indent=1)
    print(json.dumps(summ['primary'], indent=1))


if __name__ == '__main__':
    {'dev': stage_dev, 'heldout': stage_heldout}[sys.argv[1]]()
