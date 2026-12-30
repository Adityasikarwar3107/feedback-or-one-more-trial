"""Check 21: what a plain sum of returns achieves on the held-out ranking tasks of Note 22.

POST HOC.  This comparison was not in either frozen protocol.  It was suggested by a review of the finished draft.
A vote N compares one episode of each policy and keeps only the sign.  With the same episodes, n paired episodes can
instead be ranked by the sign of the SUMMED return difference (fair coin on a zero sum).  This script
  1. imports the two frozen protocol modules unchanged (their SHA-256 must be in the freeze files),
  2. redraws the same 600 held-out tasks per family from the frozen seeds and checks vote accuracy and confirmation
     error against the saved held-out tables,
  3. computes the exact misranking probability of the summed return of n paired episodes for each task,
  4. compares it, task by task, with the saved ADAPT, FIXED and ALL_N errors, with a 95% task bootstrap interval,
  5. counts paired episodes, because the frozen protocol charges one slot for a vote (1 paired episode) and one slot
     for a confirmation attempt (a batch of K paired episodes).  Two accountings: every attempted batch is run in full
     (n - a + K a for a attempts), or only the batches that finish are paid for (n - a + K q a),
  6. scores the summed return of that many paired episodes (mean over tasks for ADAPT, rounded down).
It does not run the held-out stage of the frozen code and writes nothing into protocol/.
usage: python -B check21_return_baseline.py <protocol_dir> <A|B> <out.json>        (under 1 min per family)"""
import csv, hashlib, importlib.util, json, os, sys
from collections import defaultdict
import numpy as np
PROT, FAM, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
suf = '' if FAM == 'A' else '_B'
core = os.path.join(PROT, 'equal_cost_core%s.py' % suf)
sha = hashlib.sha256(open(core, 'rb').read()).hexdigest()
assert sha in open(os.path.join(PROT, 'equal_cost%s.FREEZE.sha256' % suf)).read(), 'core differs from the frozen hash'
spec = importlib.util.spec_from_file_location('core', core)
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
cal = json.load(open(os.path.join(PROT, 'dev_calibration%s.json' % suf)))
saved = list(csv.DictReader(open(os.path.join(PROT, 'heldout_tasks%s.csv' % suf))))
K, q, H = c.GEN['K'], c.GEN['q'], c.GEN['H']
NL = c.N_LIST
rng = np.random.default_rng(c.SEEDS['heldout'])
tasks = [c.make_task(rng) for _ in range(cal['n_test'])]
assert len(tasks) == len(saved) == 600


def diff_dist(t):
    """law of (return of the better policy) - (return of the other), support -H..H"""
    a, b = (t['dA'], t['dB']) if t['vA'] > t['vB'] else (t['dB'], t['dA'])
    return np.convolve(a, b[::-1])


def powers(d, ns):
    out, x = {}, np.array([1.0])
    for k in range(1, max(ns) + 1):
        x = np.convolve(x, d)
        if k in ns:
            out[k] = x
    return out


def sign_err(x):
    m = len(x) // 2
    return float(x[:m].sum() + x[m] / 2)


# expected number of E slots under each task's true law
designs = {n: c.make_designs(cal['p_hat'], q, cal['e_bar'], n) for n in NL}


def e_slots(pol, n, p, e):
    dist, tot = {(0, 0): 1.0}, 0.0
    for s in range(n):
        new = defaultdict(float)
        for (i, j), m in dist.items():
            if pol(n - s, i, j) == 'N':
                new[(i + 1, j)] += m * p; new[(i - 1, j)] += m * (1 - p)
            else:
                tot += m
                new[(i, j + 1)] += m * q * (1 - e); new[(i, j - 1)] += m * q * e; new[(i, j)] += m * (1 - q)
        dist = new
    return tot


rows, md = [], 0.0
need = set(NL) | {K}
for idx, (t, s) in enumerate(zip(tasks, saved)):
    p, e = c.instrument_accuracy(t)
    md = max(md, abs(p - float(s['p_task'])), abs(e - float(s['e_task'])))
    d = diff_dist(t)
    pw = powers(d, need)
    r = dict(task=idx, p=p, e=e, mean=float(np.dot(np.arange(-H, H + 1), d)))
    assert abs(sign_err(pw[K]) - e) < 1e-12            # the confirmation is itself a summed return of K paired episodes
    for n in NL:
        r['SUM_n%d' % n] = sign_err(pw[n])
        for name in ('ADAPT', 'FIXED', 'ALL_N'):
            r['%s_n%d' % (name, n)] = float(s['%s_n%d' % (name, n)])
        for name in ('ADAPT', 'FIXED'):
            r['Eslots_%s_n%d' % (name, n)] = e_slots(designs[n][0][name], n, p, e)
    rows.append(r)
    r['_d'] = d
print('family', FAM, 'max |p,e - saved| =', md)
assert md < 1e-12


def boot(x, seed):
    lo, hi = c.bootstrap_ci(x, seed)
    return [lo, hi]


out = dict(check='check21', family=FAM, post_hoc=True, core_sha256=sha, n_tasks=len(rows), K=K, q=q,
           max_abs_difference_from_saved_p_e=md, by_n={})
for n in NL:
    g = lambda k: np.array([r['%s_n%d' % (k, n)] for r in rows])
    gain = 100 * (g('ADAPT') - g('SUM'))
    ea, ef = g('Eslots_ADAPT'), g('Eslots_FIXED')
    out['by_n'][n] = dict(
        mean_err_pct={k: float(100 * g(k).mean()) for k in ('SUM', 'ADAPT', 'FIXED', 'ALL_N')},
        adapt_minus_sum_pp=float(gain.mean()), ci95=boot(gain, 2100 + n), min_pp=float(gain.min()), max_pp=float(gain.max()),
        sum_better=int((gain > 1e-9).sum()), ties=int((abs(gain) <= 1e-9).sum()), adapt_better=int((gain < -1e-9).sum()),
        mean_E_slots=dict(ADAPT=float(ea.mean()), FIXED=float(ef.mean())),
        mean_paired_episodes_if_batches_run_in_full=dict(ADAPT=float((n - ea + K * ea).mean()), FIXED=float((n - ef + K * ef).mean())),
        mean_paired_episodes_if_only_finished_batches_count=dict(ADAPT=float((n - ea + K * q * ea).mean()),
                                                                 FIXED=float((n - ef + K * q * ef).mean())))
# the summed return at the mean number of paired episodes that ADAPT uses under each accounting (rounded down)
match = {n: {k: int(out['by_n'][n][k]['ADAPT']) for k in ('mean_paired_episodes_if_batches_run_in_full',
                                                         'mean_paired_episodes_if_only_finished_batches_count')} for n in NL}
ms = {m for v in match.values() for m in v.values()}
tot = {m: 0.0 for m in ms}
for r in rows:
    pw = powers(r['_d'], ms)
    for m in ms:
        tot[m] += sign_err(pw[m])
for n in NL:
    out['by_n'][n]['SUM_err_pct_at_ADAPT_mean_episodes'] = {k: dict(episodes=m, err_pct=100 * tot[m] / len(rows))
                                                            for k, m in match[n].items()}
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps(out['by_n'], indent=1))
