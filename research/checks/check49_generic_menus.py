"""Check 49: menus of generic instruments (Proposition 8.9; Proposition 3.9 of the short Supplement).

Two known hypotheses.  An instrument is a pair of laws on finitely many outcomes, all possible under both.  Proposition 8.9: if the log likelihood ratios of no
instrument lie in one arithmetic progression, then either one instrument is at least as informative as every other (and its repetition is optimal), or feedback
lowers the error at every large number of trials, even if only the last trial reacts.
  order     the order of two instruments by their Bayes errors, tested at the kinks, against a linear program that looks for a garbling
  lattice   the lemma on sums: for every random instrument there is an m from which all targets are met by sequences of m outcomes
  menus     random menus: exact comparison of the best fixed schedule with the best design that adapts only its last trial, at up to N trials, equal weights
  larger    the same for the larger of the two errors
  symmetric votes that always arrive and symmetric confirmations at or above the critical availability, the case that the proposition leaves out: no gain at any n
usage: python check49_generic_menus.py [order|lattice|menus|larger|symmetric|all] [quick]        (all: about 40 s on 5 processes)"""
import itertools, json, math, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))

def instrument(rng, k, top=60):
    """random pair of laws on k outcomes with small denominators"""
    while True:
        a, b = [[rng.randint(1, top) for _ in range(k)] for _ in "ab"]; P, Q = [[F(x, sum(z)) for x in z] for z in (a, b)]
        if P != Q: return P, Q

def risk(e, u): return sum(min(u * p, q) for p, q in zip(*e))                       # one more trial at likelihood ratio u, per unit mass of the second hypothesis

def informative(e, f):
    """e is at least as informative as f: the Bayes error with e is nowhere larger.  Both are concave and piecewise linear in u and agree at 0 and infinity"""
    return all(risk(e, u) <= risk(f, u) for u in {q / p for x in (e, f) for p, q in zip(*x)})

def order(quick):
    from scipy.optimize import linprog
    rng = random.Random(1); n = 150 if quick else 600; c = [0, 0]
    for _ in range(n):
        e = instrument(rng, 3);
        if rng.random() < .5:                                                       # a garbling of e, or a small change of one
            G = [[F(rng.randint(0, 9)) for _ in range(3)] for _ in range(3)]; G = [[x / sum(g) if sum(g) else F(1, 3) for x in g] for g in G]; f = tuple([sum(z[i] * G[i][j] for i in range(3)) for j in range(3)] for z in e)
            if any(x == 0 for z in f for x in z): continue
            if rng.random() < .4: d = F(rng.choice([-1, 1]), 40) * min(f[0][:2]); f = ([f[0][0] + d, f[0][1] - d, f[0][2]], f[1])
        else: f = instrument(rng, 3)
        A = [[float(z[i]) if jj == j else 0. for i in range(3) for jj in range(3)] for z in e for j in range(3)] + [[1. if ii == i else 0. for ii in range(3) for _ in range(3)] for i in range(3)]
        # largest slack: least total deviation of a garbling of e from f
        m, k = 6, 9; dev = np.hstack([np.vstack([np.array(A[:6])]), np.eye(6), -np.eye(6)]); row = np.hstack([np.array(A[6:]), np.zeros((3, 12))]); r = linprog([0.] * 9 + [1.] * 12, A_eq=np.vstack([dev, row]), b_eq=[float(x) for z in f for x in z] + [1.] * 3, bounds=(0, None), method="highs")
        a = informative(e, f); margin = max(float(risk(e, u) - risk(f, u)) for u in {q / p for x in (e, f) for p, q in zip(*x)})
        if abs(margin) < 1e-9 and not a: continue
        assert (r.fun < 1e-8) == a, (e, f, r.fun, margin); c[a] += 1
    return dict(pairs=sum(c), at_least_as_informative=c[1], garbling_exists_exactly_then=True)

def lattice(quick):
    """the lemma on sums: for every instrument the first m = 50, 100, 200, ... at which 300 random targets in [-m min(a,b)/2, m min(a,b)/2] are all met within 1% of the range a+b by a sequence of exactly m outcomes"""
    rng = random.Random(2); found = []
    for _ in range(40 if quick else 200):
        e = instrument(rng, 3); u = sorted(math.log(p / q) for p, q in zip(*e)); a, b = u[2], -u[0]; m = 50
        while True:
            i = np.arange(m + 1); far = 0.
            for x in (rng.uniform(-.5, .5) * m * min(a, b) for _ in range(300)):      # i outcomes of the largest score, j of the middle one, the rest of the smallest
                j = np.clip(np.rint((x - m * u[0] - i * (u[2] - u[0])) / (u[1] - u[0])), 0, m - i) if u[1] - u[0] > 1e-12 else 0 * i; far = max(far, float(abs(m * u[0] + i * (u[2] - u[0]) + j * (u[1] - u[0]) - x).min()))
                if far > .01 * (a + b): break
            if far <= .01 * (a + b): found.append(m); break
            m *= 2; assert m < 10**6, (e, far)
    found.sort(); return dict(instruments=len(found), every_target_met_from_m_median=found[len(found) // 2], from_m_90_per_cent=found[9 * len(found) // 10], from_m_largest=found[-1])

def sums(e, m):
    """log likelihoods under both hypotheses of all count vectors of m trials, with multinomial weights"""
    k = len(e[0]); lf = [0.]
    for i in range(1, m + 1): lf.append(lf[-1] + math.log(i))
    C = np.array([c for c in itertools.product(range(m + 1), repeat=k - 1) if sum(c) <= m]).reshape(-1, k - 1); C = np.hstack([C, m - C.sum(1, keepdims=True)]); w = lf[m] - np.array(lf)[C].sum(1)
    return w + C @ np.log([float(x) for x in e[0]]), w + C @ np.log([float(x) for x in e[1]])

def evaluate(menu, n, weight=.5, parts=None):
    """best fixed schedule of n trials and gain of the best change of its last trial, computed without cancellation; relative to the error of the fixed schedule"""
    K = len(menu); L = [(np.log([float(x) for x in e[0]]), np.log([float(x) for x in e[1]])) for e in menu]; off = math.log(weight), math.log(1 - weight); best = None
    def joint(c):
        P, Q = np.array([off[0]]), np.array([off[1]])
        for e, m in zip(menu, c):
            if m: a, b = parts(e, m) if parts else sums(e, m); P, Q = np.add.outer(P, a).ravel(), np.add.outer(Q, b).ravel()
        return P, Q
    for c in itertools.product(range(n + 1), repeat=K - 1):
        if sum(c) <= n:
            c = c + (n - sum(c),); P, Q = joint(c); M = np.minimum(P, Q); t = M.max(); err = t + math.log(np.exp(M - t).sum())
            if best is None or err < best[0] - 1e-13: best = (err, c)
    err, c = best; gain = 0.
    for k in range(K):
        if c[k]:
            P, Q = joint(tuple(x - (i == k) for i, x in enumerate(c))); r = [np.exp(np.minimum(np.add.outer(P, a), np.add.outer(Q, b)) - err).sum(1) for a, b in L]
            low = np.minimum.reduce(r); d = r[k] - low; d = np.where(d > 1e-13 * r[k], d, 0.); gain = max(gain, float(d.sum()))
    return err, c, gain

def cached():
    store = {}
    def f(e, m):
        key = id(e), m
        if key not in store: store[key] = sums(e, m)
        return store[key]
    return f

def menu_of(rng, K):
    M = [instrument(rng, 3) for _ in range(K)]
    if rng.random() < .3:                                                           # one instrument that dominates a second: the second is a garbling of the first
        G = [[F(rng.randint(1, 9)) for _ in range(3)] for _ in range(3)]; G = [[x / sum(g) for x in g] for g in G]; M[1] = tuple([sum(z[i] * G[i][j] for i in range(3)) for j in range(3)] for z in M[0])
    return M

def one_menu(a):
    seed, K, N = a; rng = random.Random(seed); M = menu_of(rng, K); lead = [i for i, e in enumerate(M) if all(informative(e, f) for f in M)]; parts = cached(); g = [evaluate(M, n, parts=parts)[2] for n in range(1, N + 1)]
    if lead: assert max(g) == 0., (seed, g); return "one leads", 0, 0.
    first = next((n for n in range(N, 0, -1) if g[n - 1] == 0.), 0) + 1; late = next((n for n in (32, 48, 64, 96) if evaluate(M, n)[2] > 0.), 999) if first > N and K == 2 else 0; return "none leads", first, g[-1], late

def summary(R, N):
    x = [r for r in R if r[0] == "none leads"]; first = sorted(r[1] for r in x); edges = [e for e in (0, 2, 5, 12, 24) if e < N] + [N]          # first = N + 1: no gain at N yet
    out = dict(menus=len(R), one_instrument_leads_and_no_gain_at_any_n=len(R) - len(x), no_leader=len(x), trials_up_to=N, feedback_helps_at_every_n_from={**{f"{a + 1} to {b}": sum(a < f <= b for f in first) for a, b in zip(edges, edges[1:])}, "no gain yet at N": sum(f > N for f in first)}, median=first[len(first) // 2], relative_gain_at_N_median=float(np.median([r[2] for r in x])))
    assert sum(out["feedback_helps_at_every_n_from"].values()) == len(x); late = sorted(r[3] for r in x if r[1] > N)
    if any(late): out["gain_first_seen_by_the_last_group_at"] = {str(n): late.count(n) for n in (32, 48, 64, 96)}; out["no_gain_at_96_trials"] = late.count(999)
    return out

def menus(quick, pool):
    two = [(100 + i, 2, 24) for i in range(120 if quick else 700)]; three = [(9000 + i, 3, 9) for i in range(30 if quick else 200)]
    return {k: summary(list(pool.map(one_menu, z, chunksize=5)), z[0][2]) for k, z in (("two instruments", two), ("three instruments", three))}

def one_larger(a):
    """larger of the two errors: maximum over the weight of the least weighted error, for fixed schedules and for designs that adapt only the last trial"""
    seed, n = a; rng = random.Random(seed); M = [instrument(rng, 3) for _ in range(2)]
    if any(all(informative(e, f) for f in M) for e in M): return None
    parts = cached(); L = [(np.log([float(x) for x in e[0]]), np.log([float(x) for x in e[1]])) for e in M]; J = [(np.add.outer(*(z[0] for z in s)).ravel(), np.add.outer(*(z[1] for z in s)).ravel()) for s in ((parts(M[0], c), parts(M[1], n - c)) for c in range(n + 1))]
    H = [(np.add.outer(*(z[0] for z in s)).ravel(), np.add.outer(*(z[1] for z in s)).ravel()) for s in ((parts(M[0], c), parts(M[1], n - 1 - c)) for c in range(n))]
    fixed = lambda w: min(np.exp(np.minimum(P + math.log(w), Q + math.log(1 - w))).sum() for P, Q in J)
    late = lambda w: min(np.minimum.reduce([np.exp(np.minimum(np.add.outer(P + math.log(w), a), np.add.outer(Q + math.log(1 - w), b))).sum(1) for a, b in L]).sum() for P, Q in H)
    def top(f):                                                                      # a concave function of w
        a, b = 1e-9, 1 - 1e-9
        for _ in range(60):
            x, y = a + .382 * (b - a), b - .382 * (b - a)
            if f(x) < f(y): a = x
            else: b = y
        return (a + b) / 2, f((a + b) / 2)
    w, v = top(late); x, z = top(fixed); return n, w, x, float((z - v) / v), float((fixed(w) - v) / v)

def larger(quick, pool):
    R = [r for r in pool.map(one_larger, [(500 + i, n) for i in range(8 if quick else 40) for n in (6, 12, 18)], chunksize=2) if r]; out = {}
    for n in (6, 12, 18):
        x = [r for r in R if r[0] == n]; g = [r[3] for r in x]; out[str(n)] = dict(menus_without_a_leader=len(x), last_trial_helps=sum(v > 1e-9 for v in g), median_relative_gain=float(np.median(g)), weights_between=[min(r[1] for r in x), max(r[1] for r in x)])
        assert all(r[3] >= -1e-7 and r[3] >= r[4] - 1e-6 for r in x)                  # the gain at the weight of the last-trial class is a lower bound
    return out

def symmetric(quick):
    sys.path.insert(0, HERE); from check29_critical_availability import critical
    rng = random.Random(4); c = 0
    for _ in range(20 if quick else 80):
        p = rng.uniform(.55, .9); e = rng.uniform(.02, .9) * (1 - p); qc = float(critical(p, e, math)[0]); q = min(.999, qc * rng.uniform(1.001, 1.2)); vote = ([p, 1 - p], [1 - p, p]); flag = ([q * (1 - e), q * e, 1 - q], [q * e, q * (1 - e), 1 - q]); parts = cached()
        for n in range(2, 13 if quick else 21): assert evaluate([vote, flag], n, parts=parts)[2] < 1e-11, (p, q, e, n)
        c += 1
    return dict(laws_at_or_above_the_critical_availability=c, trials="2 to 20", gain_from_the_last_trial="none")

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"; quick = "quick" in sys.argv[2:]; parts = ["order", "lattice", "menus", "larger", "symmetric"] if what == "all" else [what]
    with ProcessPoolExecutor(5) as pool:
        single = {k: pool.submit(globals()[k], quick) for k in parts if k in ("order", "lattice", "symmetric")}; out = {k: globals()[k](quick, pool) for k in parts if k in ("menus", "larger")}; out.update({k: f.result() for k, f in single.items()})
    for k in parts: print(k, json.dumps(out[k]))
    if what == "all" and not quick: json.dump({k: out[k] for k in parts}, open(os.path.join(HERE, "check49_generic_menus.json"), "w"), indent=1)
    print("PASS")
