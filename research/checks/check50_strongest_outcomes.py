"""Check 50: when feedback helps in long experiments, for every finite menu whose outcomes are possible under both hypotheses (Proposition 8.9; Proposition 3.9 of the
short Supplement).

a_e and b_e are the largest log likelihood ratios that instrument e can give for either hypothesis.  Unless one instrument is at least as informative as every
other, feedback lowers the error at every large n, except possibly if one instrument has both the largest a and the largest b and its scores lie in one arithmetic
progression.  The proof looks at the data once, before the last T trials, and gives an explicit number n0 of trials for menus in which no instrument has both.
  two        random pairs of instruments with two outcomes: exact integer comparison of the best adaptive and the best fixed design at every n up to 32; feedback
             has to help at every n >= n0, and one look before the last T trials has to be enough
  chain      random menus of two to four instruments with two to four outcomes: for random numbers of uses, n >= n0, the state that the proof needs is reached
  mixed      a vote with two outcomes and unequal errors against a confirmation that may be silent, gives the strongest evidence for both signs and has no lattice
  unequal    how much the symmetry of Theorem 3 matters: votes and flags whose errors depend on the sign, exact dynamic programming up to 32 trials
usage: python check50_strongest_outcomes.py [two|chain|mixed|unequal|all] [quick]        (all: about 60 s on 5 processes)"""
import json, math, os, random, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))

def constants(scores):
    """T and n0 of the proof for a menu given by the lists of log likelihood ratios, or None if one instrument has both strongest outcomes"""
    a, b = [max(u) for u in scores], [-min(u) for u in scores]; A, B, d, g = max(a), max(b), max(x + y for x, y in zip(a, b)), min(a + b); T = 0
    for x, y in zip(a, b):
        r = max(A - x, B - y)
        if r < 1e-12: return None
        T = max(T, math.ceil(d / r + 1e-9))
    return T, max(len(scores) * (T - 1) + 1, math.ceil(T * (1 + max(A, B) / g) + 1e-9))

# ---------------------------------------------------------------- pairs of instruments with two outcomes, exact integers
def adaptive(n, D, e, f):
    """least sum of the two errors times D^n; e = (P, R): outcome 1 has probability P/D under the first and R/D under the second hypothesis"""
    pw = [[[z**k for k in range(n + 1)] for z in (x, D - x)] for x in (*e, *f)]; V = {}
    for x in range(n + 1):
        y = n - x
        for i in range(x + 1):
            a, b = pw[0][0][i] * pw[0][1][x - i], pw[1][0][i] * pw[1][1][x - i]
            for j in range(y + 1): V[x, i, j] = min(a * pw[2][0][j] * pw[2][1][y - j], b * pw[3][0][j] * pw[3][1][y - j])
    for m in range(n - 1, -1, -1):                                                   # m trials done, x of them with e
        V = {(x, i, j): min(V[x + 1, i + 1, j] + V[x + 1, i, j], V[x, i, j + 1] + V[x, i, j]) for x in range(m + 1) for i in range(x + 1) for j in range(m - x + 1)}
    return V[0, 0, 0]

def law(x, D, e): return [(math.comb(x, i), e[0]**i * (D - e[0])**(x - i), e[1]**i * (D - e[1])**(x - i)) for i in range(x + 1)]

def fixed(n, D, e, f):
    best = None
    for x in range(n + 1):
        s = sum(c * d * min(a * p, b * q) for c, a, b in law(x, D, e) for d, p, q in law(n - x, D, f))
        if best is None or s < best[0]: best = (s, x)
    return best

def one_look(n, T, D, e, f, x):
    """x uses of e and n - x of f; before the last T trials, all of one instrument, the design may change to the other instrument"""
    out = None
    for first, g, h, m in ((law(x - T, D, e) if x >= T else None, e, f, n - x), (law(n - x - T, D, f) if n - x >= T else None, f, e, x)):
        if first is None: continue
        keep, change = law(T, D, g), law(T, D, h); s = 0
        for c, a, b in first:
            for d, p, q in law(m, D, h):
                s += c * d * min(sum(k * min(a * p * y, b * q * z) for k, y, z in keep), sum(k * min(a * p * y, b * q * z) for k, y, z in change))
        out = s if out is None else min(out, s)
    return out

def one_pair(a):
    seed, N, D = a; rng = random.Random(seed)
    while True:
        e, f = [tuple(sorted((rng.randint(1, D - 1), rng.randint(1, D - 1)), reverse=True)) for _ in "ef"]
        if e[0] == e[1] or f[0] == f[1]: continue
        u = [[math.log(x[0] / x[1]), math.log((D - x[0]) / (D - x[1]))] for x in (e, f)]; k = constants(u)
        if k is not None and k[1] <= N: break
        if k is None or rng.random() < .9: continue
        break
    T, n0 = k; gain = []
    for n in range(1, N + 1):
        v, (w, x) = adaptive(n, D, e, f), fixed(n, D, e, f); assert v <= w; gain.append(1 - v / w if v < w else 0.)
        if n >= n0:
            assert v < w, (e, f, n)
            if n in (n0, n0 + 1, N): assert one_look(n, T, D, e, f, x) < w, (e, f, n)
    return n0, max([n for n in range(1, N + 1) if gain[n - 1] == 0.]), gain[-1], T

def two(quick, pool):
    N = 24 if quick else 32; R = list(pool.map(one_pair, [(i, N, 20) for i in range(40 if quick else 100)], chunksize=1)); inside = [r for r in R if r[0] <= N]; last = sorted(r[1] for r in inside); far = [r for r in R if r[0] > N]
    return dict(pairs=len(R), trials_up_to=N, n0_within_reach=len(inside), feedback_helps_at_every_n_from_n0=True, one_look_is_enough=True, n0_median=sorted(r[0] for r in inside)[len(inside) // 2], last_n_without_gain=dict(median=last[len(last) // 2], largest=last[-1]),
                largest_T=max(r[3] for r in inside), pairs_with_larger_n0=len(far), of_these_gain_at_N=sum(r[2] > 0 for r in far), relative_gain_at_N=dict(zip(("least", "median", "largest"), np.quantile([r[2] for r in R], [0, .5, 1]).tolist())))

# ---------------------------------------------------------------- the state that the proof needs
def chain(quick):
    rng = random.Random(5); c = 0; Ts, n0s = [], []
    while c < (300 if quick else 3000):
        menu = []
        for _ in range(rng.randint(2, 4)):
            k = rng.randint(2, 4); x, y = [[rng.random() + .02 for _ in range(k)] for _ in "xy"]; menu.append(([z / sum(x) for z in x], [z / sum(y) for z in y]))
        u = [[math.log(p / q) for p, q in zip(*e)] for e in menu]; k = constants(u)
        if k is None or k[1] > 4000: continue
        T, n0 = k; n = n0 + rng.choice([0, 1, rng.randint(0, n0)]); w = [rng.random() ** 3 for _ in menu]; m = [int(n * z / sum(w)) for z in w]; m[rng.randrange(len(m))] += n - sum(m); c += 1; Ts.append(T); n0s.append(n0)
        a, b = [max(z) for z in u], [-min(z) for z in u]; A, B, d = max(a), max(b), max(x + y for x, y in zip(a, b)); e = max(range(len(m)), key=lambda i: m[i]); assert m[e] >= T
        if T * (A - a[e]) >= d: up, dn, strong, own = a, b, A, a[e]
        else: up, dn, strong, own = b, a, B, b[e]; assert T * (B - b[e]) >= d       # the same with the hypotheses exchanged
        prefix = [i for i, z in enumerate(m) for _ in range(z - T * (i == e))]; rng.shuffle(prefix); S = -sum(dn[i] for i in prefix); j = 0
        while not -T * strong < S <= -T * own: assert j < len(prefix), (T, n0, n); S += up[prefix[j]] + dn[prefix[j]]; j += 1
        assert S + T * own <= 0 < S + T * strong
    return dict(menus=c, instruments="2 to 4", outcomes="2 to 4", state_found_in_all=True, T_median=sorted(Ts)[c // 2], n0_median=sorted(n0s)[c // 2])

# ---------------------------------------------------------------- one instrument with both strongest outcomes, without a lattice
def risk(e, s): return sum(min(p * math.exp(s), q) for p, q in zip(*e))

def one_mixed(a):
    sys.path.insert(0, HERE); from check49_generic_menus import evaluate, sums
    seed, N = a; rng = random.Random(seed)
    while True:
        P, R = rng.uniform(.3, .95), rng.uniform(.05, .7)
        if P - R < .1: continue
        vote = ([P, 1 - P], [R, 1 - R]); q, x, y = rng.uniform(.1, .7), rng.uniform(.01, .2), rng.uniform(.01, .2); flag = ([q * (1 - x), q * x, 1 - q], [q * y, q * (1 - y), 1 - q]); u = [[math.log(p / r) for p, r in zip(*e)] for e in (vote, flag)]
        if max(u[1]) > max(u[0]) and min(u[1]) < min(u[0]) and any(risk(vote, s) < risk(flag, s) - 1e-3 for s in np.linspace(-6, 6, 241)): break
    store = {}
    def parts(e, m):
        k = len(e[0]), m
        if k not in store: store[k] = sums(e, m)
        return store[k]
    g = [evaluate([vote, flag], n, parts=parts)[2] for n in range(1, N + 1)]; return next((n for n in range(N, 0, -1) if g[n - 1] == 0.), 0), g[-1]

def mixed(quick, pool):
    N = 16 if quick else 32; R = list(pool.map(one_mixed, [(700 + i, N) for i in range(20 if quick else 100)], chunksize=2)); last = sorted(r[0] for r in R)
    return dict(menus=len(R), trials_up_to=N, gain_at_N=sum(r[1] > 0 for r in R), last_n_without_gain_median=last[len(last) // 2], last_n_without_gain_90_per_cent=last[9 * len(last) // 10])

# ---------------------------------------------------------------- unequal errors
def values(a):
    """mean of the two errors of the best adaptive design and of all fixed schedules of up to n + 1 trials; votes right with probability p1 or p2, flags wrong with probability e1 or e2, depending on the sign"""
    p1, p2, q, e1, e2, n = a; P, Q = (p1, 1 - p1), (1 - p2, p2); X, Y = (q * (1 - e1), q * e1), (q * e2, q * (1 - e2)); K = np.arange(n + 1.)
    u = [math.log(x / y) for x, y in zip(P + X, Q + Y)]; I = np.meshgrid(K, K, K, K, indexing="ij", sparse=True); V = np.exp(-abs(sum(x * i for x, i in zip(u, I))) / 2); c = [math.sqrt(x * y) for x, y in zip(P + X, Q + Y)]
    for _ in range(n): V = np.minimum(c[0] * V[1:, :-1, :-1, :-1] + c[1] * V[:-1, 1:, :-1, :-1], c[2] * V[:-1, :-1, 1:, :-1] + c[3] * V[:-1, :-1, :-1, 1:] + (1 - q) * V[:-1, :-1, :-1, :-1])
    from scipy.special import gammaln
    def fix(N):
        out = []
        for y in range(N + 1):
            i = np.arange(N - y + 1); w = gammaln(N - y + 1) - gammaln(i + 1) - gammaln(N - y - i + 1); j, k = [z.ravel() for z in np.meshgrid(np.arange(y + 1), np.arange(y + 1), indexing="ij")]; ok = j + k <= y; j, k = j[ok], k[ok]; t = gammaln(y + 1) - gammaln(j + 1) - gammaln(k + 1) - gammaln(y - j - k + 1) + (y - j - k) * math.log(1 - q)
            L = [np.add.outer(w + i * math.log(z[0]) + (N - y - i) * math.log(z[1]), t + j * math.log(z[2]) + k * math.log(z[3])) for z in (P + X, Q + Y)]; out.append(np.exp(np.minimum(*L)).sum() / 2)
        return min(out)
    f0, f1 = fix(n), fix(n + 1); return V.item() / 2, f0, f1

def unequal(quick, pool):
    """p = 0.7 and e = 0.05 as means over the two signs, availability between the critical one and the one at which confirmations are the more informative instrument"""
    sys.path.insert(0, HERE); from check29_critical_availability import critical
    qc = float(critical(.7, .05, math)[0]); ns = (8, 16) if quick else (8, 16, 32); J = [(d, q, n) for q in (.25, .3, .4) for d in (0., .1, .3) for n in ns]                 # d: relative half-difference of the errors
    R = list(pool.map(values, [(1 - .3 * (1 - d), 1 - .3 * (1 + d), q, .05 * (1 - d), .05 * (1 + d), n) for d, q, n in J])); out = {}
    for (d, q, n), (v, w, w1) in zip(J, R):
        if d == 0.: assert abs(w - v) < 1e-12 * w * 10, (q, n, w - v)
        assert w1 <= v; out[f"errors differ by {200 * d:.0f}%, q {q}, n {n}"] = dict(fixed=100 * w, gain_points=max(0., 100 * (w - v)) if w - v > 1e-12 * w else 0., one_more=100 * w1)
    return dict(critical_availability=qc, leader_from=.4 / .9, largest_gain_points=max(x["gain_points"] for x in out.values()), one_more_trial_is_enough_in_all=True, cases=out)

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"; quick = "quick" in sys.argv[2:]; parts = ["two", "chain", "mixed", "unequal"] if what == "all" else [what]
    with ProcessPoolExecutor(5) as pool: out = {k: chain(quick) if k == "chain" else globals()[k](quick, pool) for k in parts}
    for k in parts: print(k, json.dumps(out[k]))
    if what == "all" and not quick: json.dump(out, open(os.path.join(HERE, "check50_strongest_outcomes.json"), "w"), indent=1)
    print("PASS")
