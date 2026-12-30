"""Proposition 19.19 (stopping at any time): choosing instruments adaptively saves at most a constant number of trials.
An instrument reports with probability a and then errs with conditional probability at most x.  Its edge is eta = a(1-2x), rho = (1-x)/x, D = eta log(rho), and d(z) = (1-2z) log((1-z)/z).
walk     exact rational arithmetic: one instrument, stopped at a lead of k reports, has error 1/(1+rho^k) and needs k(1-2 error)/eta = d(error)/D trials on average (linear equations of the walk)
law      worst error law that may depend on the history, by value iteration: largest error at most 1/(1+rho^k), largest mean number of trials at most k/eta
lower    random adaptive designs with two or three instruments and random stopping, all outcomes enumerated: mean number of trials at least d(error)/(largest D)
dominated  random pairs with a dominant instrument: the search over all adaptive designs finds nothing better than this instrument
best     every 21st of the 840 held-out triples (feedback helps at fixed numbers of trials): least mean number of trials among all adaptive designs with a given error, by value iteration and supporting lines,
         against one instrument: the rule of (iii), and the best draw in advance of an instrument and a lead
fixed    part (iv): D > 2C for random instruments, both bounds for the error of schedules with two or three instruments, and the smallest schedules for given errors against the rule of (iii)
usage: python check44_free_stopping.py walk | law | lower SEED | dominated | best | fixed | all     (`all` writes check44_free_stopping.json, about a minute)"""
import json, math, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
d = lambda z: (1 - 2 * z) * np.log((1 - z) / z)
lo, hi = 1.0, 1.5
for _ in range(80): lo, hi = ((lo + hi) / 2, hi) if (lo + hi) / 2 * math.tanh((lo + hi) / 2) < 1 else (lo, (lo + hi) / 2)
U = lo                                                                                      # u tanh u = 1


def solve(k, a, x):
    """error and mean number of trials from the linear equations v(i) = c + a(1-x) v(i+1) + a x v(i-1) + (1-a) v(i), |i| < k (elimination in exact arithmetic)"""
    out = []
    for c, low in ((F(0), F(1)), (1 / a, F(0))):
        A, B = [], []                                                                       # v(i) = A + B v(i+1), from i = -k+1 upwards; v(-k) = low, v(k) = 0
        for i in range(-k + 1, k):
            p, q = (low, F(0)) if i == -k + 1 else (A[-1], B[-1]); w = 1 - x * q; A.append((c + x * p) / w); B.append((1 - x) / w)
        v = F(0)
        for i in range(k - 1, -1, -1): v = A[i + k - 1] + B[i + k - 1] * v
        out.append(v)
    return out


def walk(draws=400, seed=11):
    rng = random.Random(seed)
    for _ in range(draws):
        n = rng.choice((7, 20, 97)); a = F(rng.randint(1, n), n); x = F(rng.randint(1, n - 1), 2 * n); k = rng.randint(1, 12); err, mean = solve(k, a, x); rho = (1 - x) / x
        assert err == 1 / (1 + rho ** k) and mean == k * (1 - 2 * err) / (a * (1 - 2 * x)), (a, x, k)
    L = np.linspace(1e-6, 60, 2000001); s = (np.diff(L * np.tanh(L / 2)) / np.diff(L)).max(); assert abs(s - U) < 1e-6
    print("walk: PASS", draws, "random instruments in exact arithmetic; largest slope of d in the log odds %.6f, u = %.6f" % (s, U), flush=True); return dict(draws=draws, u=U)


def law(draws=60, seed=11):
    rng = random.Random(seed); ratio = []
    for _ in range(draws):
        a, x, k = rng.uniform(.05, 1), rng.uniform(.02, .45), rng.randint(1, 7); e, t = np.zeros(2 * k + 1), np.zeros(2 * k + 1); e[0] = 1
        for n in range(400000):
            f, g = (lambda v: np.maximum(x * v[:-2] + (1 - x) * v[2:], v[2:])), 0
            u, w = f(e), 1 / a + f(t); g = max(abs(u - e[1:-1]).max(), abs(w - t[1:-1]).max()); e[1:-1], t[1:-1] = u, w
            if g < 1e-13: break
        rho, eta = (1 - x) / x, a * (1 - 2 * x); z = 1 / (1 + rho ** k); assert g < 1e-12 and e[k] <= z + 1e-10 and d(z) / (eta * math.log(rho)) - 1e-8 <= t[k] <= k / eta + 1e-8; ratio.append(t[k] / (d(z) / (eta * math.log(rho))))
    print("law: PASS", draws, "random instruments; the worst law needs up to %.2f times the mean number of trials at the ceiling" % max(ratio), flush=True); return dict(draws=draws, largest_ratio=max(ratio))


def lower(seed, draws=2500):
    rng = np.random.default_rng(seed); slack = []
    for _ in range(draws):
        J = int(rng.integers(2, 4)); x, a = rng.uniform(.02, .48, J), rng.uniform(.05, 1, J); h = np.log((1 - x) / x); D = (a * (1 - 2 * x) * h).max(); N = int(rng.integers(3, 13)); c = rng.uniform(0, .02); mass = {(0,) * J: (1., 1.)}; err = trials = 0.
        for n in range(N + 1):
            new = {}
            for s, (P, M) in mass.items():
                l = float(np.dot(s, h)); po = 1 / (1 + math.exp(-l))
                if n == N or min(po, 1 - po) < c * (N - n) or rng.random() < .03: err += .5 * (M if l > 0 else P if l < 0 else .5 * (P + M)); continue
                trials += .5 * (P + M); j = int(rng.integers(J)) if rng.random() < .5 else int(np.argmin(x) if abs(l) > h.min() else np.argmax(a * (1 - 2 * x)))
                for o, u, v in ((1, a[j] * (1 - x[j]), a[j] * x[j]), (-1, a[j] * x[j], a[j] * (1 - x[j])), (0, 1 - a[j], 1 - a[j])):
                    t = s[:j] + (s[j] + o,) + s[j + 1:]; A, B = new.get(t, (0., 0.)); new[t] = (A + P * u, B + M * v)
            mass = new
        if err < .5 - 1e-12: slack.append(trials - d(err) / D)
    assert min(slack) > -1e-9; print("lower: PASS", len(slack), "random adaptive designs, smallest distance to the bound %.4f trials" % min(slack), flush=True); return dict(designs=len(slack), smallest=min(slack))


def free(s, p, q, e, c, I=70, K=30):
    """(error, mean number of trials) of the design with the least error + c * (mean number of trials) among all adaptive designs with free stopping; both signs are equally likely.
    A state is the net number of votes (up to 70) and of flags (up to 30); a design stops at the edge.  A vote reports with probability s."""
    r = 1 - p; L = np.arange(-I, I + 1)[:, None] * math.log(p / r) + np.arange(-K, K + 1)[None, :] * math.log((1 - e) / e); m = np.exp(-abs(L)); V = m / (1 + m); T = np.zeros_like(V); inner = V[1:-1, 1:-1].copy(); pi = 1 / (1 + np.exp(np.clip(-L, -700, 700)))
    u = (pi * p + (1 - pi) * r)[1:-1, 1:-1]; w = (pi * (1 - e) + (1 - pi) * e)[1:-1, 1:-1]
    for n in range(40000):
        a = c / s + u * V[2:, 1:-1] + (1 - u) * V[:-2, 1:-1]; b = c / q + w * V[1:-1, 2:] + (1 - w) * V[1:-1, :-2]; W = np.minimum(inner, np.minimum(a, b))
        t = np.where(inner <= W, 0., np.where(a <= b, 1 / s + u * T[2:, 1:-1] + (1 - u) * T[:-2, 1:-1], 1 / q + w * T[1:-1, 2:] + (1 - w) * T[1:-1, :-2])); g = abs(t - T[1:-1, 1:-1]).max(); h = abs(W - V[1:-1, 1:-1]).max(); V[1:-1, 1:-1], T[1:-1, 1:-1] = W, t
        if n > 2 and g < 1e-9 and h < 1e-9 * c: return V[I, K] - c * T[I, K], T[I, K]
    raise RuntimeError((s, p, q, e, c, g, h))


def alone(a, x, most=400):
    """(error, mean number of trials) of one instrument, stopped at a lead of k = 0, 1, 2, ... reports"""
    h = math.log((1 - x) / x); return [(1 / (1 + math.exp(k * h)), k * math.tanh(k * h / 2) / (a * (1 - 2 * x))) for k in range(most) if k * h < 40]


def one(s, p, q, e, z):
    """least mean number of trials at error z if one instrument and a lead are fixed in advance, by a draw if necessary"""
    P = alone(s, 1 - p) + alone(q, e); return min([t for v, t in P if v <= z] + [(t * (z - w) + y * (v - z)) / (v - w) for v, t in P if v > z for w, y in P if w < z])


def least(s, p, q, e, z):
    """least mean number of trials at error z among all adaptive designs with free stopping: the lower convex hull of (error, trials), by successive supporting lines"""
    A = (.5, 0.); B = min((y for y in alone(s, 1 - p) + alone(q, e) if y[0] <= z), key=lambda y: y[1])
    for _ in range(60):
        c = (A[0] - B[0]) / (B[1] - A[1]); C = free(s, p, q, e, c)
        if C[0] + c * C[1] >= A[0] + c * A[1] - 1e-7 * c: return (A[1] * (z - B[0]) + B[1] * (A[0] - z)) / (A[0] - B[0])
        if C[0] > z: A = C
        else: B = C
    raise RuntimeError((s, p, q, e, z))


def best_one(x, alphas=(.2, .1, .05, .01)):
    p, q, e = x; J = [(1., 1 - p), (q, e)]; D = [a * d(y) for a, y in J]; a, y = J[int(D[1] > D[0])]; out = []
    for z in alphas:
        T, S = least(1., p, q, e, z), one(1., p, q, e, z); R = next(t for v, t in alone(a, y) if v <= z * (1 + 1e-12)); assert d(z) / max(D) <= T + 1e-6 and T <= S + 1e-6 and R - d(z) / max(D) <= U / (a * (1 - 2 * y)) + 1e-9; out.append((x, z, T, S, R, U / (a * (1 - 2 * y))))
    return out


def dominated(draws=30, seed=11):
    """if one instrument has the larger edge and errs less when it reports, feedback about the choice is worth nothing: the general search has to find one instrument"""
    rng = random.Random(seed); worst = 0
    for _ in range(draws):
        p, s = rng.uniform(.55, .9), rng.uniform(.3, 1); e = rng.uniform(.02, .98) * (1 - p); q = rng.uniform(min(1, s * (2 * p - 1) / (1 - 2 * e)), 1); z = rng.choice((.2, .1, .05, .01)); worst = max(worst, abs(least(s, p, q, e, z) - one(s, p, q, e, z)))
    assert worst < 1e-5; print("dominated: PASS", draws, "random pairs with a dominant instrument, largest difference %.1e trials" % worst, flush=True); return dict(draws=draws, largest=worst)


def best(workers=6):
    from check29_critical_availability import critical
    from check32_silent_votes import heldout
    X = [(p, q, e) for p, q, e in heldout() if e < 1 - p and q * (1 - 2 * e) < 2 * p - 1 and q < critical(p, e, math)[0]]; assert len(X) == 840; X = X[::21]
    with ProcessPoolExecutor(workers) as ex: R = [r for o in ex.map(best_one, X) for r in o]
    res = {}; q = lambda v, k: float(np.quantile(v, k))
    for z in (.2, .1, .05, .01):
        S = [r for r in R if r[1] == z]; A = [r[3] - r[2] for r in S]; B = [100 * (r[3] / r[2] - 1) for r in S]; C = [r[4] - r[2] for r in S]
        res[str(z)] = dict(triples=len(S), one_no_difference=int(sum(a < 1e-6 for a in A)), trials_median=q([r[2] for r in S], .5), one_median=q(A, .5), one_90=q(A, .9), one_largest=max(A), one_percent_median=q(B, .5), one_percent_90=q(B, .9), one_percent_largest=max(B), rule_median=q(C, .5), rule_largest=max(C), share_of_bound_largest=max((r[4] - r[2]) / r[5] for r in S))
        print("best: error %.2f:" % z, json.dumps({k: round(v, 3) for k, v in res[str(z)].items()}), flush=True)
    assert all(v["share_of_bound_largest"] <= 1 for v in res.values()); print("best: PASS", flush=True); return res


def schedule_error(use):
    """error of the likelihood decision after n uses of every instrument (a, x, n), errors at their ceilings"""
    P = np.ones(1); Q = np.ones(1)
    for a, x, n in use:
        v = np.ones(1)
        for _ in range(n): v = np.convolve(v, [a * x, 1 - a, a * (1 - x)])
        P, Q = np.multiply.outer(P, v).ravel(), np.multiply.outer(Q, v[::-1]).ravel()
    return float(np.minimum(P, Q).sum() / 2)


def fixed(draws=300, seed=11):
    rng = np.random.default_rng(seed); C = lambda a, x: -np.log1p(-a * (1 - 2 * np.sqrt(x * (1 - x)))); D = lambda a, x: a * d(x)
    a, x = rng.uniform(.001, 1, 10**6), .5 * np.exp(-rng.exponential(2, 10**6)); r = D(a, x) / C(a, x); ok = x < .4999; assert r[ok].min() > 2; assert abs(D(.3, .4999) / C(.3, .4999) - 4) < 1e-3
    low = []; high = []
    for _ in range(draws):
        J = int(rng.integers(1, 4)); a, x = rng.uniform(.05, 1, J), rng.uniform(.01, .49, J); n = rng.integers(0, 40 if J < 3 else 13, J); n[0] += 1; N = int(n.sum()); err = schedule_error(list(zip(a, x, n))); c, s = C(a, x), np.log((1 - x) / x).max(); low.append(err / (.5 * math.exp(-N * c.max() - s * math.sqrt(N) / 2))); high.append(err / (.5 * math.exp(-(n * c).sum())))
    assert min(low) >= 1 - 1e-12 and max(high) <= 1 + 1e-12
    rows = []
    for name, J in (("votes, p=0.7", [(1., .3)]), ("votes, p=0.7, s=0.8; confirmations, q=0.2, e=0.05", [(.8, .3), (.2, .05)]), ("votes, p=0.8; confirmations, q=0.2, e=0.02", [(1., .2), (.2, .02)])):
        cells = []
        for z in (.1, .05, .01, .001):
            f = lambda n: min(schedule_error([(*J[0], n - k)] + ([(*J[1], k)] if len(J) > 1 else [])) for k in (range(n + 1) if len(J) > 1 else (0,))) <= z * (1 + 1e-12); hi = 1
            while not f(hi): hi *= 2
            lo = hi // 2
            while hi - lo > 1: lo, hi = (lo, (lo + hi) // 2) if f((lo + hi) // 2) else ((lo + hi) // 2, hi)
            b = max(J, key=lambda j: D(*j)); v, t = next(y for y in alone(*b) if y[0] <= z * (1 + 1e-12)); cells.append(dict(error=z, at_once=hi, rule=t, bound=d(z) / D(*b)))
        rows.append(dict(name=name, cells=cells, ratio=max(D(*j) for j in J) / max(C(*j) for j in J))); print("  ", name, "ratio D/C %.2f" % rows[-1]["ratio"], " | ".join("%g: %d at once, rule %.2f, bound %.2f" % (y["error"], y["at_once"], y["rule"], y["bound"]) for y in cells))
    print("fixed: PASS; smallest D/C among a million random instruments %.3f; %d random schedules between both bounds" % (r[ok].min(), draws), flush=True); return dict(instruments=int(ok.sum()), smallest_ratio=float(r[ok].min()), schedules=draws, table=[{**w, "ratio": float(w["ratio"])} for w in rows])


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    if a[0] == "walk": walk()
    elif a[0] == "law": law()
    elif a[0] == "lower": lower(int(a[1]))
    elif a[0] == "dominated": dominated()
    elif a[0] == "best": best()
    elif a[0] == "fixed": fixed()
    else:
        out = dict(walk=walk(), law=law(), lower=lower(11), dominated=dominated(), best=best(), fixed=fixed()); json.dump(out, open(a[1] if len(a) > 1 else os.path.join(HERE, "check44_free_stopping.json"), "w"), indent=1); print("PASS")
