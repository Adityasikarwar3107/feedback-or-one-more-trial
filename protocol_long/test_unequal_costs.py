"""Checks of unequal_costs.py against direct enumeration and, for c = 1, against the programs with equal costs.   usage: python test_unequal_costs.py"""
import itertools, os, sys, time
from functools import lru_cache
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here]
import unequal_costs as U
import confirm as C
R, P = U.R, U.P; rng = np.random.default_rng(7); law = lambda: (rng.uniform(.4, 1), rng.uniform(.52, .9), rng.uniform(.1, .9), rng.uniform(.01, .4)); near = lambda a, b, tol=1e-12: np.allclose(a, b, rtol=0, atol=tol)
def outcomes(z): s, p, q, e = z; return ((1 - s, 1 - s), (s * p, s * (1 - p)), (s * (1 - p), s * p)), ((1 - q, 1 - q), (q * (1 - e), q * e), (q * e, q * (1 - e)))

def known():
    """known laws: every adaptive design and every split by enumeration; e = 0, p = 1 and s = 1 included"""
    for z, c, B in [((.8, .7, .4, .1), 3, 7), ((1., .6, .5, .02), 2, 7), ((.6, .65, .9, .2), 4, 8), ((1., .75, .3, 0.), 3, 7), ((.4, 1., .7, .1), 2, 6)] + [(law(), int(rng.integers(1, 5)), 6) for _ in range(6)]:
        N, E = outcomes(z)
        def best(b, x, y): return min([min(x, y) / 2] + ([sum(best(b - 1, x * i, y * j) for i, j in N if i + j > 0)] if b >= 1 else []) + ([sum(best(b - c, x * i, y * j) for i, j in E if i + j > 0)] if b >= c else []))
        a = U.adaptive(z, c, B); f, t = U.fixed(z, c, B); assert all(near(a[b], best(b, 1., 1.)) for b in range(B + 1))
        g = [min(sum(min(np.prod([i for i, _ in h]), np.prod([j for _, j in h])) for h in itertools.product(*[N] * (b - c * k), *[E] * k)) / 2 for k in range(b // c + 1)) for b in range(B + 1)]; assert near(f, g) and (np.diff(f) < 1e-12).all() and (a <= f + 1e-12).all()
    print("PASS known laws, same as enumeration of all designs")
    for _ in range(12):
        z = law(); x, y = C.saved(z, (4, 8, 16)), U.own(z, 1, (4, 8, 16), 16); assert all(near(x[n][0], y[n][0], 1e-8) and x[n][1] == y[n][1] for n in (4, 8, 16)), (z, x, y)
    print("PASS equal costs, same as confirm.py")

def designs():
    """learned designs: c = 1 against long_runs.py, other costs against enumeration of all histories; the mean error on the learning laws is the value"""
    for _ in range(3):
        Z, Y = [law() for _ in range(4)], [law() for _ in range(3)]; a, b = R.Laws(Z), R.Laws(Y)
        for n in (3, 6): x, v = U.learned(a, b, 1, n); y, w = R.adaptive(b, n, R.last(a, n)); assert near(x, y, 1e-10) and near(v, w, 1e-10); t, f, u = U.split(a, b, 1, n); assert (t, near(f, R.fixed(a, b, n)[1])) == (R.fixed(a, b, n)[0], True)
        for c, B in ((2, 6), (3, 7), (4, 6)):
            O = [outcomes(z) for z in Z]
            def best(left, x, y): return min([min(x.mean(), y.mean()) / 2] + ([sum(best(left - 1, x * np.array([o[0][k][0] for o in O]), y * np.array([o[0][k][1] for o in O])) for k in range(3))] if left >= 1 else []) + ([sum(best(left - c, x * np.array([o[1][k][0] for o in O]), y * np.array([o[1][k][1] for o in O])) for k in range(3))] if left >= c else []))
            x, v = U.learned(a, b, c, B); assert near(v, best(B, np.ones(4), np.ones(4)), 1e-10) and near(U.learned(a, a, c, B)[0].mean(), v, 1e-10); t, f, w = U.split(a, a, c, B); assert near(f.mean(), w) and v <= w + 1e-12 <= U.split(a, a, c, B, (0, B // c))[2] + 2e-12
            z = U.learned(R.Laws([Z[0]]), R.Laws([Z[0]]), c, B)[1]; assert near(z, U.adaptive(Z[0], c, B)[B], 1e-10) and near(U.split(R.Laws([Z[0]]), R.Laws([Z[0]]), c, B)[2], U.fixed(Z[0], c, B)[0][B], 1e-10)
    for c, B in ((2, 7), (3, 7), (4, 8)):                                                    # the design applied to other laws, with a history kept as a whole
        Z, Y = [law() for _ in range(3)], [law() for _ in range(3)]; O, Q = [outcomes(z) for z in Z], [outcomes(z) for z in Y]
        def play(left, x, y, w):
            up, dn = x.mean(), y.mean()
            if not left: return min(up, dn) / 2, w * float(P.decide(np.array([up]), np.array([dn]))[0])
            step = lambda j, price: [sum(v) for v in zip(*[play(left - price, x * [o[j][k][0] for o in O], y * [o[j][k][1] for o in O], w * [o[j][k][0] for o in Q]) for k in range(3)])]; vote = step(0, 1); test = step(1, c) if left >= c else [np.inf]
            return test if test[0] < vote[0] * (1 - 1e-12) else vote
        v, w = play(B, *[np.ones(3)] * 3); a, u = U.learned(R.Laws(Z), R.Laws(Y), c, B); assert near(a, w, 1e-10) and near(u, v, 1e-10) and abs(a - w).max() < 1e-10
    print("PASS learned designs, same as long_runs.py for equal costs and as enumeration for others")

def large():
    Z = [law() for _ in range(12)]; a = R.Laws(Z, P.FLOOR)
    for c in (9, 25): t = time.time(); g, v = U.learned(a, a, c, 8 * c); f = U.split(a, a, c, 8 * c); assert near(g.mean(), v, 1e-9) and v <= f[2] + 1e-12; print("   c = %d, budget 8 c: adaptive %.5f, fixed %.5f with %d confirmations, seconds %.1f" % (c, v, f[2], f[0], time.time() - t))
    for z, c in ((law(), 25), (law(), 15)): v = U.learned(R.Laws([z]), R.Laws([z]), c, 8 * c)[1]; assert near(v, U.adaptive(z, c, 8 * c)[-1], 1e-9) and near(U.split(R.Laws([z]), R.Laws([z]), c, 8 * c)[2], U.fixed(z, c, 8 * c)[0][-1], 1e-9)
    print("PASS large budgets, also against the other program for known laws")

def once():
    """the frozen analysis on made-up files, and its decisions on made-up results"""
    import test_long_runs as T; keep = U.RATIOS, U.ProcessPoolExecutor; U.RATIOS, U.ProcessPoolExecutor = (3,), T.Serial
    try: x = T.refusals(U.final, 4); assert x[P.NEW]["learned"]["pairs"] == 10 and len(x[P.LATER]["rows"]) == x[P.LATER]["pairs"] - x[P.LATER]["misleading"] and "known" not in x[P.NEW + P.LIMIT]
    finally: U.RATIOS, U.ProcessPoolExecutor = keep
    good = lambda: {k: dict(known={"all, budget 8": dict(helps=5, enough={"1": .95})}, learned={"budget 8": dict(against_one_more=dict(ci=[.01, 1.]), gain=dict(ci=[-1., .49]))}) for k in (P.NEW, P.LATER, P.NEW + P.LIMIT, P.LATER + P.LIMIT)}; new = lambda k, *v: lambda x: x["learned"]["budget 8"][k].update(ci=v)
    T.changed(good, [(0, P.NEW, lambda x: x["known"]["all, budget 8"]["enough"].update({"1": .949})), (0, P.LATER, lambda x: x["known"]["all, budget 8"].update(helps=0)), (1, P.LATER, new("against_one_more", 0., 1.)), (2, P.NEW, new("gain", -1., .5)), (3, P.LATER + P.LIMIT, new("against_one_more", -.1, 1.))], U.decisions); print("PASS the frozen analysis and its decisions")

if __name__ == "__main__": known(); designs(); once(); large()
