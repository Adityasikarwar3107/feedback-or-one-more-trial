"""Where does learned feedback help or harm in longer experiments and with dearer tests?   Descriptive; written after the frozen analyses of protocol_long had been read, it changes none of them.
usage: python describe_long.py FOLDER OUT.json          (config_ties.json, human_counts_ties.json, confirm.json, ratings_final.json)
       python describe_long.py test
The designs are those of the frozen programs long_runs.py and unequal_costs.py.  For every test pair this program computes for the learned adaptive design and for the learned fixed schedule
error      the probability of a wrong decision
tests      the mean number of tests
against    the probability of a wrong decision although more votes speak for the right system than against it and at least as many tests do: the learned table then decides against the reports
and it splits the pairs by whether the votes mislead (the quick verdicts prefer the better system on at most as many items as the worse one).
All three come from the frozen programs themselves: they ask P.decide for the error of the better final decision (0, 1/2 or 1) after every history, and here P.decide returns the quantity that is to be averaged."""
import itertools, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", "..", d) for d in ("protocol_long", "protocol_lm", "protocol_confirm", "protocol_human", "protocol_stopping")]
import unequal_costs as U
R, A, P = U.R, U.A, U.P; SLOTS, TESTS = (8, 16, 32, 64), 8

DECIDE = P.decide
def size(k): v = int(((8 * k + 1) ** .5 - 3) / 2 + .5); assert (v + 1) * (v + 2) == 2 * k; return v                                                            # a matrix of histories has one row for every count (right, wrong, silent) of v votes and one column for every count of t tests
def tests(up, dn): return np.full(up.shape, float(size(up.shape[1])))
def against(up, dn): a, b = (R.layer(size(n)) for n in up.shape); return DECIDE(up, dn) * ((a[:, 0] > a[:, 1])[:, None] & (b[:, 0] >= b[:, 1])[None])
def averaged(what, design):
    P.decide = what
    try: return design()
    finally: P.decide = DECIDE
def slots(Z, Y, N): return [averaged(w, d) for d in (lambda: R.adaptive(Y, N, R.last(Z, N))[0], lambda: R.fixed(Z, Y, N)[1]) for w in (DECIDE, tests, against)]
def prices(Z, Y, c, B): return [averaged(w, d) for d in (lambda: U.learned(Z, Y, c, B)[0], lambda: U.split(Z, Y, c, B)[1]) for w in (DECIDE, tests, against)]          # budget B; a vote costs 1, a test c
def setting(arg):
    name, m, c, N, parts = arg; out = []
    for a, b in parts: Z, Y = R.Laws([A.law(r, m) for r in a], P.FLOOR), R.Laws([A.law(r, m) for r in b]); out.append(slots(Z, Y, N) if c is None else prices(Z, Y, c, N))
    return dict(name=name, m=m, c=c, N=N, who=[(r["a"], r["b"]) for _, b in parts for r in b], misled=np.array([r["w"] <= r["l"] for _, b in parts for r in b]), learning=[(len(a), sum(r["w"] <= r["l"] for r in a)) for a, _ in parts], x=[np.concatenate(v) for v in zip(*out)])

def describe(X, title):
    """means over the settings; the contributions of the two classes add up to the gain, fixed minus adaptive"""
    who = X[0]["who"]; assert all(r["who"] == who for r in X); W = P.weights(who); out = dict(title=title, classes={})
    for label in ("all", "votes mislead", "votes help"):
        K = [np.ones(len(who)) if label == "all" else r["misled"].astype(float) if label == "votes mislead" else 1. - r["misled"] for r in X]; share = float(np.mean([W[0] @ k for k in K])); mean = lambda i: float(np.mean([W[0] @ (r["x"][i] * k) for r, k in zip(X, K)]) / share) if share else float("nan")
        d = out["classes"][label] = dict(share=share, adaptive=100 * mean(0), fixed=100 * mean(3), tests=[mean(1), mean(4)], against=[100 * mean(2), 100 * mean(5)], contribution=P.ci(100 * np.mean([W @ ((r["x"][3] - r["x"][0]) * k) for r, k in zip(X, K)], 0)))
        print("%-62s %-14s share %5.1f%% | adaptive %.2f fixed %.2f | tests %.1f and %.1f | against the reports %.2f and %.2f | contribution to the gain %s" % (title, label, 100 * share, d["adaptive"], d["fixed"], *d["tests"], *d["against"], P.text(d["contribution"])), flush=True)
    out["per_setting"] = [dict(name=r["name"], m=r["m"], c=r["c"], learning=r["learning"], misled=int(r["misled"].sum()), error=[100 * float(W[0] @ r["x"][i]) for i in (0, 3)], tests=[float(W[0] @ r["x"][i]) for i in (1, 4)], against=[100 * float(W[0] @ r["x"][i]) for i in (2, 5)]) for r in X]
    for z in out["per_setting"]: print("    %s | %-22s m %2d c %-4s learning pairs, votes that mislead %s, test pairs that mislead %d | error %.2f and %.2f | tests %.1f and %.1f | against the reports %.2f and %.2f" % (title, z["name"], z["m"], z["c"], z["learning"], z["misled"], *z["error"], *z["tests"], *z["against"]), flush=True)
    return out

def run(groups):
    out = {}
    with ProcessPoolExecutor() as pool:
        for title, parts in groups.items():
            if title == P.ONCE: continue
            for N in SLOTS: out["%s, %d slots" % (title, N)] = describe(list(pool.map(setting, [(k, m, None, N, p) for k, p in parts.items() for m in P.L.M_LIST])), "%s, %d slots" % (title, N))
            X = list(pool.map(setting, [(k, 1, c, TESTS * c, p) for c in U.RATIOS for k, p in parts.items()])); out["%s, budgets of %d tests" % (title, TESTS)] = describe(X, "%s, budgets of %d tests" % (title, TESTS))
            for c in U.RATIOS: out["%s, budgets of %d tests, c = %d" % (title, TESTS, c)] = describe([x for x in X if x["c"] == c], "%s, budgets of %d tests, c = %d" % (title, TESTS, c))
    return out

def test():
    """numbers of tests and errors against an enumeration of all histories, for small budgets"""
    rng = np.random.default_rng(3); law = lambda: (rng.uniform(.4, 1), rng.uniform(.4, .9), rng.uniform(.1, .9), rng.uniform(.01, .4)); outcomes = lambda z: (lambda s, p, q, e: ((((1 - s,) * 2), (s * p, s * (1 - p)), (s * (1 - p), s * p)), (((1 - q,) * 2), (q * (1 - e), q * e), (q * e, q * (1 - e)))))(*z)
    for c, B in ((1, 5), (2, 7), (3, 8), (4, 8)):
        Z, Y = [law() for _ in range(3)], [law() for _ in range(4)]; O, Q = [outcomes(z) for z in Z], [outcomes(z) for z in Y]
        def play(left, x, y, w, t, net):
            up, dn = x.mean(), y.mean()
            if not left: e = float(P.decide(np.array([up]), np.array([dn]))[0]); return min(up, dn) / 2, w * e, w * t, w * e * (net[0] > 0 and net[1] >= 0)
            step = lambda j, price: [sum(v) for v in zip(*[play(left - price, x * [o[j][k][0] for o in O], y * [o[j][k][1] for o in O], w * [o[j][k][0] for o in Q], t + j, (net[0] + (0, 1, -1)[k] * (j == 0), net[1] + (0, 1, -1)[k] * (j == 1))) for k in range(3)])]; vote = step(0, 1); more = step(1, c) if left >= c else [np.inf]
            return more if more[0] < vote[0] * (1 - 1e-12) else vote
        def once(k):
            total = np.zeros((4, 4))
            for h in itertools.product(range(3), repeat=B - c * k + k):
                j = [0] * (B - c * k) + [1] * k; x, y, w = (np.prod([[o[i][r][z] for o in S] for i, r in zip(j, h)], 0) for S, z in ((O, 0), (O, 1), (Q, 0))); up, dn = x.mean(), y.mean(); e = float(P.decide(np.array([up]), np.array([dn]))[0]); net = [sum((0, 1, -1)[r] for i, r in zip(j, h) if i == g) for g in (0, 1)]; total += [np.full(4, min(up, dn) / 2), w * e, w * k, w * e * (net[0] > 0 and net[1] >= 0)]
            return total
        # histories in a different order have the same counts and products only up to rounding, so equal likelihoods are compared with a tolerance in P.decide
        _, *y = play(B, np.ones(3), np.ones(3), np.ones(4), 0, (0, 0)); a, b = R.Laws(Z), R.Laws(Y); x = prices(a, b, c, B); t = R.fixed(a, b, B)[0] if c == 1 else U.split(a, b, c, B)[0]; assert all(np.allclose(u, v, atol=1e-9) for u, v in zip(x, (*y, *once(t)[1:]))) and np.allclose(x[4], t, atol=1e-9) and (x[2] <= x[0] + 1e-12).all()
        if c == 1: assert all(np.allclose(u, v, atol=1e-10) for u, v in zip(x, slots(a, b, B)))
    rows = lambda S, tag: [dict(group="g", a="%s%d" % (tag, i), b="%s%d" % (tag, j), w=float(rng.uniform(.2, .5)), l=float(rng.uniform(.1, .4)), q=.4, e=.1) for i in range(S) for j in range(i)]; T, V = rows(4, "x"), rows(5, "y"); r = setting(("g", 3, None, 6, [(T, V)])); f = R.fixed(R.Laws([A.law(z, 3) for z in T], P.FLOOR), R.Laws([A.law(z, 3) for z in V]), 6); assert np.allclose(r["x"][3], f[1]) and r["misled"].tolist() == [z["w"] <= z["l"] for z in V]
    d = describe([r], "made-up")["classes"]; assert abs(d["all"]["contribution"]["mean"] - d["votes mislead"]["contribution"]["mean"] - d["votes help"]["contribution"]["mean"]) < 1e-9 and abs(d["all"]["fixed"] - d["all"]["adaptive"] - d["all"]["contribution"]["mean"]) < 1e-9; print("PASS")

if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "test": test()
    else: json.dump(run(P.groups(*(json.load(open(os.path.join(sys.argv[1], f))) for f in R.FILES))), open(sys.argv[2], "w")); print("seconds %.0f" % (time.time() - t))
