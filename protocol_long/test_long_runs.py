"""Checks of long_runs.py against the programs of protocol_stopping and protocol_lm, which use other states and other recursions, and against direct enumeration.   usage: python test_long_runs.py"""
import hashlib, itertools, json, os, sys, tempfile, time
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here]
import long_runs as R
P = R.P; S = P.S; rng = np.random.default_rng(5); draw = lambda k: [(rng.uniform(.4, 1), rng.uniform(.52, .9), rng.uniform(.1, .7), rng.uniform(.01, .4)) for _ in range(k)]
near = lambda a, b, tol=1e-10: np.allclose(a, b, rtol=0, atol=tol)

def counts():
    for v in range(0, 9):
        z = R.layer(v); assert (z.sum(1) == v).all() and len(z) == (v + 1) * (v + 2) // 2 and (R.at(z[:, 0], z[:, 1], v) == np.arange(len(z))).all()
        for j in range(3): assert (R.layer(v + 1)[R.succ(v)[j]] == z + np.eye(3, dtype=int)[j]).all(); ok = z[:, j] > 0; assert (R.pred(v)[j][~ok] == -1).all(); assert v == 0 or (R.layer(v - 1)[R.pred(v)[j][ok]] == z[ok] - np.eye(3, dtype=int)[j]).all()
        assert (z[R.swap(v)] == z[:, [1, 0, 2]]).all() and R.ways(v).sum() == 3 ** v
    for u, v in ((0, 4), (2, 5), (3, 3)): assert (R.on(u, v).sum(1) == 3 ** (v - u)).all() and near(R.ways(u) @ R.on(u, v), R.ways(v))
    print("PASS counts")

def lengths():
    """adaptive and fixed designs against silent.py (six counts together) and stopping.py"""
    for trial in range(6):
        Z, Y = draw(5), draw(4)
        for n in (1, 2, 5, 8):
            d = S.learn([tuple(z) for z in Z], n); e = S.evaluate(d, Y); A, B = R.Laws(Z), R.Laws(Y); leaves = R.last(A, n); g, v = R.adaptive(B, n, leaves); t, f, w = R.fixed(A, B, n)
            assert near(v, d["adaptive"]["error"]) and near(w, d["fixed"]["error"]) and near(g, e[:, 0]) and near(f, e[:, 1]) and t == d["fixed"]["confirmations"], (trial, n)
            t2, f2 = P.at_once(Z, Y, n); assert t2 == t and near(f2, f)
    print("PASS adaptive and fixed designs, same as silent.py and stopping.py")

def looks():
    """one look: value by enumeration of all outcomes of the first stage; k = 0 is the fixed schedule, k = N - 1 with one last slot adapted lies between fixed and adaptive"""
    for trial in range(4):
        Z, Y = draw(3), draw(3); A, B = R.Laws(Z), R.Laws(Y); N = 5; leaves = R.last(A, N); f = R.fixed(A, B, N)[2]; g = R.adaptive(B, N, leaves)[1]
        for k in (1, 2, 3):
            e, v, i = R.look(B, N, k, leaves); best = np.inf; p = np.array(S.parts(Z)).T; m = p[:, [1, 0, 2, 4, 3, 5]]
            for i2 in range(k + 1):
                total = 0
                for x in itertools.product(*[range(3)] * (k - i2) + [range(3, 6)] * i2):
                    a, b = p[:, list(x)].prod(1), m[:, list(x)].prod(1); total += min(sum(R.ways(N - k - j)[r] * R.ways(j)[s] * min((a * (p[:, :3] ** u).prod(1) * (p[:, 3:] ** w).prod(1)).mean(), (b * (m[:, :3] ** u).prod(1) * (m[:, 3:] ** w).prod(1)).mean()) for r, u in enumerate(R.layer(N - k - j)) for s, w in enumerate(R.layer(j))) / 2 for j in range(N - k + 1))
                best = min(best, total)
            assert near(v, best) and g - 1e-12 <= v <= f + 1e-12 and near(R.look(A, N, k, leaves)[0].mean(), v)
    print("PASS one look")

def stops():
    """free stopping against stopping.py, with 12 slots"""
    for trial in range(3):
        Z, Y = draw(4), draw(3); O = R.Stop(R.Laws(Z), 12); M = P.masses(Z, 12)
        for c in (.03, .01, .002):
            v, act = P.choice(M, c); w, mine = O.back(c); assert near(v, w) and near(P.play(M, act, Y), O.play(mine, R.Laws(Y)), 1e-9)
            K = P.Orders(Z, 12)
            for j, x in ((0, 0), (8, 0), (3, 0), (3, 1), (5, 1)): word = R.even(j, x, 12); assert word == P.even(j, x, 12); a, b = O.back(c, word); assert near(a, K.value(word, c)) and near(O.play(b, R.Laws(Y)), K.play(word, c, Y), 1e-9) and a >= w - 1e-12
    print("PASS free stopping")

def large():
    """64 slots: the value on the learning laws is the mean of the errors there; adaptive <= one look <= fixed; more slots never raise the error"""
    Z = draw(12); A = R.Laws(Z); old = 1
    for N in (16, 64):
        t = time.time(); leaves = R.last(A, N); g, v = R.adaptive(A, N, leaves); f = R.fixed(A, A, N); s = R.look(A, N, 8, leaves); assert near(g.mean(), v) and near(f[1].mean(), f[2]) and near(s[0].mean(), s[1]) and v <= s[1] + 1e-12 <= f[2] + 2e-12 and v < old; old = v; print("   %d slots: adaptive %.5f, one look after 8 %.5f, fixed %.5f, seconds %.1f" % (N, v, s[1], f[2], time.time() - t))
    print("PASS 64 slots")

class Serial:
    """in place of a process pool, so that changed constants are seen"""
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def map(self, f, *x, chunksize=1): return map(f, *x)
def refusals(final, new):
    """made-up files with a made-up FREEZE.json: `final` runs once and refuses a second run, a changed program and a changed input.  Returns its result"""
    import test_stopping as T; J, u, names = T.made_up(), np.random.default_rng(8), ["t%d" % i for i in range(5)]; sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); old = R.here, P.L.M_LIST[:]
    def counts(S): n = 100; return dict(items=n, systems=S, pairs=[[i, j, int(round(n * (.2 + .06 * (j - i)))), int(round(n * .15)), 2 * int(round(n * (.45 + .07 * (j - i)))) + int(round(n * .1)), 2 * n, int(round(n * .1))] for i, j in itertools.combinations(range(len(S)), 2)])
    data = dict(zip(R.FILES, (dict(dev_rows=[r for j in J.values() for r in j[0]]), dict(ende=counts(list("abcd")), zhen=counts(list("efgh"))), dict(rows=[r for j in J.values() for r in j[1]]), dict(rows=T.rows("later", names, u)))))
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(d + "/p"); os.makedirs(d + "/in"); open(d + "/p/text", "w").write("frozen")
        for f, x in data.items(): json.dump(x, open(d + "/in/" + f, "w"))
        json.dump(dict(sha256={"p/text": sha(d + "/p/text")}, inputs={f: sha(d + "/in/" + f) for f in data}), open(d + "/p/FREEZE.json", "w")); R.here = d + "/p"; P.L.M_LIST[:] = [5]
        try:
            out = json.loads(json.dumps(final(d + "/in", d + "/out.json"))); json.dump(out, open(d + "/out.json", "w")); again = 0
            for change in (None, "/p/text", "/in/confirm.json"):
                if change: x = open(d + change).read(); open(d + change, "a").write(" ")
                try: final(d + "/in", d + ("/out.json" if change is None else "/new.json"))
                except AssertionError: again += 1
                if change: open(d + change, "w").write(x)
            assert again == 3
        finally: R.here, P.L.M_LIST[:] = old
    assert set(out) == {P.NEW, P.LATER, P.NEW + P.LIMIT, P.LATER + P.LIMIT, P.ONCE, "decisions"} and len(out["decisions"]) == new; return out
def changed(good, changes, decide):
    """all predictions hold for made-up results that satisfy them, and exactly the right one fails after each change"""
    assert all(v["holds"] for v in decide(good()).values())
    for i, k, change in changes: x = good(); change(x[k]); y = [v["holds"] for v in decide(x).values()]; assert y == [j != i for j in range(len(y))], (i, k, y)

def once():
    """the frozen analysis on made-up files, with few and short designs, and its decisions on made-up results"""
    keep = {k: getattr(R, k) for k in ("LENGTHS", "GRID", "STAGES", "JUDGED", "TOP", "COSTS", "AIMS", "ProcessPoolExecutor")}
    try:
        R.LENGTHS, R.GRID, R.STAGES, R.JUDGED, R.TOP, R.COSTS, R.AIMS, R.ProcessPoolExecutor = (4,), tuple(range(1, 9)) + (64,), ((4, 2),), (4,), 10, R.COSTS[::3], (4,), Serial
        for what in ("length", "stop"): x = refusals(lambda a, b: R.final(a, b, what), 2); assert x[P.NEW]["pairs"] == 10 and x[P.LATER]["settings"] == 1
    finally:
        for k, v in keep.items(): setattr(R, k, v)
    every = (P.NEW, P.LATER, P.NEW + P.LIMIT, P.LATER + P.LIMIT); lengths = lambda: {k: dict(lengths={str(N): dict(worth=dict(ci=[-1., .099 * N])) for N in R.LENGTHS}) for k in every}; bad = lambda N: lambda x: x["lengths"][str(N)]["worth"].update(ci=[-1., .1 * N])
    changed(lengths, [(0, P.NEW, bad(16)), (0, P.LATER, bad(64)), (1, P.NEW + P.LIMIT, bad(32)), (1, P.LATER + P.LIMIT, bad(64))], lambda x: R.decisions(x, "length"))
    stops_ = lambda: {k: dict(aims={str(n): dict(slots=dict(even=dict(ci=[4., .66 * n])), saved_by_choosing=dict(ci=[-1., .099 * n])) for n in R.AIMS}) for k in every}; slow, chosen = (lambda n: lambda x: x["aims"][str(n)]["slots"]["even"].update(ci=[4., .67 * n])), (lambda n: lambda x: x["aims"][str(n)]["saved_by_choosing"].update(ci=[0., .1 * n]))
    changed(stops_, [(0, P.NEW, slow(17)), (0, P.LATER, slow(33)), (1, P.LATER, chosen(17)), (1, P.NEW, chosen(33))], lambda x: R.decisions(x, "stop")); print("PASS the frozen analysis and its decisions")

if __name__ == "__main__": counts(); lengths(); looks(); stops(); once(); large()
