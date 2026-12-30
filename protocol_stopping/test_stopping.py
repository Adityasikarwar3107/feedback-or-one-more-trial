"""Tests of stopping.py on made-up laws.   usage: python test_stopping.py [units | designs | known | complete | frozen | same]     (about a minute in all)
units     positions of the counts and their successors, all slots at once, and interpolation on a path, against the engines of protocol_lm and protocol_confirm and against loops
designs   choice, order, lead and simple with up to five slots, also in batches: value, error and mean number of slots against the enumeration of all ordered histories; the order found by local search against all words
known     one law, at most 24 slots: against the value iteration of research/checks/check44_free_stopping.py, which has no limit on the number of slots
complete  an exploration on made-up files
frozen    the final analysis on made-up files with a made-up FREEZE.json, which it must refuse if a file was changed or if it has been run, and its decisions on made-up results
same      repeated learning pairs and test pairs in two parts leave every number unchanged"""
import itertools, json, math, os, sys, tempfile
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import stopping as P
import silent as S, confirm as C
rng = np.random.default_rng(5)
def laws(k): return [(float(rng.uniform(.3, 1)) if rng.random() < .7 else 1., float(rng.uniform(.45, .9)), float(rng.uniform(.05, .8)), float(rng.uniform(.01, .5))) for _ in range(k)]
close = lambda a, b, t=1e-11: np.testing.assert_allclose(a, b, rtol=0, atol=t)

def units():
    for n in range(8): z, ix = S.states(n); assert (P.layer(n) == z).all() and (P.rank(z) == np.arange(len(z))).all() and (P.succ(n) == S.succ(n)).all()
    z = P.layer(24); assert len(z) == math.comb(29, 5) and (P.rank(z) == np.arange(len(z))).all() and (P.layer(24)[P.succ(23)[:, 4]] - P.layer(23) == np.eye(6, dtype=int)[4]).all()
    for n in (1, 2, 5, 9): Z, Y = laws(6), laws(4); d = C.learn_fixed(Z, n); t, e = P.at_once(Z, Y, n); assert t == d["best"]; close(e, C.fixed_error(d, d["best"], Y))
    for _ in range(200):
        k = int(rng.integers(2, 8)); E, T = np.sort(rng.uniform(1, 50, k))[::-1], np.sort(rng.uniform(0, 20, k)); x = float(rng.uniform(0, 50)); e, t = [50.] + E.tolist(), [0.] + T.tolist(); i = next((i for i in range(1, k + 1) if e[i] <= x), None); want = 24. if i is None else t[i - 1] + (e[i - 1] - x) / (e[i - 1] - e[i]) * (t[i] - t[i - 1]); close(P.slots_at(E, T, np.array(x)), want, 1e-9)
        x = float(rng.uniform(0, 22)); i = next((i for i in range(1, k + 1) if t[i] >= x), None); close(P.error_at(E, T, x), e[-1] if i is None else e[i - 1] + (x - t[i - 1]) / (t[i] - t[i - 1]) * (e[i] - e[i - 1]), 1e-9)
    for j in range(9):
        for x in (0, 1): w = P.even(j, x, 24); assert all(sum(w[i:i + 8]) == j for i in range(17)) and (j in (0, 8) or w[0] == x or j < 8 * x == 0 or not x)
    w = P.weights([("a", "b"), ("a", "c"), ("b", "c")], 200); close(w.sum(1), 1); print("units PASS", flush=True)

def tree(Z, n, c, kinds=None, look=1):
    """value of the best design with at most n slots by recursion over all ordered histories, without the counts; kinds: the kind of every slot if it is fixed; look: size of the batches"""
    p = [np.maximum(np.array(S.parts(Z)), P.FLOOR), np.maximum(np.array(S.parts(Z)), P.FLOOR)[[1, 0, 2, 4, 3, 5]]]
    def f(t, a, b):
        stop = min(a.mean(), b.mean()) / 2
        if t == n: return stop
        go = [sum(f(t + 1, a * p[0][j], b * p[1][j]) for j in range(3 * k, 3 * k + 3)) for k in ((0, 1) if kinds is None else (kinds[t],))]; more = c * (a.mean() + b.mean()) / 2 + min(go); return min(stop, more) if t % look == 0 else more
    return f(0, np.ones(len(Z)), np.ones(len(Z)))

def walk(n, rule, Y):
    """error and mean number of slots by enumeration of all ordered histories; rule(history) gives ("stop", error of the decision) or the kind of the next slot"""
    q = np.array(S.parts(Y)); out = np.zeros((2, len(Y)))
    def f(h, w):
        a = rule(h)
        if a[0] == "stop": out[0] += w * a[1]; return
        out[1] += w
        for j in range(3 * a[1], 3 * a[1] + 3): f(h + (j,), w * q[j])
    f((), np.ones(len(Y))); return out

def designs():
    n = 4; same = tried = 0; worst = 1.
    for i in range(24):
        Z, Y, c = laws(int(rng.integers(1, 5))), laws(3), float(np.exp(rng.uniform(np.log(.001), np.log(.05)))); M = P.masses(Z, n); v, act = P.choice(M, c); close(v, tree(Z, n, c), 1e-8); count = lambda h: tuple(h.count(j) for j in range(6)); p = [np.maximum(np.array(S.parts(Z)), P.FLOOR), np.maximum(np.array(S.parts(Z)), P.FLOOR)[[1, 0, 2, 4, 3, 5]]]
        def wrong(h): a, b = (np.prod([x[j] for j in h], 0).mean() if h else 1. for x in p); return .5 if math.isclose(a, b, rel_tol=1e-9) else float(b > a)
        rule = lambda h: ("stop", wrong(h)) if act[len(h)][P.rank(np.array([count(h)]))[0]] == 0 else ("go", int(act[len(h)][P.rank(np.array([count(h)]))[0]]) - 1); e = P.play(M, act, Y); close(e, walk(n, rule, Y))
        own = P.play(M, act, Z).mean(1); assert own[0] + c * own[1] >= v - 1e-7                       # the signs are symmetric, so the design has its value on its own learning laws
        close(own[0] + c * own[1], v, 1e-7)
        b = 1 + i % 3; O = P.Orders(Z, n, b); W = {w: O.value(w, c) for w in itertools.product((0, 1), repeat=n)}; w = O.search(c); assert v <= min(W.values()) + 1e-8 and W[w] >= min(W.values()) - 1e-13; same += W[w] <= min(W.values()) * (1 + 1e-8); worst = max(worst, W[w] / min(W.values())); tried += 1; w = tuple(int(x) for x in rng.integers(0, 2, n)); close(W[w], tree(Z, n, c, w, b), 1e-8)
        _, go, dec = O.value(w, c, True)
        def rule(h):
            z = count(h); t = sum(w[:len(h)]); a, b = P.rank(np.array([z[:3]]))[0], P.rank(np.array([z[3:]]))[0]; assert sum(z[3:]) == t; return ("go", w[len(h)]) if go[len(h)][a, b] else ("stop", wrong(h))
        assert all(g.all() for t, g in enumerate(go) if t % b and t < n); close(O.play(w, c, Y), walk(n, rule, Y)); X = P.leads(Y, n, b)
        for (j, x), k in [(P.RULES[int(rng.integers(len(P.RULES)))], int(rng.integers(1, 5))) for _ in range(4)]:
            u = P.even(j, x, n); lead = lambda h: sum({0: 1, 3: 1, 1: -1, 4: -1}.get(z, 0) for z in h); rule = lambda h: ("stop", .5 if lead(h) == 0 else float(lead(h) < 0)) if abs(lead(h)) >= k and len(h) % b == 0 or len(h) == n else ("go", u[len(h)]); close(X[:, P.RULES.index((j, x)), k - 1].T, walk(n, rule, Y))
    print("designs PASS; local search found the best of all 16 orders in %d of %d problems, and at most %.2f%% more than its value in the others" % (same, tried, 100 * worst - 100)); assert same >= .8 * tried
    Z, n, c = laws(3), 5, .004; M = P.masses(Z, n); close(P.choice(M, c)[0], tree(Z, n, c), 1e-8); print("designs PASS with five slots", flush=True)

def known():
    sys.path.insert(0, os.path.join(P.here, "..", "research", "checks")); sys.path.insert(0, P.here); import check44_free_stopping as K; worst = 0
    for s, p, q, e in ((1., .75, .3, .02), (.8, .7, .5, .15), (.6, .85, .25, .05), (1., .8, .35, .01)):
        for c in (.05, .02):
            z = [(s, p, q, e)]; v, w = P.choice(P.masses(z), c)[0], P.choice(P.masses(z, 16), c)[0]; a, t = K.free(s, p, q, e, c); x = a + c * t; print("   law", (s, p, q, e), "cost %g: value with 16 slots %.6f, with 24 slots %.6f, without a limit %.6f" % (c, w, v, x))
            assert x - 1e-9 <= v <= w + 1e-12 and v - x <= .5 * (w - x) + 1e-9; worst = max(worst, v - x)                              # the limit costs little, and less than half as much with 24 slots as with 16
        for x, y, w in ((s, 1 - p, 0), (q, e, 8)):
            for k in (1, 2): z = K.alone(x, y)[k]; o = P.leads([(s, p, q, e)], 34)[0, P.RULES.index((w, 0)), k - 1]; assert abs(o - z).max() < .02 * k, (o, z)
    assert worst < 1e-3; print("known PASS; at most %.1e above the value without a limit on the number of slots" % worst, flush=True)

def rows(group, names, rng, always=False):
    out = []; strong = {x: (7 * i % 11) / 4 for i, x in enumerate(names)}                    # the same better systems for both judges
    for a, b in itertools.combinations(names, 2):
        if strong[a] < strong[b]: a, b = b, a
        g = strong[a] - strong[b]; t = 0 if always else rng.uniform(.1, .5); p = 1 / (1 + math.exp(-g * rng.uniform(.3, .9))); q = rng.uniform(.1, .5); out.append(dict(group=group, a=a, b=b, w=(1 - t) * p, l=(1 - t) * (1 - p), q=q, e=min(.45, 1 / (1 + math.exp(1.5 * g + .3)))))
    return out

def made_up(): u = np.random.default_rng(3); dev, test = [f"d{i}" for i in range(6)], [f"t{i}" for i in range(5)]; return {j: (rows(j, dev, u), rows(j, test, u)) for j in ("x", "y")}
def complete():
    P.L.M_LIST, P.LOOKS, P.COSTS = [5], (4,), P.COSTS[::3]; J = made_up()
    with tempfile.TemporaryDirectory() as d:
        json.dump(dict(dev_rows=[r for j in J.values() for r in j[0]]), open(d + "/config_ties.json", "w")); json.dump(dict(rows=[r for j in J.values() for r in j[1]]), open(d + "/lm_ties_heldout.json", "w")); P.explore(d, d + "/out.json"); every = json.load(open(d + "/out.json")); assert len(every) == 2; out = every["judges asked in both orders"]
    x = out["at the error of 9 at once"]; assert out["pairs"] == 10 and out["settings"] == 2 and x["slots"]["choice"]["mean"] < 9 and out["largest excess of order over choice on the learning pairs"] >= -1e-9
    print("complete PASS", flush=True)

def frozen():
    import hashlib, itertools as it; P.L.M_LIST, P.LOOKS, P.COSTS, old = [5], (4,), P.COSTS[::3], P.here; J = made_up(); u = np.random.default_rng(8); names = ["t%d" % i for i in range(5)]; later = rows("later", names, u); sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    def counts(S): n = 100; return dict(items=n, systems=S, pairs=[[i, j, int(round(n * (.2 + .06 * (j - i)))), int(round(n * .15)), 2 * int(round(n * (.45 + .07 * (j - i)))) + int(round(n * .1)), 2 * n, int(round(n * .1))] for i, j in it.combinations(range(len(S)), 2)])
    data = {"config_ties.json": dict(dev_rows=[r for j in J.values() for r in j[0]]), "human_counts_ties.json": dict(ende=counts(list("abcd")), zhen=counts(list("efgh"))), "confirm.json": dict(rows=[r for j in J.values() for r in j[1]]), "ratings_final.json": dict(rows=later)}
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(d + "/p"); os.makedirs(d + "/in"); open(d + "/p/text", "w").write("frozen")
        for f, x in data.items(): json.dump(x, open(d + "/in/" + f, "w"))
        json.dump(dict(sha256={"p/text": sha(d + "/p/text")}, inputs={f: sha(d + "/in/" + f) for f in data}), open(d + "/p/FREEZE.json", "w")); P.here = d + "/p"
        try:
            P.final(d + "/in", d + "/out.json"); out = json.load(open(d + "/out.json")); again = 0
            for change in (None, "/p/text", "/in/confirm.json"):
                if change: open(d + change, "a").write(" ")
                try: P.final(d + "/in", d + ("/out.json" if change is None else "/new.json"))
                except AssertionError: again += 1
                if change: s = open(d + change).read()[:-1]; open(d + change, "w").write(s)
            assert again == 3 and not os.path.exists(d + "/new.json")
        finally: P.here = old
    assert set(out) == {P.NEW, P.LATER, P.NEW + P.LIMIT, P.LATER + P.LIMIT, P.ONCE, "decisions"} and len(out["decisions"]) == 5 and out[P.NEW]["pairs"] == 10 and out[P.LATER]["settings"] == 1
    good = lambda: {k: {"at the error of 9 at once": dict(saves_per_cent={"order": dict(ci=[26., 40.]), "simple": dict(ci=[25.1, 30.]), "order/4": dict(ci=[20.5, 30.])}, saved_by_choosing=dict(ci=[-.2, .2]))} for k in (P.NEW, P.LATER, P.NEW + P.LIMIT, P.LATER + P.LIMIT)}; assert all(v["holds"] for v in P.decisions(good()).values())
    for i, (k, change) in enumerate([(P.LATER, lambda x: x["saves_per_cent"]["order"].update(ci=[24., 40.])), (P.NEW, lambda x: x["saved_by_choosing"].update(ci=[-.1, .26])), (P.NEW, lambda x: x["saves_per_cent"]["simple"].update(ci=[25., 40.])), (P.LATER, lambda x: x["saves_per_cent"]["order/4"].update(ci=[19., 40.])), (P.LATER + P.LIMIT, lambda x: x["saved_by_choosing"].update(ci=[-.3, .1]))]): x = good(); change(x[k]["at the error of 9 at once"]); assert [v["holds"] for v in P.decisions(x).values()] == [j != i for j in range(5)]
    print("frozen PASS", flush=True)

def same():
    a, b = made_up()["x"]
    with ProcessPoolExecutor(3) as pool: r, twice, split = pool.map(P.setting, [("x", 5, z, (3,), P.COSTS[::3]) for z in ([(a, b)], [(a + a, b)], [(a, b[:4]), (a, b[4:])])])
    for k in (*P.CLASSES, "at_once", "simple/3", "order/3"): close(r[k], twice[k], 1e-7); close(r[k], split[k], 1e-9)
    print("same PASS", flush=True)

if __name__ == "__main__":
    for f in (sys.argv[1:] or ["units", "designs", "known", "complete", "frozen", "same"]): globals()[f]()
    print("PASS")
