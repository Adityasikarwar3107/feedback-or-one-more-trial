"""Tests of small_pilots.py on made-up data.   usage: python test_small_pilots.py [job | study | complete | frozen]     (independent parts, about half a minute each)
job        errors, slots and learned rules of every pilot against a second calculation with dictionaries of leads and plain loops
study      averages over settings and pilots, slots at equal error and per cent saved against the same second calculation
complete   an exploration on made-up files of all three kinds
frozen     the predictions on made-up results, and the whole frozen analysis on made-up files, which has to refuse changed files, other ratings and a second run"""
import collections, hashlib, itertools, json, os, sys, tempfile
import numpy as np
import small_pilots as B
P, Q, A, L = B.P, B.Q, B.A, B.L
COSTS = P.COSTS[::4]

# ---------------------------------------------------------------- second calculation
def rule(law, kinds, k, look):
    """error and mean number of slots of one rule: distribution of the lead, slot by slot"""
    s, p, q, e = law; H, err, use = {0: 1.}, 0., 0.
    for n, w in enumerate(kinds, 1):
        up, dn = (q * (1 - e), q * e) if w else (s * p, s * (1 - p)); use += sum(H.values()); G = collections.defaultdict(float)
        for x, v in H.items(): G[x + 1] += v * up; G[x - 1] += v * dn; G[x] += v * (1 - up - dn)
        if n % look == 0: err += sum(v for x, v in G.items() if x <= -k); G = {x: v for x, v in G.items() if abs(x) < k}
        H = G
    return err + sum(v * (1. if x < 0 else .5 if x == 0 else 0.) for x, v in H.items()), use

def once(law, t):
    """error of nine slots at once with t tests if every report counts once"""
    s, p, q, e = law; H = {0: 1.}
    for w in [0] * (9 - t) + [1] * t:
        up, dn = (q * (1 - e), q * e) if w else (s * p, s * (1 - p)); G = collections.defaultdict(float)
        for x, v in H.items(): G[x + 1] += v * up; G[x - 1] += v * dn; G[x] += v * (1 - up - dn)
        H = G
    return sum(v * (1. if x < 0 else .5 if x == 0 else 0.) for x, v in H.items())

def second(names, score, votes, test, m, size, draws, same):
    """for every test pair the list of (error of nine at once, {look: [(error, slots) for every cost]}) over the pilots without its systems"""
    out = [[] for _ in test]; laws = [A.law(r, m) for r in test]; R = [(j, x, k) for j, x in P.RULES for k in range(1, P.LEADS + 1)]; tab = {(y, b): [rule(y, P.even(j, x), k, b) for j, x, k in R] for y in laws for b in B.LOOKS}; ones = {y: [once(y, t) for t in range(10)] for y in laws}
    for who, items in Q.sets(len(score), score.shape[1], *size, draws):
        Z = [A.law(r, m) for r in Q.pilot_rows(score, votes, who, items)]
        if not Z: continue
        E = np.mean([[once(z, t) for t in range(10)] for z in Z], 0); t = min((t for t in range(10) if E[t] <= E.min() + 1e-12), key=lambda t: (abs(2 * t - 9), -t)); V = {b: np.mean([[rule(z, P.even(j, x), k, b) for j, x, k in R] for z in Z], 0) for b in B.LOOKS}; pick = {b: [int(np.argmin(np.round(V[b][:, 0] + c * V[b][:, 1], 12))) for c in COSTS] for b in B.LOOKS}
        for i, (r, y) in enumerate(zip(test, laws)):
            if not same or not {names.index(r["a"]), names.index(r["b"])} & set(who.tolist()): out[i].append((ones[y][t], {b: [tab[y, b][u] for u in pick[b]] for b in B.LOOKS}))
    return out

def made_up(seed, n=8, items=40):
    """systems with different scores and two judges"""
    u = np.random.default_rng(seed); names = ["s%d_%d" % (seed, i) for i in range(n)]; score = (u.random((n, items)) < np.linspace(.35, .8, n)[:, None]).astype(float); V = {}
    for g, noise in (("ja", .25), ("jb", .4)):
        win, total = np.zeros((n, n, items)), np.ones((n, n, items))
        for a, b in itertools.combinations(range(n), 2): d = score[a] - score[b] + u.normal(0, 1.2, items) * noise * 2; win[a, b], win[b, a] = d > .3, d < -.3
        V[g] = (win, total)
    rows = []
    for g, (win, _) in V.items():
        for a, b in itertools.combinations(range(n), 2):
            w, l = (score[a] > score[b]).mean(), (score[a] < score[b]).mean(); x, y = (a, b) if w > l else (b, a)
            if abs(w - l) >= .02: rows.append(dict(group=g, a=names[x], b=names[y], w=win[x, y].mean(), l=win[y, x].mean(), q=w + l, e=min(w, l) / (w + l)))
    return names, score, V, rows

def job():
    names, score, V, rows = made_up(1); test = [r for r in rows if r["group"] == "ja"][::4]
    for same in (True, False):
        other = names if same else ["x%d" % i for i in range(8)]; got = B.job((other, score, V["ja"], test, 5, [(3, 10), (4, 20)], 6, same, COSTS))
        for size in ((3, 10), (4, 20)):
            want = second(other, score, V["ja"], test, 5, size, 6, same); g = got[size]; assert g["seen"].tolist() == [len(x) for x in want]
            for i, x in enumerate(want): np.testing.assert_allclose(g["sum"][i], np.sum([[a] + [v for b in B.LOOKS for k in (0, 1) for v in [z[k] for z in d[b]]] for a, d in x], 0) if x else 0, rtol=0, atol=1e-9)
            assert all(sum(u.values()) == 6 - g["no_plan"] for u in g["use"])
    print("job PASS", flush=True)

def study():
    B.L.M_LIST = [3]; B.SIZES = ((2, 10), (2, 20)); draws = 14; src = [(*made_up(k, 6), True) for k in (2, 3)]; out = B.study("made-up data", src, ["ja", "jb"], draws=draws, costs=COSTS); per = {}          # so many pilots that every pair of systems is outside at least one of them
    for size in B.SIZES:
        T = []
        for j in ("ja", "jb"):
            X = [x for n, s, V, R, _ in src for x in second(n, s, V[j], [r for r in R if r["group"] == j], 3, size, draws, True)]; e = np.mean([np.mean([a for a, _ in x]) for x in X]); row = [100 * e]
            for b in B.LOOKS:
                path = [(.5, 0.)] + [tuple(np.mean([np.mean([d[b][c] for _, d in x], 0) for x in X], 0)) for c in range(len(COSTS))]; i = next(i for i in range(1, len(path)) if path[i][0] <= e); (a, s), (a2, s2) = path[i - 1], path[i]; row.append(s + (a - e) / (a - a2) * (s2 - s))
            T.append(row)
        per[size] = np.mean(T, 0); d = out["sizes"]["%d %d" % size]; np.testing.assert_allclose([d["error"]["mean"], d["slots"]["simple"]["mean"], d["slots"]["simple/4"]["mean"]], per[size], rtol=0, atol=1e-8); assert abs(d["saves_per_cent"]["simple"]["mean"] - 100 * (1 - per[size][1] / 9)) < 1e-8
    d = out["all_items"]["2"]; np.testing.assert_allclose([d["error"]["mean"], d["slots"]["simple"]["mean"], d["slots"]["simple/4"]["mean"]], np.mean(list(per.values()), 0), rtol=0, atol=1e-8); print("study PASS", flush=True)

def complete():
    import test_pilot as TP; M = Q.M; L.M_LIST = [3]; B.SIZES = ((2, 10),)
    with tempfile.TemporaryDirectory() as T:
        rows = []
        for t, seed in (("arc", 5), ("csqa", 6)): TP.files(T + "/heldout", seed, task=t); rows += [dict(r, task=t) for r in M.load(T + "/heldout", T + "/heldout", t)]
        json.dump(dict(rows=rows), open(T + "/rows.json", "w")); ties = TP.ratings(T + "/human"); B.explore(T, T, T + "/rows.json", ties, T + "/out.json", T + "/human"); out = json.load(open(T + "/out.json")); assert set(out) == {"judges asked in both orders", "translations", "summaries"} and all(x["all_items"]["2"]["slots"]["simple"]["mean"] > 0 for x in out.values())
    print("complete PASS", flush=True)

def frozen():
    import test_pilot as TP, test_ratings as TR, ratings as R; d = lambda a, b: dict(saves_per_cent={"simple": dict(ci=[a, 60.]), "simple/4": dict(ci=[b, 50.])}); one = lambda a=26., b=21., a4=27., b4=22., s=25.5: dict(all_items={"3": d(a, b), "4": d(a4, b4)}, sizes={"3 10": d(s, 0.)}); holds = lambda x, y: [v["holds"] for v in B.decisions({B.NEW: x, B.LATER: y}).values()]
    assert holds(one(), one()) == [True] * 3 and holds(one(a=25.), one()) == [False, True, True] == holds(one(), one(a4=24.)) and holds(one(), one(b=20.)) == [True, False, True] == holds(one(b4=1.), one()) and holds(one(s=25.), one()) == [True, True, False] == holds(one(), one(s=3.))
    L.M_LIST = [3]; B.SIZES = ((3, 10), (4, 10)); M = Q.M
    with tempfile.TemporaryDirectory() as T:
        rows = []; sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
        for t, seed in (("mmlu", 5), ("svamp", 6)): TP.files(T + "/new", seed, models=9, task=t); rows += [dict(r, task=t) for r in M.load(T + "/new", T + "/new", t)]
        json.dump(dict(rows=rows), open(T + "/confirm.json", "w")); os.makedirs(T + "/web"); TR.files(T + "/web"); q = {y: R.quick(y, T + "/web") for y in R.QUICK}; counts = {k: R.tally(*R.read(k, q, T + "/web")[:3]) for k in R.EXPERT}; json.dump(dict(counts=counts), open(T + "/ratings_final.json", "w")); json.dump(dict(counts=dict(counts, x=1)), open(T + "/other.json", "w"))
        for x in ("a", "b"): os.makedirs(T + "/" + x)
        open(T + "/b/p.py", "w").write("1"); fr = dict(sha256={"b/p.py": sha(T + "/b/p.py")}, inputs={f: sha(T + "/" + f) for f in ("confirm.json", "ratings_final.json", "other.json")}); json.dump(fr, open(T + "/a/FREEZE_PILOTS.json", "w")); B.here = T + "/a"; go = lambda g="ratings_final.json", o="out.json": B.final(T + "/new", T + "/confirm.json", T + "/" + g, T + "/" + o, T + "/web")
        def refused(f, why):
            try: f()
            except AssertionError as z: assert why in str(z), z; return
            raise SystemExit("not refused: " + why)
        refused(lambda: go("other.json", "x.json"), "not the recorded ratings"); open(T + "/b/p.py", "w").write("2"); refused(go, "differs from the frozen file"); open(T + "/b/p.py", "w").write("1"); go(); refused(go, "already been run"); out = json.load(open(T + "/out.json")); assert set(out) == {B.NEW, B.LATER, "decisions"} and out[B.NEW]["pairs"] == len({(r["task"], r["a"], r["b"]) for r in rows}) and all(set(out[k]["all_items"]) == {"3", "4"} for k in (B.NEW, B.LATER))
        open(T + "/confirm.json", "a").write(" "); refused(lambda: go(o="y.json"), "differs from the frozen input")
    print("frozen PASS", flush=True)

if __name__ == "__main__":
    for f in (sys.argv[1:] or ["job", "study", "complete", "frozen"]): globals()[f]()
    print("PASS")
