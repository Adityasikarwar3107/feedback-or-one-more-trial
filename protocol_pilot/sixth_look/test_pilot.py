"""Tests of pilot.py on made-up data.   usage: python test_pilot.py [FOLDER for the made-up files]"""
import collections, functools, gzip, hashlib, itertools, json, os, random, statistics, subprocess, sys, tempfile
import numpy as np
import pilot as P
S, A, C, L, M = P.S, P.A, P.C, P.L, P.M

def files(folder, seed, models=7, items=80, judged=40, task="gsm8k"):
    """made-up output of lm_verdicts (gen, judge) and lm_swap (swap)"""
    rng = random.Random(seed); os.makedirs(folder, exist_ok=True); W = lambda f, x: json.dump(x, gzip.open(os.path.join(folder, f), "wt")); skill = {f"m{i}": .3 + .08 * i for i in range(models)}; ok = {k: [int(rng.random() < v) for _ in range(items)] for k, v in skill.items()}; Q = sorted(rng.sample(range(items), judged))
    for k in skill: W(f"gen_{task}_{k}.json.gz", dict(model="org/" + k, rows=[dict(ok=x) for x in ok[k]]))
    for g, noise in (("ja", .2), ("jb", .4)):
        X, one, two = [], [], []
        for a, b in itertools.combinations(sorted(skill), 2):
            for i in Q:
                sw = rng.random() < .5; X.append((a, b, i, int(sw)))
                for out, s in ((one, sw), (two, not sw)): d = ok[a][i] - ok[b][i] or rng.choice((-1, 1)); d = d if rng.random() > noise else -d; out.append((-.1, -3.) if (d > 0) != s else (-3., -.1))
        W(f"judge_{task}_{g}.json.gz", dict(judge="org/" + g, complete=True, pairs=X, logp_AB=one)); W(f"swap_{task}_{g}.json.gz", dict(judge="org/" + g, complete=True, pairs=[(a, b, i, 1 - s) for a, b, i, s in X], logp_AB=two))
    return ok, Q

def ratings(folder):
    """made-up public files and their counts, from the tests of protocol_human"""
    h = next(d for d in (os.path.join(P.here, "..", "protocol_human"), P.here) if os.path.exists(os.path.join(d, "human_ties.py"))); go = lambda *a: subprocess.run([sys.executable, "-B", os.path.join(h, a[0]), *a[1:]], check=True, stdout=subprocess.DEVNULL); os.makedirs(folder); go("test_human_verdicts.py", folder); go("human_ties.py", "collect", folder + "/ties.json", folder, hashlib.sha256(open(folder + "/counts.json", "rb").read()).hexdigest()); return folder + "/ties.json"

# ---------------------------------------------------------------- a second calculation that does not use the engines
def rows(score, votes, who, items, add):
    """pilot rows, counted item by item"""
    win, total = votes; out = []
    for a, b in itertools.combinations(who, 2):
        c = collections.Counter(int(score[a, i] - score[b, i] > 1e-9) - int(score[a, i] - score[b, i] < -1e-9) for i in items); t = np.sign(c[1] - c[-1])
        if t: x, y = (a, b) if t > 0 else (b, a); v = [sum(int(z[i]) for i in items) for z in (win[x, y], win[y, x], total[a, b])]; w, l, up, dn = ((z * len(items) + add) / (len(items) + 3 * add) for z in (v[0] / v[2], v[1] / v[2], c[t] / len(items), c[-t] / len(items))); out.append((w, l, up + dn, dn / (up + dn)))
    return out

def error(law, votes, tests):
    """error of the count of all reports from the distributions of the net votes and the net tests"""
    s, p, q, e = law; f = np.ones(1)
    for up, dn, k in ((s * p, s * (1 - p), votes), (q * (1 - e), q * e, tests)):
        for _ in range(k): f = np.convolve(f, [dn, 1 - up - dn, up])
    return f[:votes + tests].sum() + f[votes + tests] / 2

def split(loss, c):
    """the most even split among the numbers of tests whose mean error is at most c standard errors above the smallest one; loss[i][t]: error of pair i with t tests"""
    n = len(loss[0]) - 1; mean = [statistics.fmean(x[t] for x in loss) for t in range(n + 1)]; b = min(range(n + 1), key=lambda t: mean[t]); d = [[x[t] - x[b] for x in loss] for t in range(n + 1)]
    return min((t for t in range(n + 1) if statistics.fmean(d[t]) <= (c * statistics.stdev(d[t]) / len(loss) ** .5 if len(loss) > 1 else 0) + 1e-12), key=lambda t: (abs(2 * t - n), -t))

def second(Z, Y, n, counting):
    """errors on the laws Y of the best adaptive design for the laws Z, by recursion over the six counts"""
    chance = lambda z: [(s * p, s * (1 - p), 1 - s, q * (1 - e), q * e, 1 - q) for s, p, q, e in z]; Z, Y = chance(Z), chance(Y); more = lambda c, j: c[:j] + (c[j] + 1,) + c[j + 1:]
    def like(c, z): x = 1.; [x := x * z[j] ** c[j] for j in range(6)]; return x
    @functools.lru_cache(None)
    def best(c):
        """(mean probability of all histories from here with a wrong decision, use a test, error of the decision)"""
        if sum(c) == n:
            up = sum(like(c, z) for z in Z); dn = sum(like((c[1], c[0], c[2], c[4], c[3], c[5]), z) for z in Z); x = c[0] - c[1] + c[3] - c[4] if counting else 0 if abs(up - dn) <= 1e-9 * max(up, dn) else up - dn; f = 0. if x > 0 else 1. if x < 0 else .5; return up * f + dn * (1 - f), None, f
        v, t = (sum(best(more(c, j))[0] for j in k) for k in ((0, 1, 2), (3, 4, 5))); return min(v, t), t < v - 1e-14, None
    out = []
    for y in Y:
        @functools.lru_cache(None)
        def go(c): return best(c)[2] if sum(c) == n else sum(y[j] * go(more(c, j)) for j in ((3, 4, 5) if best(c)[1] else (0, 1, 2)))
        out.append(go((0,) * 6))
    return np.array(out)

def main(folder=None):
    L.M_LIST = [1, 3]; P.DRAWS = 12; P.MODELS, P.ITEMS, P.SIZES = (2, 3, 5), (10, 40), (4, 8); P.BROAD = [((3, 10), (2, 40)), ((5, 10), (3, 40))]; rng = random.Random(4)
    with tempfile.TemporaryDirectory(dir=folder) as T:
        ok, Q = files(T + "/dev", 3); names, G, V = P.recorded(T + "/dev", T + "/dev"); assert names == sorted(ok) and all((G[i] == np.array([ok[m][q] for q in Q])).all() for i, m in enumerate(names)); dev = M.load(T + "/dev", T + "/dev", "gsm8k")
        for r in dev: (w, t), a, b = V[r["group"]], names.index(r["a"]), names.index(r["b"]); assert abs(w[a, b].mean() - r["w"]) < 1e-12 and abs(w[b, a].mean() - r["l"]) < 1e-12 and (t == 1).all()
        print("item-level data agree with the loader"); ties = ratings(T + "/human"); people = P.human(ties, T + "/human"); assert [len(people[k]) for k in ("translations", "summaries")] == [2, 4]
        for score, votes in [(G, V["ja"]), (people["translations"][0][1], people["translations"][0][2]["raters"]), (people["summaries"][3][1], people["summaries"][3][2]["raters"])]:
            for M_, k in ((3, 10), (5, 15)):                                                          # pilot rows against counting item by item
                X, X2 = (P.sets(len(score), score.shape[1], M_, k, 6) for _ in range(2)); assert all((x == y).all() for a, b in zip(X, X2) for x, y in zip(a, b))
                for who, items in X:
                    assert len(set(who)) == M_ and len(set(items)) == k
                    for add in (0., .5): got = [(r["w"], r["l"], r["q"], r["e"]) for r in P.pilot_rows(score, votes, who, items, add)]; want = rows(score, votes, who, items, add); assert len(got) == len(want) and (not got or np.allclose(got, want, atol=1e-12))
        try: json.dump({**json.load(open(ties)), "ende": 0}, open(T + "/other.json", "w")); P.human(T + "/other.json", T + "/human"); raise SystemExit("other ratings were not refused")
        except AssertionError as z: print("pilot rows agree with counting |", z)
        law = lambda: (rng.uniform(.4, 1), rng.uniform(.45, .95), rng.uniform(.1, .9), rng.uniform(.02, .45)); close = lambda a, b, tol=1e-12: np.allclose(a, b, rtol=0, atol=tol)
        for n in (2, 4, 5, 8):
            Z, Y = [law() for _ in range(5)], [law() for _ in range(9)]; W, B = P.weights(n, Y), P.both(n, Z); assert all(np.allclose(P.weights(n, Z, g), S.weight(S.states(n)[0], Z, g), rtol=1e-12, atol=0) for g in (1, -1)) and close(W @ P.adaptive(B, n), S.evaluate(S.learn(Z, n), Y)[:, 0]) and close(W @ P.adaptive(B, n), second(Z, Y, n, False)) and close(W @ P.adaptive(B, n, True), second(Z, Y, n, True)); f = P.fixed(B, n); x = C.learn_fixed(Z, n); assert f[2] == x["best"] and close(W @ f[0], C.fixed_error(x, x["best"], Y)) and close(W @ f[1], C.fixed_error(x, x["single"], Y))
            U = B[0]; a, b = (U @ P.adaptive(B, n, c) for c in (False, True)); j = (U @ P.count(n)).mean(0).min(); assert a.mean() <= b.mean() + 1e-13 and b.mean() <= j + 1e-13 and a.mean() <= (U @ f[0]).mean() + 1e-13          # on the learning pairs the adaptive designs are at least as good
        y = [law() for _ in range(6)]
        for n in (3, 4, 9): assert close(P.weights(n, y) @ P.count(n), [[error(z, n - j, j) for j in range(n + 1)] for z in y])
        for n in (3, 4): assert close((P.weights(n, y) @ P.count(n))[0], [sum(np.prod([[z[0] * z[1], z[0] * (1 - z[1]), 1 - z[0], z[2] * (1 - z[3]), z[2] * z[3], 1 - z[2]][o + 3 * (i < j)] for i, o in enumerate(h)]) * (.5 if h.count(0) == h.count(1) else h.count(0) < h.count(1)) for h in itertools.product(range(3), repeat=n)) for z in y[:1] for j in range(n + 1)])
        assert (P.even(8), P.even(9), P.even(4), P.even(5)) == (4, 5, 2, 3) and P.tests(np.array([[3., 1, 1, 1, 2]]), 4) == 2 and P.tests(np.array([[1., 1, 1, 1]]), 3) == 2 and P.tests(np.array([[5., 1, 2, 1, 5]]), 4) == 3 and P.tests(np.array([[4., 2, 3, 2, 1]]), 4) == 4 and P.tests(np.array([[4., 2, 3, 2, 1]]), 4, 2.) == 4
        x = np.array([[1., 2, 3, 4, 0], [0, 1, 2, 4, 1], [5, 4, 3, 5, 5]]); assert [P.tests(x, 4, c) for c in (0., .3, 2.)] == [split(x.tolist(), c) for c in (0., .3, 2.)] == [4, 4, 2]; x = np.array([[1., 2, 9, 9, 3], [1, .5, 9, 9, 3], [1, 1.5, 4, 9, 3]]); assert [P.tests(x, 4, c) for c in (0., 2., 5.)] == [split(x.tolist(), c) for c in (0., 2., 5.)] == [0, 1, 2]
        bad = [(.9, .2, .1, .1)] * 3; f = P.fixed(P.both(5, bad), 5); assert P.turned(f[0], 5, f[2]) == (f[2] < 5) and f[2] < 5; print("errors agree with the engines, with a second calculation and with all histories")
        test = [dict(r, task=t) for t, seed in (("svamp", 5), ("mmlu", 6)) if files(T + "/new", seed, task=t) for r in M.load(T + "/new", T + "/new", t)]; json.dump(dict(rows=test), open(T + "/test.json", "w")); L.M_LIST = [3]            # errors of the designs of every pilot
        for same, data in ((True, (*P.recorded(T + "/new", T + "/new", "mmlu"), [r for r in test if r["task"] == "mmlu" and r["group"] == "ja"], "ja")), (False, (names, G, V, [r for r in test if r["task"] == "svamp" and r["group"] == "ja"], "ja")), (True, (*people["summaries"][1][:4], "raters"))):
            who_, score, votes, R, j = data; sizes = [(2, 10), (3, 10), (4, 20)][:2 if len(who_) < 7 else 3]; got = P.job((who_, score, votes[j], R, 3, sizes, 5, same)); every = [A.law(r, 3) for r in R]; base = np.array([100 * error(y, 4, 5) for y in every]); assert close(base, got["even"], 1e-9) and close([100 * error(y, 9, 0) for y in every], got["votes_only"], 1e-9) and close([100 * error(y, 0, 9) for y in every], got["tests_only"], 1e-9) and abs(C.learned((j, 3, 9, [(R, R)]))["error"]["fixed"] - got["best"].mean()) < 1e-9
            for M_, k in sizes:
                g, excess, total, seen = got[M_, k], [], np.zeros((len(R), 5)), np.zeros(len(R), int)
                for who, items in P.sets(len(who_), score.shape[1], M_, k, 5):
                    free = [i for i, r in enumerate(R) if not same or not {who_.index(r["a"]), who_.index(r["b"])} & set(who.tolist())]; z = [A.law(dict(w=x[0], l=x[1], q=x[2], e=x[3]), 3) for x in rows(score, votes[j], who, items, .5)]
                    if not free or not z: continue
                    Y = [every[i] for i in free]; loss = [[error(x, 9 - t, t) for t in range(10)] for x in z]; X = C.learn_fixed(z, 9)
                    D = 100 * np.stack([[error(y, 9 - t, t) for y in Y] for t in (split(loss, 0), split(loss, P.CARE))] + [C.fixed_error(X, X["best"], Y), second(z, Y, 8, True), second(z, Y, 8, False)], 1); excess.append((D - base[free][:, None]).mean(0)); total[free] += D; seen[free] += 1
                assert len(excess) == len(g["excess"]) == 5 - g["no_plan"] and close(excess, g["excess"], 1e-8) and (seen == g["seen"]).all() and close(total, g["sum"], 1e-7)
        L.M_LIST = [1, 3]; P.DRAWS = 40; print("designs learned from pilots agree with a second calculation, pilot systems are not tested"); more = {"translations": people["translations"], "summaries": people["summaries"]}
        z = P.pilots("human raters, translations", more["translations"], ["raters"]); assert set(z["sizes"]) == {"2 10", "2 40"} and set(z["all_items"]) == {"2"}; x = P.pilots("human raters, summaries", more["summaries"], ["raters"]); assert set(x["sizes"]) == {"2 10"} and x["pairs"] == sum(len(y[3]) for y in more["summaries"])
        keep = P.here; P.here = T; json.dump(dict(sha256={}), open(T + "/FREEZE.json", "w")); P.final(T, T, T + "/new", T + "/test.json", T + "/out.json")
        r = json.load(open(T + "/out.json")); assert set(r["pilots"]) == {"judges, same benchmark", "judges, GSM8K"} and set(r["pilots"]["judges, GSM8K"]["sizes"]) == {f"{a} {b}" for a in (2, 3, 5) for b in (10, 40)} and set(r["pilots"]["judges, same benchmark"]["sizes"]) == {f"{a} {b}" for a in (2, 3) for b in (10, 40)} and set(r["reference"]) == {"judges asked in both orders", "judges asked once", "svamp", "mmlu"} and r["decisions"]["S1"] is r["decisions"]["S2"] is r["decisions"]["S3"] is False and set(r["decisions"]) == {"S1", "S2", "S3", "S4"}
        a = r["pilots"]["judges, GSM8K"]; assert set(a["broad_minus_deep"]) == {"3 10 - 2 40", "5 10 - 3 40"} and all(abs(a["broad_minus_deep"]["3 10 - 2 40"][c]["mean"] - a["sizes"]["3 10"]["error"][c] + a["sizes"]["2 40"]["error"][c]) < 1e-9 and abs(a["all_items"]["3"]["error"][c] - np.mean([a["sizes"][f"3 {k}"]["error"][c] for k in (10, 40)])) < 1e-9 for c in P.PILOT)
        assert abs(a["at_known_laws"]["even"] - r["reference"]["judges asked in both orders"]["8"]["error"]["even_plus_1"]) < 1e-9
        for name, change in (("judges asked in both orders", lambda z: z), ("judges asked once", A.broken)):       # the same designs as in the confirmatory analysis
            for n in (4, 8):
                g = r["reference"][name][str(n)]; x = [C.learned((j, m, n, [([change(z) for z in dev if z["group"] == j], [change(z) for z in test if z["group"] == j])])) for j in V for m in L.M_LIST]
                for a, b in (("adaptive", "adaptive"), ("table", "fixed"), ("table_plus_1", "fixed_plus_1"), ("one_instrument", "single")): assert abs(np.mean([y["error"][b] for y in x]) - g["error"][a]) < 1e-9, (name, n, a)
                assert g["error"]["best"] <= min(g["error"][c] for c in ("even", "count", "careful", "table", "one_instrument")) + 1e-9 and g["error"]["best_adaptive"] <= min(g["error"][c] for c in ("best", "adaptive", "adaptive_count")) + 1e-9; Y = [[A.law(change(z), m) for z in test if z["group"] == j] for j in V for m in L.M_LIST]
                assert abs(g["error"]["best_adaptive"] - 100 * np.mean([S.learn(y, n)["adaptive"]["error"] for y in Y])) < 1e-9 and all(abs(g["error"]["best" + e] - 100 * np.mean([C.learn_fixed(y, k)["errors"].min() for y in Y])) < 1e-9 for k, e in ((n, ""), (n + 1, "_plus_1"))); q = [([A.law(change(z), m) for z in dev if z["group"] == j], [A.law(change(z), m) for z in test if z["group"] == j]) for j in V for m in L.M_LIST] if n == 4 else []; assert not q or abs(g["error"]["adaptive_count"] - 100 * np.mean([second(*z, 4, True).mean() for z in q])) < 1e-9
        a, b = (r["reference"][t]["8"] for t in ("svamp", "mmlu")); c = r["reference"]["judges asked in both orders"]["8"]; assert all(abs((a["error"][k] * a["pairs"] + b["error"][k] * b["pairs"]) / c["pairs"] - c["error"][k]) < 1e-9 for k in P.COLUMNS if not k.startswith("best"))
        try: P.final(T, T, T + "/new", T + "/test.json", T + "/out.json"); raise SystemExit("a second run was not refused")
        except AssertionError as z: print("second run refused:", z)
        P.here = keep
    low, high = dict(ci=[-2, -1]), dict(ci=[1, 2]); p = lambda: dict(pilots={"judges, same benchmark": dict(all_items={str(k): dict(difference={"count - adaptive_count": low, "count - adaptive": low, "table - count": high}) for k in (3, 4, 6)}, broad_minus_deep={"6 20 - 3 100": dict(table=low, adaptive=low)})},
        reference={"judges asked in both orders": {"8": dict(difference={"best_adaptive - best_plus_1": high, "best - best_adaptive": dict(ci=[0, .4])})}}); assert P.decisions(p()) == dict(S1=True, S2=True, S3=True, S4=True); q = lambda x: x["pilots"]["judges, same benchmark"]; r = lambda x: x["reference"]["judges asked in both orders"]["8"]["difference"]          # the decisions
    for key, change in (("S1", lambda x: q(x)["all_items"]["6"]["difference"].update({"count - adaptive_count": dict(ci=[-1, 0])})), ("S1", lambda x: q(x)["all_items"]["3"]["difference"].update({"count - adaptive": high})), ("S2", lambda x: q(x)["all_items"]["4"]["difference"].update({"table - count": dict(ci=[-.1, 3])})), ("S3", lambda x: q(x)["broad_minus_deep"]["6 20 - 3 100"].update(adaptive=dict(ci=[-3, .1]))),
                        ("S4", lambda x: r(x).update({"best - best_adaptive": dict(ci=[0, .5])})), ("S4", lambda x: r(x).update({"best_adaptive - best_plus_1": dict(ci=[-.1, 1])}))): x = p(); change(x); assert P.decisions(x) == {k: k != key for k in ("S1", "S2", "S3", "S4")}
if __name__ == "__main__": main(*sys.argv[1:]); print("PASS")
