"""Tests of pilot.py on made-up data.   usage: python test_pilot.py [FOLDER for the made-up files]"""
import collections, gzip, hashlib, itertools, json, os, random, subprocess, sys, tempfile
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

def rows(score, votes, who, items, halves, add):
    """pilot rows, counted item by item"""
    win, total = votes; out = []
    for a, b in itertools.combinations(who, 2):
        d = [int(score[a, i] - score[b, i] > 1e-9) - int(score[a, i] - score[b, i] < -1e-9) for i in items]; c = collections.Counter(); parts = [(range(len(items)),) * 2] if halves is None else [z for h in halves for z in ([[j for j, x in enumerate(h) if x], [j for j, x in enumerate(h) if not x]], [[j for j, x in enumerate(h) if not x], [j for j, x in enumerate(h) if x]])]
        for judge, counted in parts:
            t = sum(d[j] for j in judge); x, y = (a, b) if t > 0 else (b, a)
            for j in counted if t else (): c["w"] += int(win[x, y, items[j]]); c["l"] += int(win[y, x, items[j]]); c["v"] += int(total[a, b, items[j]]); c["n"] += 1; c["up"] += d[j] * t > 0; c["dn"] += d[j] * t < 0
        if not c["n"]: continue
        w, l, up, dn = ((x * len(items) + add) / (len(items) + 3 * add) for x in (c["w"] / c["v"], c["l"] / c["v"], c["up"] / c["n"], c["dn"] / c["n"]))
        out.append((w, l, up + dn, dn / (up + dn) if up + dn else .5))
    return out

def error(law, votes, tests, c):
    """error of the weighted count from the distributions of the net votes and the net tests"""
    s, p, q, e = law; f = np.ones(1); g = np.ones(1)
    for _ in range(votes): f = np.convolve(f, [s * (1 - p), 1 - s, s * p])
    for _ in range(tests): g = np.convolve(g, [q * e, 1 - q, q * (1 - e)])
    return sum(x * y * (.5 if (z := i - votes + c * (j - tests)) == 0 else z < 0) for i, x in enumerate(f) for j, y in enumerate(g))

def main(folder=None):
    L.M_LIST = [1, 3]; P.DRAWS = 12; P.MODELS, P.ITEMS, P.SIZES = (2, 3, 5), (10, 40), (4, 8); P.BROAD = [((3, 10), (2, 40)), ((5, 10), (3, 40))]; rng = random.Random(4)
    with tempfile.TemporaryDirectory(dir=folder) as T:
        ok, Q = files(T + "/dev", 3); names, G, V = P.recorded(T + "/dev", T + "/dev"); assert names == sorted(ok) and all((G[i] == np.array([ok[m][q] for q in Q])).all() for i, m in enumerate(names)); dev = M.load(T + "/dev", T + "/dev", "gsm8k")
        for r in dev: (w, t), a, b = V[r["group"]], names.index(r["a"]), names.index(r["b"]); assert abs(w[a, b].mean() - r["w"]) < 1e-12 and abs(w[b, a].mean() - r["l"]) < 1e-12 and (t == 1).all()
        print("item-level data agree with the loader"); ties = ratings(T + "/human"); people = P.human(ties, T + "/human"); assert [len(people[k]) for k in ("translations", "summaries")] == [2, 4]
        for score, votes in [(G, V["ja"]), (people["translations"][0][1], people["translations"][0][2]["raters"]), (people["summaries"][3][1], people["summaries"][3][2]["raters"])]:
            for M_, k in ((3, 10), (5, 15)):                                                          # pilot rows against counting item by item
                X, X2 = (P.sets(len(score), score.shape[1], M_, k, 6) for _ in range(2)); assert all((x == y).all() for a, b in zip(X, X2) for x, y in zip(a, b))
                for who, items, halves in X:
                    assert len(set(who)) == M_ and len(set(items)) == k and halves.shape == (P.HALVES, k) and (halves.sum(1) == k // 2).all()
                    for h in (halves, None):
                        for add in (0., .5): got = [(r["w"], r["l"], r["q"], r["e"]) for r in P.pilot_rows(score, votes, who, items, h, add)]; want = rows(score, votes, who, items, h, add); assert len(got) == len(want) and np.allclose(got, want, atol=1e-12)
        try: json.dump({**json.load(open(ties)), "ende": 0}, open(T + "/other.json", "w")); P.human(T + "/other.json", T + "/human"); raise SystemExit("other ratings were not refused")
        except AssertionError as z: print("pilot rows agree with counting |", z)
        law = lambda: (rng.uniform(.4, 1), rng.uniform(.52, .95), rng.uniform(.1, .9), rng.uniform(.02, .45))
        for n in (2, 5, 8): Z, Y = [law() for _ in range(5)], [law() for _ in range(9)]; d = S.learn(Z, n); assert np.allclose(S.weight(S.states(n)[0], Y) @ P.adaptive(d), S.evaluate(d, Y)[:, 0], atol=1e-13); f = P.fixed(Z, n + 1); x = C.learn_fixed(Z, n + 1); assert np.allclose(S.weight(S.states(n + 1)[0], Y) @ f[0], C.fixed_error(x, x["best"], Y), atol=1e-13) and not P.turned(f[0], n + 1, f[2])
        for n in (3, 4, 9):                                                                           # the counting rules against all histories and against distributions
            for c in P.WEIGHTS:
                y = law(); p = [float(x[0]) for x in S.parts([y])]; got = S.weight(S.states(n)[0], [y])[0] @ P.count(n, c)
                for j in range(n + 1):
                    assert abs(got[j] - error(y, n - j, j, c)) < 1e-13
                    if n < 5: assert abs(got[j] - sum(np.prod([p[o + 3 * (i < j)] for i, o in enumerate(z)]) * (.5 if (g := sum(((o == 0) - (o == 1)) * (c if i < j else 1) for i, o in enumerate(z))) == 0 else g < 0) for z in itertools.product(range(3), repeat=n))) < 1e-13
        assert (P.even(8), P.even(9), P.even(4), P.even(5)) == (4, 5, 2, 3) and P.tests(np.array([[3., 1, 1, 1, 2]]), 4) == 2 and P.tests(np.array([[1., 1, 1, 1]]), 3) == 2 and P.tests(np.array([[5., 1, 2, 1, 5]]), 4) == 3 and P.tests(np.array([[4., 2, 3, 2, 1]]), 4) == 4
        e = np.ones((5, 1, 5)); assert P.weigh(e, 4) == (1, 2); e[3, 0, 1] = e[4, 0, 1] = 0; assert P.weigh(e, 4) == (3, 1); bad = [(.9, .2, .1, .1)] * 3; f = P.fixed(bad, 5); assert P.turned(f[0], 5, f[2]) == (f[2] < 5) and f[2] < 5; print("errors agree with the engines, counting rules with all histories")
        test = [dict(r, task=t) for t, seed in (("svamp", 5), ("mmlu", 6)) if files(T + "/new", seed, task=t) for r in M.load(T + "/new", T + "/new", t)]; json.dump(dict(rows=test), open(T + "/test.json", "w")); L.M_LIST = [3]            # errors of the designs of every pilot
        for same, data in ((True, (*P.recorded(T + "/new", T + "/new", "mmlu"), [r for r in test if r["task"] == "mmlu" and r["group"] == "ja"], "ja")), (False, (names, G, V, [r for r in test if r["task"] == "svamp" and r["group"] == "ja"], "ja")), (True, (*people["summaries"][1][:4], "raters"))):
            who_, score, votes, R, j = data; sizes = [(2, 10), (3, 10), (4, 20)][:2 if len(who_) < 7 else 3]; got = P.job((who_, score, votes[j], R, 3, sizes, 5, same)); every = [A.law(r, 3) for r in R]; base = np.array([100 * error(y, 4, 5, 1) for y in every]); assert np.allclose(base, got["even"], atol=1e-9) and np.allclose([100 * error(y, 9, 0, 1) for y in every], got["votes_only"], atol=1e-9) and np.allclose([100 * error(y, 0, 9, 1) for y in every], got["tests_only"], atol=1e-9) and abs(C.learned((j, 3, 9, [(R, R)]))["error"]["fixed"] - got["best"].mean()) < 1e-9
            for M_, k in sizes:
                g, each, total, seen = got[M_, k], [], np.zeros((len(R), 8)), np.zeros(len(R), int)
                for who, items, halves in P.sets(len(who_), score.shape[1], M_, k, 5):
                    free = [i for i, r in enumerate(R) if not same or not {who_.index(r["a"]), who_.index(r["b"])} & set(who.tolist())]; Z = [P.pilot_rows(score, votes[j], who, items, h) for h in (halves, None)]
                    if not free or not Z[0] or not Z[1]: continue
                    Y = [every[i] for i in free]; D = np.zeros((len(free), 8))
                    for z, h, at in zip(Z, (halves, None), ((0, 1, 2), (5, 6, 7))):
                        z = [A.law(x, 3) for x in z]; loss = {(c, t): np.mean([error(x, 9 - t, t, c) for x in z]) for c in P.WEIGHTS for t in range(10)}; low = min(loss[1, t] for t in range(10)); t = min((t for t in range(10) if loss[1, t] < low + 1e-12), key=lambda t: (abs(2 * t - 9), -t)); low = min(loss.values()); c2, t2 = min((x for x in loss if loss[x] < low + 1e-12), key=lambda x: (abs(2 * x[1] - 9), -x[1], abs(np.log(x[0]))))
                        D[:, at[0]] = [100 * error(y, 9 - t, t, 1) for y in Y]; D[:, at[1]] = [100 * error(y, 9 - t2, t2, c2) for y in Y]; X = C.learn_fixed(z, 9); D[:, at[2]] = 100 * C.fixed_error(X, X["best"], Y)
                        if h is not None: D[:, 3] = 100 * S.evaluate(S.learn(z, 8), Y)[:, 0]; t = 5 if sum(s * (2 * p - 1) for s, p, _, _ in z) > 0 else 9; D[:, 4] = [100 * error(y, 9 - t, t, 1) for y in Y]
                    D -= base[free][:, None]; each.append(D.mean(0)); total[free] += D; seen[free] += 1
                assert len(each) == len(g["per_pilot"]) == 5 - g["no_plan"] and np.allclose(each, g["per_pilot"], atol=1e-8) and (seen == g["seen"]).all() and np.allclose(total, g["sum"], atol=1e-7)
        L.M_LIST = [1, 3]; P.DRAWS = 40; print("designs learned from pilots agree with a second calculation, pilot systems are not tested"); more = {"translations": people["translations"], "summaries": people["summaries"]}
        z = P.pilots("human raters, translations", more["translations"], ["raters"]); assert set(z["sizes"]) == {"2 10", "2 40"}; x = P.pilots("human raters, summaries", more["summaries"], ["raters"]); assert set(x["sizes"]) == {"2 10"} and x["pairs"] == sum(len(y[3]) for y in more["summaries"])
        keep = P.here; P.here = T; json.dump(dict(sha256={}), open(T + "/FREEZE.json", "w")); P.final(T, T, T + "/new", T + "/test.json", T + "/out.json")
        r = json.load(open(T + "/out.json")); assert set(r["pilots"]) == {"judges, same benchmark", "judges, GSM8K"} and set(r["pilots"]["judges, GSM8K"]["sizes"]) == {f"{a} {b}" for a in (2, 3, 5) for b in (10, 40)} and set(r["pilots"]["judges, same benchmark"]["sizes"]) == {f"{a} {b}" for a in (2, 3) for b in (10, 40)} and set(r["reference"]) == {"judges asked in both orders", "judges asked once", "svamp", "mmlu"}
        a = r["pilots"]["judges, GSM8K"]; assert set(a["broad_minus_deep"]) == {"3 10 - 2 40", "5 10 - 3 40"} and all(abs(a["broad_minus_deep"]["3 10 - 2 40"][c]["mean"] - a["sizes"]["3 10"]["error"][c] + a["sizes"]["2 40"]["error"][c]) < 1e-9 for c in P.PILOT[:4])
        assert abs(a["at_known_laws"]["even"] - r["reference"]["judges asked in both orders"]["8"]["error"]["even_plus_1"]) < 1e-9
        for name, change in (("judges asked in both orders", lambda z: z), ("judges asked once", A.broken)):       # the same designs as in the confirmatory analysis
            for n in (4, 8):
                g = r["reference"][name][str(n)]; x = [C.learned((j, m, n, [([change(z) for z in dev if z["group"] == j], [change(z) for z in test if z["group"] == j])])) for j in V for m in L.M_LIST]
                for a, b in (("adaptive", "adaptive"), ("learned", "fixed"), ("learned_plus_1", "fixed_plus_1"), ("one_instrument", "single")): assert abs(np.mean([y["error"][b] for y in x]) - g["error"][a]) < 1e-9, (name, n, a)
                assert g["error"]["best"] <= min(g["error"][c] for c in ("even", "counted", "weighted", "learned", "one_instrument")) + 1e-9
        a, b = (r["reference"][t]["8"] for t in ("svamp", "mmlu")); c = r["reference"]["judges asked in both orders"]["8"]; assert all(abs((a["error"][k] * a["pairs"] + b["error"][k] * b["pairs"]) / c["pairs"] - c["error"][k]) < 1e-9 for k in ("even", "even_plus_1", "adaptive", "learned"))
        try: P.final(T, T, T + "/new", T + "/test.json", T + "/out.json"); raise SystemExit("a second run was not refused")
        except AssertionError as z: print("second run refused:", z)
        P.here = keep
if __name__ == "__main__": main(*sys.argv[1:]); print("PASS")
