"""Tests of pilot.py on made-up data.   usage: python test_pilot.py [FOLDER for the made-up files]"""
import collections, gzip, itertools, json, os, random, sys, tempfile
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

def main(folder=None):
    L.M_LIST = [1, 3]; P.DRAWS = 12; P.MODELS, P.ITEMS, P.SAME, P.SIZES = (3, 5), (10, 40), (10, 40), (4, 8); rng = random.Random(4)
    with tempfile.TemporaryDirectory(dir=folder) as T:
        ok, Q = files(T + "/dev", 3); names, G, V = P.recorded(T + "/dev", T + "/dev"); assert names == sorted(ok) and all((G[i] == np.array([ok[m][q] for q in Q], bool)).all() for i, m in enumerate(names)); rows = M.load(T + "/dev", T + "/dev", "gsm8k")
        for r in rows:                                                                                # all judged questions: the votes agree with the loader of protocol_lm
            t = V[r["group"]][names.index(r["a"]), names.index(r["b"])]; assert abs((t > 0).mean() - r["w"]) < 1e-12 and abs((t < 0).mean() - r["l"]) < 1e-12
        print("item-level data agree with the loader")
        for M_, k in ((3, 10), (5, 40)):                                                              # pilot rows against counting question by question
            for who, items in P.sets(len(names), len(Q), M_, k, 12):
                assert len(set(who)) == M_ and len(set(items)) == k
                for j in V:
                    R = P.pilot_rows(G, V[j], who, items); n = 0
                    for x, y in itertools.combinations(who, 2):
                        c = collections.Counter(int(G[x, i]) - int(G[y, i]) for i in items); v = collections.Counter(int(V[j][x, y, i]) for i in items)
                        if c[1] == c[-1]: continue
                        s = 1 if c[1] > c[-1] else -1; r = R[n]; n += 1; assert np.allclose((r["w"], r["l"], r["q"], r["e"]), (v[s] / k, v[-s] / k, (c[1] + c[-1]) / k, c[-s] / (c[1] + c[-1])))
                    assert n == len(R); H = P.pilot_rows(G, V[j], who, items, .5); assert len(H) == n and all(np.allclose((h["w"], h["l"], h["q"], h["e"]), ((r["w"] * k + .5) / (k + 1.5), (r["l"] * k + .5) / (k + 1.5), (r["q"] * k + 1) / (k + 1.5), (r["q"] * r["e"] * k + .5) / (r["q"] * k + 1))) for r, h in zip(R, H))
        assert all((a[0] == b[0]).all() and (a[1] == b[1]).all() for a, b in zip(P.sets(len(names), len(Q), 5, 40, 12), P.sets(len(names), len(Q), 5, 40, 12))); print("pilot rows agree with counting")
        law = lambda: (rng.uniform(.4, 1), rng.uniform(.52, .95), rng.uniform(.1, .9), rng.uniform(.02, .45))
        for n in (2, 5, 8): Z, Y = [law() for _ in range(5)], [law() for _ in range(9)]; d = S.learn(Z, n); assert np.allclose(S.weight(S.states(n)[0], Y) @ P.adaptive(d), S.evaluate(d, Y)[:, 0], atol=1e-13); f = P.fixed(Z, n + 1); x = C.learn_fixed(Z, n + 1); assert np.allclose(S.weight(S.states(n + 1)[0], Y) @ f[0], C.fixed_error(x, x["best"], Y), atol=1e-13) and not P.turned(f[0], n + 1, f[2])
        for n in (3, 4):                                                                              # the counting rule against all histories
            y = law(); p = [float(x[0]) for x in S.parts([y])]; got = S.weight(S.states(n)[0], [y])[0] @ P.count(n)
            for j in range(n + 1): want = sum(np.prod([p[o + 3 * (i < j)] for i, o in enumerate(z)]) * (.5 if (g := sum((o == 0) - (o == 1) for o in z)) == 0 else g < 0) for z in itertools.product(range(3), repeat=n)); assert abs(got[j] - want) < 1e-13
        assert (P.even(8), P.even(9), P.even(4), P.even(5)) == (4, 5, 2, 3) and P.tests(np.array([[3., 1, 1, 1, 2]]), 4) == 2 and P.tests(np.array([[1., 1, 1, 1]]), 3) == 2 and P.tests(np.array([[5., 1, 2, 1, 5]]), 4) == 3 and P.tests(np.array([[4., 2, 3, 2, 1]]), 4) == 4
        bad = [(.9, .2, .1, .1)] * 3; f = P.fixed(bad, 5); assert P.turned(f[0], 5, f[2]) == (f[2] < 5) and f[2] < 5; print("errors agree with the engines, counting rule with all histories")
        test = [dict(r, task=t) for t, seed in (("svamp", 5), ("mmlu", 6)) if files(T + "/new", seed, task=t) for r in M.load(T + "/new", T + "/new", t)]; json.dump(dict(rows=test), open(T + "/test.json", "w")); L.M_LIST = [3]; j = "ja"            # errors of the designs of every pilot against the engines of protocol_confirm
        for same, task in ((True, "mmlu"), (False, "svamp")):
            names, G, V = P.recorded(*((T + "/new",) * 2 + ("mmlu",) if same else (T + "/dev",) * 2)); R = [r for r in test if r["task"] == task and r["group"] == j]; got = P.job((names, G, V[j], R, j, 3, [(3, 10), (4, 40)], 12, same))
            for (M_, k), g in got.items():
                seen, each = 0, []
                for who, items in P.sets(len(names), G.shape[1], M_, k, 12):
                    Y = [r for r in R if not same or not {names.index(r["a"]), names.index(r["b"])} & set(who.tolist())]; Z = P.pilot_rows(G, V[j], who, items, .5)
                    if not Y or not Z: continue
                    x, y = (C.learned((j, 3, 8, [(Z, Y)]))["error"], C.learned((j, 3, 9, [(Z, Y)]))["error"]); assert abs(x["fixed_plus_1"] - y["fixed"]) < 1e-9; base = 100 * np.mean(S.weight(S.states(9)[0], [A.law(r, 3) for r in Y]) @ P.count(9)[:, 5]); each.append((y["fixed"] - base, x["adaptive"] - base)); seen += len(Y)
                assert len(each) == len(g["per_pilot"]) == 12 - g["no_plan"] and np.allclose(each, g["per_pilot"][:, 2:], atol=1e-9) and seen == g["seen"].sum() and np.allclose(g["sum"].sum(0)[2:], sum(np.array(e) * c for e, c in zip(each, [sum(not same or not {names.index(r["a"]), names.index(r["b"])} & set(w.tolist()) for r in R) for w, i in P.sets(len(names), G.shape[1], M_, k, 12) if P.pilot_rows(G, V[j], w, i)])), atol=1e-7)
        L.M_LIST = [1, 3]; P.DRAWS = 40; print("designs learned from pilots agree with the engines, pilot models are not tested"); keep = P.here; P.here = T; json.dump(dict(sha256={}), open(T + "/FREEZE.json", "w")); P.final(T, T, T + "/new", T + "/test.json", T + "/out.json")
        r = json.load(open(T + "/out.json")); assert set(r["pilots"]["another benchmark"]) == {f"{a} {b}" for a in (3, 5) for b in (10, 40)} and set(r["pilots"]["same benchmark"]) == {"3 10", "3 40"} and set(r["reference"]) == {"judges asked in both orders", "judges asked once", "svamp", "mmlu"}
        for name, change in (("judges asked in both orders", lambda z: z), ("judges asked once", A.broken)):       # the same designs as in the confirmatory analysis
            for n in (4, 8):
                g = r["reference"][name][str(n)]; x = [C.learned((j, m, n, [([change(z) for z in rows if z["group"] == j], [change(z) for z in test if z["group"] == j])])) for j in V for m in L.M_LIST]
                for a, b in (("adaptive", "adaptive"), ("learned", "fixed"), ("learned_plus_1", "fixed_plus_1"), ("one_instrument", "single")): assert abs(np.mean([y["error"][b] for y in x]) - g["error"][a]) < 1e-9, (name, n, a)
                assert g["error"]["best"] <= min(g["error"][c] for c in ("even", "counted", "learned", "one_instrument")) + 1e-9
        a, b = (r["reference"][t]["8"] for t in ("svamp", "mmlu")); c = r["reference"]["judges asked in both orders"]["8"]; assert all(abs((a["error"][k] * a["pairs"] + b["error"][k] * b["pairs"]) / c["pairs"] - c["error"][k]) < 1e-9 for k in ("even", "even_plus_1", "adaptive", "learned"))
        try: P.final(T, T, T + "/new", T + "/test.json", T + "/out.json"); raise SystemExit("a second run was not refused")
        except AssertionError as z: print("second run refused:", z)
        P.here = keep
if __name__ == "__main__": main(*sys.argv[1:]); print("PASS")
