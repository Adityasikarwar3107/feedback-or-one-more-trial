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
    L.M_LIST = [1, 3]; P.DRAWS = 12; P.MODELS, P.ITEMS = (3, 5), (10, 40)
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
        rng = random.Random(4); law = lambda: (rng.uniform(.4, 1), rng.uniform(.52, .95), rng.uniform(.1, .9), rng.uniform(.02, .45))
        for n in (2, 5, 8): Z, Y = [law() for _ in range(5)], [law() for _ in range(9)]; d = S.learn(Z, n); assert np.allclose(S.weight(S.states(n)[0], Y) @ P.adaptive(d), S.evaluate(d, Y)[:, 0], atol=1e-13); f = P.fixed(Z, n + 1); x = C.learn_fixed(Z, n + 1); assert np.allclose(S.weight(S.states(n + 1)[0], Y) @ f[0], C.fixed_error(x, x["best"], Y), atol=1e-13)
        y = Y[0]; p = [float(x[0]) for x in S.parts([y])]; want = sum(np.prod([p[o + 3 * (i > 0)] for i, o in enumerate(z)]) * (.5 if (g := sum((o == 0) - (o == 1) for o in z)) == 0 else g < 0) for z in itertools.product(range(3), repeat=3)); assert abs(S.weight(S.states(3)[0], [y]) @ P.default(3) - want) < 1e-13; print("errors agree with the engines")
        test = [dict(r, task=t) for t, seed in (("svamp", 5), ("mmlu", 6)) if files(T + "/" + t, seed, task=t) for r in M.load(T + "/" + t, T + "/" + t, t)]; json.dump(dict(rows=test), open(T + "/test.json", "w")); keep = P.here; P.here = T; json.dump(dict(sha256={}, main=dict(models=5, questions=40, kind="smoothed"), limit=.5), open(T + "/FREEZE.json", "w")); P.final(T + "/dev", T + "/dev", T + "/test.json", T + "/out.json")
        r = json.load(open(T + "/out.json")); full = r["all_development_data"]; assert set(r["pilots"]) == {f"{a} {b} {c}" for a in (3, 5) for b in (10, 40) for c in P.KINDS} and r["settings"] == 4 and set(r["decisions"]) == {"main", "R1_loss_below_the_limit", "R2_fixed_nine_beats_adaptive_eight", "R3_mixing_beats_one_instrument"}
        assert r["learned_on_the_test_pairs"]["mean"] <= full["fixed_plus_1"]["mean"] + 1e-9
        want = np.mean([100 * C.fixed_error(d, d["best"], [A.law(z, m) for z in test if z["group"] == j]).mean() for j in V for m in L.M_LIST for d in [C.learn_fixed([A.law(z, m) for z in rows if z["group"] == j], 9)]]); assert abs(want - full["fixed_plus_1"]["mean"]) < 1e-9
        x = r["pilots"]["5 40 plain"]; assert abs(x["error"]["fixed_plus_1"] - full["fixed_plus_1"]["mean"] - x["loss"]["mean"]) < 1e-9
        try: P.final(T + "/dev", T + "/dev", T + "/test.json", T + "/out.json"); raise SystemExit("a second run was not refused")
        except AssertionError as z: print("second run refused:", z)
        P.here = keep
if __name__ == "__main__": main(*sys.argv[1:]); print("PASS")
