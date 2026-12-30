"""Tests of confirm.py: fixed schedules against enumeration in rational arithmetic, learned designs against protocol_lm/silent.py, trials saved against research/checks/check35, and a complete run on made-up files.
usage: python test_confirm.py units | complete [FOLDER for the made-up files]      (two independent parts)"""
import gzip, itertools, json, os, random, sys, tempfile
from fractions import Fraction as F
import numpy as np
import confirm as C
sys.path.insert(0, os.path.join(C.here, "..", "research", "checks"))
S, A = C.S, C.A

def slow_fixed(Z, Y, n):
    """learned fixed schedules by enumeration of all report sequences: errors on Z for every number of confirmations, errors on Y of the best one and of the best single instrument"""
    def prob(z, seq, j, sign):
        s, p, q, e = z; x = F(1)
        for i, o in enumerate(seq): a, b = (q, 1 - e) if i < j else (s, p); x *= 1 - a if o == 0 else a * (b if o == sign else 1 - b)
        return x
    f, g = [], []
    for j in range(n + 1):
        loss = 0; test = [F(0)] * len(Y)
        for seq in itertools.product((1, -1, 0), repeat=n):
            u, d = sum(prob(z, seq, j, 1) for z in Z), sum(prob(z, seq, j, -1) for z in Z); loss += min(u, d) / 2; w = F(1, 2) if u == d else F(int(u < d))
            test = [t + w * prob(y, seq, j, 1) for t, y in zip(test, Y)]                             # by symmetry the error is the same for both signs
        f.append(loss / len(Z)); g.append(test)
    b = f.index(min(f)); single = 0 if f[0] <= f[n] else n; return [float(x) for x in f], [float(x) for x in g[b]], [float(x) for x in g[single]]

def law(rng): return F(rng.randint(3, 10), 10), F(rng.randint(11, 19), 20), F(rng.randint(1, 10), 10), F(rng.randint(1, 9), 20)

def files(folder, seed=1, models=6, items=60, judged=30):
    """made-up output of the data-collection run: better models are right more often, judges are noisy"""
    rng = random.Random(seed); os.makedirs(folder, exist_ok=True); skill = {f"m{i}": .35 + .1 * i for i in range(models)}; W = lambda f, x: json.dump(x, gzip.open(os.path.join(folder, f), "wt"))
    for t in C.TASKS:
        ok = {k: [int(rng.random() < v) for _ in range(items)] for k, v in skill.items()}
        for k in skill: W(f"gen_{t}_{k}.json.gz", dict(model="org/" + k, rows=[dict(ok=x) for x in ok[k]]))
        for g, noise in (("ja", .25), ("jb", .4)):
            P, one, two = [], [], []
            for a, b in itertools.combinations(sorted(skill), 2):
                for i in sorted(rng.sample(range(items), judged)):
                    sw = rng.random() < .5; P.append((a, b, i, int(sw)))
                    for out, s in ((one, sw), (two, not sw)):
                        d = ok[a][i] - ok[b][i] or rng.choice((-1, 1)); d = d if rng.random() > noise else -d; out.append((-.1, -3.) if (d > 0) != s else (-3., -.1))
            W(f"judge_{t}_{g}.json.gz", dict(judge="org/" + g, complete=True, pairs=P, logp_AB=one)); W(f"swap_{t}_{g}.json.gz", dict(judge="org/" + g, complete=True, pairs=[(a, b, i, 1 - s) for a, b, i, s in P], logp_AB=two))

def units():
    from check35_trials_saved import errors, extra
    rng = random.Random(5); flo = lambda Z: [tuple(map(float, z)) for z in Z]
    for n in (1, 2, 3, 4):
        Z, Y = [law(rng) for _ in range(3)], [law(rng) for _ in range(2)]; f, g, h = slow_fixed(Z, Y, n); d = C.learn_fixed(flo(Z), n); assert np.allclose(d["errors"], f, atol=1e-13) and np.allclose(C.fixed_error(d, d["best"], flo(Y)), g, atol=1e-13) and np.allclose(C.fixed_error(d, d["single"], flo(Y)), h, atol=1e-13)
    print("fixed schedules agree with enumeration")
    for n in (4, 8):
        Z, Y = flo([law(rng) for _ in range(6)]), flo([law(rng) for _ in range(5)]); d, o = C.learn_fixed(Z, n), S.learn(Z, n); assert abs(d["errors"].min() - o["fixed"]["error"]) < 1e-12 and d["best"] == o["fixed"]["confirmations"] and np.allclose(C.fixed_error(d, d["best"], Y), S.evaluate(o, Y)[:, 1], atol=1e-12)
    print("learned fixed schedules agree with protocol_lm/silent.py"); helps = 0
    for _ in range(300):
        s, p, q, e = map(float, law(rng)); s = 1. if rng.random() < .3 else s
        if e >= .5 or abs((1 - p) - e) < 1e-9: continue
        x = C.saved((s, p, q, e)); ad, fx = errors(s, p, q, e, 16, 12)
        for n in C.SLOTS: g = 50 * (fx[n] - ad[n]); assert abs(x[n][0] - g) < 1e-9 and x[n][1] == (extra(ad, fx, n) if g > 1e-9 else 0) or abs(g) < 1e-8, (s, p, q, e, n, x[n], g); helps += g > 1e-9
    print("trials saved agree with check 35 in", helps, "cases with a gain"); assert helps > 100

def complete(folder=None):
    C.L.M_LIST = [1, 3, 25]                                                                          # fewer settings keep the test short
    with tempfile.TemporaryDirectory(dir=folder) as T:
        files(T + "/dev", 3); files(T + "/heldout", 4); dev = [r for t in C.TASKS for r in __import__("silent_lm").load(T + "/dev", T + "/dev", t)]; judges = sorted({r["group"] for r in dev}); B = [C.learned((j, m, 8, [([r for r in dev if r["group"] == j],) * 2])) for j in judges for m in C.L.M_LIST]; best = C.main_row(B)
        json.dump(dict(main=dict(judge=best["name"], m=best["m"]), dev_rows=dev), open(T + "/config_ties.json", "w")); keep = C.here; C.here = T; json.dump(dict(sha256={}), open(T + "/FREEZE.json", "w")); C.final(T + "/heldout", T + "/config_ties.json", T + "/out.json"); r = json.load(open(T + "/out.json"))
        assert r["both"]["summary"]["cases"] == len(r["rows"]) * 3 and set(r["decisions"]) >= {"P1_one_is_enough_in_at_least_95_per_cent", "P2_one_additional_slot_beats_feedback_on_average", "P3_gain_of_feedback_below_half_a_point_on_average"}
        x = r["both"]["main"]; e = x["error"]; assert abs(x["difference"]["mixing_minus_feedback"]["mean"] - (e["single"] - e["fixed"] - e["fixed"] + e["adaptive"])) < 1e-9 and abs(x["difference"]["adaptive_minus_fixed_plus_1"]["mean"] - (e["adaptive"] - e["fixed_plus_1"])) < 1e-9
        y = r["both"]["average"]["8"]; Q = [z for z in r["both"]["learned"] if z["n"] == 8]; assert len(Q) == 6 and abs(y["error"]["adaptive"] - np.mean([z["error"]["adaptive"] for z in Q])) < 1e-9 and y["rows"] == len(r["rows"]) // 2
        assert all(abs(z["law"][0] - 1) < 1e-9 for z in r["asked_once"]["own"] if z["m"] % 2)                      # an odd number of forced choices always reports
        try: C.final(T + "/heldout", T + "/config_ties.json", T + "/out.json"); raise SystemExit("a second run was not refused")
        except AssertionError as z: print("second run refused:", z)
        C.here = keep

if __name__ == "__main__": {"units": units, "complete": complete}[sys.argv[1]](*sys.argv[2:]); print("PASS")
