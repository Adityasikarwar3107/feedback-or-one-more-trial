"""Tests of plan_from_pilot.py: estimated laws, errors, tests on other systems and decisions against rational arithmetic that shares no code with the engine, and the command line.  usage: python test_plan_from_pilot.py"""
import csv, itertools, json, os, random, subprocess, sys, tempfile
from fractions import Fraction as F
import numpy as np
import plan_from_pilot as P
here = os.path.dirname(os.path.abspath(__file__)); rng = random.Random(4); K = 60

def table(folder, laws, name="pilot.csv", known=True, systems=None):
    """a pilot in which every pair has exactly the given numbers of right and wrong votes and checks on K items; with names of systems the rows of a pair come in both orders"""
    f = os.path.join(folder, name); rows = []
    for i, (w, l, a, b) in enumerate(laws):
        t = rng.choice((-1, 1)); v = [t] * w + [-t] * l + [0] * (K - w - l); c = [t] * a + [-t] * b + [0] * (K - a - b); rng.shuffle(v); rng.shuffle(c)
        for k, (x, y) in enumerate(zip(v, c)):
            turn = rng.choice((-1, 1)) if systems else 1; who = dict(zip(("first", "second"), systems[i][::turn])) if systems else dict(pair=f"p{i}"); rows.append(dict(who, item=k, vote=turn * x, check=turn * y, **(dict(better=turn * t) if known else {})))
    rng.shuffle(rows)
    with open(f, "w", newline="") as h: W = csv.DictWriter(h, rows[0].keys()); W.writeheader(); W.writerows(rows)
    return f

def vote_law(w, l, m):
    """(right, wrong, silent) for the balance of m items"""
    d = {0: F(1)}
    for _ in range(m):
        g = {}
        for k, x in d.items():
            for z, y in ((1, w), (-1, l), (0, 1 - w - l)): g[k + z] = g.get(k + z, 0) + x * y
        d = g
    return sum(x for k, x in d.items() if k > 0), sum(x for k, x in d.items() if k < 0), d[0]

share = lambda x: (F(x) + F(1, 2)) / (K + F(3, 2))
def slow(train, test, n, m, learned):
    """for every number of checks: mean error on the training laws, mean error on the test laws, decisions, errors on the training laws.  learned: best decision for every outcome, otherwise every report counts once"""
    law = lambda z: (vote_law(share(z[0]), share(z[1]), m), (share(z[2]), share(z[3]), 1 - share(z[2]) - share(z[3]))); A, B = [law(z) for z in train], [law(z) for z in test]; out = []
    def prob(z, hist, k, sign): x = F(1); [x := x * z[i >= n - k][o if sign > 0 else (1, 0, 2)[o]] for i, o in enumerate(hist)]; return x
    for k in range(n + 1):
        f = g = F(0); T = {}; each = [F(0)] * len(A)
        for h in itertools.product(range(3), repeat=n):
            up = sum(prob(z, h, k, 1) for z in A)
            if learned: dn = sum(prob(z, h, k, -1) for z in A); d = 1 if up > dn else -1 if up < dn else 0; f += min(up, dn) / 2
            else: lead = h.count(0) - h.count(1); d = (lead > 0) - (lead < 0); c = {1: 0, -1: 1, 0: F(1, 2)}[d]; f += up * c; each = [e + c * prob(z, h, k, 1) for e, z in zip(each, A)]
            g += sum(prob(z, h, k, 1) for z in B) * {1: 0, -1: 1, 0: F(1, 2)}[d]; T.setdefault(" ".join(str(sum(o == q for o in x)) for x in (h[:n - k], h[n - k:]) for q in (0, 1)), set()).add(d)
        assert all(len(x) == 1 for x in T.values()); out.append((f / len(A), g / len(B), {a: next(iter(b)) for a, b in T.items()}, each))
    return out
def best(X, n, learned, care=0):
    """number of checks: the best one with a learned table; otherwise the most even split that is at most `care` standard errors worse than the best one, decided with squares so that no root is needed"""
    low = min(x[0] for x in X); top = [k for k in range(n + 1) if X[k][0] == low][0]
    if learned: return top
    ok = []
    for k in range(n + 1): d = [x - y for x, y in zip(X[k][3], X[top][3])]; q, mean = len(d), sum(d) / len(d); var = sum((x - mean) ** 2 for x in d) / (q - 1) / q if q > 1 else 0; ok += [k] * (mean ** 2 <= care ** 2 * var)
    return min(ok, key=lambda k: (abs(2 * k - n), -k))

def check(R, laws, folds, n, m, more, care=0):
    """errors, numbers of checks, tests on other pairs and decisions of the plans with n to n + more - 1 slots"""
    for learned, key in ((False, "schedules"), (True, "schedules_with_a_table")):
        q = P.plan(R, n, m, learned, care); assert q["care"] == care and q["tested_on_other_pairs"] and q["adaptive"]["error_on_the_pilot"] <= q["schedules_with_a_table"][0]["error_on_the_pilot"] + 1e-9 <= q["schedules"][0]["error_on_the_pilot"] + 2e-9
        for j in range(more):
            X = slow(laws, laws, n + j, m, learned); k = best(X, n + j, learned, care); z = q[key][j]; assert z["checks"] == k and abs(z["error_on_the_pilot"] - 100 * float(X[k][0])) < 1e-9; total = 0
            for a, b in folds: Y = slow([laws[i] for i in a], [laws[i] for i in b], n + j, m, learned); total += len(b) * Y[best(Y, n + j, learned, care)][1]
            assert abs(z["error"] - 100 * float(total / len(laws))) < 1e-9
            if q["slots"] == n + j: assert q["decision"] == X[k][2] and q["checks"] == k
        good = [x["slots"] for x in q[key] if x["error"] <= q["adaptive"]["error"] + 1e-10]; assert q["slots"] == (good or [n + 3])[0] and q["as_good_as_feedback"] == bool(good)
        if q["rule"]: i, j = q["rule"]; assert all(np.sign(j * (a - b) + i * (c - d)) == x for k, x in q["decision"].items() for a, b, c, d in [map(int, k.split())])

def stops(law, word, k, look):
    """error and mean number of slots of a rule that stops at a lead of k: distribution of the lead, slot by slot"""
    H, err, use = {0: 1.}, 0., 0.
    for n, w in enumerate(word, 1):
        up, dn, no = law[w]; use += sum(H.values()); G = {}
        for x, v in H.items():
            for y, u in ((x + 1, up), (x - 1, dn), (x, no)): G[y] = G.get(y, 0.) + v * u
        if n % look == 0: err += sum(v for x, v in G.items() if x <= -k); G = {x: v for x, v in G.items() if abs(x) < k}
        H = G
    return err + sum(v * (1. if x < 0 else .5 if x == 0 else 0.) for x, v in H.items()), use

def check_early(R, laws, folds, n, m, look):
    """the rule that can stop: choice on the pilot and test on other pairs, with plain loops"""
    q = P.plan(R, n, m, look=look); N = q["slots"]; law = [tuple(tuple(float(x) for x in z) for z in (vote_law(share(a[0]), share(a[1]), m), (share(a[2]), share(a[3]), 1 - share(a[2]) - share(a[3])))) for a in laws]
    words = {(j, x): [(i * j + 7 * x) // 8 - ((i - 1) * j + 7 * x) // 8 for i in range(1, 25)] for j in range(9) for x in (0, 1)}; rules = [(w, k) for w in words for k in range(1, 13)]; X = {r: [stops(z, words[r[0]], r[1], look) for z in law] for r in rules}
    def learned(a):
        """error and slots of the first rule, from high to low prices of a slot, that is good enough on the pairs a; equal rules have equal words, so it does not matter which one is taken"""
        Y = slow([laws[i] for i in a], [laws[i] for i in a], N, m, False); e = float(Y[best(Y, N, False)][0]); V = {r: [sum(X[r][z][i] for z in a) / len(a) for i in (0, 1)] for r in rules}
        for i in range(24):
            c = .1 * .005 ** (i / 23); r = min(rules, key=lambda r: round(V[r][0] + c * V[r][1], 13))
            if V[r][0] <= e + 1e-11: break
        return r
    r = learned(range(len(laws))); s = q["stopping"]; assert s["look"] == look and s["lead"] == r[1] and s["order"] == "".join("VC"[z] for z in words[r[0]][:8]), (s, r); assert abs(s["error_on_the_pilot"] / 100 - sum(x[0] for x in X[r]) / len(laws)) < 1e-9 and abs(s["slots_on_the_pilot"] - sum(x[1] for x in X[r]) / len(laws)) < 1e-9
    new = [X[learned(a)][i] for a, b in folds for i in b]; assert abs(s["error"] / 100 - sum(x[0] for x in new) / len(new)) < 1e-9 and abs(s["slots"] - sum(x[1] for x in new) / len(new)) < 1e-9

draw = lambda: (w := rng.randint(24, 45), rng.randint(3, 59 - w if w > 40 else 20), a := rng.randint(8, 30), rng.randint(1, a - 1))
with tempfile.TemporaryDirectory() as t:
    for n, m in ((3, 1), (4, 3)):                                                                    # five pairs without names of systems: leave one out
        laws = [draw() for _ in range(5)]; R, left, known = P.read(table(t, laws)); assert (left, known) == (0, True) and len(R) == 5; laws = [laws[int(r["pair"][1:])] for r in R]
        for r, (w, l, a, b) in zip(R, laws): assert max(abs(r["w"] - float(share(w))), abs(r["l"] - float(share(l))), abs(r["q"] - float(share(a) + share(b))), abs(r["e"] - float(share(b) / (share(a) + share(b))))) < 1e-12
        assert sorted(i for _, b in P.folds(R) for i in b) == list(range(5)); check(R, laws, [([j for j in range(5) if j != i], [i]) for i in range(5)], n, m, 2 if n < 4 else 1); check_early(R, laws, [([j for j in range(5) if j != i], [i]) for i in range(5)], n, m, 1 if n < 4 else 3)
    who = list(itertools.combinations("ABCDE", 2)); laws = [draw() for _ in who]; R, left, known = P.read(table(t, laws, "named.csv", systems=[z[::rng.choice((-1, 1))] for z in who])); laws = [laws[who.index(r["systems"])] for r in R]; folds = P.folds(R)
    assert len(R) == 10 and len(folds) == 10 and all(len(b) == 1 and set(a) == {i for i in range(10) if not set(R[i]["systems"]) & set(R[b[0]]["systems"])} for a, b in folds) and P.plan(R, 3)["systems"] == 5; check(R, laws, folds, 3, 1, 2); check(R, laws, folds, 3, 1, 1, 2); check_early(R, laws, folds, 3, 1, 2)            # every pair is tested with the plan learned from the three pairs of the other systems
    many = [dict(systems=z) for z in itertools.combinations([f"s{i}" for i in range(13)], 2)]; f = P.folds(many); assert sorted(i for _, b in f for i in b) == list(range(78)) and all(not {x for i in a for x in many[i]["systems"]} & {x for i in b for x in many[i]["systems"]} for a, b in f)
    assert P.folds([dict(systems=z) for z in itertools.combinations("ABC", 2)]) == [] and P.folds([dict(systems=None)]) == []
    laws = [draw() for _ in range(9)] + [(30, 10, 12, 12)]; f = table(t, laws, "unknown.csv", known=False); R, left, known = P.read(f); assert (left, known) == (1, False) and len(R) == 9                         # the better system from the balance of the checks
    for r in R: w, l, a, b = laws[int(r["pair"][1:])]; w, l, a, b = (w, l, a, b) if a > b else (l, w, b, a); assert abs(r["w"] - float(share(w))) + abs(r["e"] - float(share(b) / (share(a) + share(b)))) < 1e-12
    go = lambda *a: subprocess.run([sys.executable, "-B", os.path.join(here, "plan_from_pilot.py"), *a], capture_output=True, text=True); o = os.path.join(t, "plan.json"); jobs = 0
    for extra in ([], ["--table"], ["--care", "2"]):
        r = go(f, "-n", "6", "-m", "3", "--out", o, *extra); assert r.returncode == 0 and "Plan: send" in r.stdout and "Stop as soon as one system leads by" in r.stdout and "Name the systems" in r.stdout and "Give the column better" in r.stdout, r.stderr
        p = json.load(open(o)); k = [p["votes"], 0, p["checks"], 0]; assert "first system" in go("--decide", o, *map(str, k)).stdout and "second system" in go("--decide", o, *(str(k[i]) for i in (1, 0, 3, 2))).stdout and "undecided" in go("--decide", o, "0", "0", "0", "0").stdout; jobs += 1
    r = go(os.path.join(t, "named.csv"), "-n", "3"); assert r.returncode == 0 and "of 5 systems" in r.stdout and "5 systems are few" in r.stdout and "Give the column better" not in r.stdout, r.stderr; r = go(os.path.join(here, "example_pilot.csv")); assert r.returncode == 0 and "Plan: send" in r.stdout, r.stderr
    bad = os.path.join(t, "bad.csv")
    for text, message in (("pair,vote,check\nx,2,1\n", "is not -1, 0 or 1"), ("first,second,vote,check\nx,x,1,1\n", "compared with itself"), ("pair,vote,check\nx,1,\n", "at least one vote and one check"), ("first,second,vote,check,better\nx,y,1,1,1\ny,x,1,1,1\n", "the same in every row")): open(bad, "w").write(text); r = go(bad); assert r.returncode and message in r.stderr, r.stderr
print("PASS three pilots against rational arithmetic, tests on other systems, unknown better systems, rules that stop early, command line")
