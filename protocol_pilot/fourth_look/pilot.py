"""What must be known before a comparison starts?   Analysis of PROTOCOL.md in this folder, with the engines of protocol_lm, protocol_confirm and protocol_human.
usage: python pilot.py explore FIRST SECOND lm_ties_heldout.json human_counts_ties.json OUT.json [FOLDER]     (test pairs of the first data; reads the public human ratings from the web, or from FOLDER)
       python pilot.py final   FIRST SECOND NEW confirm.json OUT.json                                         (once; needs FREEZE.json; test pairs of the second data)
FIRST holds the folders dev and heldout of lm_verdicts, SECOND those of lm_swap, NEW the folder heldout of confirm_collect.

Designs.  A slot buys a vote or a test.  All votes and tests of a fixed design run at once.
"Even split": half of the slots are votes and half are tests (one more test if their number is odd), every report counts once, the system that is ahead is chosen, a coin decides if none is.  It uses no data.
"Counted": the same rule, but the number of tests is the one with the smallest mean error on the learning pairs (among equal ones the most even split).
"Weighted": the number of tests and the weight of a test (1/2, 1, 2, 3 or 10 votes) are the best ones for the learning pairs.  A vote is never read the wrong way round.
"Learned": number of tests and decision for every outcome are the best ones for the learning pairs together.  "One instrument": the better one on the learning pairs, with the learned rule.
"Adaptive": the best adaptive design for the learning pairs together.  "Guarded": the even split, but only tests if the votes of the pilot are wrong more often than right.
"Best": the best schedule for the test pairs themselves, which nobody can know in advance.

A pilot is a random set of M systems and k items for which both instruments have been recorded for all pairs of these systems.
Pilots from the same data use systems and items of the test data and are applied to all pairs of systems that are not in the pilot.  Pilots from another benchmark use the development models and the judged questions of GSM8K and are applied to all test pairs.
The pilot itself has to say which system of a pair is better.  If the same items decide this and measure the tests, the tests look better than they are.  We therefore let one half of the items decide and count votes and tests on the other half,
both ways, and add up 20 random halves; a pair whose better system is unclear then has little influence.  "Same items": the simple way for comparison, all items decide and all are counted, pairs with a balance of zero are left out.
Before the shares are formed, half an item is added to each of the three outcomes (right, wrong, silent) of a vote and of a test.  All designs are applied unchanged to pairs of other systems, whose errors are exact.
The only random numbers are the pilots, their halves and the bootstrap draws of the test systems."""
import glob, gzip, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm", "protocol_human")]
import lm_core as L, designs as D, silent as S, silent_analysis as A, silent_lm as M, confirm as C
MODELS, ITEMS, DRAWS, HALVES, SEED, SLOTS, SIZES, ADD, WEIGHTS = (3, 4, 6, 12), (10, 20, 50, 100), 200, 20, 0x135296f, 8, (4, 8, 16), .5, (.5, 1, 2, 3, 10)

# ---------------------------------------------------------------- data: names, score[system, item], and for every judge (votes[a, b, item] for a against b, all votes[a, b, item])
def recorded(first, second, task="gsm8k"):
    """answers and preferences on the judged questions; a preference counts if it is the same in both orders"""
    J = lambda f: json.load(gzip.open(f, "rt")); ok = {}
    for f in sorted(glob.glob(f"{first}/gen_{task}_*.json.gz")): d = J(f); ok[d["model"].split("/")[-1]] = np.array([bool(r["ok"]) for r in d["rows"]])
    names = sorted(ok); ix = {m: i for i, m in enumerate(names)}; P, items = {}, None
    for f in sorted(glob.glob(f"{first}/judge_{task}_*.json.gz")):
        x, y = J(f), J(f"{second}/swap_{task}_" + os.path.basename(f).split("_", 2)[2]); assert x["judge"] == y["judge"]; u, v = M.prefers(x), M.prefers(y); assert u.keys() == v.keys(); q = sorted({i for _, _, i in u}); assert items is None or items == q; items = q; at = {i: k for k, i in enumerate(q)}
        T = np.zeros((len(names), len(names), len(q)), np.int16)
        for (a, b, i), z in u.items():
            if z and v[a, b, i] == z: T[(ix[a], ix[b], at[i]) if z > 0 else (ix[b], ix[a], at[i])] = 1
        P[x["judge"].split("/")[-1]] = (T, np.ones_like(T))
    return names, np.array([ok[m][items] for m in names], float), P

def human(counts, folder=None):
    """the public human ratings item by item, as lists of (names, score, votes, test pairs, same data); stops if they do not add up to the recorded counts"""
    import human_verdicts as H, human_ties as T; parts = []
    def tally(systems, items, panel, votes):
        n = len(systems); win, total = np.zeros((2, n, n, len(items)), np.int16)
        for i, j in combinations(range(n), 2):
            for k, x in enumerate(items): v = votes(systems[i], systems[j], x); win[i, j, k] = sum(y > z for y, z in v); win[j, i, k] = sum(y < z for y, z in v); total[i, j, k] = total[j, i, k] = len(v)
        parts.append((systems, np.array([[panel[s, x] for x in items] for s in systems]), win, total)); return T.tally(systems, items, panel, votes)
    H.tally = tally; c = json.loads(json.dumps(dict(ende=H.translation("ende", folder), zhen=H.translation("zhen", folder), **H.summaries(folder)))); assert c == json.load(open(counts)), "not the recorded ratings"; out = dict(translations=[], summaries=[])
    for name, group, use, keys in [(k, "translations", parts[i:i + 1], (k,)) for i, k in enumerate(("ende", "zhen"))] + [(d, "summaries", parts[2 + 2 * i:4 + 2 * i], (d + "/learn", d + "/test")) for i, d in enumerate(H.DIMS)]:
        assert all(p[0] == use[0][0] for p in use); s = use[0][0]; score, win, total = (np.concatenate([p[k] for p in use], -1) for k in (1, 2, 3)); rows = [dict(r, group="raters", task=name) for r in T.rows(name, *[c[k] for k in keys])]
        for r in rows: a, b = s.index(r["a"]), s.index(r["b"]); d = score[a] - score[b]; assert np.allclose((r["w"], r["l"], r["q"], r["e"]), (win[a, b].sum() / total[a, b].sum(), win[b, a].sum() / total[a, b].sum(), (abs(d) > 1e-9).mean(), (d < -1e-9).sum() / (abs(d) > 1e-9).sum()), atol=1e-12)
        out[group].append((s, score, {"raters": (win, total)}, rows, True))
    return out

# ---------------------------------------------------------------- pilots
def sets(n_systems, n_items, M_, k, draws):
    """the pilots of one size: systems, items and halves of the items; the generators depend on the size only"""
    u, v = np.random.default_rng([SEED, M_, k]), np.random.default_rng([SEED, M_, k, 1]); return [(np.sort(u.choice(n_systems, M_, replace=False)), np.sort(u.choice(n_items, k, replace=False)), np.argsort(v.random((HALVES, k)), 1) < k // 2) for _ in range(draws)]

def pilot_rows(score, votes, who, items, halves=None, add=ADD):
    """rows (w, l, q, e) of the pilot pairs, seen from the better system.  halves: it is determined on one half and the instruments are counted on the other; None: all items for both"""
    win, total = votes; out = []
    for a, b in combinations(who, 2):
        d = score[a][items] - score[b][items]; d = (d > 1e-9).astype(int) - (d < -1e-9)
        if halves is None: t = np.sign(d.sum()); f, g = np.full(len(d), float(t > 0)), np.full(len(d), float(t < 0))                       # f, g: how often a (b) counts as the better system when this item is counted
        else: x, y = halves @ d, ~halves @ d; f, g = ((~halves * (s * x > 0)[:, None] + halves * (s * y > 0)[:, None]).sum(0).astype(float) for s in (1, -1))
        n = (f + g).sum()
        if not n: continue
        u, v, t = win[a, b][items], win[b, a][items], total[a, b][items]; T = ((f + g) * t).sum(); w, l = (f * u + g * v).sum() / T, (f * v + g * u).sum() / T; up, dn = (f * (d > 0) + g * (d < 0)).sum() / n, (f * (d < 0) + g * (d > 0)).sum() / n
        w, l, up, dn = ((x * len(items) + add) / (len(items) + 3 * add) for x in (w, l, up, dn))
        out.append(dict(w=float(w), l=float(l), q=float(up + dn), e=float(dn / (up + dn)) if up + dn else .5))
    return out

# ---------------------------------------------------------------- designs as vectors: S.weight(states, laws) times the vector gives the exact errors
def even(n): return n - n // 2

def count(n, c=1):
    """one column for every number of tests j = 0..n: the sign of (net votes + c net tests) decides, a coin decides at zero"""
    z = S.states(n)[0]; x = z[:, 0] - z[:, 1] + c * (z[:, 3] - z[:, 4]); f = S.multiplicity(z) * np.where(x > 0, 0., np.where(x < 0, 1., .5)); return f[:, None] * (z[:, 3:].sum(1)[:, None] == np.arange(n + 1))

def tests(E, n):
    """number of tests with the smallest mean error (E: learning pairs x numbers of tests); among equal ones the most even split"""
    f = E.mean(0); return int(min(np.flatnonzero(f <= f.min() + 1e-12), key=lambda j: (abs(2 * j - n), -j)))

def weigh(E, n):
    """weight and number of tests with the smallest mean error (E: one matrix for every weight); among equal ones the most even split, then the weight nearest to one"""
    f = np.array([x.mean(0) for x in E]); return min(zip(*np.nonzero(f <= f.min() + 1e-12)), key=lambda z: (abs(2 * z[1] - n), -z[1], abs(np.log(WEIGHTS[z[0]]))))

def fixed(Z, n):
    """learned schedule, better single instrument with the learned rule, number of tests"""
    d = C.learn_fixed(Z, n); return d["loss"] * (d["k"] == d["best"]), d["loss"] * (d["k"] == d["single"]), d["best"]

def turned(f, n, k):
    """does the learned rule choose the other system when all n - k votes name the same one and all k tests are silent?"""
    return k < n and f[S.states(n)[1][(n - k, 0, 0, 0, 0, k)]] > .75

def adaptive(d):
    """learned adaptive design: number of histories that end in each state, times its loss there"""
    n, N = d["n"], np.ones(1)
    for t in range(n):
        s, use = S.succ(t), d["adaptive"]["policy"][t]; new = np.zeros(len(S.states(t + 1)[0]))
        for j in range(6): np.add.at(new, s[:, j], N * (use if j > 2 else ~use))
        N = new
    return N * d["decide"]

# ---------------------------------------------------------------- everything learned from all learning pairs
COLUMNS = ("even", "even_plus_1", "counted", "counted_plus_1", "weighted", "weighted_plus_1", "learned", "learned_plus_1", "one_instrument", "adaptive", "best")
DIFFERENCES = {"%s - %s" % z: z for z in (("adaptive", "even"), ("adaptive", "even_plus_1"), ("learned", "even"), ("weighted", "even"), ("counted", "even"), ("one_instrument", "even"), ("adaptive", "weighted"), ("weighted", "learned"), ("weighted", "best"), ("even", "best"))}
def reference(arg):
    """one setting: errors (per cent) of all designs with n slots (plus_1: one more) on the test pairs; parts = [(learning rows, test rows), ...]"""
    name, m, n, parts = arg; X, who, use = [], [], []; P = lambda k, Z: S.weight(S.states(k)[0], Z); F = {k: [count(k, c) for c in WEIGHTS] for k in (n, n + 1)}; one = WEIGHTS.index(1)
    for a, b in parts:
        Z, Y = [A.law(r, m) for r in a], [A.law(r, m) for r in b]; col = []; note = {}
        for k in (n, n + 1):
            U, W = P(k, Z), P(k, Y); E = [W @ f for f in F[k]]; j, (c, i), (f, s, h) = tests(U @ F[k][one], k), weigh([U @ f for f in F[k]], k), fixed(Z, k); col.append(dict(even=E[one][:, even(k)], counted=E[one][:, j], weighted=E[c][:, i], learned=W @ f, one_instrument=W @ s))
            if k == n: best, _, g = fixed(Y, n); extra = dict(adaptive=W @ adaptive(S.learn(Z, n)), best=W @ best); note = dict(counted=j, weighted=int(i), weight=WEIGHTS[c], learned=h, best=g, votes_turned=bool(turned(f, n, h)))
        col = {**col[0], **{k + "_plus_1": v for k, v in col[1].items()}, **extra}; X.append(100 * np.stack([col[c] for c in COLUMNS], 1)); who += [(r["a"], r["b"]) for r in b]; use.append(note)
    return dict(name=name, m=m, n=n, who=who, tests=use, X=np.concatenate(X))

def interval(x, who): return dict(mean=float(np.mean(x)), ci=D.dyadic(x, who, sorted({z for p in who for z in p})))
text = lambda d: "%.2f (%.2f to %.2f)" % (d["mean"], *d["ci"])
def summary(R, n, title):
    """means over the settings with n slots, with intervals over systems"""
    R = [r for r in R if r["n"] == n]; assert all(r["who"] == R[0]["who"] for r in R); X = np.mean([r["X"] for r in R], 0); at = {c: i for i, c in enumerate(COLUMNS)}
    out = dict(title=title, n=n, settings=len(R), pairs=len(X), error=dict(zip(COLUMNS, X.mean(0).tolist())), difference={k: interval(X[:, at[a]] - X[:, at[b]], R[0]["who"]) for k, (a, b) in DIFFERENCES.items()}, per_setting=[dict(name=r["name"], m=r["m"], tests=r["tests"], error=dict(zip(COLUMNS, r["X"].mean(0).tolist()))) for r in R])
    print("REFERENCE", title, "| slots", n, "settings", len(R), "pairs", len(X), "|", " ".join("%s %.2f" % z for z in out["error"].items())); print("   ", " | ".join("%s %s" % (k, text(v)) for k, v in out["difference"].items()))
    if n == SLOTS:
        for r in out["per_setting"]: print("    %-28s m %2d %s | %s" % (r["name"], r["m"], [tuple(u.values()) for u in r["tests"]], " ".join("%.2f" % v for v in r["error"].values())))
    return out

# ---------------------------------------------------------------- designs learned from pilots
PILOT = ("counted", "weighted", "learned", "adaptive", "guarded", "counted_same_items", "weighted_same_items", "learned_same_items")          # nine slots at once; adaptive: eight slots one after the other
PAIRS = [("weighted", "counted"), ("learned", "weighted"), ("learned", "counted"), ("adaptive", "weighted"), ("adaptive", "learned"), ("counted", "counted_same_items"), ("weighted", "weighted_same_items"), ("learned", "learned_same_items")]
BROAD = [((6, 20), (3, 100)), ((6, 10), (3, 20)), ((6, 10), (3, 50)), ((12, 10), (4, 100))]                                                      # the first and the third with equal numbers of compared answers, the second with equal numbers of scored answers
def job(arg):
    """one judge, one m and one set of test pairs: errors (per cent) of the designs of all pilots minus those of the even split with nine slots"""
    names, score, votes, test, m, sizes, draws, same = arg; Y = [A.law(r, m) for r in test]; n = SLOTS; F = [count(n + 1, c) for c in WEIGHTS]; one = WEIGHTS.index(1); P = lambda k, Z: S.weight(S.states(k)[0], Z); W, V = P(n + 1, Y), P(n, Y); E = [100 * (W @ f) for f in F]; base = E[one][:, even(n + 1)]
    pair = np.array([(names.index(r["a"]), names.index(r["b"])) for r in test]) if same else None; out = dict(even=base, best=100 * (W @ fixed(Y, n + 1)[0]), tests_only=E[one][:, n + 1], votes_only=E[one][:, 0])
    for M_, k in sizes:
        X, use, total, seen = [], [], np.zeros((len(Y), len(PILOT))), np.zeros(len(Y), int); empty = 0
        for who, items, halves in sets(len(score), score.shape[1], M_, k, draws):
            free = ~np.isin(pair, who).any(1) if same else np.ones(len(Y), bool); R = [pilot_rows(score, votes, who, items, h) for h in (halves, None)]
            if not all(R) or not free.any(): empty += 1; continue                                # all pilot systems have the same score: no plan
            c, u = {}, {}
            for r, end in zip(R, ("", "_same_items")):
                Z = [A.law(x, m) for x in r]; U = P(n + 1, Z); j, (g, i), (f, _, t) = tests(U @ F[one], n + 1), weigh([U @ x for x in F], n + 1), fixed(Z, n + 1); c["counted" + end], c["weighted" + end], c["learned" + end] = E[one][:, j], E[g][:, i], 100 * (W @ f)
                if not end: c["adaptive"] = 100 * (V @ adaptive(S.learn(Z, n))); g = even(n + 1) if sum(s * (2 * p - 1) for s, p, _, _ in Z) > 0 else n + 1; c["guarded"] = E[one][:, g]; u.update(only=g == n + 1)
                u.update({"tests" + end: j, "turned" + end: bool(turned(f, n + 1, t))})
            Q = (np.stack([c[x] for x in PILOT], 1) - base[:, None])[free]; total[free] += Q; seen[free] += 1; X.append(Q.mean(0)); use.append(u)
        out[M_, k] = dict(sum=total, seen=seen, per_pilot=np.array(X), use=use, no_plan=empty)
    return out

def pilots(title, sources, judges, items=None):
    """designs learned from pilots of several sizes, compared with the even split of nine slots; sources = [(names, score, {judge: votes}, test rows, same data), ...]; every setting (judge and m) has the same weight"""
    items = items or ITEMS; by = lambda R, j: [r for r in R if r["group"] == j]; settings = [(j, m) for j in judges for m in L.M_LIST]; who = [(r["a"], r["b"]) for x in sources for r in by(x[3], judges[0])]; assert all([(r["a"], r["b"]) for x in sources for r in by(x[3], j)] == who for j in judges)
    sizes = [(M_, k) for M_ in MODELS for k in items if all(M_ <= len(x[0]) - 4 * x[4] and k <= x[1].shape[1] for x in sources)]; at = {c: i for i, c in enumerate(PILOT)}
    with ProcessPoolExecutor() as pool: R = list(pool.map(job, [(x[0], x[1], x[2][j], by(x[3], j), m, sizes, DRAWS, x[4]) for x in sources for j, m in settings]))
    R = [R[i:i + len(settings)] for i in range(0, len(R), len(settings))]; mean = lambda f: np.mean([np.concatenate([f(r[i]) for r in R]) for i in range(len(settings))], 0); known = {k: float(mean(lambda o: o[k]).mean()) for k in ("even", "best", "tests_only", "votes_only")}; E = known["even"]; out = dict(pairs=len(who), at_known_laws=known, sizes={}); full = {}
    print("PILOTS", title, "| %d slots at once, adaptive %d, %d pairs | even split %.2f, best schedule for all these pairs together %.2f, tests only %.2f, votes only %.2f" % (SLOTS + 1, SLOTS, len(who), *known.values()))
    for size in sizes:
        assert all((o[size]["seen"] > 0).all() for r in R for o in r); X = full[size] = mean(lambda o: o[size]["sum"] / o[size]["seen"][:, None]); Q = np.concatenate([np.mean([o[size]["per_pilot"] for o in r], 0) for r in R]); flat = [o[size] for r in R for o in r]; use = [u for x in flat for u in x["use"]]; share = lambda k: float(np.mean([u[k] for u in use]))      # a pilot without a plan has none for any judge and m
        y = dict(systems=size[0], items=size[1], pilots_without_a_plan=sum(r[0][size]["no_plan"] for r in R), error={c: E + float(v) for c, v in zip(PILOT, X.mean(0))}, minus_even={c: interval(X[:, i], who) for c, i in at.items()}, difference={"%s - %s" % z: interval(X[:, at[z[0]]] - X[:, at[z[1]]], who) for z in PAIRS},
                 quantiles_over_pilots={c: np.quantile(Q[:, i], [.1, .5, .9, 1]).tolist() for c, i in at.items()}, tests=np.bincount([u["tests"] for u in use], minlength=SLOTS + 2).tolist(), only_tests=share("only"), votes_turned=share("turned"), votes_turned_same_items=share("turned_same_items")); out["sizes"]["%d %d" % size] = y
        print("%2d systems %3d items |" % size, " ".join("%s %.2f" % z for z in y["error"].items()), "| minus even split:", " ; ".join("%s %s" % (c, text(y["minus_even"][c])) for c in PILOT[:5]), "| 90 and 100% of the pilots:", " ; ".join("%s %.2f %.2f" % (c, *y["quantiles_over_pilots"][c][2:]) for c in PILOT[:4]))
        print("    ", " | ".join("%s %s" % (k, text(v)) for k, v in y["difference"].items()), "| votes turned %.3f (%.3f) | only tests %.3f, no plan %d" % (y["votes_turned"], y["votes_turned_same_items"], y["only_tests"], y["pilots_without_a_plan"]), flush=True)
    out["broad_minus_deep"] = {"%d %d - %d %d" % (*a, *b): {c: interval(full[a][:, at[c]] - full[b][:, at[c]], who) for c in PILOT[:4]} for a, b in BROAD if a in full and b in full}
    for k, v in out["broad_minus_deep"].items(): print("BROAD minus DEEP", title, k, "|", " ; ".join("%s %s" % (c, text(x)) for c, x in v.items()), flush=True)
    return out

# ---------------------------------------------------------------- the two runs
def run(first, second, rows, new, more=None, raters=None):
    """new = {benchmark: folders of its recorded answers and of the preferences in the second order}; more = {name: {name: [(learning rows, test rows), ...]}}; raters = output of human()"""
    dev = M.load(first + "/dev", second + "/dev", "gsm8k"); names, ok, P = recorded(first + "/dev", second + "/dev"); judges = sorted(P); by = lambda R, j: [r for r in R if r["group"] == j]; assert judges == sorted({r["group"] for r in rows}); tasks = sorted(new); assert tasks == sorted({r["task"] for r in rows})
    rows = [r for t in tasks for r in rows if r["task"] == t]; data = {t: recorded(*new[t], t) for t in tasks}; assert all({r[k] for r in rows if r["task"] == t for k in "ab"} <= set(data[t][0]) for t in tasks)
    print("development models", len(names), "judged questions", ok.shape[1], "| test pairs", {j: len(by(rows, j)) for j in judges}, "|", {t: "%d models, %d judged questions" % x[1].shape for t, x in data.items()}, flush=True); once = lambda R: [A.broken(r) for r in R]
    parts = {"judges asked in both orders": {j: [(by(dev, j), by(rows, j))] for j in judges}, "judges asked once": {j: [(once(by(dev, j)), once(by(rows, j)))] for j in judges}, **{t: {j: [(by(dev, j), [r for r in by(rows, j) if r["task"] == t])] for j in judges} for t in tasks}, **(more or {})}
    with ProcessPoolExecutor() as pool: R = iter(list(pool.map(reference, [(name, m, n, p) for g in parts.values() for name, p in g.items() for m in L.M_LIST for n in SIZES])))
    ref = {t: [next(R) for _ in g for _ in L.M_LIST for _ in SIZES] for t, g in parts.items()}; out = dict(reference={t: {str(n): summary(x, n, t) for n in SIZES} for t, x in ref.items()})
    out["pilots"] = {"judges, same benchmark": pilots("judges, same benchmark, other models", [(*data[t], [r for r in rows if r["task"] == t], True) for t in tasks], judges), "judges, GSM8K": pilots("judges, pilots from GSM8K", [(names, ok, P, rows, False)], judges), **{k: pilots("human raters, " + k + ", other systems", v, ["raters"]) for k, v in (raters or {}).items()}}; return out

def explore(first, second, f, counts, target, folder=None):
    import human_ties as H; c = json.load(open(counts)); d = H.H.DIMS; half = [(H.rows(k, c[k + "/learn"]), H.rows(k, c[k + "/test"])) for k in d]; rows = json.load(open(f))["rows"]
    json.dump(run(first, second, rows, {t: (first + "/heldout", second + "/heldout") for t in {r["task"] for r in rows}}, {"translations": {"translations": [(H.rows("ende", c["ende"]), H.rows("zhen", c["zhen"]))]}, "summaries": {"summaries": half}}, human(counts, folder)), open(target, "w"), indent=1)

def final(first, second, new, f, target):
    fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "the final analysis has already been run"
    for g, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, "..", g), "rb").read()).hexdigest() == h, f"{g} differs from the frozen file"
    rows = json.load(open(f))["rows"]; json.dump(run(first, second, rows, {t: (new, new) for t in {r["task"] for r in rows}}), open(target, "w"), indent=1)
if __name__ == "__main__": t = time.time(); {"explore": explore, "final": final}[sys.argv[1]](*sys.argv[2:]); print("seconds %.0f" % (time.time() - t))
