"""Does one more trial still replace feedback if the designs have to be learned from a small pilot?   Analysis of PROTOCOL.md in this folder, with the engines of protocol_lm, protocol_confirm and protocol_human.
usage: python pilot.py explore FIRST SECOND lm_ties_heldout.json human_counts_ties.json OUT.json [FOLDER]     (test pairs of the first data; reads the public human ratings from the web, or from FOLDER)
       python pilot.py final   FIRST SECOND NEW confirm.json OUT.json                                         (once; needs FREEZE.json; test pairs of the second data)
FIRST holds the folders dev and heldout of lm_verdicts, SECOND those of lm_swap, NEW the folder heldout of confirm_collect.

Designs.  A slot buys a vote or a test.  In the first three designs all votes and tests run at once, in the next two every slot is chosen after all earlier outcomes.
even            half of the slots are votes and half are tests (one more test if their number is odd).  Every report counts once, the system that is ahead is chosen, and a coin decides if none is.  Uses no data
count           the same rule, but the number of tests is the best one for the learning pairs (among equal ones the most even split).  One number is learned
careful         the same, but the most even split whose mean error on the learning pairs is at most CARE standard errors above that of the best one (standard error of the mean difference over the learning pairs)
table           the number of tests and the decision for every outcome are the best ones for the learning pairs together
adaptive_count  the best adaptive choice of the instruments for the learning pairs together if every report counts once at the end
adaptive        the best adaptive design for the learning pairs together
one_instrument  the better instrument for the learning pairs, with a learned table
best            the best schedule, with its best table, for the test pairs themselves, which nobody can know in advance
best_adaptive   the best adaptive design for the test pairs themselves.  No adaptive design that treats all pairs alike has a smaller mean error on them, however it was learned

A pilot is a random set of M systems and k items for which both instruments have been recorded for all pairs of these systems.  The better system of a pair is the one that more tests of the pilot favour, and pairs with a balance of zero are left out.
Half an item is added to each of the three outcomes (right, wrong, silent) of a vote and of a test.  Pilots from the same data use systems and items of the test data and are applied to all pairs of systems that are not in the pilot.
Pilots from another benchmark use the development models and the judged questions of GSM8K and are applied to all test pairs.  All designs are applied unchanged, and their errors are exact.
The only random numbers are the pilots and the bootstrap draws of the test systems."""
import glob, gzip, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm", "protocol_human")]
import lm_core as L, designs as D, silent as S, silent_analysis as A, silent_lm as M, confirm as C
MODELS, ITEMS, DRAWS, SEED, SLOTS, SIZES, ADD, CARE = (3, 4, 6, 12), (10, 20, 50, 100), 200, 0x135296f, 8, (4, 8, 16), .5, 2.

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
    """the pilots of one size: systems and items; the generator depends on the size only"""
    u = np.random.default_rng([SEED, M_, k]); return [(np.sort(u.choice(n_systems, M_, replace=False)), np.sort(u.choice(n_items, k, replace=False))) for _ in range(draws)]

def pilot_rows(score, votes, who, items, add=ADD):
    """rows (w, l, q, e) of the pilot pairs, seen from the system that more tests of the pilot favour"""
    win, total = votes; out = []; share = lambda x, n: (x / n * len(items) + add) / (len(items) + 3 * add)
    for a, b in combinations(who, 2):
        d = score[a][items] - score[b][items]; u, v = int((d > 1e-9).sum()), int((d < -1e-9).sum())
        if u == v: continue
        if u < v: a, b, u, v = b, a, v, u
        t = total[a, b][items].sum(); w, l, u, v = share(win[a, b][items].sum(), t), share(win[b, a][items].sum(), t), share(u, len(items)), share(v, len(items)); out.append(dict(w=float(w), l=float(l), q=float(u + v), e=float(v / (u + v))))
    return out

# ---------------------------------------------------------------- designs as vectors: weights(n, laws) times the vector gives the exact errors
def weights(n, Z, sign=1):
    """laws x states: probability of one ordered history with these counts if the sign is + (or -), as in silent.py, from a table of powers"""
    z, c = S.states(n)[0], S.parts(Z); c = c if sign > 0 else [c[i] for i in (1, 0, 2, 4, 3, 5)]; out = np.ones((len(Z), len(z)))
    for j in range(6): out *= (np.clip(c[j], 0, 1)[:, None] ** np.arange(n + 1))[:, z[:, j]]
    return out
def both(n, Z): return weights(n, Z), weights(n, Z, -1)
def even(n): return n - n // 2

@lru_cache(None)
def table(n):
    """states: number of histories with these counts; number of tests; error if each report counts once: 0 if the better system is ahead, 1 if it is behind, 1/2 if none is"""
    z = S.states(n)[0]; x = z[:, 0] - z[:, 1] + z[:, 3] - z[:, 4]; return S.multiplicity(z), z[:, 3:].sum(1), np.where(x > 0, 0., np.where(x < 0, 1., .5))
def count(n): w, k, f = table(n); return (w * f)[:, None] * (k[:, None] == np.arange(n + 1))                                                 # one column for every number of tests

def tests(E, n, care=0.):
    """the most even split whose mean error (E: learning pairs x numbers of tests) is at most `care` standard errors above the smallest one; 0: the best one, among equal ones the most even split"""
    f = E.mean(0); d = E - E[:, [int(np.argmin(f))]]; se = d.std(0, ddof=1) / len(E) ** .5 if len(E) > 1 else 0.; return int(min(np.flatnonzero(d.mean(0) <= care * se + 1e-12), key=lambda j: (abs(2 * j - n), -j)))

def decide(up, dn): return np.where(np.isclose(up, dn, rtol=1e-9, atol=0), .5, np.where(up > dn, 0., 1.))                                       # error of the best decision in every state if the sign is +
def fixed(U, n):
    """learned table, better single instrument with a learned table, number of tests (U: output of both(n, learning laws))"""
    up, dn = (x.mean(0) for x in U); w, k, _ = table(n); f = np.bincount(k, w * np.minimum(up, dn) / 2, n + 1); h, one = int(np.argmin(f)), 0 if f[0] <= f[n] else n; d = w * decide(up, dn); return d * (k == h), d * (k == one), h

def turned(f, n, k):
    """does the learned table choose the other system when all n - k votes name the same one and all k tests are silent?"""
    return k < n and f[S.states(n)[1][(n - k, 0, 0, 0, 0, k)]] > .75

def adaptive(U, n, counting=False):
    """best adaptive choice of the instruments for the learning pairs together (U: output of both(n, learning laws)), with the best decision in every state or with every report counted once: number of histories that end in a state, times its error there"""
    up, dn = (x.mean(0) for x in U); f = table(n)[2] if counting else decide(up, dn); policy = {}; S.back(policy, n, (up * f + dn * (1 - f)) / 2 if counting else np.minimum(up, dn) / 2); N = np.ones(1)
    for t in range(n):
        s, use = S.succ(t), policy[t]; N = sum(np.bincount(s[:, j], N * (use if j > 2 else ~use), len(S.states(t + 1)[0])) for j in range(6))
    return N * f

# ---------------------------------------------------------------- everything learned from all learning pairs
COLUMNS = ("even", "even_plus_1", "count", "count_plus_1", "careful", "careful_plus_1", "table", "table_plus_1", "one_instrument", "adaptive_count", "adaptive", "best", "best_plus_1", "best_adaptive")
DIFFERENCES = [("adaptive", "even"), ("adaptive", "even_plus_1"), ("adaptive", "careful_plus_1"), ("adaptive_count", "count"), ("adaptive_count", "careful_plus_1"), ("adaptive", "table_plus_1"), ("table", "count"), ("count", "even"), ("careful", "even"), ("one_instrument", "even"), ("even", "best"), ("best", "best_adaptive"), ("best_adaptive", "best_plus_1"), ("best_adaptive", "even_plus_1")]
def reference(arg):
    """one setting: errors (per cent) of all designs with n slots (plus_1: one more) on the test pairs; parts = [(learning rows, test rows), ...]"""
    name, m, n, parts = arg; X, who, use = [], [], []
    for a, b in parts:
        Z, Y = [A.law(r, m) for r in a], [A.law(r, m) for r in b]; col = {}; note = {}
        for k, end in ((n, ""), (n + 1, "_plus_1")):
            U, V, F = both(k, Z), both(k, Y), count(k); W, G = V[0], U[0] @ F; j, i, (f, s, h), (best, _, g) = tests(G, k), tests(G, k, CARE), fixed(U, k), fixed(V, k); E = W @ F; col.update({"even" + end: E[:, even(k)], "count" + end: E[:, j], "careful" + end: E[:, i], "table" + end: W @ f, "best" + end: W @ best})
            if k == n: col.update(one_instrument=W @ s, adaptive_count=W @ adaptive(U, n, True), adaptive=W @ adaptive(U, n), best_adaptive=W @ adaptive(V, n)); note = dict(count=j, careful=i, table=h, best=g, votes_turned=bool(turned(f, n, h)))
        X.append(100 * np.stack([col[c] for c in COLUMNS], 1)); who += [(r["a"], r["b"]) for r in b]; use.append(note)
    return dict(name=name, m=m, n=n, who=who, tests=use, X=np.concatenate(X))

def interval(x, who): return dict(mean=float(np.mean(x)), ci=D.dyadic(x, who, sorted({z for p in who for z in p})))
text = lambda d: "%.2f (%.2f to %.2f)" % (d["mean"], *d["ci"])
def summary(R, n, title):
    """means over the settings with n slots, with intervals over systems"""
    R = [r for r in R if r["n"] == n]; assert all(r["who"] == R[0]["who"] for r in R); X = np.mean([r["X"] for r in R], 0); at = {c: i for i, c in enumerate(COLUMNS)}
    out = dict(title=title, n=n, settings=len(R), pairs=len(X), error=dict(zip(COLUMNS, X.mean(0).tolist())), difference={"%s - %s" % z: interval(X[:, at[z[0]]] - X[:, at[z[1]]], R[0]["who"]) for z in DIFFERENCES}, per_setting=[dict(name=r["name"], m=r["m"], tests=r["tests"], error=dict(zip(COLUMNS, r["X"].mean(0).tolist()))) for r in R])
    print("REFERENCE", title, "| slots", n, "settings", len(R), "pairs", len(X), "|", " ".join("%s %.2f" % z for z in out["error"].items())); print("   ", " | ".join("%s %s" % (k, text(v)) for k, v in out["difference"].items()))
    if n == SLOTS:
        for r in out["per_setting"]: print("    %-28s m %2d %s | %s" % (r["name"], r["m"], [tuple(u.values()) for u in r["tests"]], " ".join("%.2f" % v for v in r["error"].values())))
    return out

# ---------------------------------------------------------------- designs learned from pilots
PILOT = ("count", "careful", "table", "adaptive_count", "adaptive")                                                                            # the first three: nine slots at once; the others: eight slots one after the other
PAIRS = [("careful", "adaptive_count"), ("careful", "adaptive"), ("count", "adaptive_count"), ("count", "adaptive"), ("table", "count"), ("careful", "count"), ("adaptive", "table")]
BROAD = [((6, 20), (3, 100)), ((6, 10), (3, 50)), ((12, 10), (4, 100))]                                                                        # many systems and few items against few systems and many items, with (about) the same number of compared answers
def job(arg):
    """one judge, one m and one set of test pairs: errors (per cent) of the designs of all pilots"""
    names, score, votes, test, m, sizes, draws, same = arg; n = SLOTS; Y = [A.law(r, m) for r in test]; W, V, F = weights(n + 1, Y), weights(n, Y), count(n + 1); E = 100 * W @ F; base = E[:, even(n + 1)]
    pair = np.array([(names.index(r["a"]), names.index(r["b"])) for r in test]) if same else None; out = dict(even=base, best=100 * W @ fixed(both(n + 1, Y), n + 1)[0], best_adaptive=100 * V @ adaptive(both(n, Y), n), tests_only=E[:, n + 1], votes_only=E[:, 0])
    for M_, k in sizes:
        total, seen, excess, use, empty = np.zeros((len(Y), len(PILOT))), np.zeros(len(Y), int), [], [], 0
        for who, items in sets(len(score), score.shape[1], M_, k, draws):
            free = ~np.isin(pair, who).any(1) if same else np.ones(len(Y), bool); Z = [A.law(r, m) for r in pilot_rows(score, votes, who, items)]
            if not Z or not free.any(): empty += 1; continue                                      # all pilot systems have the same score: no plan
            U, L_ = both(n + 1, Z), both(n, Z); G = U[0] @ F; j, i, (f, _, t) = tests(G, n + 1), tests(G, n + 1, CARE), fixed(U, n + 1); X = np.stack([E[:, j], E[:, i], 100 * W @ f, 100 * V @ adaptive(L_, n, True), 100 * V @ adaptive(L_, n)], 1)[free]
            total[free] += X; seen[free] += 1; excess.append((X - base[free][:, None]).mean(0)); use.append((j, i, bool(turned(f, n + 1, t))))
        out[M_, k] = dict(sum=total, seen=seen, excess=np.array(excess), use=use, no_plan=empty)
    return out

def pilots(title, sources, judges):
    """designs learned from pilots of several sizes; sources = [(names, score, {judge: votes}, test rows, same data), ...]; every setting (judge and m) has the same weight"""
    by = lambda R, j: [r for r in R if r["group"] == j]; settings = [(j, m) for j in judges for m in L.M_LIST]; who = [(r["a"], r["b"]) for x in sources for r in by(x[3], judges[0])]; assert all([(r["a"], r["b"]) for x in sources for r in by(x[3], j)] == who for j in judges)
    sizes = [(M_, k) for M_ in MODELS for k in ITEMS if all(M_ <= len(x[0]) - 4 * x[4] and k <= x[1].shape[1] for x in sources)]; at = {c: i for i, c in enumerate(PILOT)}
    with ProcessPoolExecutor() as pool: R = list(pool.map(job, [(x[0], x[1], x[2][j], by(x[3], j), m, sizes, DRAWS, x[4]) for x in sources for j, m in settings]))
    R = [R[i:i + len(settings)] for i in range(0, len(R), len(settings))]; mean = lambda f: np.mean([np.concatenate([f(r[i]) for r in R]) for i in range(len(settings))], 0); base = mean(lambda o: o["even"]); known = {k: float(mean(lambda o: o[k]).mean()) for k in ("even", "best", "best_adaptive", "tests_only", "votes_only")}; full = {}
    print("PILOTS", title, "| %d slots at once, adaptive %d, %d pairs | even split %.2f, best schedule for all these pairs together %.2f, best adaptive design for them %.2f, tests only %.2f, votes only %.2f" % (SLOTS + 1, SLOTS, len(who), *known.values())); out = dict(pairs=len(who), at_known_laws=known, sizes={}, all_items={}, broad_minus_deep={})
    def block(X): return dict(error=dict(zip(PILOT, X.mean(0).tolist())), minus_even={c: interval(X[:, i] - base, who) for c, i in at.items()}, difference={"%s - %s" % z: interval(X[:, at[z[0]]] - X[:, at[z[1]]], who) for z in PAIRS})
    show = lambda y: " ".join("%s %.2f" % z for z in y["error"].items()) + " | " + " | ".join("%s %s" % (k, text(v)) for k, v in y["difference"].items())
    for size in sizes:
        assert all((o[size]["seen"] > 0).all() for r in R for o in r); X = full[size] = mean(lambda o: o[size]["sum"] / o[size]["seen"][:, None]); Q = np.concatenate([np.mean([o[size]["excess"] for o in r], 0) for r in R]); use = [u for r in R for o in r for u in o[size]["use"]]          # a pilot without a plan has none for any judge and m
        y = out["sizes"]["%d %d" % size] = dict(block(X), systems=size[0], items=size[1], pilots_without_a_plan=sum(r[0][size]["no_plan"] for r in R), excess_over_even_exceeded_by_a_tenth_of_the_pilots=dict(zip(PILOT, np.quantile(Q, .9, 0).tolist())), tests=np.bincount([u[0] for u in use], minlength=SLOTS + 2).tolist(), careful_tests=np.bincount([u[1] for u in use], minlength=SLOTS + 2).tolist(), votes_turned=float(np.mean([u[2] for u in use])), error_of_the_mean_over_pilots=dict(zip(PILOT, (Q.std(0, ddof=1) / len(Q) ** .5).tolist())))
        print("%2d systems %3d items |" % size, show(y), "| a tenth of the pilots exceeds the even split by", " ".join("%.2f" % v for v in y["excess_over_even_exceeded_by_a_tenth_of_the_pilots"].values()), "| standard error from the choice of the pilots", " ".join("%.2f" % v for v in y["error_of_the_mean_over_pilots"].values()), "| votes turned %.3f, no plan %d" % (y["votes_turned"], y["pilots_without_a_plan"]), flush=True)
    for M_ in sorted({a for a, _ in sizes}): X = [full[z] for z in sizes if z[0] == M_]; y = out["all_items"][str(M_)] = dict(block(np.mean(X, 0)), numbers_of_items=len(X)); print("%2d systems, mean over %d numbers of items |" % (M_, len(X)), show(y), "| minus even split", " ; ".join("%s %s" % (c, text(v)) for c, v in y["minus_even"].items()), flush=True)
    for a, b in BROAD:
        if a in full and b in full: y = out["broad_minus_deep"]["%d %d - %d %d" % (*a, *b)] = {c: interval(full[a][:, i] - full[b][:, i], who) for c, i in at.items()}; print("BROAD minus DEEP", title, "%d x %d - %d x %d |" % (*a, *b), " ; ".join("%s %s" % (c, text(x)) for c, x in y.items()), flush=True)
    return out

def decisions(out):
    """the predictions of PROTOCOL.md; a missing size counts as failed"""
    p = out["pilots"]["judges, same benchmark"]; r = out["reference"]["judges asked in both orders"][str(SLOTS)]["difference"]; up = lambda d: d["ci"][0] > 0; down = lambda d: d["ci"][1] < 0; g = lambda M_, k: p["all_items"][str(M_)]["difference"][k]
    f = dict(S1=lambda: all(down(g(M_, "count - " + c)) for M_ in (3, 4, 6) for c in ("adaptive_count", "adaptive")), S2=lambda: all(up(g(M_, "table - count")) for M_ in (3, 4)), S3=lambda: all(down(p["broad_minus_deep"]["6 20 - 3 100"][c]) for c in ("table", "adaptive")), S4=lambda: up(r["best_adaptive - best_plus_1"]) and r["best - best_adaptive"]["ci"][1] < .5); d = {}
    for k, h in f.items():
        try: d[k] = bool(h())
        except KeyError: d[k] = False
    return d

# ---------------------------------------------------------------- the two runs
def run(first, second, rows, new, more=None, raters=None):
    """new = {benchmark: folders of its recorded answers and of the preferences in the second order}; more = {name: {name: [(learning rows, test rows), ...]}}; raters = output of human()"""
    dev = M.load(first + "/dev", second + "/dev", "gsm8k"); names, ok, P = recorded(first + "/dev", second + "/dev"); judges = sorted(P); by = lambda R, j: [r for r in R if r["group"] == j]; assert judges == sorted({r["group"] for r in rows}); tasks = sorted(new); assert tasks == sorted({r["task"] for r in rows})
    rows = [r for t in tasks for r in rows if r["task"] == t]; data = {t: recorded(*new[t], t) for t in tasks}; assert all({r[k] for r in rows if r["task"] == t for k in "ab"} <= set(data[t][0]) for t in tasks)
    print("development models", len(names), "judged questions", ok.shape[1], "| test pairs", {j: len(by(rows, j)) for j in judges}, "|", {t: "%d models, %d judged questions" % x[1].shape for t, x in data.items()}, flush=True); once = lambda R: [A.broken(r) for r in R]
    parts = {"judges asked in both orders": {j: [(by(dev, j), by(rows, j))] for j in judges}, "judges asked once": {j: [(once(by(dev, j)), once(by(rows, j)))] for j in judges}, **{t: {j: [(by(dev, j), [r for r in by(rows, j) if r["task"] == t])] for j in judges} for t in tasks}, **(more or {})}
    with ProcessPoolExecutor() as pool: R = iter(list(pool.map(reference, [(name, m, n, p) for g in parts.values() for name, p in g.items() for m in L.M_LIST for n in SIZES])))
    ref = {t: [next(R) for _ in g for _ in L.M_LIST for _ in SIZES] for t, g in parts.items()}; out = dict(reference={t: {str(n): summary(x, n, t) for n in SIZES} for t, x in ref.items()})
    out["pilots"] = {"judges, same benchmark": pilots("judges, same benchmark, other models", [(*data[t], [r for r in rows if r["task"] == t], True) for t in tasks], judges), "judges, GSM8K": pilots("judges, pilots from GSM8K", [(names, ok, P, rows, False)], judges), **{k: pilots("human raters, " + k + ", other systems", v, ["raters"]) for k, v in (raters or {}).items()}}
    out["decisions"] = decisions(out); print("DECISIONS", json.dumps(out["decisions"]), flush=True); return out

def explore(first, second, f, counts, target, folder=None):
    import human_ties as H; c = json.load(open(counts)); d = H.H.DIMS; half = [(H.rows(k, c[k + "/learn"]), H.rows(k, c[k + "/test"])) for k in d]; rows = json.load(open(f))["rows"]
    json.dump(run(first, second, rows, {t: (first + "/heldout", second + "/heldout") for t in {r["task"] for r in rows}}, {"translations": {"translations": [(H.rows("ende", c["ende"]), H.rows("zhen", c["zhen"]))]}, "summaries": {"summaries": half}}, human(counts, folder)), open(target, "w"), indent=1)

def final(first, second, new, f, target):
    fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "the final analysis has already been run"
    for g, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, "..", g), "rb").read()).hexdigest() == h, f"{g} differs from the frozen file"
    rows = json.load(open(f))["rows"]; json.dump(run(first, second, rows, {t: (new, new) for t in {r["task"] for r in rows}}), open(target, "w"), indent=1)
if __name__ == "__main__": t = time.time(); {"explore": explore, "final": final}[sys.argv[1]](*sys.argv[2:]); print("seconds %.0f" % (time.time() - t))
