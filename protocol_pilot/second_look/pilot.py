"""What must be known before a comparison starts?   Analysis of PROTOCOL.md in this folder, with the engines of protocol_lm and protocol_confirm.
usage: python pilot.py explore FIRST/dev SECOND/dev lm_ties_heldout.json human_counts_ties.json OUT.json     (test pairs of the first data)
       python pilot.py final   FIRST/dev SECOND/dev confirm.json OUT.json                                    (once; needs FREEZE.json; test pairs of the second data)
FIRST holds the files of lm_verdicts, SECOND those of lm_swap.

Designs.  "Even split": half of the slots are votes and half are tests (one more test if their number is odd), every report counts once, the system that is ahead is chosen, a coin decides if none is.  It uses no data.
"Counted": the same rule, but the number of tests is the one with the smallest mean error on the learning pairs (among equal ones the most even split).
"Learned": number of tests and decision rule are the best ones for the learning pairs together.  "One instrument": the better one on the learning pairs, with the learned rule.  "Adaptive": the best adaptive design for the learning pairs together.
"Best": the best schedule for the test pairs themselves, which nobody can know in advance.

A pilot is a random set of M development models and k development questions with references.  All its models answer these questions, each answer is scored, and the judge compares the answers of all pairs in both orders.
The better model of a pilot pair is the one with more right answers in the pilot itself; pairs with equal numbers are left out.  For the learned and the adaptive designs half an observation is added to each of the three outcomes
(right, wrong, silent) of a vote on one question and of a test before the shares are formed.  All designs are applied unchanged to other models and tasks, whose errors are exact.
The only random numbers are the pilots and the bootstrap draws of the test models."""
import glob, gzip, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm", "protocol_human")]
import lm_core as L, designs as D, silent as S, silent_analysis as A, silent_lm as M, confirm as C
MODELS, ITEMS, DRAWS, SEED, SLOTS, SIZES, ADD = (3, 4, 6, 12), (10, 20, 50, 100, 300), 200, 0x135296f, 8, (4, 8, 16), .5

# ---------------------------------------------------------------- data
def recorded(first, second, task="gsm8k"):
    """item-level development data: models, ok[model, question], and for every judge pref[a, b, question] = 1, -1 or 0 on the judged questions (0: not the same preference in both orders)"""
    J = lambda f: json.load(gzip.open(f, "rt")); ok = {}
    for f in sorted(glob.glob(f"{first}/gen_{task}_*.json.gz")): d = J(f); ok[d["model"].split("/")[-1]] = np.array([bool(r["ok"]) for r in d["rows"]])
    names = sorted(ok); ix = {m: i for i, m in enumerate(names)}; P, items = {}, None
    for f in sorted(glob.glob(f"{first}/judge_{task}_*.json.gz")):
        x, y = J(f), J(f"{second}/swap_{task}_" + os.path.basename(f).split("_", 2)[2]); assert x["judge"] == y["judge"]; u, v = M.prefers(x), M.prefers(y); assert u.keys() == v.keys(); q = sorted({i for _, _, i in u}); assert items is None or items == q; items = q; at = {i: k for k, i in enumerate(q)}
        T = np.zeros((len(names), len(names), len(q)), np.int8)
        for (a, b, i), z in u.items():
            if z and v[a, b, i] == z: T[ix[a], ix[b], at[i]] = z; T[ix[b], ix[a], at[i]] = -z
        P[x["judge"].split("/")[-1]] = T
    return names, np.array([ok[m][items] for m in names]), P

def pilot_rows(ok, T, who, items, add=0.):
    """rows (w, l, q, e) of the pilot pairs, seen from the model with more right answers in the pilot"""
    out = []; g = ok[np.ix_(who, items)].astype(int); n = len(items)
    for x, y in combinations(range(len(who)), 2):
        up, dn = int((g[x] > g[y]).sum()), int((g[y] > g[x]).sum())
        if up == dn: continue
        if up < dn: x, y, up, dn = y, x, dn, up
        t = T[who[x], who[y]][items]; N = n + 3 * add; out.append(dict(w=float((t > 0).sum() + add) / N, l=float((t < 0).sum() + add) / N, q=(up + dn + 2 * add) / N, e=(dn + add) / (up + dn + 2 * add)))
    return out

def sets(n_models, n_items, M_, k, draws):
    """the pilots of one size; the generator depends on the size only"""
    rng = np.random.default_rng([SEED, M_, k]); return [(np.sort(rng.choice(n_models, M_, replace=False)), np.sort(rng.choice(n_items, k, replace=False))) for _ in range(draws)]

# ---------------------------------------------------------------- designs as vectors: S.weight(states, laws) times the vector gives the exact errors
def even(n): return n - n // 2

def count(n):
    """one column for every number of tests j = 0..n: the system that is ahead in all reports is chosen, a coin decides if they are equal"""
    z = S.states(n)[0]; x = z[:, 0] - z[:, 1] + z[:, 3] - z[:, 4]; f = S.multiplicity(z) * np.where(x > 0, 0., np.where(x < 0, 1., .5)); return f[:, None] * (z[:, 3:].sum(1)[:, None] == np.arange(n + 1))

def tests(E, n):
    """number of tests with the smallest mean error (E: learning pairs x numbers of tests); among equal ones the most even split"""
    f = E.mean(0); return int(min(np.flatnonzero(f <= f.min() + 1e-12), key=lambda j: (abs(2 * j - n), -j)))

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
COLUMNS = ("even", "even_plus_1", "counted", "counted_plus_1", "learned", "learned_plus_1", "one_instrument", "adaptive", "best")
DIFFERENCES = {"adaptive - even": ("adaptive", "even"), "adaptive - even+1": ("adaptive", "even_plus_1"), "learned - even": ("learned", "even"), "one instrument - even": ("one_instrument", "even"), "counted - even": ("counted", "even"), "adaptive - counted": ("adaptive", "counted"), "even - best": ("even", "best")}
def reference(arg):
    """one setting: errors (per cent) of all designs with n slots (plus_1: one more) on the test pairs; parts = [(learning rows, test rows), ...]"""
    name, m, n, parts = arg; X, who, use = [], [], []; F, G = count(n), count(n + 1); P = lambda k, Z: S.weight(S.states(k)[0], Z)
    for a, b in parts:
        Z, Y = [A.law(r, m) for r in a], [A.law(r, m) for r in b]; W, V = P(n, Y), P(n + 1, Y); i, j = tests(P(n, Z) @ F, n), tests(P(n + 1, Z) @ G, n + 1); (f, one, k), (g, _, k1), (best, _, k2) = fixed(Z, n), fixed(Z, n + 1), fixed(Y, n)
        X.append(100 * np.stack([W @ F[:, even(n)], V @ G[:, even(n + 1)], W @ F[:, i], V @ G[:, j], W @ f, V @ g, W @ one, W @ adaptive(S.learn(Z, n)), W @ best], 1)); who += [(r["a"], r["b"]) for r in b]; use.append(dict(counted=i, learned=k, best=k2, votes_turned=bool(turned(f, n, k))))
    return dict(name=name, m=m, n=n, who=who, tests=use, X=np.concatenate(X))

def interval(x, who): return dict(mean=float(np.mean(x)), ci=D.dyadic(x, who, sorted({z for p in who for z in p})))
text = lambda d: "%.2f (%.2f to %.2f)" % (d["mean"], *d["ci"])
def summary(R, n, title):
    """means over the settings with n slots, with intervals over models"""
    R = [r for r in R if r["n"] == n]; assert all(r["who"] == R[0]["who"] for r in R); X = np.mean([r["X"] for r in R], 0); at = {c: i for i, c in enumerate(COLUMNS)}
    out = dict(title=title, n=n, settings=len(R), pairs=len(X), error=dict(zip(COLUMNS, X.mean(0).tolist())), difference={k: interval(X[:, at[a]] - X[:, at[b]], R[0]["who"]) for k, (a, b) in DIFFERENCES.items()}, better_than_adaptive_in=sum(bool(r["X"][:, at["even"]].mean() < r["X"][:, at["adaptive"]].mean()) for r in R),
               per_setting=[dict(name=r["name"], m=r["m"], tests=r["tests"], error=dict(zip(COLUMNS, r["X"].mean(0).tolist()))) for r in R])
    print("REFERENCE", title, "| slots", n, "settings", len(R), "pairs", len(X), "|", " ".join("%s %.2f" % z for z in out["error"].items())); print("   ", " | ".join("%s %s" % (k, text(v)) for k, v in out["difference"].items()), "| even split better than adaptive in", out["better_than_adaptive_in"], "settings")
    if n == SLOTS:
        for r in out["per_setting"]: print("    %-28s m %2d tests %s | %s" % (r["name"], r["m"], [tuple(u.values()) for u in r["tests"]], " ".join("%.2f" % v for v in r["error"].values())))
    return out

# ---------------------------------------------------------------- pilots
PILOT = ("counted", "guarded", "learned", "adaptive")                                     # nine, nine and nine slots at once, eight one after the other; guarded: even split, but tests only if votes are wrong more often than right in the pilot
def job(arg):
    """one judge and one m: errors (per cent) of the designs of all pilots on the test rows"""
    ok, T, test, judge, m, models, questions, draws = arg; Y = [A.law(r, m) for r in test]; n = SLOTS; G, P = count(n + 1), lambda k, Z: S.weight(S.states(k)[0], Z); W, V = P(n + 1, Y), P(n, Y); E = 100 * (W @ G); out = {}
    for M_ in models:
        for k in questions:
            X, use = [], []
            for who, items in sets(len(ok), ok.shape[1], M_, k, draws):
                R = pilot_rows(ok, T, who, items)
                if not R: continue                                                         # all pilot models have the same score: no plan
                Z = [A.law(r, m) for r in R]; H = [A.law(r, m) for r in pilot_rows(ok, T, who, items, ADD)]; j = tests(P(n + 1, Z) @ G, n + 1); g = even(n + 1) if sum(s * (2 * p - 1) for s, p, _, _ in Z) > 0 else n + 1; f, _, h = fixed(H, n + 1)
                X.append(np.stack([E[:, j], E[:, g], 100 * (W @ f), 100 * (V @ adaptive(S.learn(H, n)))], 1)); use.append((j, g, bool(turned(f, n + 1, h))))
            X = np.array(X); out[f"{M_} {k}"] = dict(mean=X.mean(0), per_pilot=X.mean(1), tests=np.bincount([u[0] for u in use], minlength=n + 2).tolist(), only_tests=sum(u[1] == n + 1 for u in use), turned=np.array([u[2] for u in use]), no_plan=draws - len(X))
    return judge, m, out

def pilots(ok, P, rows, judges, base):
    """designs learned from pilots of several sizes, compared with the even split of nine slots; base: summary of the designs learned from all development data"""
    by = lambda j: [r for r in rows if r["group"] == j]; who = [(r["a"], r["b"]) for r in by(judges[0])]; jobs = [(ok, P[j], by(j), j, m, MODELS, ITEMS, DRAWS) for j in judges for m in L.M_LIST]; out = {}
    single = [100 * (S.weight(S.states(SLOTS + 1)[0], [A.law(r, m) for r in by(j)]) @ count(SLOTS + 1)[:, even(SLOTS + 1)]) for j in judges for m in L.M_LIST]; even9 = np.mean(single, 0); assert abs(even9.mean() - base["error"]["even_plus_1"]) < 1e-9
    with ProcessPoolExecutor() as pool: R = list(pool.map(job, jobs))
    print("PILOTS: %d slots at once, adaptive %d; the even split has %.2f per cent" % (SLOTS + 1, SLOTS, even9.mean()))
    for M_ in MODELS:
        for k in ITEMS:
            z = [o[f"{M_} {k}"] for _, _, o in R]; X = np.mean([x["mean"] for x in z], 0); Q = np.mean([x["per_pilot"] for x in z], 0) - even9.mean()       # a pilot without a plan has none for any judge and m
            t = np.concatenate([x["turned"] for x in z]); loss = np.concatenate([x["per_pilot"][:, 2] - e.mean() for x, e in zip(z, single)]); part = lambda a: float(loss[a].mean()) if a.any() else None
            y = dict(models=M_, questions=k, pilots_without_a_plan=z[0]["no_plan"], error=dict(zip(PILOT, X.mean(0).tolist())), minus_even={c: interval(X[:, i] - even9, who) for i, c in enumerate(PILOT)}, adaptive_minus_counted=interval(X[:, 3] - X[:, 0], who),
                     quantiles_over_pilots={c: np.quantile(Q[:, i], [.1, .5, .9, 1]).tolist() for i, c in enumerate(PILOT)}, better_than_even={c: float((Q[:, i] < 0).mean()) for i, c in enumerate(PILOT)}, tests=np.sum([x["tests"] for x in z], 0).tolist(), only_tests=sum(x["only_tests"] for x in z) / len(t),
                     votes_turned=float(t.mean()), learned_minus_even_if_turned=part(t), learned_minus_even_if_not=part(~t)); out[f"{M_} {k}"] = y
            print("%2d models %3d questions | error" % (M_, k), " ".join("%.2f" % v for v in y["error"].values()), "| minus even split:", " ; ".join("%s %s, pilots 10 50 90 100%%: %s, better in %.2f" % (c, text(y["minus_even"][c]), " ".join("%.2f" % q for q in y["quantiles_over_pilots"][c]), y["better_than_even"][c]) for c in PILOT),
                  "| votes turned %.3f, learned minus even then %s, otherwise %s | only tests %.3f, no plan %d" % (y["votes_turned"], *("--" if v is None else "%.2f" % v for v in (y["learned_minus_even_if_turned"], y["learned_minus_even_if_not"])), y["only_tests"], y["pilots_without_a_plan"]), flush=True)
    return out

# ---------------------------------------------------------------- the two runs
def run(first, second, rows, human=None):
    names, ok, P = recorded(first, second); dev = M.load(first, second, "gsm8k"); judges = sorted(P); by = lambda R, j: [r for r in R if r["group"] == j]; assert judges == sorted({r["group"] for r in rows}); who = [(r["a"], r["b"], r["task"]) for r in by(rows, judges[0])]; assert all([(r["a"], r["b"], r["task"]) for r in by(rows, j)] == who for j in judges)
    print("development models", len(names), "judged questions", ok.shape[1], "test pairs", {j: len(by(rows, j)) for j in judges}, flush=True); once = lambda R: [A.broken(r) for r in R]; tasks = sorted({r["task"] for r in rows})
    parts = {"judges asked in both orders": {j: [(by(dev, j), by(rows, j))] for j in judges}, "judges asked once": {j: [(once(by(dev, j)), once(by(rows, j)))] for j in judges}, **{t: {j: [(by(dev, j), [r for r in by(rows, j) if r["task"] == t])] for j in judges} for t in tasks}, **(human or {})}
    with ProcessPoolExecutor() as pool: R = iter(list(pool.map(reference, [(name, m, n, p) for g in parts.values() for name, p in g.items() for m in L.M_LIST for n in SIZES])))
    ref = {t: [next(R) for _ in g for _ in L.M_LIST for _ in SIZES] for t, g in parts.items()}; out = dict(reference={t: {str(n): summary(x, n, t) for n in SIZES} for t, x in ref.items()})
    out["pilots"] = pilots(ok, P, rows, judges, out["reference"]["judges asked in both orders"][str(SLOTS)]); return out

def explore(first, second, f, counts, target):
    import human_ties as H; c = json.load(open(counts)); d = H.H.DIMS; half = [(H.rows(k, c[k + "/learn"]), H.rows(k, c[k + "/test"])) for k in d]
    json.dump(run(first, second, json.load(open(f))["rows"], {"translations": {"translations": [(H.rows("ende", c["ende"]), H.rows("zhen", c["zhen"]))]}, "summaries": {"summaries": half}}), open(target, "w"), indent=1)

def decide(out, main):
    """the predictions of PROTOCOL.md"""
    r = out["reference"]["judges asked in both orders"]["8"]["difference"]; p = out["pilots"]["%d %d" % (main["models"], main["questions"])]["minus_even"]; lo, hi = lambda x: x["ci"][0], lambda x: x["ci"][1]
    return dict(main=main, S1_even_split_beats_adaptive=lo(r["adaptive - even"]) > 0, S2_even_split_close_to_the_best=hi(r["even - best"]) < main["limit"], S3_mixing_beats_one_instrument=lo(r["one instrument - even"]) > 0, S4_a_rule_learned_from_a_small_pilot_is_worse=lo(p["learned"]) > 0)

def final(first, second, f, target):
    fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "the final analysis has already been run"
    for g, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, "..", g), "rb").read()).hexdigest() == h, f"{g} differs from the frozen file"
    out = run(first, second, json.load(open(f))["rows"]); out["decisions"] = decide(out, fr["main"]); json.dump(out, open(target, "w"), indent=1); print("DECISIONS", json.dumps(out["decisions"], indent=1))
if __name__ == "__main__": t = time.time(); {"explore": explore, "final": final}[sys.argv[1]](*sys.argv[2:]); print("seconds %.0f" % (time.time() - t))
