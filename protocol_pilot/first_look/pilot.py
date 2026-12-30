"""How large must a pilot be?   Analysis of PROTOCOL.md in this folder, with the engines of protocol_lm and protocol_confirm.
usage: python pilot.py explore FIRST/dev SECOND/dev lm_ties_heldout.json OUT.json                       (test pairs of the first data)
       python pilot.py final   FIRST/dev SECOND/dev confirm.json OUT.json                               (once; needs FREEZE.json; test pairs of the second data)
FIRST holds the files of lm_verdicts, SECOND those of lm_swap.  A pilot is a random set of M development models and k development questions with references.  All its models answer these questions, each answer is scored, and
the judge compares the answers of all pairs in both orders.  The better model of a pilot pair is the one with more right answers in the pilot itself; pairs with equal numbers are left out.  Nothing else is used: from the pilot come the
number of tests in the schedule, the decision rule and, for the comparison, the better single instrument and the adaptive design.  They are applied unchanged to other models and tasks, whose errors are exact.
"Smoothed" means that half an observation is added to each of the three outcomes of a vote on one question and of a test (right, wrong, silent) before the shares are formed.  "Without a pilot" is the schedule with
four votes and five tests in which all reports count the same.
The only random numbers are the pilots and the bootstrap draws of the test models."""
import glob, gzip, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm")]
import lm_core as L, designs as D, silent as S, silent_analysis as A, silent_lm as M, confirm as C
MODELS, ITEMS, DRAWS, SEED, SLOTS = (3, 4, 6, 12), (10, 20, 50, 100, 300), 200, 0x135296f, 8
NAMES = ("fixed_plus_1", "single_plus_1", "adaptive")                                     # nine slots at once; nine slots with one instrument; eight slots one after the other
KINDS = {"plain": 0., "smoothed": .5}                                                     # observations added to each outcome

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

def fixed(Z, n):
    d = C.learn_fixed(Z, n); return d["loss"] * (d["k"] == d["best"]), d["loss"] * (d["k"] == d["single"]), d["best"]

def default(n):
    """no pilot: n // 2 votes, the rest tests, majority of all reports, a coin if there is none"""
    z = S.states(n)[0]; x = z[:, 0] - z[:, 1] + z[:, 3] - z[:, 4]; return S.multiplicity(z) * np.where(x > 0, 0., np.where(x < 0, 1., .5)) * (z[:, 3:].sum(1) == n - n // 2)

def job(arg):
    """one judge and one m: errors of the designs of all pilots on the test rows (per cent), and those of the designs learned on all development pairs"""
    ok, T, dev, test, judge, m, models, questions, draws = arg; Y = [A.law(r, m) for r in test]; n = SLOTS; W, V = S.weight(S.states(n + 1)[0], Y), S.weight(S.states(n)[0], Y); out = {}
    f, s, _ = fixed([A.law(r, m) for r in dev], n + 1); full = 100 * np.stack([W @ f, W @ s, V @ adaptive(S.learn([A.law(r, m) for r in dev], n))], 1)
    best = fixed(Y, n + 1); out["all development data"] = full.tolist(); out["learned on the test pairs"] = (100 * (W @ best[0])).tolist(); out["without a pilot"] = (100 * (W @ default(n + 1))).tolist()
    for M_ in models:
        for k in questions:
            for kind, add in KINDS.items():
                X, tests, bad = [], [], 0
                for who, items in sets(len(ok), ok.shape[1], M_, k, draws):
                    R = pilot_rows(ok, T, who, items, add)
                    if not R: bad += 1; continue                                           # all pilot models have the same score: no plan
                    Z = [A.law(r, m) for r in R]; f, s, j = fixed(Z, n + 1); X.append(np.stack([W @ f, W @ s, V @ adaptive(S.learn(Z, n))], 1)); tests.append(j)
                X = 100 * np.array(X); out[f"{M_} {k} {kind}"] = dict(mean=X.mean(0).tolist(), per_pilot=X.mean(1).tolist(), tests=np.bincount(tests, minlength=n + 2).tolist(), no_plan=bad)
    return judge, m, out

def adaptive(d):
    """number of histories of the learned adaptive design that end in each state, times its loss there; S.weight(states, laws) times this vector gives the exact errors"""
    n, N = d["n"], np.ones(1)
    for t in range(n):
        s, use = S.succ(t), d["adaptive"]["policy"][t]; new = np.zeros(len(S.states(t + 1)[0]))
        for j in range(6): np.add.at(new, s[:, j], N * (use if j > 2 else ~use))
        N = new
    return N * d["decide"]

def run(first, second, rows, target):
    names, ok, P = recorded(first, second); dev = M.load(first, second, "gsm8k"); judges = sorted(P); by = lambda R, j: [r for r in R if r["group"] == j]; assert judges == sorted({r["group"] for r in rows}); print("development models", len(names), "judged questions", ok.shape[1], "test pairs", {j: len(by(rows, j)) for j in judges}, flush=True)
    who = [(r["a"], r["b"], r["task"]) for r in by(rows, judges[0])]; assert all([(r["a"], r["b"], r["task"]) for r in by(rows, j)] == who for j in judges); pairs = [w[:2] for w in who]; models = sorted({x for w in pairs for x in w})
    jobs = [(ok, P[j], by(dev, j), by(rows, j), j, m, MODELS, ITEMS, DRAWS) for j in judges for m in L.M_LIST]
    with ProcessPoolExecutor() as pool: R = list(pool.map(job, jobs))
    ref = {k: np.mean([o[k] for _, _, o in R], 0) for k in ("all development data", "learned on the test pairs", "without a pilot")}; full = ref["all development data"]; I = lambda x: dict(mean=float(np.mean(x)), ci=D.dyadic(x, pairs, models)); f = lambda d: "%.2f (%.2f to %.2f)" % (d["mean"], *d["ci"])
    out = dict(settings=len(R), rows=len(pairs), all_development_data={k: I(full[:, i]) for i, k in enumerate(NAMES)}, learned_on_the_test_pairs=I(ref["learned on the test pairs"]), without_a_pilot=I(ref["without a pilot"]), loss_without_a_pilot=I(ref["without a pilot"] - full[:, 0]), pilots={})
    print("schedules with %d slots and adaptive design with %d, mean over %d settings and %d test pairs" % (SLOTS + 1, SLOTS, len(R), len(pairs))); print("all development data:", {k: "%.2f" % v["mean"] for k, v in out["all_development_data"].items()}, "| best common schedule for the test pairs: %.2f" % out["learned_on_the_test_pairs"]["mean"], "| without a pilot: %.2f, loss" % out["without_a_pilot"]["mean"], f(out["loss_without_a_pilot"]))
    for M_ in MODELS:
        for k in ITEMS:
            for kind in KINDS:
                z = [o[f"{M_} {k} {kind}"] for _, _, o in R]; X = np.mean([x["mean"] for x in z], 0); loss = np.mean([np.array(x["per_pilot"])[:, 0] for x in z], 0) - full[:, 0].mean()          # a pilot without a plan has none for any judge and m
                y = dict(models=M_, questions=k, kind=kind, pilots_without_a_plan=z[0]["no_plan"], error={n: float(X[:, i].mean()) for i, n in enumerate(NAMES)}, loss=I(X[:, 0] - full[:, 0]), adaptive_minus_fixed_plus_1=I(X[:, 2] - X[:, 0]), single_minus_fixed_plus_1=I(X[:, 1] - X[:, 0]), without_a_pilot_minus_fixed_plus_1=I(ref["without a pilot"] - X[:, 0]),
                         loss_quantiles_over_pilots=np.quantile(loss, [.5, .9, 1]).tolist(), share_of_pilots_with_a_loss_below_one_point=float((loss < 1).mean()), tests=np.sum([x["tests"] for x in z], 0).tolist()); out["pilots"][f"{M_} {k} {kind}"] = y
                print("%2d models %3d questions %-8s | error" % (M_, k, kind), " ".join("%.2f" % v for v in y["error"].values()), "| loss", f(y["loss"]), "over pilots, 50 90 100%:", " ".join("%.2f" % q for q in y["loss_quantiles_over_pilots"]), "below 1 point %.3f" % y["share_of_pilots_with_a_loss_below_one_point"], "| adaptive 8 - fixed 9", f(y["adaptive_minus_fixed_plus_1"]), "| one instrument 9 - fixed 9", f(y["single_minus_fixed_plus_1"]), "| no pilot - fixed 9", f(y["without_a_pilot_minus_fixed_plus_1"]), "| without a plan", y["pilots_without_a_plan"], flush=True)
    out["per_setting"] = [dict(judge=j, m=m, **{k: (dict(mean_error=np.mean(v["mean"], 0).tolist(), tests=v["tests"], no_plan=v["no_plan"]) if isinstance(v, dict) else np.mean(v, 0).tolist()) for k, v in o.items()}) for j, m, o in R]; json.dump(out, open(target, "w"), indent=1); return out

def explore(first, second, f, target): run(first, second, json.load(open(f))["rows"], target)
def final(first, second, f, target):
    fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "the final analysis has already been run"
    for g, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, "..", g), "rb").read()).hexdigest() == h, f"{g} differs from the frozen file"
    out = run(first, second, json.load(open(f))["rows"], target); x = out["pilots"]["%d %d %s" % (fr["main"]["models"], fr["main"]["questions"], fr["main"]["kind"])]
    out["decisions"] = dict(main=fr["main"], R1_loss_below_the_limit=x["loss"]["ci"][1] < fr["limit"], R2_fixed_nine_beats_adaptive_eight=x["adaptive_minus_fixed_plus_1"]["ci"][0] > 0, R3_mixing_beats_one_instrument=x["single_minus_fixed_plus_1"]["ci"][0] > 0); json.dump(out, open(target, "w"), indent=1); print("DECISIONS", json.dumps(out["decisions"], indent=1))
if __name__ == "__main__": t = time.time(); {"explore": explore, "final": final}[sys.argv[1]](*sys.argv[2:]); print("seconds %.0f" % (time.time() - t))
