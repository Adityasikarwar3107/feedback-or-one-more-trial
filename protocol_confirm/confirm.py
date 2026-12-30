"""Does one additional trial replace feedback?  Analysis of PROTOCOL.md in this folder, with the engine of protocol_lm.
usage: python confirm.py explore FOLDER OUT.json                          (first data; reads config.json, lm_heldout.json, human_counts_ties.json, config_ties.json, lm_ties_heldout.json as far as they exist)
       python confirm.py final NEW_RUN/heldout config_ties.json OUT.json  (once; needs FREEZE.json)
A law is (s, p, q, e): a vote reports with probability s and is then right with probability p, a confirmation reports with probability q and is then wrong with probability e.
All errors are exact; the only random numbers are the bootstrap draws of the models."""
import collections, hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_human")]
import lm_core as L, designs as D, silent as S, silent_analysis as A
SLOTS, TASKS = (4, 8, 16), ("svamp", "mmlu")

# ---------------------------------------------------------------- learned designs
def learn_fixed(Z, n):
    """errors of all schedules with j confirmations and n-j votes on these laws (equal weights, both signs equally likely), and the decision rule that is best for them"""
    C = S.states(n)[0]; up, dn = S.weight(C, Z).mean(0), S.weight(C, Z, -1).mean(0); w, k = S.multiplicity(C), C[:, 3:].sum(1); V = w * np.minimum(up, dn) / 2
    f = np.array([V[k == j].sum() for j in range(n + 1)]); return dict(n=n, k=k, loss=w * np.where(np.isclose(up, dn, rtol=1e-9, atol=0), .5, np.where(up > dn, 0., 1.)), errors=f, best=int(np.argmin(f)), single=0 if f[0] <= f[n] else n)

def fixed_error(d, j, Z): return S.weight(S.states(d["n"])[0], Z) @ (d["loss"] * (d["k"] == j))

COLUMNS = ("adaptive", "fixed", "fixed_plus_1", "fixed_plus_2", "single")
DIFFERENCES = dict(adaptive_minus_fixed_plus_1=(1, 0, -1, 0, 0), adaptive_minus_fixed_plus_2=(1, 0, 0, -1, 0), fixed_minus_adaptive=(-1, 1, 0, 0, 0), single_minus_fixed=(0, -1, 0, 0, 1), mixing_minus_feedback=(1, -2, 0, 0, 1))
def table(X, who):
    """means of the columns and of their differences, with 95% intervals over models"""
    diff = X @ np.array(list(DIFFERENCES.values()), float).T; ci = np.array(D.dyadic(diff, who, sorted({z for q in who for z in q}))).T
    return dict(rows=len(X), error=dict(zip(COLUMNS, X.mean(0).tolist())), difference={k: dict(mean=float(diff[:, i].mean()), ci=ci[i].tolist()) for i, k in enumerate(DIFFERENCES)})

def learned(arg):
    """designs learned on some pairs and applied unchanged to others; parts = [(learning rows, test rows), ...].  Errors in per cent"""
    name, m, n, parts = arg; X, who, use = [], [], []
    for a, b in parts:
        Z, Y = [A.law(r, m) for r in a], [A.law(r, m) for r in b]; ad = S.learn(Z, n); F = [learn_fixed(Z, n + k) for k in range(3)]; who += [(r["a"], r["b"]) for r in b]
        X.append(100 * np.stack([S.evaluate(ad, Y)[:, 0]] + [fixed_error(d, d["best"], Y) for d in F] + [fixed_error(F[0], F[0]["single"], Y)], 1)); use.append(dict(confirmations=[d["best"] for d in F], single=F[0]["single"], learning_gain=100 * float(F[0]["errors"].min() - ad["adaptive"]["error"])))
    X = np.concatenate(X); return dict(table(X, who), name=name, m=m, n=n, learning_gain=float(np.mean([u["learning_gain"] for u in use])), designs=use, who=who, per_row=X.tolist())

def average(B, n):
    """the learned designs with n slots, averaged pair by pair over all settings (judges and numbers m of items per vote)"""
    R = [x for x in B if x["n"] == n]; assert all(x["who"] == R[0]["who"] for x in R); return dict(table(np.mean([x["per_row"] for x in R], 0), R[0]["who"]), name="average", n=n, settings=len(R), one_more_slot_better_in=sum(x["difference"]["adaptive_minus_fixed_plus_1"]["mean"] > 0 for x in R))

# ---------------------------------------------------------------- each pair at its own law
def walk(up, down, N):
    """law of the net number of reports for the true sign after 0..N uses"""
    d = np.zeros((N + 1, 2 * N + 3)); d[0, N + 1] = 1
    for t in range(N): d[t + 1] = (1 - up - down) * d[t]; d[t + 1, 1:] += up * d[t, :-1]; d[t + 1, :-1] += down * d[t, 1:]
    return d
def saved(z, slots=SLOTS, more=16):
    """number of slots -> (gain of feedback in percentage points, smallest number of additional slots with which the best fixed schedule is at least as good; never more than the number of slots)"""
    s, p, q, e = z; N = max(slots) + more; I = np.arange(-N - 1, N + 2); lo = I[:, None] * np.log(p / (1 - p)) + I[None, :] * np.log((1 - e) / e); g = np.where(lo < -1e-9, 1., np.where(lo > 1e-9, 0., .5))
    K = walk(s * p, s * (1 - p), N) @ g @ walk(q * (1 - e), q * e, N).T; fx = [min(K[k, n - k] for k in range(n + 1)) for n in range(N + 1)]; out = {}
    for n in slots:
        ad = S.errors(s, p, q, e, n)["adaptive"]; gain = fx[n] - ad; out[n] = (100 * gain, next(k for k in range(more + 1) if fx[n + k] <= ad * (1 + 1e-11)) if gain > 1e-11 * fx[n] else 0)
    return out
def own(arg): r, m = arg; z = A.law(r, m); v, ratio = S.verdict(*z); return dict(group=r["group"], task=r.get("task"), a=r["a"], b=r["b"], m=m, law=z, verdict=v, ratio=ratio, saved={} if v == "outside" else {str(n): x for n, x in saved(z).items()})

def summary(O):
    """counts over cases, and the share of the cases with a gain in which one additional slot is enough, with an interval over models"""
    out = dict(cases=len(O), inside=sum(bool(o["saved"]) for o in O), verdicts=dict(collections.Counter(o["verdict"] for o in O)))
    for n in map(str, SLOTS):
        H = [o for o in O if o["saved"] and o["saved"][n][1] > 0]; out[n] = dict(helps=len(H), needed=dict(sorted(collections.Counter(o["saved"][n][1] for o in H).items())), median_gain=float(np.median([o["saved"][n][0] for o in H])) if H else 0., largest_gain=max((o["saved"][n][0] for o in H), default=0.))
        if H: out[n]["one_is_enough"] = float(np.mean([o["saved"][n][1] == 1 for o in H])); out[n]["interval"] = D.dyadic([o["saved"][n][1] == 1 for o in H], [(o["a"], o["b"]) for o in H], sorted({x for o in O for x in (o["a"], o["b"])}))
    return out

def main_row(B):
    """8 slots, the name and m with the largest gain of feedback on the learning pairs (ties: first name, smallest m)"""
    c = [x for x in B if x["n"] == 8]; return c[max(range(len(c)), key=lambda i: (round(c[i]["learning_gain"], 9), -i))]
def verdict(x):
    d = x["difference"]; up = lambda k: d[k]["ci"][0] > 0; lo, hi = d["fixed_minus_adaptive"]["ci"]
    return dict(one_additional_slot_replaces_feedback=up("adaptive_minus_fixed_plus_1"), feedback_worth_more_than_one_slot=d["adaptive_minus_fixed_plus_1"]["ci"][1] < 0, feedback_lowers_misranking=lo > 0, negligible=-.5 < lo and hi < .5, mixing_worth_more_than_feedback=up("mixing_minus_feedback"))

def line(x): return "%s m=%d n=%d rows %d | %s | %s | %s" % (x["name"], x["m"], x["n"], x["rows"], " ".join("%s %.2f" % (k, v) for k, v in x["error"].items()), " ".join("%s %.2f (%.2f to %.2f)" % (k, v["mean"], *v["ci"]) for k, v in x["difference"].items()), "tests in the fixed schedules %s" % [u["confirmations"] for u in x["designs"]])
def run(name, rows, parts):
    """rows: all test rows; parts: name -> [(learning rows, test rows), ...]"""
    with ProcessPoolExecutor() as pool: O = list(pool.map(own, [(r, m) for r in rows for m in L.M_LIST], chunksize=16)); B = list(pool.map(learned, [(k, m, n, p) for k, p in parts.items() for m in L.M_LIST for n in SLOTS]))
    s = summary(O); best = main_row(B); mean = {str(n): average(B, n) for n in SLOTS} if len({len(x["who"]) for x in B}) == 1 else {}; print("=====", name); print("OWN", json.dumps(s)); print("\n".join(line(x) for x in B))
    for n, x in mean.items(): print("AVERAGE over %d settings, better with one more slot in %d," % (x["settings"], x["one_more_slot_better_in"]), line(dict(x, m=0, designs=[])), json.dumps(verdict(x)))
    print("MAIN", line(best), json.dumps(verdict(best)), flush=True); return dict(own=O, summary=s, learned=B, average=mean, main=best, verdict=verdict(best))

def always(r): return dict(group=r["judge"], a=r["a"], b=r["b"], w=r["p1"], l=1 - r["p1"], q=r["q"], e=r["e"])          # one random order of the two answers, no ties

def explore(folder, target):
    J = lambda f: json.load(open(os.path.join(folder, f))); has = lambda f: os.path.exists(os.path.join(folder, f)); out = {}; by = lambda R, j: [r for r in R if r["group"] == j]
    if has("config.json") and has("lm_heldout.json"):
        a, b = [always(r) for r in J("config.json")["dev_rows"]], [always(r) for t in J("lm_heldout.json")["tasks"].values() for r in t["rows"]]; out["language models, votes always report"] = run("language models, votes always report", b, {j: [(by(a, j), by(b, j))] for j in sorted({r["group"] for r in b})})
    if has("config_ties.json") and has("lm_ties_heldout.json"):
        a, b = J("config_ties.json")["dev_rows"], J("lm_ties_heldout.json")["rows"]; out["language models, votes with ties"] = run("language models, votes with ties", b, {j: [(by(a, j), by(b, j))] for j in sorted({r["group"] for r in b})})
    if has("human_counts_ties.json"):
        import human_ties as H; C = J("human_counts_ties.json"); f = H.H.DIMS; G = {k: H.rows(k, C[k]) for k in ("ende", "zhen")}; half = [(H.rows(d, C[d + "/learn"]), H.rows(d, C[d + "/test"])) for d in f]
        out["translations"] = run("translations", G["ende"] + G["zhen"], {"translations": [(G["ende"], G["zhen"])]}); out["summaries"] = run("summaries", [r for d in f for r in H.rows(d, C[d + "/learn"], C[d + "/test"])], {"summaries": half})
    json.dump(out, open(target, "w"))

def final(folder, config, target):
    import silent_lm as M
    fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "the final analysis has already been run"
    for f, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, "..", f), "rb").read()).hexdigest() == h, f"{f} differs from the frozen file"
    c = json.load(open(config)); held = {t: M.load(folder, folder, t) for t in TASKS}; rows = [r for t in TASKS for r in held[t]]; judges = sorted({r["group"] for r in rows}); by = lambda R, j: [r for r in R if r["group"] == j]; dev = c["dev_rows"]; assert sorted({r["group"] for r in dev}) == judges
    parts = lambda R, f=lambda r: r: {j: [([f(r) for r in by(dev, j)], [f(r) for r in by(R, j)])] for j in judges}; out = dict(both=run("both tasks", rows, parts(rows))); x = out["both"]["main"]; assert (x["name"], x["m"]) == (c["main"]["judge"], c["main"]["m"]), "the main setting differs from the choice made on the development task"
    for t in TASKS: out[t] = run(t, held[t], parts(held[t]))
    out["asked_once"] = run("both tasks, every judge asked once in random order", [A.broken(r) for r in rows], parts(rows, A.broken)); n, v = out["both"]["summary"]["8"], verdict(out["both"]["average"]["8"])
    out["decisions"] = dict(P1_one_is_enough_in_at_least_95_per_cent=bool(n["helps"] and n["one_is_enough"] >= .95), P1_share=n.get("one_is_enough"), P1_cases=n["helps"], P2_one_additional_slot_beats_feedback_on_average=v["one_additional_slot_replaces_feedback"], P3_gain_of_feedback_below_half_a_point_on_average=v["negligible"], main_setting=verdict(x))
    json.dump(dict(out, rows=rows), open(target, "w")); print("DECISIONS", json.dumps(out["decisions"], indent=1))
if __name__ == "__main__": {"explore": explore, "final": final}[sys.argv[1]](*sys.argv[2:])
