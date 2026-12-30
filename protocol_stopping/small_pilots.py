"""Does stopping early still save trials if the rule is learned from a small pilot?   Analysis of PROTOCOL_PILOTS.md in this folder, with the engines of stopping.py, protocol_pilot and protocol_ratings.
usage: python small_pilots.py explore FIRST SECOND lm_ties_heldout.json human_counts_ties.json OUT.json [FOLDER]     (first data; reads the public human ratings from the web, or from FOLDER)
       python small_pilots.py final   NEW confirm.json ratings_final.json OUT.json [FOLDER]                           (once; needs FREEZE_PILOTS.json; new models and later translations; reads the public ratings of 2022 to 2024 from the web, or from FOLDER)
FIRST and SECOND hold the folder heldout of v9_lm_verdicts and of v9_lm_swap, NEW is the folder heldout of v9_confirm_collect.

The pilots are those of protocol_pilot: a random set of M systems and k items for which both instruments have been recorded for all pairs, 200 for every size, applied to all pairs of the other systems of the same data.
From every pilot two plans are learned, and in both every report counts once.
count       nine slots at once with the best number of tests for the pilot pairs (one number)
simple      the rule of stopping.py: votes and tests in a fixed proportion, stop as soon as one system leads by k reports (three numbers: proportion, which kind comes first, k).  simple/4: the lead is looked at only after every fourth slot
The rule minimises error + c * (mean number of slots) on the pilot pairs; every c of COSTS gives one rule.  Errors and mean numbers of slots on the test pairs are exact.  They are averaged over the pilots for every c, and the path of these averages is compared with the average error of `count` from the same pilots."""
import collections, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm", "protocol_human", "protocol_pilot", "protocol_ratings")]
import stopping as P, pilot as Q
A, L, ONCE, LOOKS, SIZES = P.A, P.L, Q.SLOTS + 1, (1, 4), tuple((a, k) for a in (3, 4, 6) for k in Q.ITEMS)

def best(X, costs):
    """indices of the best rule and lead for every cost; X: rules x leads x (error, slots) on the pilot pairs"""
    return tuple(np.array(z) for z in zip(*[np.unravel_index(int(np.argmin(X[..., 0] + c * X[..., 1])), X.shape[:2]) for c in costs]))

def job(arg):
    """one judge, one m and one set of test pairs.  For every size: test pairs x (error of `count`, then for every look errors and slots for every cost), added over the pilots without the systems of the pair"""
    names, score, votes, test, m, sizes, draws, same, costs = arg; Y = [A.law(r, m) for r in test]; F = Q.count(ONCE); E = Q.weights(ONCE, Y) @ F; T = {b: P.leads(Y, look=b) for b in LOOKS}; pair = np.array([(names.index(r["a"]), names.index(r["b"])) for r in test]) if same else None; out = {}
    for M_, k in sizes:
        R = [(who, Q.pilot_rows(score, votes, who, items)) for who, items in Q.sets(len(score), score.shape[1], M_, k, draws)]; Z = [A.law(r, m) for _, x in R for r in x]; cut = np.cumsum([0] + [len(x) for _, x in R]); G = Q.weights(ONCE, Z) @ F; X = {b: P.leads(Z, look=b) for b in LOOKS}
        total, seen, empty, use = np.zeros((len(Y), 1 + 2 * len(LOOKS) * len(costs))), np.zeros(len(Y), int), 0, [collections.Counter() for _ in costs]
        for (who, _), i, j in zip(R, cut, cut[1:]):
            free = ~np.isin(pair, who).any(1) if same else np.ones(len(Y), bool)
            if i == j or not free.any(): empty += 1; continue                                      # all pilot systems have the same score: no plan
            row = [E[:, [Q.tests(G[i:j], ONCE)]]]
            for b in LOOKS:
                a, l = best(X[b][i:j].mean(0), costs); row += [T[b][:, a, l, 0], T[b][:, a, l, 1]]
                if b == 1: [u.update([(*P.RULES[x], int(y) + 1)]) for u, x, y in zip(use, a, l)]
            total[free] += np.concatenate(row, 1)[free]; seen[free] += 1
        out[M_, k] = dict(sum=total, seen=seen, no_plan=empty, use=use)
    return out

def study(title, sources, judges, draws=Q.DRAWS, costs=P.COSTS):
    """sources = [(names, score, {judge: votes}, test rows, same data), ...] as in pilot.py; every setting (judge and m) has the same weight; intervals over the test systems"""
    by = lambda R, j: [r for r in R if r["group"] == j]; settings = [(j, m) for j in judges for m in L.M_LIST]; who = [(r["a"], r["b"]) for x in sources for r in by(x[3], judges[0])]; assert all([(r["a"], r["b"]) for x in sources for r in by(x[3], j)] == who for j in judges)
    sizes = [z for z in SIZES if all(z[0] <= len(x[0]) - 4 * x[4] and z[1] <= x[1].shape[1] for x in sources)]; W, N, full, out = P.weights(who), len(costs), {}, dict(pairs=len(who), settings=len(settings), sizes={}, all_items={})
    with ProcessPoolExecutor() as pool: R = list(pool.map(job, [(x[0], x[1], x[2][j], by(x[3], j), m, sizes, draws, x[4], costs) for x in sources for j, m in settings]))
    R = [R[i:i + len(settings)] for i in range(0, len(R), len(settings))]
    def block(v): return dict(error=P.ci(v[0]), slots={k: P.ci(v[i]) for i, k in enumerate(("simple", "simple/4"), 1)}, saves_per_cent={k: P.ci(100 * (1 - v[i] / ONCE)) for i, k in enumerate(("simple", "simple/4"), 1)})
    show = lambda d: "error of nine at once %s | slots %s | saved in per cent %s" % (P.text(d["error"]), ", ".join("%s %s" % (k, P.text(v)) for k, v in d["slots"].items()), ", ".join("%s %s" % (k, P.text(v)) for k, v in d["saves_per_cent"].items())); print("=====", title, "| pairs", len(who), "settings", len(settings), flush=True)
    for z in sizes:
        assert all((o[z]["seen"] > 0).all() for r in R for o in r); v, use, miss = [], collections.Counter(), 0
        for i in range(len(settings)):
            X = W @ np.concatenate([r[i][z]["sum"] / r[i][z]["seen"][:, None] for r in R]); e = 100 * X[:, 0]; row = [e]
            for b in range(len(LOOKS)): p, t = 100 * X[:, 1 + 2 * b * N:1 + (2 * b + 1) * N], X[:, 1 + (2 * b + 1) * N:1 + (2 * b + 2) * N]; row.append(P.slots_at(p, t, e)); miss += int(row[-1][0] >= P.MOST)
            v.append(np.stack(row)); near = int(np.argmin(abs(X[0, 1 + N:1 + 2 * N] - row[1][0]))); [use.update(r[i][z]["use"][near]) for r in R]
        full[z] = np.mean(v, 0); s = sum(use.values()); lead = collections.Counter(); [lead.update({k[2]: n}) for k, n in use.items()]; mixed = sum(n for k, n in use.items() if 0 < k[0] < 8)
        d = out["sizes"]["%d %d" % z] = dict(block(full[z]), systems=z[0], items=z[1], not_reached=miss, no_plan=sum(r[0][z]["no_plan"] for r in R), share_of_rules_with_both_kinds=mixed / s, shares_of_the_leads={str(k): n / s for k, n in sorted(lead.items())}, per_setting=[dict(name=j, m=m, error=float(x[0, 0]), simple=float(x[1, 0]), simple_4=float(x[2, 0])) for (j, m), x in zip(settings, v)])
        print("%2d systems %3d items | %s | both kinds in %.0f%%, leads %s, not reached %d, no plan %d" % (*z, show(d), 100 * mixed / s, {k: round(n / s, 2) for k, n in sorted(lead.items())}, miss, d["no_plan"]), flush=True)
    for M_ in sorted({a for a, _ in sizes}): X = [full[z] for z in sizes if z[0] == M_]; d = out["all_items"][str(M_)] = dict(block(np.mean(X, 0)), numbers_of_items=len(X)); print("%2d systems, mean over %d numbers of items | %s" % (M_, len(X), show(d)), flush=True)
    return out

def explore(first, second, f, counts, target, folder=None):
    rows = json.load(open(f))["rows"]; judges = sorted({r["group"] for r in rows}); people = Q.human(counts, folder); data = {t: Q.recorded(first + "/heldout", second + "/heldout", t) for t in sorted({r["task"] for r in rows})}
    out = {"judges asked in both orders": study("judges asked in both orders, first data", [(*x, [r for r in rows if r["task"] == t], True) for t, x in data.items()], judges), **{k: study(k + ", first data", v, ["raters"]) for k, v in people.items()}}; json.dump(out, open(target, "w"))

# ---------------------------------------------------------------- the frozen analysis
NEW, LATER = "new models asked in both orders", "later translations"
def later(counts, folder=None):
    """the later translations, item by item, with the evaluations and systems of ratings.py; stops if the counts of all pairs are not those of its frozen analysis"""
    import ratings as R; q = {y: R.quick(y, folder) for y in R.QUICK}; data = {k: R.read(k, q, folder) for k in R.EXPERT}; assert json.loads(json.dumps({k: R.tally(*v[:3]) for k, v in data.items()})) == counts, "not the recorded ratings"
    use = [z for z in (R.source(k, *v[:3]) for k, v in data.items()) if len(z[0]) >= 8 and z[1].shape[1] >= 100 and z[3]]; print("evaluations with complete ratings:", [(z[0][0].split("/")[0], len(z[0]), z[1].shape[1], len(z[3])) for z in use], flush=True); return use

def decisions(out):
    """the predictions of PROTOCOL_PILOTS.md; each has to hold for the new models and for the later translations"""
    more = lambda d, rule, share: d["saves_per_cent"][rule]["ci"][0] > share; mean = lambda k, M_: out[k]["all_items"][str(M_)]
    F = dict(G1_the_simple_rule_saves_more_than_a_quarter=lambda k: all(more(mean(k, M_), "simple", 25) for M_ in (3, 4)), G2_looking_after_every_fourth_slot_saves_more_than_a_fifth=lambda k: all(more(mean(k, M_), "simple/4", 20) for M_ in (3, 4)), G3_the_smallest_pilot_is_enough=lambda k: more(out[k]["sizes"]["3 10"], "simple", 25))
    return {f: dict({k: bool(g(k)) for k in (NEW, LATER)}, holds=all(g(k) for k in (NEW, LATER))) for f, g in F.items()}

def final(new, f, g, target, folder=None):
    sha = lambda x: hashlib.sha256(open(x, "rb").read()).hexdigest(); fr = json.load(open(os.path.join(here, "FREEZE_PILOTS.json"))); assert not os.path.exists(target), "the final analysis has already been run"
    for x, h in fr["sha256"].items(): assert sha(os.path.join(here, "..", x)) == h, f"{x} differs from the frozen file"
    for x in (f, g): assert sha(x) == fr["inputs"][os.path.basename(x)], f"{x} differs from the frozen input"
    rows = json.load(open(f))["rows"]; tasks = sorted({r["task"] for r in rows}); data = {t: Q.recorded(new, new, t) for t in tasks}; people = later(json.load(open(g))["counts"], folder)
    out = {NEW: study(NEW, [(*data[t], [r for r in rows if r["task"] == t], True) for t in tasks], sorted({r["group"] for r in rows})), LATER: study(LATER, people, ["raters"])}; out["decisions"] = decisions(out); json.dump(out, open(target, "w")); print("DECISIONS", json.dumps(out["decisions"], indent=1), flush=True)

if __name__ == "__main__": t = time.time(); {"explore": explore, "final": final}[sys.argv[1]](*sys.argv[2:]); print("seconds %.0f" % (time.time() - t))
