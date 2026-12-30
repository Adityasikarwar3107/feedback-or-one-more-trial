"""How many slots do the learned designs need if they stop as soon as the remaining slots cannot change the decision?   Exploratory; the decisions and hence the errors stay the same.
usage: python when_to_stop_recorded.py FOLDER OUT.json      (reads config.json, lm_heldout.json, human_counts_ties.json, config_ties.json, lm_ties_heldout.json and confirm.json as far as they exist)
A design is given by its action in every state of the counts and by its final decision.  A state is settled if every state that the design can still reach has the same decision.  A fixed schedule is
run with the votes first or with the confirmations first, whichever needs fewer slots on the learning pairs."""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", "..", d) for d in ("protocol_confirm", "protocol_lm", "protocol_human")]
import lm_core as L, designs as D, silent as S, silent_analysis as A, confirm as C


def run(use, decide, n, Z, possible):
    """use(t): True where the design asks for a confirmation.  Returns for every law in Z the error and the mean number of slots until the decision is settled"""
    lo, hi, act = decide.copy(), decide.copy(), {}; live = [None] * n
    for t in range(n - 1, -1, -1):
        c = S.succ(t); act[t] = np.broadcast_to(use(t), len(c)); ok = (np.arange(6) > 2) == act[t][:, None]; ok &= possible; lo = np.where(ok, lo[c], 9.).min(1); hi = np.where(ok, hi[c], -9.).max(1); live[t] = lo < hi
    M = np.ones((len(Z), 1)); p = S.parts(Z); mean = np.zeros(len(Z))
    for t in range(n):
        mean += M @ live[t]; s = S.succ(t); new = np.zeros((len(Z), len(S.states(t + 1)[0])))
        for j in range(6): np.add.at(new.T, s[:, j], (M * (act[t] if j > 2 else ~act[t]) * p[j][:, None]).T)
        M = new
    return M @ decide, mean


def designs(Z, n=8):
    """learned on the laws Z: name -> (action, decision, number of slots)"""
    a = S.learn(Z, n); out = dict(adaptive=(lambda t: a["adaptive"]["policy"][t], a["decide"], n)); ok = np.array([x.max() > 0 for x in S.parts(Z)])
    for k in (0, 1):
        N = n + k; W = S.states(N)[0]; up, dn = S.weight(W, Z).mean(0), S.weight(W, Z, -1).mean(0); d = np.where(np.isclose(up, dn, rtol=1e-9, atol=0), .5, np.where(up > dn, 0., 1.)); j = C.learn_fixed(Z, N)["best"]
        both = [((lambda t, N=N, j=j: t >= N - j), d, N), ((lambda t, j=j: t < j), d, N)]; out["fixed" if k == 0 else "fixed_plus_1"] = min(both, key=lambda x: run(*x, Z, ok)[1].mean())
    return out


def setting(arg):
    name, m, parts = arg; X, who = [], []
    for a, b in parts:
        Z, Y = [A.law(r, m) for r in a], [A.law(r, m) for r in b]; ok = np.array([x.max() > 0 for x in S.parts(Z + Y)]); R = [run(*d, Y, ok) for d in designs(Z).values()]; X.append(np.stack([100 * e for e, _ in R] + [t for _, t in R], 1)); who += [(r["a"], r["b"]) for r in b]
    return dict(name=name, m=m, x=np.concatenate(X).tolist(), who=who)


COLUMNS = ("error_adaptive", "error_fixed", "error_fixed_plus_1", "slots_adaptive", "slots_fixed", "slots_fixed_plus_1")
def average(B):
    X = np.mean([b["x"] for b in B], 0); who = B[0]["who"]; assert all(b["who"] == who for b in B); ci = np.array(D.dyadic(X, who, sorted({z for q in who for z in q}))).T
    return dict(settings=len(B), rows=len(X), **{k: dict(mean=float(X[:, i].mean()), ci=ci[i].tolist()) for i, k in enumerate(COLUMNS)}, smallest_and_largest_setting={k: [min(np.mean(b["x"], 0)[i] for b in B), max(np.mean(b["x"], 0)[i] for b in B)] for i, k in enumerate(COLUMNS) if i > 2})


def main(folder, target):
    J = lambda f: json.load(open(os.path.join(folder, f))); has = lambda f: os.path.exists(os.path.join(folder, f)); by = lambda R, j: [r for r in R if r["group"] == j]; todo = {}
    if has("config.json") and has("lm_heldout.json"):
        a, b = [C.always(r) for r in J("config.json")["dev_rows"]], [C.always(r) for t in J("lm_heldout.json")["tasks"].values() for r in t["rows"]]; todo["judges asked once"] = {j: [(by(a, j), by(b, j))] for j in sorted({r["group"] for r in b})}
    if has("config_ties.json"):
        a = J("config_ties.json")["dev_rows"]
        for f, k in (("lm_ties_heldout.json", "judges asked in both orders"), ("confirm.json", "new models and benchmarks, both orders")):
            if has(f): b = J(f)["rows"]; todo[k] = {j: [(by(a, j), by(b, j))] for j in sorted({r["group"] for r in b})}
    if has("human_counts_ties.json"):
        import human_ties as H; K = J("human_counts_ties.json"); todo["translations"] = {"translations": [(H.rows("ende", K["ende"]), H.rows("zhen", K["zhen"]))]}; todo["summaries"] = {"summaries": [(H.rows(d, K[d + "/learn"]), H.rows(d, K[d + "/test"])) for d in H.H.DIMS]}
    out = {}
    with ProcessPoolExecutor() as pool:
        for k, parts in todo.items():
            B = list(pool.map(setting, [(j, m, p) for j, p in parts.items() for m in L.M_LIST])); out[k] = average(B); print(k, "| settings", out[k]["settings"], "| pairs", out[k]["rows"], "|", " | ".join("%s %.2f (%.2f to %.2f)" % (c, out[k][c]["mean"], *out[k][c]["ci"]) for c in COLUMNS), "| over settings", {c: ["%.2f" % z for z in v] for c, v in out[k]["smallest_and_largest_setting"].items()}, flush=True)
    json.dump(out, open(target, "w"), indent=1)


if __name__ == "__main__": main(*sys.argv[1:])
