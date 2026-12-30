"""AMENDMENT_3.md: three instruments, the two judges (whose tied items count for nobody) and the test on the reference answers.
usage: python menu_lm.py dev     FIRST/dev     SECOND/dev     config_menu.json
       python menu_lm.py heldout FIRST/heldout SECOND/heldout OUT.json            (once; needs FREEZE_TIES.json)
FIRST holds the files of v9_lm_verdicts, SECOND those of v9_lm_swap."""
import collections, hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import designs as D, lm_core as L, menus as M, silent as S, silent_lm as X
here = os.path.dirname(os.path.abspath(__file__)); SLOTS = (4, 8)

def rows(first, second, task):
    """one row per pair of models: laws of one judged item for every judge, and of the test"""
    R = {}
    for r in X.load(first, second, task): z = R.setdefault((r["a"], r["b"]), dict(task=task, a=r["a"], b=r["b"], gap=r["gap"], q=r["q"], e=r["e"], judges={})); assert (z["q"], z["e"]) == (r["q"], r["e"]); z["judges"][r["group"]] = (r["w"], r["l"])
    return [dict(z, judges=dict(sorted(z["judges"].items()))) for z in R.values()]

def law(r, m):
    """[(availability, error)] of every judge's vote on m items, then of the test; errors are kept away from 0 as in PROTOCOL.md"""
    v = [S.majority(w, l, m) for w, l in r["judges"].values()]; return [(s, max(1 - p, 1e-9)) for s, p in v] + [(r["q"], max(r["e"], 1e-6))]

def own(arg):
    r, m = arg; z = law(r, m); v, inside, useful = M.verdict(z); E = {}
    for n in SLOTS: E[str(n)] = {k: 100 * float(x) for k, x in M.errors(z, n).items()}; E[str(n)]["best_pair"] = 100 * min(float(M.errors(z[:i] + z[i + 1:], n)["adaptive"]) for i in range(3))
    return dict(task=r["task"], a=r["a"], b=r["b"], m=m, law=z, verdict=v, inside=inside, useful=useful, errors=E)

def learned(arg):
    m, n, dev, test = arg; d = M.learn([law(r, m) for r in dev], n); x = 100 * M.evaluate(d, [law(r, m) for r in test]); who = [(r["a"], r["b"]) for r in test]; diff = x[:, 1] - x[:, 0]; ci = D.dyadic(diff, who, sorted({z for q in who for z in q}))
    return dict(m=m, n=n, rows=len(x), fixed_schedule=d["fixed"], learning={k: 100 * v for k, v in d["error"].items()}, learning_gain=100 * (d["error"]["fixed"] - d["error"]["adaptive"]), error=dict(adaptive=float(x[:, 0].mean()), fixed=float(x[:, 1].mean())), difference=dict(mean=float(diff.mean()), ci=ci))

def main(stage, first, second, target):
    for x in (first, second): assert os.path.basename(os.path.normpath(x)) == stage
    if stage == "heldout":
        fr = json.load(open(os.path.join(here, "FREEZE_TIES.json"))); assert not os.path.exists(target), "this analysis has already been run"; assert {"menus.py", "menu_lm.py", "config_menu.json"} <= fr["sha256"].keys(), "FREEZE_TIES.json does not cover this analysis"
        for f, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, f), "rb").read()).hexdigest() == h, f"{f} differs from the frozen file"
    R = [r for t in X.TASKS[stage] for r in rows(first, second, t)]; assert all(len(r["judges"]) == 2 for r in R); dev = R if stage == "dev" else json.load(open(os.path.join(here, "config_menu.json")))["dev_rows"]
    with ProcessPoolExecutor() as pool: A, B = list(pool.map(own, [(r, m) for r in R for m in L.M_LIST], chunksize=8)), list(pool.map(learned, [(m, n, dev, R) for m in L.M_LIST for n in SLOTS]))
    print("judges, in this order:", list(R[0]["judges"]), "| pairs", len(R))
    for m in L.M_LIST:
        Z = [z for z in A if z["m"] == m]; H = [z for z in Z if z["verdict"] == "feedback helps"]; print("m", m, dict(collections.Counter(z["verdict"] for z in Z)), "useful instruments", dict(sorted(collections.Counter(z["useful"] for z in Z).items())), end=" ")
        for n in map(str, SLOTS):
            g = np.array([z["errors"][n]["fixed"] - z["errors"][n]["adaptive"] for z in H]); t = np.array([z["errors"][n]["best_pair"] - z["errors"][n]["adaptive"] for z in H]); k = np.array([z["errors"][n]["fixed"] - z["errors"][n]["last"] for z in H])
            if len(H): print("| %s slots: gain median %.3f max %.3f, at least 0.1: %d, 0.5: %d, 1: %d; kept by the last slot alone %.3f; third instrument lowers the best error by median %.3f max %.3f" % (n, np.median(g), g.max(), *[(g >= x).sum() for x in (.1, .5, 1)], k.sum() / g.sum(), np.median(t), t.max()), end=" ")
        print(flush=True)
    for x in B: print("learned m", x["m"], "n", x["n"], "rows", x["rows"], "schedule", x["fixed_schedule"], {k: round(v, 3) for k, v in x["error"].items()}, "fixed minus adaptive %.3f (%.3f, %.3f)" % (x["difference"]["mean"], *x["difference"]["ci"]), "learning gain %.4f" % x["learning_gain"], flush=True)
    c = [x for x in B if x["n"] == 8]; i = max(range(len(c)), key=lambda i: (round(c[i]["learning_gain"], 9), -i)); lo, hi = c[i]["difference"]["ci"]; best = dict(c[i], feedback_lowers_misranking=lo > 0, negligible=-.5 < lo and hi < .5)
    if stage == "heldout": assert best["m"] == json.load(open(os.path.join(here, "config_menu.json")))["main"]["m"]
    json.dump(dict(main=dict(m=best["m"]), dev_rows=R, dev_table=B) if stage == "dev" else dict(rows=R, own=A, learned=B, main=best), open(target, "w"), indent=1 if stage == "dev" else None); print("MAIN", json.dumps(best))
if __name__ == "__main__": main(*sys.argv[1:5])
