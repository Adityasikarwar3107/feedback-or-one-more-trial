"""Development stage of the language-model comparison.  Reads the GSM8K ("dev") files only and never opens the held-out folder.
usage: python stage_dev.py FOLDER_WITH_DEV_FILES [OUT_JSON]
Prints what is needed to fix the held-out protocol: accuracies, instrument laws, verdicts of Theorem 3 and calibration candidates."""
import json, os, sys, collections
import numpy as np
import lm_core as L
folder = sys.argv[1]; assert os.path.basename(os.path.normpath(folder)) == "dev"
G, V = L.load(folder, "gsm8k"); rows = L.pair_rows(G, V); judges = sorted(V); q3 = lambda x: "/".join("%.3f" % z for z in np.quantile(x, [.1, .5, .9]))
print("items", len(next(iter(G.values()))), "| accuracy", {k: round(float(v.mean()), 3) for k, v in sorted(G.items(), key=lambda z: -z[1].mean())})
print("pairs per judge", {j: sum(r["judge"] == j for r in rows) for j in judges}, "of", len(G) * (len(G) - 1) // 2, "| margin", L.MARGIN)
one = [r for r in rows if r["judge"] == judges[0]]
print("10/50/90% over pairs: gap", q3([r["gap"] for r in one]), "| q", q3([r["q"] for r in one]), "| e", q3([r["e"] for r in one]))
out = dict(rows=rows, table=[])
for j in judges:
    R = [r for r in rows if r["judge"] == j]; print("judge", j, "p1", q3([r["p1"] for r in R]), "| below one half:", sum(r["p1"] <= .5 for r in R))
    for m in L.M_LIST:
        c = collections.Counter(); g = {n: [] for n in L.N_LIST}; lead = []
        for r in R:
            p = L.majority(r["p1"], m); name, x = L.rule(p, r["q"], r["e"]); c[name] += 1; lead.append(x)
            for n in (4, 8, 16):
                if name == "feedback helps":
                    use, W, k = L.design(p, r["q"], r["e"], n); u, v = np.log(p / (1 - p)), np.log((1 - r["e"]) / r["e"])
                    g[n].append(100 * (L.fixed_errors(p, r["q"], r["e"], n).min() - float(L.propagate(use, W, n, [p], [r["q"]], [r["e"]], u, v)[0])))
        pm = [L.majority(r["p1"], m) for r in R]; row = dict(judge=j, m=m, verdicts=dict(c), p10=float(np.quantile(pm, .1)), p25=float(np.quantile(pm, .25)), p50=float(np.median(pm)),
            gain={n: [float(np.median(x)), float(np.max(x))] if x else None for n, x in g.items()}); out["table"].append(row)
        print("  m=%2d" % m, "p_m 10/25/50%%: %.3f %.3f %.3f" % (row["p10"], row["p25"], row["p50"]), dict(c), "| best possible gain, median and max (pp):", {n: tuple(round(z, 2) for z in x) for n, x in row["gain"].items() if x})
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], "w"))
