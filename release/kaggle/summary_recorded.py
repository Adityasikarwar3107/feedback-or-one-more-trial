"""Prints the summary numbers of the comparison of language models (PROTOCOL.md, Amendments 1 to 3) and the rows of the tables in Supplementary Note 24.
usage: python summary_recorded.py FOLDER_WITH_JSON_FILES      (config.json, lm_heldout.json and lm_last_two.json; sections on ties and on three instruments if their files exist)"""
import collections, json, os, sys
import numpy as np
has = lambda f: os.path.exists(os.path.join(sys.argv[1], f)); J = lambda f: json.load(open(os.path.join(sys.argv[1], f))); q = lambda x, d=3: ", ".join("%.*f" % (d, z) for z in np.quantile(x, [.1, .5, .9])); M = [1, 3, 5, 9, 15, 25]
def num(x, d=2): s = "%.*f" % (d, x); s = s[1:] if float(s) == 0 and s[0] == "-" else s; return s if s[0] != "-" else "\\(%s\\)" % s
def ci(d, k=2): return "%s (%s to %s)" % (num(d["mean"], k), *[num(z, k) for z in d["ci"]])
def gain(g): return "%.2f (%.2f)" % (np.median(g), max(g)) if len(g) else "--"
def row(*x): print("ROW", " & ".join(map(str, x)) + r"\\")
H, L2, D = J("lm_heldout.json"), J("lm_last_two.json"), J("config.json"); FIX = "feedback never helps"; name = lambda v: FIX if v.startswith("between") else "one instrument dominates" if v.endswith("dominates") else v; judges = sorted({r["judge"] for r in D["dev_rows"]}); tasks = [("gsm8k", D["dev_rows"])] + [(t, x["rows"]) for t, x in H["tasks"].items()]
print("== accuracies"); [print(t, x["items"], " ".join("%s %.3f" % (k, v) for k, v in sorted(x["accuracy"].items(), key=lambda z: -z[1]))) for t, x in H["tasks"].items()]
print("== laws, 10/50/90%: task, pairs, q, e, accuracy of one judgement for each judge; then pairs in which the judge favours the worse model, and the gap")
for t, R in tasks:
    one = [r for r in R if r["judge"] == judges[0]]; row(t, len(one), q([r["q"] for r in one], 2), q([r["e"] for r in one], 2), *[q([r["p1"] for r in R if r["judge"] == j], 2) for j in judges]); print("   below half", {j: sum(r["p1"] <= .5 for r in R if r["judge"] == j) for j in judges}, "gap", q([r["gap"] for r in one]))
print("== votes always report: own law, both tasks (judge, m, inside, one instrument dominates, never helps, helps, gains at 4, 8, 16, 32 slots)"); own = [z for x in H["tasks"].values() for z in x["own"]]; G = []
for j in judges:
    for m in M:
        Z = [z for z in own if (z["judge"], z["m"]) == (j, m)]; c = collections.Counter(name(z["verdict"]) for z in Z); h = [z for z in Z if z["verdict"] == "feedback helps"]; G += [z["gain"]["8"] for z in h]; row(j, m, len(Z) - c["outside"], c["one instrument dominates"], c[FIX], len(h), *[gain([z["gain"][n] for z in h]) for n in ("4", "8", "16", "32")])
c = collections.Counter(name(z["verdict"]) for z in own); print("all", dict(c), "gain at 8 slots: median %.3f max %.3f, at least 0.1: %d, 0.5: %d, 1: %d of %d" % (np.median(G), max(G), *[sum(g >= x for g in G) for x in (.1, .5, 1)], len(G))); [print(t, dict(collections.Counter(name(z["verdict"]) for z in x["own"]))) for t, x in H["tasks"].items()]
r = [z["ratio"] for z in L2["own_law"] if z["ratio"] is not None]; print("q/q_c, 10/50/90%", q(r), "cases", len(r)); used = c["one instrument dominates"] + c[FIX] + c["feedback helps"]; print("shares inside: dominates %.1f%% never %.1f%% helps %.1f%% of %d" % (*[100 * c[k] / used for k in ("one instrument dominates", FIX, "feedback helps")], used))
print("== votes always report: learned designs, both tasks (judge, m, slots, tests in the fixed design, adaptive, fixed, last two, tests only, votes only, fixed minus adaptive, fixed minus last two)")
for x in H["learned"]:
    y = next(z for z in L2["designs"] if (z["judge"], z["m"], z["n"]) == (x["judge"], x["m"], x["n"])); e = x["both"]["mean"]; row(x["judge"], x["m"], x["n"], x["k"], *["%.2f" % z for z in (e["adaptive"], e["fixed"], y["heldout"]["last_two"], e["tests"], e["votes"])], ci(x["both"]["lower"]["adaptive_vs_fixed"]), ci(y["fixed_minus_last_two"]))
if has("lm_ties_heldout.json"):
    T = J("lm_ties_heldout.json"); S = T["own"]; helps = lambda z: z["verdict"].startswith(("feedback helps", "waiting")); judges = sorted({r["group"] for r in T["rows"]}); print("== votes with ties: judge, 10/50/90% of ties, of accuracy without ties")
    for j in judges: R = [r for r in T["rows"] if r["group"] == j]; row(j, q([1 - r["w"] - r["l"] for r in R], 2), q([r["w"] / max(r["w"] + r["l"], 1e-12) for r in R], 2)); [print("   ", t, "ties", q([1 - r["w"] - r["l"] for r in R if r["task"] == t], 2), "accuracy", q([r["w"] / max(r["w"] + r["l"], 1e-12) for r in R if r["task"] == t], 2)) for t in H["tasks"]]
    print("== votes with ties: own law, both tasks (judge, m, median s, inside, one instrument dominates, never helps, helps (waiting optimal), gains at 4, 8, 16 slots, last two, forced choice)")
    for j in judges:
        for m in M:
            Z = [z for z in S if (z["group"], z["m"]) == (j, m)]; h = [z for z in Z if helps(z)]; e = lambda n, k: np.array([z["errors"][n]["fixed"] - z["errors"][n][k] for z in h]); f = [z["errors_ties_broken"]["8"]["adaptive"] - z["errors"]["8"]["adaptive"] for z in Z if z["errors"]]; c = collections.Counter(z["verdict"] for z in Z)
            row(j, m, "%.2f" % np.median([z["s"] for z in Z]), len(f), c["one instrument dominates"], c["fixed schedule is optimal"], "%d (%d)" % (len(h), c["waiting for one report is optimal"]), *[gain(e(n, "adaptive")) for n in ("4", "8", "16")], "%.0f\\%%" % (100 * e("8", "last_two").sum() / e("8", "adaptive").sum()) if h else "--", "%.1f (%.1f)" % (np.median(f), max(f)))
    Z = [z for z in S if z["errors"]]; g = np.array([z["errors"]["8"]["fixed"] - z["errors"]["8"]["adaptive"] for z in Z if helps(z)]); print("all", dict(collections.Counter(z["verdict"] for z in S)), "inside", len(Z), "gain at 8 slots: median %.3f max %.3f, at least 0.1: %d, 0.5: %d, 1: %d of %d" % (np.median(g), g.max(), *[(g >= x).sum() for x in (.1, .5, 1)], len(g)))
    print("== votes with ties: learned designs, both tasks (judge, m, slots, adaptive, fixed, waiting, last two, fixed minus adaptive, fixed minus last two)")
    for x in T["learned"]: row(x["name"], x["m"], x["n"], *["%.2f" % x["error"][k] for k in ("adaptive", "fixed", "waiting", "last_two")], ci(x["difference"]["fixed_minus_adaptive"]), ci(x["difference"]["fixed_minus_last_two"])); print("   ", x["designs"], "learning gain %.3f" % x["learning_gain"])
    m = T["main"]; print("MAIN", m["name"], m["m"], m["difference"]["fixed_minus_adaptive"], "lowers", m["feedback_lowers_misranking"], "negligible", m["negligible"])
if has("lm_menu_heldout.json"):
    T = J("lm_menu_heldout.json"); S = T["own"]; print("== three instruments: own law, both tasks (m, one instrument dominates, feedback helps, open, outside, undominated instruments 1/2/3, then at 4 and 8 slots: gain, share kept by the last slot, value of the third instrument)"); A = []
    for m in M:
        Z = [z for z in S if z["m"] == m]; c = collections.Counter(z["verdict"] for z in Z); u = collections.Counter(z["useful"] for z in Z); h = [z for z in Z if z["verdict"] == "feedback helps"]; e = lambda n, a, b: np.array([z["errors"][n][a] - z["errors"][n][b] for z in h]); A += list(e("8", "fixed", "adaptive")) if h else []
        row(m, c["one instrument dominates"], c["feedback helps"], c["open"], c["outside"], "%d, %d, %d" % (u[1], u[2], u[3]), *[y for n in ("4", "8") for y in ((gain(e(n, "fixed", "adaptive")), "%.0f\\%%" % (100 * e(n, "fixed", "last").sum() / e(n, "fixed", "adaptive").sum()), gain(e(n, "best_pair", "adaptive"))) if h else ("--",) * 3)])
    A = np.array(A); print("all", dict(collections.Counter(z["verdict"] for z in S)), "gain at 8 slots: median %.3f max %.3f, at least 0.1: %d, 0.5: %d, 1: %d of %d" % (np.median(A), A.max(), *[(A >= x).sum() for x in (.1, .5, 1)], len(A)))
    print("== three instruments: learned designs (m, slots, schedule, adaptive, fixed, fixed minus adaptive)"); [row(x["m"], x["n"], x["fixed_schedule"], num(x["error"]["adaptive"]), num(x["error"]["fixed"]), ci(x["difference"])) for x in T["learned"]]; m = T["main"]; print("MAIN", m["m"], m["difference"], "lowers", m["feedback_lowers_misranking"], "negligible", m["negligible"])
