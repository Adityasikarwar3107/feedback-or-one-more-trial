"""Prints the tables of the confirmatory study for Supplementary Note 24, after the frozen analysis has been run.   usage: python describe_confirm.py NEW_RUN/heldout confirm.json"""
import collections, glob, gzip, json, sys
import numpy as np
folder, target = sys.argv[1:3]; C = json.load(open(target)); q = lambda x, d=2: ", ".join("%.*f" % (d, z) for z in np.quantile(x, [.1, .5, .9])); M = [1, 3, 5, 9, 15, 25]; row = lambda *x: print("ROW", " & ".join(map(str, x)) + r"\\")
G = collections.defaultdict(dict)
for f in glob.glob(folder + "/gen_*.json.gz"): d = json.load(gzip.open(f, "rt")); G[d["model"].split("/")[-1]][f.replace("\\", "/").split("/")[-1].split("_")[1]] = (np.mean([bool(r["ok"]) for r in d["rows"]]), len(d["rows"]))
tasks = ("svamp", "mmlu"); print("== accuracies (model, SVAMP, MMLU), items", {t: sorted({v[t][1] for v in G.values()}) for t in tasks}, "models", len(G)); [row(k, *["%.3f" % v[t][0] for t in tasks]) for k, v in sorted(G.items(), key=lambda z: -np.mean([z[1][t][0] for t in tasks]))]
R = C["rows"]; judges = sorted({r["group"] for r in R}); print("== pairs with a gap of at least 0.02", {t: sum(r["task"] == t and r["group"] == judges[0] for r in R) for t in tasks})
print("== tests: task, q, e (10, 50, 90 per cent of the pairs)"); [row(t, q([r["q"] for r in R if r["task"] == t and r["group"] == judges[0]]), q([r["e"] for r in R if r["task"] == t and r["group"] == judges[0]])) for t in tasks]
print("== judges: judge, task, share of ties, accuracy without ties, pairs in which the judge favours the worse model")
for j in judges:
    for t in (*tasks, "both"): Z = [r for r in R if r["group"] == j and t in (r["task"], "both")]; row(j, t, q([1 - r["w"] - r["l"] for r in Z]), q([r["w"] / max(r["w"] + r["l"], 1e-12) for r in Z]), "%d of %d" % (sum(r["w"] <= r["l"] for r in Z), len(Z)))
helps = lambda o: o["verdict"].startswith(("feedback helps", "waiting")); gain = lambda g: "%.2f (%.2f)" % (np.median(g), max(g)) if len(g) else "--"
for block, name in (("both", "judges asked in both orders"), ("asked_once", "judges asked once")):
    O = C[block]["own"]; print("== each pair at its own law,", name, "(judge, m, median s, inside, one instrument dominates, never helps, helps (waiting optimal), gain at 4, 8, 16 slots, cases in which one more slot is not enough at 8 slots)")
    for j in judges:
        for m in M:
            Z = [o for o in O if (o["group"], o["m"]) == (j, m)]; c = collections.Counter(o["verdict"] for o in Z); h = [o for o in Z if helps(o)]; row(j, m, "%.2f" % np.median([o["law"][0] for o in Z]), sum(bool(o["saved"]) for o in Z), c["one instrument dominates"], c["fixed schedule is optimal"], "%d (%d)" % (len(h), c["waiting for one report is optimal"]), *[gain([o["saved"][n][0] for o in h]) for n in ("4", "8", "16")], sum(o["saved"]["8"][1] > 1 for o in h))
    for o in O:
        if o["saved"] and o["saved"]["8"][1] > 1: print("   more than one slot:", o["task"], o["group"], o["a"], o["b"], "m", o["m"], "law", ["%.4f" % x for x in o["law"]], "saved", {n: ["%.3f" % x[0], x[1]] for n, x in o["saved"].items()})
print("== learned designs (m, tests in the fixed schedule with 8 slots, adaptive, fixed, one more slot, better single instrument, fixed minus adaptive, adaptive minus one more)"); num = lambda x: ("%.2f" % x).replace("-0.00", "0.00"); ci = lambda d: "%s (%s to %s)" % (num(d["mean"]), *map(num, d["ci"]))
for b in ("both", *tasks, "asked_once"):
    for x in C[b]["learned"]:
        if x["n"] == 8: row(b, x["name"], x["m"], x["designs"][0]["confirmations"][0], *[num(x["error"][k]) for k in ("adaptive", "fixed", "fixed_plus_1", "single")], ci(x["difference"]["fixed_minus_adaptive"]), ci(x["difference"]["adaptive_minus_fixed_plus_1"]))
    for n, x in C[b]["average"].items(): row(b, "average", n, *[num(x["error"][k]) for k in ("adaptive", "fixed", "fixed_plus_1", "single")], ci(x["difference"]["fixed_minus_adaptive"]), ci(x["difference"]["adaptive_minus_fixed_plus_1"]), ci(x["difference"]["single_minus_fixed"]), ci(x["difference"]["mixing_minus_feedback"]))
