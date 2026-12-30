"""Prints the table rows of the later human evaluations for Supplementary Note 24, after the frozen analysis has been run.   usage: python describe_ratings.py ratings_final.json"""
import collections, json, sys
import numpy as np
C = json.load(open(sys.argv[1])); row = lambda *x: print("ROW", " & ".join(map(str, x)) + r"\\"); num = lambda x: ("%.2f" % x).replace("-0.00", "0.00"); ci = lambda d: "%s (%s to %s)" % (num(d["mean"]), *map(num, d["ci"])); helps = lambda o: o["verdict"].startswith(("feedback helps", "waiting"))
sets = [k for k in C["counts"] if k in C]; Q = lambda x: ", ".join("%.2f" % z for z in np.quantile(x, [.1, .5, .9])); med = lambda x: "%.2f" % np.median(x)
print("== evaluation, systems, pairs, items, ties among the quick comparisons, accuracy of a quick comparison, q, e (10, 50, 90 per cent of the pairs), pairs in which the ratings favour the other system")
for k in (*sets, "all"):
    R = [r for r in C["rows"] if k in (r["task"], "all")]; row(k, len({z for r in R for z in (r["a"], r["b"])}), len(R), "/".join(map(str, sorted({r["items"] for r in R}))), Q([1 - r["w"] - r["l"] for r in R]), Q([r["w"] / (r["w"] + r["l"]) for r in R]), Q([r["q"] for r in R]), Q([r["e"] for r in R]), sum(r["w"] <= r["l"] for r in R))
print("== evaluation, cases, votes better than chance, one instrument dominates, never helps, helps (waiting optimal), median and largest gain at 4, 8, 16 slots, additional slots at 4, 8, 16")
for k in ("all", *sets):
    O = C[k]["own"]; c = collections.Counter(o["verdict"] for o in O); H = [o for o in O if helps(o)]; g = [[o["saved"][n][0] for o in H] for n in ("4", "8", "16")]; row(k, len(O), sum(bool(o["saved"]) for o in O), c["one instrument dominates"], c["fixed schedule is optimal"], "%d (%d)" % (len(H), c["waiting for one report is optimal"]), *["%.2f (%.2f)" % (np.median(x), max(x)) if x else "--" for x in g], *[dict(sorted(collections.Counter(o["saved"][n][1] for o in H).items())) for n in ("4", "8", "16")])
    for o in O:
        if o["saved"] and max(o["saved"][n][1] for n in ("4", "8", "16")) > 1: print("   more than one slot:", o["task"], o["a"], o["b"], "m", o["m"], "law", ["%.4f" % x for x in o["law"]], {n: ["%.4f" % x[0], x[1]] for n, x in o["saved"].items()})
print("== all evaluations by m: m, share of votes that arrive, votes better than chance, one instrument dominates, never helps, helps (waiting optimal), median and largest gain at 4, 8, 16 slots")
for m in sorted({o["m"] for o in C["all"]["own"]}):
    O = [o for o in C["all"]["own"] if o["m"] == m]; c = collections.Counter(o["verdict"] for o in O); H = [o for o in O if helps(o)]; g = [[o["saved"][n][0] for o in H] for n in ("4", "8", "16")]; row(m, "%.2f" % np.median([o["law"][0] for o in O]), sum(bool(o["saved"]) for o in O), c["one instrument dominates"], c["fixed schedule is optimal"], "%d (%d)" % (len(H), c["waiting for one report is optimal"]), *["%.2f (%.2f)" % (np.median(x), max(x)) if x else "--" for x in g])
print("== designs learned on WMT 2020: evaluation, slots, adaptive, fixed, one more slot, better single instrument, fixed minus adaptive, adaptive minus one more")
for k in ("all", *sets):
    for n, x in C[k]["average"].items(): row(k, n, *[num(x["error"][z]) for z in ("adaptive", "fixed", "fixed_plus_1", "single")], ci(x["difference"]["fixed_minus_adaptive"]), ci(x["difference"]["adaptive_minus_fixed_plus_1"]))
print("== the same for every m, eight slots, all evaluations (tests in the fixed schedules with 8, 9, 10 slots)")
for x in C["all"]["learned"]:
    if x["n"] == 8: row(x["m"], x["designs"][0]["confirmations"], *[num(x["error"][z]) for z in ("adaptive", "fixed", "fixed_plus_1", "single")], ci(x["difference"]["fixed_minus_adaptive"]), ci(x["difference"]["adaptive_minus_fixed_plus_1"]))
print("== limit for every way of learning: slots, adaptive, fixed, one more slot, fixed minus adaptive, adaptive minus one more")
for n, x in C["limit"].items(): row(n, *[num(x["error"][z]) for z in ("best_adaptive", "best", "best_plus_1")], ci(x["difference"]["best - best_adaptive"]), ci(x["difference"]["best_adaptive - best_plus_1"]), "even split %s, with one more %s" % (num(x["error"]["even"]), num(x["error"]["even_plus_1"])))
P = C["pilots"]; print("== pilots:", P.get("pairs"), "pairs, at known laws", {k: round(v, 2) for k, v in P.get("at_known_laws", {}).items()}); half = lambda x, a, b: [num(x["error"][a]), num(x["error"][b]), ci(x["difference"]["%s - %s" % (a, b)])]
for M, x in P.get("all_items", {}).items(): row(M, *half(x, "count", "adaptive_count"), *half(x, "table", "adaptive"), "table - count " + ci(x["difference"]["table - count"]))
for z, x in P.get("sizes", {}).items(): row(z, *half(x, "count", "adaptive_count"), *half(x, "table", "adaptive"), "votes turned %.3f" % x["votes_turned"], "no plan %d" % x["pilots_without_a_plan"])
print("DECISIONS", json.dumps(C["decisions"]))
