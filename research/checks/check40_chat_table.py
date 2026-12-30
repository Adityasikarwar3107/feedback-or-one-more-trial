"""Repeats the analysis of protocol_chat from the table of verdicts that is printed in Supplementary Note 24, with the frozen program, and adds which instrument dominates.
usage: python check40_chat_table.py NOTE24.tex OUT.json      (10 to 20 s)"""
import collections, contextlib, io, json, os, sys, tempfile
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.join(here, "..", ".."); sys.path[:0] = [os.path.join(root, d) for d in ("protocol_chat", "protocol_confirm", "protocol_lm", "protocol_human")]

def table(path):
    s = open(path, encoding="utf-8").read(); s = s[s.index("% chat verdicts begin") + 21:s.index("% chat verdicts end")]; R = [[c.strip() for c in l.strip().rstrip("\\").split("&")] for l in s.strip().splitlines()]
    return [(r[0], r[1], *map(int, r[2:])) for r in R]

def main(path, out):
    import chat, confirm as C, lm_core as L, silent as S, silent_analysis as A
    T = table(path); counts = dict(human={}, gpt4_pair={})
    for a, b, *v in T:
        for k, (x, y, t) in (("human", v[:3]), ("gpt4_pair", v[3:])): counts[k]["|".join(sorted((a, b)))] = [x, y, t] if a < b else [y, x, t]
    with tempfile.TemporaryDirectory() as d:
        f, g = os.path.join(d, "counts.json"), os.path.join(d, "chat.json"); json.dump(counts, open(f, "w")); log = io.StringIO()
        with contextlib.redirect_stdout(log): chat.analyse(f, g)
        z = json.load(open(g))
    R = chat.rows(counts); own = []
    for r in R:
        for m in L.M_LIST:
            s, p, q, e = law = A.law(r, m); v, _ = S.verdict(*law); first = s * (2 * p - 1) - q * (1 - 2 * e); own.append((r["a"], r["b"], m, v, "votes" if first > 0 else "tests", 1 - p < e))
    n = collections.Counter((v, k) for *_, v, k, _ in own); single = [r for r in R if r["w"] + r["l"] > 0 and r["l"] / (r["w"] + r["l"]) < r["e"]]
    B = [x for x in z["learned"] if x["n"] == 8]; who = [set(x) for x in B[0]["who"]]; assert len(B) == 6 and all([set(y) for y in x["who"]] == who for x in B); e = [[sum(x["per_row"][i][c] for x in B) / 6 for c in range(len(C.COLUMNS))] for i in range(15)]; w = [i for i, x in enumerate(who) if x == {"Assistant 03", "Assistant 02"}]
    assert len(w) == 1 and abs(sum(x[0] for x in e) / 15 - z["average"]["8"]["error"]["adaptive"]) < 1e-9
    without = {k: round(sum(x[c] for i, x in enumerate(e) if i != w[0]) / 14, 4) for c, k in enumerate(C.COLUMNS)}; share = e[w[0]][0] / sum(x[0] for x in e)
    res = dict(eight_slots_share_of_the_adaptive_error_from_the_misled_pair=round(share, 4), eight_slots_mean_errors_without_it=without, pairs=len(R), cases=len(own), kinds={"%s, larger edge: %s" % k: c for k, c in sorted(n.items())}, outside=sorted({(a, b) for a, b, _, v, *_ in own if v == "outside"}), gpt4_errs_less_often_than_an_expert=len(single),
               tests_better_at=sorted({(a, b, m) for a, b, m, v, k, _ in own if v != "outside" and k == "tests"}), decisions=z["decisions"], average={k: dict(error=x["error"], difference=x["difference"]) for k, x in z["average"].items()})
    json.dump(res, open(out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "average"}, indent=1)); print("\n".join("%s slots: %s | %s" % (k, {a: round(b, 2) for a, b in x["error"].items()}, {a: [round(b["mean"], 2), *[round(c, 2) for c in b["ci"]]] for a, b in x["difference"].items()}) for k, x in res["average"].items()))

if __name__ == "__main__": main(*sys.argv[1:])
