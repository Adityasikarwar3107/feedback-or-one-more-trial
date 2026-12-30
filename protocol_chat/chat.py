"""The analysis of PROTOCOL.md in this folder.   usage: python chat.py collect COUNTS.json [ROWS.json]      python chat.py analyse COUNTS.json OUT.json
collect reads the public verdicts (or, for tests, a file with rows of the same form) and keeps only numbers of verdicts per pair of models"""
import collections, hashlib, itertools, json, os, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_confirm", "protocol_lm", "protocol_human")]
NAME, SPLITS, MARGIN = "lmsys/mt_bench_human_judgments", ("human", "gpt4_pair"), .02

def tally(rows):
    """'a|b' with a < b -> [verdicts for a, verdicts for b, ties]"""
    out = {}
    for r in rows:
        a, b = r["model_a"], r["model_b"]; k = "|".join(sorted((a, b))); z = out.setdefault(k, [0, 0, 0]); w = {"model_a": a, "model_b": b}.get(r["winner"]); z[2 if w is None else int(w == max(a, b))] += 1
    return dict(sorted(out.items()))

def collect(target, source=None):
    if source: D = json.load(open(source))
    else:
        from datasets import load_dataset
        D = {k: [dict(r) for r in load_dataset(NAME, split=k).select_columns(["question_id", "turn", "model_a", "model_b", "winner"])] for k in SPLITS}
    for k in SPLITS: print(k, "rows", len(D[k]), "labels", dict(collections.Counter(r["winner"] for r in D[k])), "items", len({(r["question_id"], r["turn"]) for r in D[k]}), "models", sorted({r[c] for r in D[k] for c in ("model_a", "model_b")}), flush=True)
    s = json.dumps({k: tally(D[k]) for k in SPLITS}, sort_keys=True, separators=(",", ":")); open(target, "w").write(s); print("COUNTS", s); print("SHA256", hashlib.sha256(s.encode()).hexdigest(), flush=True)

def rows(C):
    """one row per pair with a clear winner, seen from the better model; w, l: verdicts of GPT-4 for and against it; q, e: availability and error of a verdict of a human expert"""
    out = []
    for k in sorted(C["human"]):
        a, b = k.split("|"); x, y, t = C["human"][k]; n = x + y + t; u, v, z = C["gpt4_pair"][k]; m = u + v + z
        if abs(x - y) < MARGIN * n: continue
        if x < y: a, b, x, y, u, v = b, a, y, x, v, u
        out.append(dict(group="chat", a=a, b=b, gap=(x - y) / n, w=u / m, l=v / m, q=(x + y) / n, e=y / (x + y), human=n, gpt4=m))
    return out

def parts(R): return [([r for r in R if not {r["a"], r["b"]} & {t["a"], t["b"]}], [t]) for t in R]

def analyse(source, target):
    import confirm as C
    assert not os.path.exists(target), "the analysis has already been run"; R = rows(json.load(open(source))); P = parts(R); print("pairs", len(R), "| pairs without a common model", [len(a) for a, _ in P])
    for r in R: print("%-18s better than %-18s by %5.1f%% of %d verdicts | GPT-4 for %.3f against %.3f | expert reports %.3f errs %.3f" % (r["a"], r["b"], 100 * r["gap"], r["human"], r["w"], r["l"], r["q"], r["e"]))
    out = C.run("chat models, GPT-4 and human experts", R, {"chat": P}); n, x = out["summary"]["8"], out["average"]["8"]["difference"]
    out["decisions"] = dict(C1_one_is_enough_in_at_least_95_per_cent=bool(n["one_is_enough"] >= .95) if n["helps"] else None, C1_share=n.get("one_is_enough"), C1_cases=n["helps"], C2_nine_fixed_slots_better_than_eight_adaptive=x["adaptive_minus_fixed_plus_1"]["mean"] > 0)
    json.dump(dict(out, rows=R), open(target, "w")); print("DECISIONS", json.dumps(out["decisions"], indent=1), flush=True)

if __name__ == "__main__": {"collect": collect, "analyse": analyse}[sys.argv[1]](*sys.argv[2:])
