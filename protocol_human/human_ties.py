"""AMENDMENT_1.md: quick ratings whose ties are reported.
usage: python human_ties.py collect counts_ties.json [FOLDER] [SHA256 of the counts of the first analysis]
       python human_ties.py analyse counts_ties.json OUT.json"""
import hashlib, json, os, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, "..", "protocol_lm")]
import human_verdicts as H, silent_analysis as A, lm_core as L
FIRST = "462102f6b7ed24a05eae33e877f0e84e4dc46657dae05520a8f683eda8eba31f"; first_tally = H.tally

def tally(systems, items, panel, votes):
    """the counts of the first analysis, and as a seventh entry the number of tied comparisons"""
    out = first_tally(systems, items, panel, votes)
    for z in out["pairs"]: a, b = systems[z[0]], systems[z[1]]; z.append(sum(x == y for i in items for x, y in votes(a, b, i)))
    return out

def collect(target, folder=None, sha=FIRST):
    H.tally = tally; C = dict(ende=H.translation("ende", folder or None), zhen=H.translation("zhen", folder or None), **H.summaries(folder or None)); dump = lambda x: json.dumps(x, separators=(",", ":"), sort_keys=True); s = dump(C)
    old = dump({k: dict(v, pairs=[z[:6] for z in v["pairs"]]) for k, v in C.items()}); h = hashlib.sha256(old.encode()).hexdigest(); print("counts of the first analysis reproduced:", h == sha, flush=True); assert h == sha
    open(target, "w").write(s); print("COUNTS", s, flush=True); print("SHA256", hashlib.sha256(s.encode()).hexdigest(), flush=True)

def rows(name, *parts):
    """one row per pair with a clear winner, seen from the better system"""
    n = sum(c["items"] for c in parts); S = parts[0]["systems"]; out = []
    for z in zip(*[c["pairs"] for c in parts]):
        i, j = z[0][:2]; w, l, v, t, c = (sum(x[k] for x in z) for k in (2, 3, 4, 5, 6)); t //= 2; a = (v - c) // 2; b = t - a - c             # votes in half units: v = 2 a + c
        if abs(w - l) < H.MARGIN * n: continue
        if w < l: i, j, w, l, a, b = j, i, l, w, b, a
        out.append(dict(group=name, a=S[i], b=S[j], gap=(w - l) / n, w=a / t, l=b / t, q=(w + l) / n, e=l / (w + l)))
    return out

def analyse(source, target):
    import numpy as np
    C = json.load(open(source)); G = dict(ende=rows("ende", C["ende"]), zhen=rows("zhen", C["zhen"]), **{d: rows(d, C[d + "/learn"], C[d + "/test"]) for d in H.DIMS}); q3 = lambda x: "/".join("%.3f" % z for z in np.quantile(x, [.1, .5, .9]))
    for k, R in G.items(): print(k, "pairs", len(R), "10/50/90%: ties", q3([1 - r["w"] - r["l"] for r in R]), "| accuracy of a rating that is not a tie", q3([r["w"] / (r["w"] + r["l"]) for r in R]), "| q", q3([r["q"] for r in R]), "| e", q3([r["e"] for r in R]), flush=True)
    half = [(rows(d, C[d + "/learn"]), rows(d, C[d + "/test"])) for d in H.DIMS]; jobs = [(t, m, n, p) for t, p in (("translation", [(G["ende"], G["zhen"])]), ("summaries", half)) for m in L.M_LIST for n in A.SLOTS]
    own, res = A.run([r for R in G.values() for r in R], jobs); A.show(own, res, [("translation", ("ende", "zhen")), ("summaries", H.DIMS)] + [(k, (k,)) for k in G]); main = {t: A.main_row(res, [t]) for t in ("translation", "summaries")}
    for t, x in main.items(): print("MAIN", t, json.dumps(x), flush=True)
    json.dump(dict(rows=G, own=own, learned=res, main=main), open(target, "w"))
if __name__ == "__main__": {"collect": collect, "analyse": analyse}[sys.argv[1]](*sys.argv[2:])
