"""Quick ratings and expert panels: see PROTOCOL.md.
usage: python human_verdicts.py collect counts.json [FOLDER]      win and vote counts per pair of systems (downloads the public files, or reads them from FOLDER)
       python human_verdicts.py analyse counts.json OUT.json      parts A and B, computed from the counts alone"""
import collections, csv, hashlib, io, json, os, random, sys, urllib.request
from concurrent.futures import ProcessPoolExecutor
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, "..", "protocol_lm")]
import lm_core as L, designs as D, population as P, last_two as T
WMT = "https://raw.githubusercontent.com/google/wmt-mqm-human-evaluation/main/newstest2020/%s/%s"
SUM = "https://storage.googleapis.com/sfr-summarization-repo-research/model_annotations.aligned.jsonl"
DIMS = ("coherence", "consistency", "fluency", "relevance"); SLOTS = (4, 8, 16); MARGIN = 0.02; SEED = 0x135296c

# ---------------------------------------------------------------- counts
def text(url, folder): return (open(os.path.join(folder, url.split("/")[-1]), encoding="utf-8").read() if folder else urllib.request.urlopen(url).read().decode("utf-8"))

def tally(systems, items, panel, votes):
    """for i<j: items on which the panel prefers i, items on which it prefers j, votes for i in half units, all votes in half units"""
    out = []
    for i, a in enumerate(systems):
        for j in range(i + 1, len(systems)):
            b = systems[j]; w = l = v = t = 0
            for x in items:
                d = panel[a, x] - panel[b, x]; w += d > 1e-9; l += d < -1e-9
                for y, z in votes(a, b, x): v += 2 * (y > z) + (y == z); t += 2
            out.append([i, j, w, l, v, t])
    return dict(systems=systems, items=len(items), pairs=out)

def translation(lang, folder):
    quick, src, skip = collections.defaultdict(dict), {}, 0; clean = lambda z: "".join(z.replace("<v>", "").replace("</v>", "").split())
    for r in filter(None, text(WMT % (lang, f"psqm_newstest2020_{lang}.tsv"), folder).split("\n")[1:]):
        c = r.rstrip("\r").split("\t")
        if len(c) == 8 and c[7].strip().replace(".", "", 1).isdigit() and 0 <= float(c[7]) <= 6: quick[c[0], int(c[3])][c[4]] = float(c[7]); src[int(c[3])] = clean(c[5])
        else: skip += 1
    panel = {}
    for r in text(WMT % (lang, f"mqm_newstest2020_{lang}.avg_seg_scores.tsv"), folder).split("\n")[1:]:
        c = r.split()
        if len(c) == 3 and c[1] not in ("None", "nan"): panel[c[0], int(c[2])] = float(c[1])                          # stored as minus the error score: higher is better
    err, same = collections.defaultdict(lambda: collections.defaultdict(float)), {}                                     # check of the files, see PROTOCOL.md
    for r in filter(None, text(WMT % (lang, f"mqm_newstest2020_{lang}.tsv"), folder).split("\n")[1:]):
        c = r.rstrip("\r").split("\t"); k, v = c[7].lower(), c[8].lower(); same[int(c[3])] = src.get(int(c[3])) == clean(c[5])
        err[c[0], int(c[3])][c[4]] += 25 if k.startswith("non-translation") else 5 if v == "major" else (.1 if "punctuation" in k else 1) if v == "minor" else 0
    near = [abs(sum(e.values()) / len(e) + panel[k]) < 2e-3 for k, e in err.items() if k in panel]; a, b = sum(near) / len(near), sum(same.values()) / len(same)
    print(lang, "quick ratings read", sum(map(len, quick.values())), "skipped", skip, "| published averages", len(panel), "recomputed", round(a, 4), "| same source sentence", round(b, 4), flush=True); assert a >= .9 and b >= .9
    systems = sorted({s for s, _ in panel} & {s for s, _ in quick}); items = sorted(x for x in {x for _, x in panel} if all((s, x) in panel and (s, x) in quick for s in systems))
    votes = lambda a, b, x: [(quick[a, x][k], quick[b, x][k]) for k in sorted(quick[a, x].keys() & quick[b, x].keys())]
    return tally(systems, items, panel, votes)

def summaries(folder):
    R = [json.loads(z) for z in text(SUM, folder).split("\n") if z.strip()]; by = {(r["model_id"], r["id"]): r for r in R}; arts = sorted({i for _, i in by}); systems = sorted(m for m in {m for m, _ in by} if all((m, i) in by for i in arts))
    half = set(random.Random(SEED).sample(arts, len(arts) // 2)); out = {}
    for d in DIMS:
        panel = {k: float(sum(x[d] for x in r["expert_annotations"])) for k, r in by.items()}; quick = {k: [x[d] for x in r["turker_annotations"]] for k, r in by.items()}
        votes = lambda a, b, x: [(y, z) for y in quick[a, x] for z in quick[b, x]]
        for name, items in (("learn", [i for i in arts if i in half]), ("test", [i for i in arts if i not in half])): out[f"{d}/{name}"] = tally(systems, items, panel, votes)
    return out

def collect(target, folder=None):
    C = dict(ende=translation("ende", folder), zhen=translation("zhen", folder), **summaries(folder)); s = json.dumps(C, separators=(",", ":"), sort_keys=True); open(target, "w").write(s)
    print("COUNTS", s, flush=True); print("SHA256", hashlib.sha256(s.encode()).hexdigest(), flush=True)

# ---------------------------------------------------------------- analysis
def rows(name, *parts):
    """p1, q, e for every pair with a clear winner; several parts (halves of the articles) are added up"""
    n = sum(c["items"] for c in parts); S = parts[0]["systems"]; out = []
    for z in zip(*[c["pairs"] for c in parts]):
        i, j = z[0][:2]; w, l, v, t = (sum(x[k] for x in z) for k in (2, 3, 4, 5))
        if abs(w - l) < MARGIN * n: continue
        if w < l: i, j, w, l, v = j, i, l, w, t - v
        out.append(dict(judge=name, a=S[i], b=S[j], gap=(w - l) / n, p1=v / t, q=(w + l) / n, e=l / (w + l)))
    return out

def own(arg):
    r, m = arg; g = {str(n): D.own_gain(r, m, n) for n in L.N_LIST}; name = g["8"][0]; name = "feedback never helps" if name.startswith("between") else name; ratio = T.place(r, m); kept = None
    if name == "feedback helps": assert ratio < 1 + 1e-9; d = P.learn([r], m, 8); f = float(d["fixed_errors"].min()); kept = (f - T.learn_last([r], m, 8)["error"]) / (f - d["adaptive_error"])
    elif ratio is not None: assert ratio >= 1 - 1e-9
    return dict(group=r["judge"], a=r["a"], b=r["b"], m=m, p=L.majority(r["p1"], m), q=r["q"], e=r["e"], verdict=name, ratio=ratio, gain={k: x[2] for k, x in g.items()}, kept=kept)

def learned(arg):
    name, m, n, pairs = arg; X, who, dev = [], [], []                                                                    # pairs: list of (learning rows, test rows)
    for a, b in pairs:
        f, t = P.learn(a, m, n), T.learn_last(a, m, n); X.append(100 * np.column_stack([P.evaluate(f, b), T.evaluate_last(t, b)])); who += [(r["a"], r["b"]) for r in b]; dev.append(100 * (float(f["fixed_errors"].min()) - f["adaptive_error"]))
    x = np.concatenate(X); diff = np.stack([x[:, 1] - x[:, 0], x[:, 1] - x[:, 2]], 1); ci = np.array(D.dyadic(diff, who, sorted({z for q in who for z in q}))).T
    return dict(transfer=name, m=m, n=n, learning_gain=float(np.mean(dev)), rows=len(x), adaptive=float(x[:, 0].mean()), fixed=float(x[:, 1].mean()), last_two=float(x[:, 2].mean()),
                fixed_minus_adaptive=dict(mean=float(diff[:, 0].mean()), ci=ci[0].tolist()), fixed_minus_last_two=dict(mean=float(diff[:, 1].mean()), ci=ci[1].tolist()))

def analyse(source, target):
    C = json.load(open(source)); G = dict(ende=rows("ende", C["ende"]), zhen=rows("zhen", C["zhen"]), **{d: rows(d, C[d + "/learn"], C[d + "/test"]) for d in DIMS}); q3 = lambda x: "/".join("%.3f" % z for z in np.quantile(x, [.1, .5, .9]))
    for k, R in G.items(): print(k, "pairs", len(R), "10/50/90%: p1", q3([r["p1"] for r in R]), "| q", q3([r["q"] for r in R]), "| e", q3([r["e"] for r in R]), flush=True)
    half = [(rows(d, C[d + "/learn"]), rows(d, C[d + "/test"])) for d in DIMS]; jobs = [(t, m, n, p) for t, p in (("translation", [(G["ende"], G["zhen"])]), ("summaries", half)) for m in L.M_LIST for n in SLOTS]
    with ProcessPoolExecutor() as pool: A = list(pool.map(own, [(r, m) for R in G.values() for r in R for m in L.M_LIST], chunksize=16)); B = list(pool.map(learned, jobs))
    for name, keys in (("translation", ("ende", "zhen")), ("summaries", DIMS)):
        for m in L.M_LIST:
            Z = [z for z in A if z["group"] in keys and z["m"] == m]; h = [z for z in Z if z["verdict"] == "feedback helps"]; g = [z["gain"]["8"] for z in h]
            print(name, "m", m, dict(collections.Counter(z["verdict"] for z in Z)), "| gain at 8 slots, median and max: %.3f %.3f | kept by the last two, median %.3f" % (np.median(g), max(g), np.median([z["kept"] for z in h])) if h else "", flush=True)
    main = {}
    for t in ("translation", "summaries"):
        best = max((x for x in B if x["transfer"] == t and x["n"] == 8), key=lambda x: (round(x["learning_gain"], 9), -x["m"])); lo, hi = best["fixed_minus_adaptive"]["ci"]; main[t] = dict(best, feedback_lowers_misranking=lo > 0, negligible=-.5 < lo and hi < .5); print("MAIN", t, json.dumps(main[t]), flush=True)
    json.dump(dict(own=A, learned=B, main=main), open(target, "w"))

if __name__ == "__main__": {"collect": collect, "analyse": analyse}[sys.argv[1]](*sys.argv[2:])
