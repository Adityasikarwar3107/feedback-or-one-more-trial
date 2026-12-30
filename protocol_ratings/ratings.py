"""One more trial instead of feedback, for human raters: seven later evaluations of machine translation (WMT 2022 to 2024).  Analysis of PROTOCOL.md in this folder, with the engines of protocol_lm, protocol_human, protocol_confirm and protocol_pilot.
usage: python ratings.py layout [FOLDER]                                        numbers of systems, documents, segments and raters; prints nothing about the scores
       python ratings.py final human_counts_ties.json OUT.json [FOLDER]         (once; needs FREEZE.json; reads the public files from the web, or from FOLDER)
A quick rating is a number from 0 to 100 that one person gave to one translated segment.  The expert score of a segment is minus the weighted number of the errors that were marked in it (mean over the raters).
An item is one segment of the test set.  A pair of systems is compared on all items for which both systems have a quick rating and an expert score."""
import collections, csv, hashlib, html, io, json, os, re, sys, time, unicodedata, urllib.request
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm", "protocol_human", "protocol_pilot")]
G, W = "https://raw.githubusercontent.com/google/wmt-mqm-human-evaluation/main/", "https://raw.githubusercontent.com/wmt-conference/"
QUICK = {2022: [W + "wmt22-news-systems/main/humaneval/DA%2BSQM/scores/WMT22.Appraise.DocLvl.20221107.filtered.csv"], 2023: [W + "wmt23-news-systems/master/humaneval/DA%2BSQM/WMT23.scores_all.csv"], 2024: [W + "wmt24-news-systems/main/humeval/esa_generalMT2024_wave%d.csv" % i for i in range(4)]}
EXPERT = {"%d %s-%s" % (y, p[:2], p[2:]): (y, p, G + "generalMT%d/%smqm_generalMT%d_%s.tsv" % (y, p + "/" if y < 2024 else "", y, p)) for y, p in ((2022, "ende"), (2022, "enru"), (2022, "enzh"), (2022, "zhen"), (2023, "ende"), (2023, "zhen"), (2024, "enes"))}
CODE = dict(en="eng", de="deu", ru="rus", zh="zho", es="spa"); MARGIN, MIN_ITEMS = .02, 50

# ---------------------------------------------------------------- reading
def text(url, folder=None): return open(os.path.join(folder, url.split("/")[-1]), encoding="utf-8").read() if folder else urllib.request.urlopen(url).read().decode("utf-8")
def plain(name): return re.sub(r"[^a-z0-9]", "", re.sub(r"\.(en|de|ru|zh|es)$", "", name).lower().replace("human", ""))                          # names of the systems without case, punctuation, language suffix and the word human

def quick(year, folder=None):
    """language pair -> {(system, document, number of the segment): {person: score}}; ratings of single segments from the main task without fillers and controls, the last one if a person changed a rating"""
    out = collections.defaultdict(dict); last = {}
    for u in QUICK[year]:
        for c in csv.reader(io.StringIO(text(u, folder))):
            if len(c) < 11 or c[3] != "TGT" or c[8] != "False" or "tutorial" in c[1] or "#" in c[7]: continue
            k, t = (plain(c[1]), c[7], int(c[2])), float(c[-1])
            if t > last.get((c[4], c[5], k, c[0]), -1): last[c[4], c[5], k, c[0]] = t; out[c[4], c[5]].setdefault(k, {})[c[0]] = float(c[6])
    return out

NAMES = dict(system=("system", "system_id"), doc=("doc", "document_id"), seg=("docSegId", "doc_segment_id", "doc_id"), glob=("globalSegId", "seg_id"), rater=("rater", "rater_id"), source=("source",), category=("category",), severity=("severity",))
def weight(category, severity):
    """major and critical errors 5, minor ones 1, minor punctuation 0.1, segments that are no translation 25; errors of the source text do not count"""
    if "non-translation" in category or "non_translation" in category: return 25.
    if category.startswith("source") or "reinterpretation" in category: return 0.
    return 5. if severity in ("major", "critical") else (.1 if "punctuation" in category else 1.) if severity == "minor" else 0.

def clean(z): return re.sub(r"\W+", "", unicodedata.normalize("NFKC", html.unescape(re.sub(r"</?v>", "", z))).lower())                                   # letters and digits of a text
def expert(url, folder=None):
    """{(system, document, (number in the document, number in the file)): {rater: weighted errors}}, {(document, numbers): source text}, lines whose number of fields differs from the usual one, counts of the severities"""
    lines = [z.rstrip("\r").split("\t") for z in text(url, folder).split("\n") if z.strip()]; head = lines[0]; at = {k: next((head.index(n) for n in names if n in head), None) for k, names in NAMES.items()}; usual = collections.Counter(map(len, lines[1:])).most_common(1)[0][0]
    out, source, kinds = collections.defaultdict(lambda: collections.defaultdict(float)), {}, collections.Counter()
    for c in lines[1:]:
        if len(c) != usual: continue
        g = lambda k: c[at[k]] if at[k] is not None else "0"; n = int(g("seg")), int(g("glob")); kinds[g("severity").lower()] += 1; source[g("doc"), n] = clean(g("source")); out[plain(g("system")), g("doc"), n][g("rater")] += weight(g("category").lower(), g("severity").lower())
    return out, source, sum(len(c) != usual for c in lines[1:]), kinds

def official(y, p, folder=None):
    """document -> source texts of its segments, in the order of the official test set"""
    out = {}
    for d in re.finditer(r"<doc\b([^>]*)>(.*?)</doc>", text(W + "wmt%d-news-systems/%s/xml/wmttest%d.%s-%s.all.xml" % (y % 100, "master" if y == 2023 else "main", y, p[:2], p[2:]), folder), re.S):
        name = html.unescape(re.search(r'\bid="([^"]*)"', d[1])[1]); t = [clean(z) for z in re.findall(r"<seg\b[^>]*>(.*?)</seg>", re.search(r"<src\b.*?</src>", d[2], re.S)[0], re.S)]; assert name not in out; out[name] = t
    return out

def title(d, D):
    """name of a document in the official test set: the same, or the same without its language pair and its domain"""
    b = d.split(":")[0]; return next((z for z in [d, b] + [b[i + 1:] for i, c in enumerate(b) if c == "_"] if z in D), None)

def place(D, segments, share):
    """finds how the segments (document, numbers) of a file are numbered: in the document or in the file, and with which shift (-2 to 2).  share(position) is the share of the file that fits the official test set if position(document, numbers) gives document and number of a segment there.
    The program stops unless one choice fits 90% and all choices that lead to other segments less than 80%"""
    order = [(d, k + 1) for d, t in D.items() for k in range(len(t))]
    def position(i, o):
        def f(d, n):
            n = n[i] + o; z = (d, n) if i == 0 else order[n - 1] if 0 < n <= len(order) else (None, 0); return z if z[0] == d and d in D and 0 < z[1] <= len(D[d]) else None
        return f
    fit = sorted(((share(position(i, o)), -abs(o), i, o) for i in range(2) for o in range(-2, 3)), reverse=True); same = lambda z: [position(*z[2:])(*k) for k in segments]; best = same(fit[0]); other = next(z for z in fit[1:] if same(z) != best); assert fit[0][0] >= .9 and other[0] < .8, fit[:4]
    return position(*fit[0][2:]), "%s, shift %d, fits %.3f, next best %.3f" % (("in the document", "in the file")[fit[0][2]], fit[0][3], fit[0][0], other[0])

def read(key, Q, folder=None):
    """systems, and for every system {item: {person: quick score}} and {item: expert score}; an item is a document and the number of the segment in the official test set"""
    y, p, url = EXPERT[key]; D = official(y, p, folder); q = Q[y][CODE[p[:2]], CODE[p[2:]]]; x, source, bad, kinds = expert(url, folder); by = collections.defaultdict(set); known = {z: title(z[0], D) for z in source}; there = [z for z in source if known[z]]
    for k in q: by[k[1]].add(k[2])
    at, one = place(D, [(d, (n, n)) for d, v in by.items() for n in sorted(v)], lambda f: sum(all(f(d, (n, n)) for n in v) for d, v in by.items()) / len(by))                                                        # quick ratings: documents all of whose numbers exist
    to, two = place(D, [(known[k], k[1]) for k in there], lambda f: sum(D[z[0]][z[1] - 1] == source[k] for k in there if (z := f(known[k], k[1]))) / len(there))                             # expert file: segments with the same source text
    common = sorted({k[0] for k in q} & {k[0] for k in x}); R, S, lost = {s: {} for s in common}, {s: {} for s in common}, 0
    for k, v in q.items():
        z = at(k[1], (k[2], k[2])); lost += z is None
        if z and k[0] in R: R[k[0]][z] = v
    for k, v in x.items():
        z = known[k[1:]] and to(known[k[1:]], k[2])
        if z and k[0] in S and D[z[0]][z[1] - 1] == source[k[1:]]: assert z not in S[k[0]]; S[k[0]][z] = -sum(v.values()) / len(v)
    return common, R, S, dict(documents=len(D), documents_quick=len(by), documents_expert=len({z[0] for z in there}), unknown_documents_expert=len({z[0] for z in source if not known[z]}), quick_numbers=one, expert_numbers=two, quick_ratings_without_a_segment=lost, lines_left_out=bad, kinds=dict(kinds),
                               only_quick=sorted({k[0] for k in q} - set(common)), only_expert=sorted({k[0] for k in x} - set(common)), people=len({z for v in q.values() for z in v}), experts=len({z for v in x.values() for z in v}))

def votes(u, v):
    """comparisons of the quick ratings of two translations of the same item: by the same people if somebody rated both, otherwise by all pairs of people"""
    both = sorted(u.keys() & v.keys()); return [(u[z], v[z]) for z in both] if both else [(a, b) for a in u.values() for b in v.values()]

def tally(common, R, S):
    """for i<j: number of items, items on which the experts prefer i and j, expected number of items on which a quick rating prefers i and j, items with a person who rated both"""
    out = []
    for i, j in combinations(range(len(common)), 2):
        a, b = common[i], common[j]; items = sorted(R[a].keys() & R[b].keys() & S[a].keys() & S[b].keys()); w = l = u = v = same = 0
        for z in items:
            d = S[a][z] - S[b][z]; w += d > 1e-9; l += d < -1e-9; c = votes(R[a][z], R[b][z]); u += sum(x > y for x, y in c) / len(c); v += sum(x < y for x, y in c) / len(c); same += bool(R[a][z].keys() & R[b][z].keys())
        out.append([i, j, len(items), w, l, round(u, 9), round(v, 9), same])
    return dict(systems=common, pairs=out)

def complete(common, R, S):
    """the systems and items for the pilots: items with both kinds of ratings for all systems, after systems with less than half of the largest number of items have been left out"""
    n = {s: len(R[s].keys() & S[s].keys()) for s in common}; keep = [s for s in common if n[s] >= max(n.values()) / 2]; return keep, sorted(set.intersection(*[R[s].keys() & S[s].keys() for s in keep]))

def layout(folder=None):
    Q = {y: quick(y, folder) for y in QUICK}
    for key in EXPERT:
        try: common, R, S, note = read(key, Q, folder)
        except AssertionError as z: print("\nSET", key, "not read:", z, flush=True); continue
        c = tally(common, R, S)["pairs"]; n = [z[2] for z in c]; keep, items = complete(common, R, S); per = collections.Counter(len(v) for s in common for v in R[s].values())
        print("\nSET", key, "|", len(common), "systems", common, "|", note); print("   items for a pair: smallest %d median %d largest %d" % (min(n), np.median(n), max(n)), "| share rated by one person for both systems %.3f" % (sum(z[7] for z in c) / max(sum(n), 1)), "| quick ratings of one translation", dict(sorted(per.items())), "| items with all ratings %d for %d systems" % (len(items), len(keep)), flush=True)

# ---------------------------------------------------------------- analysis
def rows(key, c):
    """one row per pair with at least MIN_ITEMS items and a clear winner, seen from the system that the experts prefer on more items"""
    out = []
    for i, j, n, w, l, u, v, _ in c["pairs"]:
        if n < MIN_ITEMS or abs(w - l) < MARGIN * n: continue
        if w < l: i, j, w, l, u, v = j, i, l, w, v, u
        out.append(dict(group="raters", task=key, a=key + "/" + c["systems"][i], b=key + "/" + c["systems"][j], items=n, gap=(w - l) / n, w=u / n, l=v / n, q=(w + l) / n, e=l / (w + l)))
    return out

def source(key, common, R, S):
    """input of pilot.pilots: names, score[system, item], votes[a, b, item], test pairs (all pairs of these systems on these items)"""
    keep, items = complete(common, R, S); k = len(keep); score = np.array([[S[s][z] for z in items] for s in keep]); win, total = np.zeros((2, k, k, len(items)))
    for i, j in combinations(range(k), 2):
        for t, z in enumerate(items): c = votes(R[keep[i]][z], R[keep[j]][z]); win[i, j, t] = sum(x > y for x, y in c) / len(c); win[j, i, t] = sum(x < y for x, y in c) / len(c); total[i, j, t] = total[j, i, t] = 1
    T = [r for r in rows(key, tally(keep, {s: {z: R[s][z] for z in items} for s in keep}, {s: {z: S[s][z] for z in items} for s in keep}))]; return [key + "/" + s for s in keep], score, {"raters": (win, total)}, T, True

def decisions(out):
    """the predictions of PROTOCOL.md; anything that is missing counts as failed"""
    up = lambda d: d["ci"][0] > 0; down = lambda d: d["ci"][1] < 0; a = lambda: out["all"]["average"]["8"]["difference"]; one = lambda: out["all"]["summary"]["8"]; g = lambda M_, k: out["pilots"]["all_items"][str(M_)]["difference"][k]
    f = dict(R1=lambda: one()["helps"] > 0 and one()["one_is_enough"] >= .95, R2=lambda: up(a()["adaptive_minus_fixed_plus_1"]), R3=lambda: -.5 < a()["fixed_minus_adaptive"]["ci"][0] and a()["fixed_minus_adaptive"]["ci"][1] < .5, R4=lambda: up(out["limit"]["8"]["difference"]["best_adaptive - best_plus_1"]),
             R5=lambda: all(down(g(M_, k)) for M_ in (3, 4) for k in ("count - adaptive_count", "table - adaptive"))); d = {}
    for k, h in f.items():
        try: d[k] = bool(h())
        except (KeyError, IndexError, TypeError): d[k] = False
    return d

def analyse(data, first):
    """data: evaluation -> output of read(); first: the recorded counts of the ratings of WMT 2020"""
    import confirm as C, pilot as P, human_ties as H, lm_core as L
    counts = {k: tally(*v[:3]) for k, v in data.items()}; new = {k: rows(k, c) for k, c in counts.items()}; new = {k: v for k, v in new.items() if v}; every = [r for v in new.values() for r in v]; old = H.rows("ende", first["ende"]) + H.rows("zhen", first["zhen"]); q3 = lambda x: "/".join("%.3f" % z for z in np.quantile(x, [.1, .5, .9]))
    for k, v in new.items(): print(k, "pairs", len(v), "of", len(counts[k]["pairs"]), "| items", q3([r["items"] for r in v]), "| ties", q3([1 - r["w"] - r["l"] for r in v]), "| accuracy of a rating that is not a tie", q3([r["w"] / (r["w"] + r["l"]) for r in v]), "| q", q3([r["q"] for r in v]), "| e", q3([r["e"] for r in v]), flush=True)
    out = dict(all=C.run("all evaluations", every, {"translations": [(old, every)]}))
    for k, v in new.items(): out[k] = C.run(k, v, {"translations": [(old, v)]})
    with ProcessPoolExecutor() as pool: R = list(pool.map(P.reference, [("translations", m, n, [(old, every)]) for m in L.M_LIST for n in P.SIZES]))
    out["limit"] = {str(n): P.summary(R, n, "all evaluations") for n in P.SIZES}; use = [z for z in (source(k, *v[:3]) for k, v in data.items()) if len(z[0]) >= 8 and z[1].shape[1] >= 100 and z[3]]; print("evaluations with complete ratings:", [(z[0][0].split("/")[0], len(z[0]), z[1].shape[1], len(z[3])) for z in use], flush=True)
    out["pilots"] = P.pilots("human raters, other systems of the same evaluation", use, ["raters"]) if use else {}; out["decisions"] = decisions(out); return dict(out, counts=counts, rows=every)

def final(first, target, folder=None):
    fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "the final analysis has already been run"
    for g, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, "..", g), "rb").read()).hexdigest() == h, f"{g} differs from the frozen file"
    Q = {y: quick(y, folder) for y in QUICK}; data = {k: read(k, Q, folder) for k in EXPERT}; out = analyse(data, json.load(open(first))); json.dump(out, open(target, "w")); c = json.dumps(out["counts"], separators=(",", ":"), sort_keys=True); print("COUNTS", len(c), "characters, SHA256", hashlib.sha256(c.encode()).hexdigest()); print("DECISIONS", json.dumps(out["decisions"]), flush=True)
if __name__ == "__main__": t = time.time(); {"layout": layout, "final": final}[sys.argv[1]](*sys.argv[2:]); print("seconds %.0f" % (time.time() - t))
