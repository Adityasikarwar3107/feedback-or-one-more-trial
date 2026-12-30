"""Tests of ratings.py on made-up files: reading and alignment against known scores, counts against a second program, all laws against direct counting, and a complete run.
usage: python test_ratings.py units | complete      (two independent parts)"""
import collections, itertools, json, os, random, sys, tempfile
from fractions import Fraction as F
import numpy as np
import ratings as R

def files(folder, seed=3):
    """made-up files in the seven layouts of the public ones, with unusual numbering, disturbed texts, fillers and controls; returns the true scores"""
    rng = random.Random(seed); truth = {}; Q = collections.defaultdict(list); W = lambda f, s: open(os.path.join(folder, f), "w", encoding="utf-8", newline="").write(s)
    for key, (y, p, url) in R.EXPERT.items():
        n_sys = 12 if key != "2024 en-es" else 5; docs = {("GCC-%d" if y == 2023 else "t3_doc.%d") % i: rng.randint(2, 9) for i in range(40)}; names = ["Online-%s" % c for c in "ABGWY"] + ["Team_%d" % i for i in range(n_sys - 6)] + ["refA"]; skill = {s: .15 * i for i, s in enumerate(names)}; words = lambda: " ".join(rng.choice(("Größe", "wind", "it's", "&", "东西", "house", "red,")) + str(rng.randrange(10 ** 6)) for _ in range(4))
        src = {d: [words() for _ in range(k)] for d, k in docs.items()}; esc = lambda z: z.replace("&", "&amp;"); order = [(d, k) for d, v in src.items() for k in range(len(v))]
        W("wmttest%d.%s-%s.all.xml" % (y, p[:2], p[2:]), "<dataset>" + "".join('<doc origlang="xx" id="%s">\n<src lang="xx"><p>%s</p></src>\n<hyp system="z"><p>%s</p></hyp></doc>\n' % (d, "\n".join('<seg id="%d">%s</seg>' % (i + 1, esc(z)) for i, z in enumerate(v)), "".join('<seg id="%d">nonsense</seg>' % (i + 1) for i in range(len(v)))) for d, v in src.items()) + "</dataset>")
        quality = {(s, d, k): skill[s] + rng.gauss(0, 1) for s in names for d, k in order}; quick, score = collections.defaultdict(dict), {}; rows = []
        for (s, d, k), v in quality.items():
            for who in rng.sample(range(30), rng.choice((1, 2))):
                x = max(0, min(100, round(70 + 12 * v + rng.gauss(0, 15)))); user = "%s%s%02d" % (R.CODE[p[:2]], R.CODE[p[2:]], who); quick[R.plain(s), d, k + 1][user] = float(x); n = k + 1 if y < 2024 else order.index((d, k)) + 1; name = "Human-refA" if s == "refA" and y == 2023 else s
                line = lambda x, t, kind="TGT", doc=d, name=name: [user, name, str(n), kind, R.CODE[p[:2]], R.CODE[p[2:]], str(x), doc, "False"] + (["[{\"a\"\":1,\"\"b\"\":2}]"] if y == 2024 else []) + [str(t), str(t + 5.5)]
                if rng.random() < .05: Q[y].append(line(rng.randint(0, 100), 100.))                                                                          # an earlier rating by the same person that was changed
                Q[y].append(line(x, 200.))
                if rng.random() < .05: Q[y].append(line(rng.randint(0, 100), 300., "BAD"))
                if rng.random() < .05: Q[y].append(line(rng.randint(0, 100), 300., "TGT", d + "#dup"))
                if rng.random() < .02: Q[y].append(line(rng.randint(0, 100), 300., "TGT", d, "tutorial1"))
        for (s, d, k), v in quality.items():
            if k == 0 and rng.random() < .1 and s == names[0]: continue                                                                                       # missing in the expert file for one system
            total = []
            for who in rng.sample(range(5), rng.choice((1, 1, 3))):
                e = [rng.choice((("Accuracy/Mistranslation", "major", 5), ("Fluency/Grammar", "minor", 1), ("Fluency/Punctuation", "Minor", F(1, 10)), ("Style/Awkward", "minor", 1), ("Source error", "major", 0), ("Terminology", "critical", 5), ("Other", "neutral", 0)) + ((("non_translation" if p == "enzh" else "Non-translation!"), "major", 25),) * (rng.random() < .05)) for _ in range(max(0, round(2 - v + rng.gauss(0, 1))))] or [("No-error", "no-error", 0)]; total.append(sum(F(x[2]) for x in e))
                if rng.random() < .03: e.append(("x", "HOTW-test", 0))
                for c, sev, _ in e: rows.append((s, d, k, "rater%d" % who, "<v>" + src[d][k].replace("'", "’", 0) + "</v>" if rng.random() < .3 else src[d][k], c, sev))
            score[R.plain(s), d, k + 1] = -sum(total) / len(total)
        rows = [z for z in rows if z[2] != 1 or z[1] != "t3_doc.0"]; [score.pop(z) for z in [z for z in score if z[1:] == ("t3_doc.0", 2)]]; dom = {d: rng.choice(("news", "user_review", "mastodon")) for d in docs}
        if p == "enzh": T = [["year", "source_lang", "target_lang", "document_id", "doc_segment_id", "system_id", "rater_id", "source", "reference", "candidate", "category", "severity"]] + [["2022", "en", "zh", d, str(k + 1), s, who, x, "ref", "cand", c, v] for s, d, k, who, x, c, v in rows]
        elif p == "enru": T = [["system", "doc", "doc_id", "seg_id", "rater", "source", "target", "category", "severity"]] + [[s, d, str(k), str(order.index((d, k)) + 7), who, x, "t", c, v, "{}"] for s, d, k, who, x, c, v in rows]
        elif y == 2022: T = [["system", "doc", "doc_id", "seg_id", "rater", "source", "target", "category", "severity"]] + [[s + (".en" if p == "zhen" else ""), dom[d] + "_" + d + ":English-German", str(k + 1), str(order.index((d, k)) + 1), who, x, "t", c, v] for s, d, k, who, x, c, v in rows]
        elif y == 2023: T = [["system", "doc", "docSegId", "globalSegId", "rater", "source", "target", "category", "severity", "metadata", "# Documentation"]] + [[s, dom[d] + "_" + d + ":zh-en", str(k + 1), str(order.index((d, k)) + 1), who, x, "t", c, v, "{}"] for s, d, k, who, x, c, v in rows]
        else: T = [["system", "doc", "docSegId", "globalSegId", "rater", "source", "target", "category", "severity", "metadata"], ["Online-A", "canary", "1", "1", "rater1", "CANARY", "CANARY", "No-error", "No-error", "{}"]] + [[s, d, str(k + 1), str(order.index((d, k)) + 2), who, x, "t", c, v, "{}"] for s, d, k, who, x, c, v in rows]
        W(url.split("/")[-1], "\n".join("\t".join(z) for z in T) + "\nbroken line\n"); truth[key] = names, quick, score
    for y, u in R.QUICK.items():
        rng.shuffle(Q[y])
        for i, f in enumerate(u): W(f.split("/")[-1], "".join(",".join('"%s"' % c.replace('"', '""') if "," in c or '"' in c else c for c in z) + "\n" for z in Q[y][i::len(u)]))
    return truth

def slow(names, quick, score, a, b):
    """counts for one pair by enumeration in rational arithmetic"""
    n = w = l = 0; u = v = F(0)
    for d, k in {z[1:] for z in score}:
        if not ((a, d, k) in score and (b, d, k) in score and quick.get((a, d, k)) and quick.get((b, d, k))): continue
        n += 1; w += score[a, d, k] > score[b, d, k]; l += score[a, d, k] < score[b, d, k]; x, y = quick[a, d, k], quick[b, d, k]; c = [(x[z], y[z]) for z in x if z in y] or list(itertools.product(x.values(), y.values())); u += F(sum(s > t for s, t in c), len(c)); v += F(sum(s < t for s, t in c), len(c))
    return n, w, l, u, v

def units():
    with tempfile.TemporaryDirectory() as T:
        truth = files(T); Q = {y: R.quick(y, T) for y in R.QUICK}; pairs = kept = 0
        for key, (names, quick, score) in truth.items():
            common, r, s, note = R.read(key, Q, T); assert common == sorted(R.plain(z) for z in names), (common, names); assert note["lines_left_out"] == 1 and note["quick_ratings_without_a_segment"] == 0 and note["unknown_documents_expert"] == (key == "2024 en-es"), note
            assert {(a, *z): v for a in common for z, v in r[a].items()} == quick, key; got = {(a, *z): v for a in common for z, v in s[a].items()}; assert got.keys() == score.keys() and all(abs(got[z] - float(score[z])) < 1e-9 for z in got), key
            c = R.tally(common, r, s); assert c["systems"] == common
            for i, j, *z in c["pairs"]: o = slow(names, quick, score, common[i], common[j]); assert z[:3] == list(o[:3]) and abs(z[3] - o[3]) < 1e-8 and abs(z[4] - o[4]) < 1e-8, (key, i, j, z, o); pairs += 1
            for x in R.rows(key, c):
                a, b = (x[t].split("/")[1] for t in "ab"); n, w, l, u, v = slow(names, quick, score, a, b); assert n >= 50 and w - l >= .02 * n and np.allclose((x["w"], x["l"], x["q"], x["e"]), [float(z) for z in (u / n, v / n, F(w + l, n), F(l, w + l))], atol=1e-9); kept += 1
            use, S, V, t, same = R.source(key, common, r, s); win, total = V["raters"]; assert same and (total + total.transpose(1, 0, 2) > 0).any()
            for x in t:                                                                                                                                      # the arrays of the pilots give the same laws
                a, b = use.index(x["a"]), use.index(x["b"]); d = S[a] - S[b]; assert np.allclose((x["w"], x["l"], x["q"], x["e"]), (win[a, b].mean(), win[b, a].mean(), (abs(d) > 1e-9).mean(), (d < -1e-9).sum() / (abs(d) > 1e-9).sum()), atol=1e-8)
    print("reading, alignment and counts agree for", pairs, "pairs;", kept, "rows with a clear winner")

def complete():
    import confirm as C, pilot as P, lm_core as L
    import human_ties as H; rng = random.Random(1); part = lambda: dict(items=600, systems=["h%d" % i for i in range(8)], pairs=[[i, j, 200 + 12 * (j - i), 200, 300 + 6 * (j - i), 1200, 200] for i in range(8) for j in range(i + 1, 8)]); L.M_LIST = [1, 9]; P.DRAWS = 40; P.ITEMS = (10,)
    with tempfile.TemporaryDirectory() as T:
        files(T); first = dict(ende=part(), zhen=part()); R.EXPERT = {k: R.EXPERT[k] for k in ("2022 zh-en", "2023 en-de")}; out = R.analyse({k: R.read(k, {y: R.quick(y, T) for y in (2022, 2023)}, T) for k in R.EXPERT}, first); json.dumps(out)
        n = len(out["rows"]); assert {len(x["who"]) for x in out["all"]["learned"]} == {n} and len(out["all"]["own"]) == 2 * n and set(out["decisions"]) == {"R1", "R2", "R3", "R4", "R5"}; a = out["all"]["average"]["8"]["error"]; b = out["limit"]["8"]["error"]
        assert abs(a["adaptive"] - b["adaptive"]) < 1e-9 and abs(a["fixed_plus_1"] - b["table_plus_1"]) < 1e-9, (a, b); assert b["best_adaptive"] <= b["best"] + 1e-9 and b["best_plus_1"] <= b["best"] + 1e-9; one = [sum(o["saved"].get("8", (0, 0))[1] > 0 for o in out[k]["own"]) for k in R.EXPERT]; assert sum(one) == out["all"]["summary"]["8"]["helps"]
        assert R.decisions({}) == dict.fromkeys(("R1", "R2", "R3", "R4", "R5"), False); print("complete run: rows", n, out["decisions"])
if __name__ == "__main__": {"units": units, "complete": complete}[sys.argv[1]](); print("PASS")
