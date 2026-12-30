"""Tests the counts of human_verdicts.py on made-up files with the public layout, against direct enumeration, and runs the whole analysis on them.
usage: python test_human_verdicts.py EMPTY_FOLDER"""
import json, os, random, subprocess, sys
from fractions import Fraction as F
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); import human_verdicts as H
folder = sys.argv[1]; rng = random.Random(3); S = ["s%d" % i for i in range(6)]
K = [("Style/Awkward", "Minor", 1), ("Accuracy/Mistranslation", "Major", 5), ("Fluency/Punctuation", "Minor", .1), ("Fluency/Punctuation", "Major", 5), ("Other", "Neutral", 0), ("Non-translation!", "Major", 25)]
for lang, n in (("ende", 60), ("zhen", 80)):
    with open(f"{folder}/psqm_newstest2020_{lang}.tsv", "w", encoding="utf-8") as f, open(f"{folder}/mqm_newstest2020_{lang}.avg_seg_scores.tsv", "w") as g, open(f"{folder}/mqm_newstest2020_{lang}.tsv", "w", encoding="utf-8") as h:
        h.write("system\tdoc\tdoc_id\tseg_id\trater\tsource\ttarget\tcategory\tseverity\n"); f.write("system\tdoc\tdoc_id\tseg_id\trater\tsource\ttarget\tscore\n"); g.write("system mqm_avg_score seg_id\n")
        for i, s in enumerate(S):
            for x in range(1, n + 1):
                for r in range(3): f.write(f"{s}\td\t1\t{x}\trater{(x + r) % 6}\tsrc \"quoted\tout\t{min(6, max(0, round(rng.gauss(4 + .2 * i, 1.2))))}\n")
                E = [[rng.choice(K) for _ in range(max(0, round(rng.gauss(1.2 - .2 * i, 1))))] for r in range(3)]; g.write(f"{s} {-sum(k[2] for e in E for k in e) / 3:.6f} {x}\n")
                for r, e in enumerate(E):
                    for k in e or [("No-error", "no-error", 0)]: h.write(f"{s}\td\t1\t{x}\trater{r}\tsrc <v>\"quoted</v>\tout\t{k[0]}\t{k[1]}\n")
with open(f"{folder}/model_annotations.aligned.jsonl", "w") as f:
    for i, s in enumerate(S):
        for x in range(20):
            q = lambda sd: {d: min(5, max(1, round(rng.gauss(3 + .15 * i, sd)))) for d in H.DIMS}; f.write(json.dumps(dict(id=f"a{x}", model_id=s, expert_annotations=[q(.7) for _ in range(3)], turker_annotations=[q(1.2) for _ in range(5)])) + "\n")
H.collect(f"{folder}/counts.json", folder); C = json.load(open(f"{folder}/counts.json"))
rows = [z.rstrip("\n").split("\t") for z in open(f"{folder}/psqm_newstest2020_ende.tsv", encoding="utf-8")][1:]; m = [z.split() for z in open(f"{folder}/mqm_newstest2020_ende.avg_seg_scores.tsv")][1:]
for i, j, w, l, v, t in C["ende"]["pairs"]:
    a, b = C["ende"]["systems"][i], C["ende"]["systems"][j]; A = {z[2]: float(z[1]) for z in m if z[0] == a}; B = {z[2]: float(z[1]) for z in m if z[0] == b}; assert (w, l) == (sum(A[x] > B[x] for x in A), sum(A[x] < B[x] for x in A))
    A = {(z[3], z[4]): float(z[7]) for z in rows if z[0] == a}; B = {(z[3], z[4]): float(z[7]) for z in rows if z[0] == b}; assert F(v, t) == sum((F(int(A[x] > B[x])) + F(int(A[x] == B[x]), 2) for x in A), F(0)) / len(A)
J = [json.loads(z) for z in open(f"{folder}/model_annotations.aligned.jsonl")]; d = "fluency"
for z, y in zip(C[d + "/learn"]["pairs"], C[d + "/test"]["pairs"]):
    a, b = (C[d + "/learn"]["systems"][k] for k in z[:2]); w = l = 0; v = F(0)
    for x in range(20):
        A, B = (next(r for r in J if r["model_id"] == s and r["id"] == f"a{x}") for s in (a, b)); g = sum(q[d] for q in A["expert_annotations"]) - sum(q[d] for q in B["expert_annotations"]); w += g > 0; l += g < 0
        v += F(sum(2 * (p[d] > q[d]) + (p[d] == q[d]) for p in A["turker_annotations"] for q in B["turker_annotations"]), 50 * 20)
    assert (w, l) == (z[2] + y[2], z[3] + y[3]) and F(z[4] + y[4], z[5] + y[5]) == v
print("counts agree with direct enumeration"); subprocess.run([sys.executable, "-B", os.path.join(here, "human_verdicts.py"), "analyse", f"{folder}/counts.json", f"{folder}/out.json"], check=True)
