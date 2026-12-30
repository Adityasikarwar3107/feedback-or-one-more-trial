"""human_ties.py on the made-up files of test_human_verdicts.py: ties and wins against direct enumeration, then the whole analysis.
usage: python test_human_ties.py EMPTY_FOLDER"""
import hashlib, json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); folder = sys.argv[1]; go = lambda *a: subprocess.run([sys.executable, "-B", *a], check=True, stdout=subprocess.DEVNULL)
go(os.path.join(here, "test_human_verdicts.py"), folder); sha = hashlib.sha256(open(f"{folder}/counts.json", "rb").read()).hexdigest(); go(os.path.join(here, "human_ties.py"), "collect", f"{folder}/counts_ties.json", folder, sha)
bad = subprocess.run([sys.executable, "-B", os.path.join(here, "human_ties.py"), "collect", f"{folder}/x.json", folder], capture_output=True, text=True); assert bad.returncode and not os.path.exists(f"{folder}/x.json")          # stops if the first counts differ
sys.path.insert(0, here); import human_ties as T
C = json.load(open(f"{folder}/counts_ties.json")); n = 0
for lang in ("ende", "zhen"):
    Q = {(z[0], z[3], z[4]): float(z[7]) for z in (y.rstrip("\n").split("\t") for y in list(open(f"{folder}/psqm_newstest2020_{lang}.tsv", encoding="utf-8"))[1:])}; M = {(z[0], z[2]): float(z[1]) for z in (y.split() for y in list(open(f"{folder}/mqm_newstest2020_{lang}.avg_seg_scores.tsv"))[1:])}
    for r in T.rows(lang, C[lang]):
        d = [Q[r["a"], x, k] - Q[r["b"], x, k] for s, x, k in Q if s == r["a"]]; p = [M[r["a"], x] - M[r["b"], x] for s, x in M if s == r["a"]]; w, l = sum(x > 0 for x in p), sum(x < 0 for x in p); n += 1
        assert w > l and max(abs(r["w"] - sum(x > 0 for x in d) / len(d)), abs(r["l"] - sum(x < 0 for x in d) / len(d)), abs(r["q"] - (w + l) / len(p)), abs(r["e"] - l / (w + l))) < 1e-12
J = [json.loads(z) for z in open(f"{folder}/model_annotations.aligned.jsonl")]; R = {(r["model_id"], r["id"]): r for r in J}
for d in ("coherence", "fluency"):
    for r in T.rows(d, C[d + "/learn"], C[d + "/test"]):
        z = [x[d] - y[d] for s, i in R if s == r["a"] for x in R[r["a"], i]["turker_annotations"] for y in R[r["b"], i]["turker_annotations"]]; p = [sum(x[d] for x in R[r["a"], i]["expert_annotations"]) - sum(x[d] for x in R[r["b"], i]["expert_annotations"]) for s, i in R if s == r["a"]]; w, l = sum(x > 0 for x in p), sum(x < 0 for x in p); n += 1
        assert w > l and max(abs(r["w"] - sum(x > 0 for x in z) / len(z)), abs(r["l"] - sum(x < 0 for x in z) / len(z)), abs(r["q"] - (w + l) / len(p)), abs(r["e"] - l / (w + l))) < 1e-12
print("rows agree with direct enumeration:", n); out = subprocess.run([sys.executable, "-B", os.path.join(here, "human_ties.py"), "analyse", f"{folder}/counts_ties.json", f"{folder}/out_ties.json"], capture_output=True, text=True); assert out.returncode == 0, out.stderr; print(out.stdout[:1500]); print("PASS")
