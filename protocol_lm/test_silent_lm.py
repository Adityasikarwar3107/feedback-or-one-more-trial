"""silent_lm.py on made-up model outputs: counts against a plain loop, then the whole path development, freeze, held-out.
usage: python test_silent_lm.py EMPTY_FOLDER"""
import gzip, hashlib, json, os, random, shutil, subprocess, sys
from itertools import combinations
top = sys.argv[1]; assert not os.listdir(top); here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); rnd = random.Random(3); models = ["m%d" % i for i in range(5)]; judges = ["ja", "jb"]; plain = {}
def put(f, d): os.makedirs(os.path.dirname(f), exist_ok=True); json.dump(d, gzip.open(f, "wt"))
for task, split in (("gsm8k", "dev"), ("arc", "heldout"), ("csqa", "heldout")):
    ok = {m: [int(rnd.random() < .35 + .1 * k) for _ in range(200)] for k, m in enumerate(models)}; items = sorted(rnd.sample(range(200), 40)); acc = {m: sum(ok[m]) / 200 for m in models}
    for m in models: put(f"{top}/first/{split}/gen_{task}_{m}.json.gz", dict(model="x/" + m, rows=[dict(ok=z) for z in ok[m]]))
    for j in judges:
        A, B = [], []; bias = .5 if j == "ja" else 1.2
        for a, b in combinations(models, 2):
            c = [0, 0]
            for i in items:
                swap = int(rnd.random() < .5); like = (ok[a][i] - ok[b][i]) + rnd.gauss(0, .8); out = []
                for s in (swap, 1 - swap):
                    lead = (-like if s else like) + bias; x, y = (-.1, -.1 - lead) if rnd.random() > .05 else (-.7, -.7); out.append((x, y))          # now and then exactly equal probabilities
                A.append(((a, b, i, swap), out[0])); B.append(((a, b, i, 1 - swap), out[1])); one = [0 if x == y else (1 if (x > y) != bool(s) else -1) for (x, y), s in zip(out, (swap, 1 - swap))]; c[0] += one == [1, 1]; c[1] += one == [-1, -1]
            if abs(acc[a] - acc[b]) >= .02:
                g, h = (a, b) if acc[a] > acc[b] else (b, a); c = c if g == a else c[::-1]; u = sum(x > y for x, y in zip(ok[g], ok[h])); v = sum(x < y for x, y in zip(ok[g], ok[h])); plain[task, j, g, h] = (c[0] / 40, c[1] / 40, (u + v) / 200, v / (u + v))
        for name, D, fold in (("judge", A, "first"), ("swap", B, "second")): put(f"{top}/{fold}/{split}/{name}_{task}_{j}.json.gz", dict(judge="x/" + j, complete=True, pairs=[z for z, _ in D], logp_AB=[z for _, z in D]))
import silent_lm as M
got = {(r["task"], r["group"], r["a"], r["b"]): (r["w"], r["l"], r["q"], r["e"]) for s, ts in M.TASKS.items() for t in ts for r in M.load(f"{top}/first/{s}", f"{top}/second/{s}", t)}
assert got.keys() == plain.keys() and max(abs(x - y) for k in got for x, y in zip(got[k], plain[k])) < 1e-12; print("counts agree with a plain loop:", len(got), "rows")
import silent_analysis as A, silent as S                          # ties broken by a coin: all outcomes of m items, and never better than reported ties
for r in M.load(f"{top}/first/dev", f"{top}/second/dev", "gsm8k")[:4]:
    x = A.own((r, 3)); t = 1 - r["w"] - r["l"]; one = [r["w"], r["l"], t / 2, t / 2]; p = sum(one[a] * one[b] * one[c] for a in range(4) for b in range(4) for c in range(4) if sum(1 if z in (0, 2) else -1 for z in (a, b, c)) > 0)
    y = A.law(A.broken(r), 3); assert abs(y[0] - 1) < 1e-12 and abs(y[1] - p) < 1e-12 and all(x["errors_ties_broken"][n]["adaptive"] >= x["errors"][n]["adaptive"] - 1e-10 for n in x["errors"])
code = os.path.join(top, "code"); os.makedirs(code); names = [f for f in os.listdir(here) if f.endswith(".py")]; [shutil.copy(os.path.join(here, f), code) for f in names]; go = lambda *a: subprocess.run([sys.executable, "-B", os.path.join(code, "silent_lm.py"), *a], capture_output=True, text=True)
r = go("dev", f"{top}/first/dev", f"{top}/second/dev", f"{code}/config_ties.json"); assert r.returncode == 0, r.stderr; print(r.stdout[-300:])
r = go("heldout", f"{top}/first/heldout", f"{top}/second/heldout", f"{top}/out.json"); assert r.returncode and "FREEZE_TIES" in r.stderr
json.dump(dict(sha256={f: hashlib.sha256(open(os.path.join(code, f), "rb").read()).hexdigest() for f in names + ["config_ties.json"]}), open(f"{code}/FREEZE_TIES.json", "w"))
r = go("heldout", f"{top}/first/heldout", f"{top}/second/heldout", f"{top}/out.json"); assert r.returncode == 0, r.stderr; print(r.stdout[-900:]); r = go("heldout", f"{top}/first/heldout", f"{top}/second/heldout", f"{top}/out.json"); assert r.returncode and "already been run" in r.stderr; print("PASS")
