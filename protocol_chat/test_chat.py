"""chat.py on made-up verdicts of six made-up models.   usage: python test_chat.py [FOLDER]"""
import json, os, random, sys, tempfile
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); import chat, confirm as C, lm_core as L

def main(folder):
    rng = random.Random(3); names = ["m%d" % i for i in range(6)]; skill = dict(zip(names, (0, .25, .5, .8, 1.2, 1.25))); D = {}
    for split, per, tie, sharp in (("human", 22, .25, 1.2), ("gpt4_pair", 16, .15, 1.8)):
        D[split] = []
        for i in range(6):
            for j in range(i + 1, 6):
                for t in range(per):
                    a, b = (names[i], names[j]) if rng.random() < .5 else (names[j], names[i]); p = 1 / (1 + 2.718 ** (-sharp * (skill[a] - skill[b]))); u = rng.random(); D[split].append(dict(question_id=81 + t % 8, turn=1 + t % 2, model_a=a, model_b=b, winner="tie" if u < tie else "tie (inconsistent)" if u < tie + .02 else "model_a" if rng.random() < p else "model_b"))
    f = lambda x: os.path.join(folder, x); json.dump(D, open(f("rows.json"), "w")); chat.collect(f("counts.json"), f("rows.json")); K = json.load(open(f("counts.json")))
    for split in chat.SPLITS:                                                   # direct count, one label at a time
        for k, z in K[split].items():
            a, b = k.split("|"); assert a < b and sum(z) == sum({r["model_a"], r["model_b"]} == {a, b} for r in D[split]); win = lambda m: sum(r[r["winner"]] == m for r in D[split] if r["winner"] in ("model_a", "model_b") and {r["model_a"], r["model_b"]} == {a, b}); assert z[:2] == [win(a), win(b)]
    R = chat.rows(K); assert 8 <= len(R) <= 15
    for r in R:
        x, y, t = K["human"]["|".join(sorted((r["a"], r["b"])))]; x, y = (x, y) if r["a"] < r["b"] else (y, x); assert x > y and abs(r["q"] - (x + y) / (x + y + t)) < 1e-12 and abs(r["e"] - y / (x + y)) < 1e-12 and r["gap"] >= chat.MARGIN
        u, v, z = K["gpt4_pair"]["|".join(sorted((r["a"], r["b"])))]; u, v = (u, v) if r["a"] < r["b"] else (v, u); assert abs(r["w"] - u / (u + v + z)) < 1e-12 and abs(r["l"] - v / (u + v + z)) < 1e-12
    for a, (t,) in chat.parts(R): assert a and all(not {r["a"], r["b"]} & {t["a"], t["b"]} for r in a)
    C.SLOTS, L.M_LIST = (4, 8), [1, 3]
    class Pool:                                                                 # one process, so that the small settings above apply
        def __enter__(s): return s
        def __exit__(s, *a): pass
        def map(s, g, x, chunksize=1): return map(g, x)
    C.ProcessPoolExecutor = Pool; chat.analyse(f("counts.json"), f("out.json")); o = json.load(open(f("out.json"))); assert len(o["learned"]) == 4 and all(len(x["who"]) == len(R) for x in o["learned"]) and set(o["decisions"]) >= {"C1_cases"}
    try: chat.analyse(f("counts.json"), f("out.json")); raise SystemExit("the second run was not refused")
    except AssertionError: pass
    print("PASS")

if __name__ == "__main__":
    if len(sys.argv) > 1: main(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory() as d: main(d)
