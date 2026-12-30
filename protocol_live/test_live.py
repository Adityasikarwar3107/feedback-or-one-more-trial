"""Tests of live.py that need no GPU: the rules as they are played against exact enumeration, the bookkeeping of the questions, the analysis against a second implementation, and a complete run with made-up models in two processes.
usage: python test_live.py rules0 | rules1 | rules2 | rules3 | questions | complete      (six independent parts)"""
import gzip, hashlib, itertools, json, os, random, shutil, sys, tempfile
from functools import lru_cache
from fractions import Fraction as F
import numpy as np
import live as V
sys.path.insert(0, os.path.join(V.here, "..", "protocol_lm"))
import silent as S, silent_analysis as A

def config(folder, seed, pairs=9):
    """made-up development pairs in the format of config_ties.json"""
    rng = random.Random(seed); R = []
    for g in ("Qwen3-4B", "other"):
        for i in range(pairs): w = rng.randint(30, 60) / 100; R.append(dict(group=g, task="gsm8k", a=f"d{i}", b=f"e{i}", gap=.1, w=w, l=rng.randint(5, 35) / 100, q=rng.randint(15, 60) / 100, e=rng.randint(4, 35) / 100))
    f = os.path.join(folder, f"config_{seed}.json"); json.dump(dict(main=dict(judge="Qwen3-4B", m=3), dev_rows=R), open(f, "w")); return f, [r for r in R if r["group"] == "Qwen3-4B"]

def played(rule):
    """every sequence of outcomes, one comparison each: instruments used and decision"""
    n = rule["n"]; X = list(itertools.product((1, -1, 0), repeat=n)); seen = [0] * len(X)
    def measure(slots):
        out = []
        for r, _, _ in slots: out.append(X[r][seen[r]]); seen[r] += 1
        return out
    H, D, rounds = V.play(rule, len(X), measure); assert rounds == (1 if rule["first"] else n) and [["+-0"[0 if o > 0 else 1 if o < 0 else 2] for o in x] for x in X] == [[z[1] for z in h.split()] for h in H]; return H, D

def slow_optimum(laws, n):
    """smallest mean error over these laws in rational arithmetic: a tree over counts, independent of silent.py"""
    P = [(s * p, s * (1 - p), 1 - s, q * (1 - e), q * e, 1 - q) for s, p, q, e in laws]
    @lru_cache(None)
    def value(z):
        if sum(z) == n:
            up = dn = F(0)
            for c in P:
                a = b = F(1)
                for i, k in enumerate(z): a *= c[i] ** k; b *= c[(1, 0, 2, 4, 3, 5)[i]] ** k
                up += a; dn += b
            return min(up, dn) / 2
        return min(sum(value(z[:i] + (z[i] + 1,) + z[i + 1:]) for i in I) for I in ((0, 1, 2), (3, 4, 5)))
    return value((0,) * 6) / len(laws)

def test_rules(seeds):
    with tempfile.TemporaryDirectory() as t:
        for seed in seeds:
            f, dev = config(t, seed); rule, designs = V.rules(f); rng = random.Random(seed + 50); laws = [S.clip(rng.uniform(.5, 1), rng.uniform(.52, .97), rng.uniform(.1, .9), rng.uniform(.01, .45)) for _ in range(5)] + [A.law(r, 3) for r in dev]; E = V.predicted(designs, laws) / 100
            for j, k in enumerate(V.COLUMNS):
                H, D = played(rule[k]); D = np.array(D); assert set(D) <= {0., .5, 1.}
                for z, (s, p, q, e) in enumerate(laws):
                    for true in (1, -1):                                                              # which model is the better one
                        c = {"V+": s * p, "V-": s * (1 - p), "V0": 1 - s, "T+": q * (1 - e), "T-": q * e, "T0": 1 - q}
                        if true < 0: c = {a: c[a[0] + {"+": "-", "-": "+", "0": "0"}[a[1]]] for a in c}
                        w = np.array([np.prod([c[o] for o in h.split()]) for h in H]); assert abs(w.sum() - 1) < 1e-9 and abs(w @ (D if true > 0 else 1 - D) - E[z, j]) < 1e-9, (seed, k, z, true)
                if k == "fixed": assert len({" ".join(o[0] for o in h.split()) for h in H}) == 1
                if k == "adaptive" and seed == 0: print("instruments of the adaptive rule after no report, a vote for the first model, a silent vote", {h.split()[0]: h.split()[1][0] for h in H})
            if seed < 2: exact = [tuple(F(x).limit_denominator(10 ** 9) for x in A.law(r, 3)) for r in dev[:3]]; Z = [A.law(r, 3) for r in dev[:3]]; assert abs(float(slow_optimum(exact, 8)) - S.evaluate(S.learn(Z, 8), Z)[:, 0].mean()) < 1e-8
            print("seed", seed, "votes and tests of the fixed schedules", {k: (rule[k]["n"] - rule[k]["tests"], rule[k]["tests"]) for k in ("fixed", "shorter")}, "mean errors", np.round(100 * E.mean(0), 3))
    print("PASS rules")

def test_questions():
    pool = random.Random(3).sample(range(5000), V.COPIES * V.NEED); use = {}
    for r in range(V.COPIES):
        for kind, most in (("vote", 9), ("test", 9)):
            for k in range(most): q = V.reserved(pool, r, kind, k); assert len(q) == (3 if kind == "vote" else 1); [use.setdefault(i, []).append((r, kind, k)) for i in q]
    assert len(use) == V.COPIES * V.NEED and all(len(v) == 1 for v in use.values())                    # no question serves two purposes
    for seed in range(300):
        rng = random.Random(seed); right = {}; first = {}; slots = [(r, rng.choice(("vote", "test")), rng.randrange(9)) for r in range(rng.randint(1, 6)) for _ in range(rng.randint(1, 3))]; slots = list(dict.fromkeys(slots)); asked = []
        def answer(I): asked.append(list(I)); [right.setdefault(i, (rng.randint(0, 1), rng.randint(0, 1))) for i in I]; return [(f"A{i}", right[i][0], 5) for i in I], [(f"B{i}", right[i][1], 5) for i in I]
        def judge(x, y):
            assert [(i, s, t) for i, s, t in x] == [(i, t, s) for i, s, t in y] and all(s == f"A{i}" and t == f"B{i}" for i, s, t in x); [first.setdefault(i, (rng.choice((1, -1, 0)), rng.choice((1, -1, 0)))) for i, _, _ in x]; return [first[i][0] for i, _, _ in x], [first[i][1] for i, _, _ in y]
        got = V.outcomes(slots, lambda *x: V.reserved(pool, *x), answer, judge); assert len(asked) == 1 and len(asked[0]) == sum(3 if k == "vote" else 1 for _, k, _ in slots)
        for (r, k, n), x in zip(slots, got):
            q = V.reserved(pool, r, k, n)
            if k == "test": a, b = right[q[0]]; assert x == a - b
            else: v = sum(1 if first[i] == (1, -1) else -1 if first[i] == (-1, 1) else 0 for i in q); assert x == (1 if v > 0 else -1 if v < 0 else 0)      # preferred in both orders: shown first and shown second
    d = data(); L = V.unused(d); old = {d[i]["question"] for i in random.Random(f"{0x135296d}-mmlu").sample(range(len(d)), 1200)}; assert not old & {x["q"].split("\n")[0] for x in L} and len({x["q"] for x in L}) == len(L) and all(d[x["id"]]["question"] == x["q"].split("\n")[0] and "ABCD"[d[x["id"]]["answer"]] == x["ref"] for x in L)
    assert {x["question"] for x in d} == old | {x["q"].split("\n")[0] for x in L}; print("PASS questions:", len(L), "unused questions of", len(d))

# ---------------------------------------------------------------- made-up models: everything is a function of a hash, so that the recorded and the live answers come from the same law
u = lambda *x: int(hashlib.sha256(repr(x).encode()).hexdigest()[:12], 16) / 16 ** 12
SKILL = {f"org/m{i}": .3 + .08 * i for i in range(6)}
def data(): return [dict(question=f"question {i if i % 50 else 7}", choices=["a", "b", "c", "d"], answer=i % 4) for i in range(4000)]
def reply(name, q): return f"{name} says {int(u(name, q) < SKILL[name])}"
def prefers(q, a, b):
    """+1 if the text shown first is preferred"""
    x, y = int(a[-1]), int(b[-1]); d = x - y or (1 if (u(q, min(a, b)) < .5) == (a < b) else -1); return -d if u(q, a, b, "noise") < .25 else d
def server(gpu, pipe):
    pipe.send(("ok", None)); name = None
    while True:
        op, x = pipe.recv()
        if op == "stop": return
        if op == "load": name = x; pipe.send(("failed", "no such model") if x == "org/broken" else ("ok", None))
        elif op == "answer": pipe.send(("ok", [(reply(name, q[len("P "):]), int(reply(name, q[len("P "):])[-1]), 5) for q in x[1]]))
        else: pipe.send(("ok", [prefers(*z) for z in x]))
def ask_for(mode): return "mmlu", [dict(x, prompt="P " + x["q"]) for x in V.unused(data())]

def recorded(folder):
    """files of the data-collection run for the made-up models"""
    d = data(); text = lambda x: x["question"] + "\n" + "\n".join(f"{l}. {t}" for l, t in zip("ABCD", x["choices"])); Q = [text(d[i]) + f" #{i}" for i in sorted(random.Random(f"{0x135296d}-mmlu").sample(range(len(d)), 1200))]; W = lambda f, x: json.dump(x, gzip.open(os.path.join(folder, f), "wt")); G = {k: [reply(k, q) for q in Q] for k in SKILL}; short = lambda k: k.split("/")[1]
    for k in SKILL: W(f"gen_mmlu_{short(k)}.json.gz", dict(model=k, rows=[dict(ok=int(s[-1])) for s in G[k]]))
    for g in ("Qwen3-4B", "zz"):
        P, one, two = [], [], []; lp = lambda z: (-.1, -3.) if z > 0 else (-3., -.1)
        for a, b in itertools.combinations(SKILL, 2):
            for i in random.Random(5).sample(range(1200), 150): sw = int(u(a, b, i) < .5); x, y = (b, a) if sw else (a, b); P.append((short(a), short(b), i, sw)); one.append(lp(prefers(Q[i], G[x][i], G[y][i]))); two.append(lp(prefers(Q[i], G[y][i], G[x][i])))
        W(f"judge_mmlu_{g}.json.gz", dict(judge="org/" + g, complete=True, pairs=P, logp_AB=one)); W(f"swap_mmlu_{g}.json.gz", dict(judge="org/" + g, complete=True, pairs=[(a, b, i, 1 - s) for a, b, i, s in P], logp_AB=two))
    return {k: np.mean([int(s[-1]) for s in G[k]]) for k in SKILL}

def test_complete():
    import time; os.environ["RUN_T0"] = str(time.time())
    with tempfile.TemporaryDirectory() as t:
        f, _ = config(t, 1); L = os.path.join(t, "live.jsonl"); V.run("full", 1e9, f, L, server=server, ask_for=ask_for, names=[*SKILL, "org/broken"]); live = [json.loads(x) for x in open(L)]; assert len(live) == 15 and all("broken" not in x["a"] + x["b"] for x in live)
        V.run("full", -1, f, os.path.join(t, "none.jsonl"), server=server, ask_for=ask_for, names=[*SKILL]); assert os.path.getsize(os.path.join(t, "none.jsonl")) == 0
        for x in live:                                                                               # the k-th use of an instrument sees the same questions under both rules
            for part in ("alone", "together"):
                for h, g in zip(x[part]["adaptive"]["history"], x[part]["fixed"]["history"], strict=True):
                    for k in "VT": a, b = [[o for o in z.split() if o[0] == k] for z in (h, g)]; n = min(len(a), len(b)); assert a[:n] == b[:n]
        R = os.path.join(t, "heldout"); os.makedirs(R); acc = recorded(R); root = os.path.join(t, "copy"); H = {}
        for d in ("protocol_lm", "protocol_confirm", "protocol_live"):
            os.makedirs(os.path.join(root, d))
            for g in os.listdir(os.path.join(V.here, "..", d)):
                if g.endswith(".py"): shutil.copy(os.path.join(V.here, "..", d, g), os.path.join(root, d, g)); H[f"{d}/{g}"] = hashlib.sha256(open(os.path.join(root, d, g), "rb").read()).hexdigest()
        z = os.path.join(root, "protocol_live", "FREEZE.json"); json.dump(dict(sha256=H), open(z, "w")); import subprocess; go = lambda o: subprocess.run([sys.executable, "-B", os.path.join(root, "protocol_live", "live.py"), "analyse", L, R, f, o], capture_output=True, text=True); o = os.path.join(t, "out.json"); r = go(o); assert r.returncode == 0, r.stderr; out = json.load(open(o))
        assert "already been run" in go(o).stderr; open(os.path.join(root, "protocol_lm", "silent.py"), "a").write("\n"); assert "differs from the frozen file" in go(o + "2").stderr
        # second implementation of the averages
        E = {k: [] for k in V.COLUMNS}; ratio = []; und = []
        for x in live:
            ga, gb = acc["org/" + x["a"]], acc["org/" + x["b"]]
            if abs(ga - gb) < .02: continue
            for k in ("adaptive", "fixed"): D = x["alone"][k]["decision"] + x["together"][k]["decision"]; E[k].append(np.mean([.5 if z == .5 else float((z == 0) != (ga > gb)) for z in D])); und += [z == .5 for z in D] if k == "fixed" else []
            ratio.append(np.log(x["alone"]["fixed"]["seconds"] / x["alone"]["adaptive"]["seconds"]))
        for k in ("adaptive", "fixed"): assert abs(out["error"][k]["mean"] - 100 * np.mean(E[k])) < 1e-9
        assert abs(out["difference"]["adaptive_minus_fixed"]["mean"] - 100 * (np.mean(E["adaptive"]) - np.mean(E["fixed"]))) < 1e-9 and abs(np.log(out["time_fixed_over_adaptive"]["mean"]) - np.mean(ratio)) < 1e-9 and abs(out["undecided"]["fixed"] - np.mean(und)) < 1e-12 and out["pairs_used"] == len(ratio) and out["pairs_run"] == 15
        lo, hi = out["difference"]["adaptive_minus_fixed"]["ci"]; assert lo <= out["difference"]["adaptive_minus_fixed"]["mean"] <= hi; assert all(abs(v["mean"]) < 8 for v in out["observed_minus_predicted"].values()); print({k: out[k] for k in ("pairs_used", "comparisons", "error", "observed_minus_predicted", "difference", "decisions")})
    print("PASS complete")
if __name__ == "__main__":
    if sys.argv[1].startswith("rules"): test_rules([int(sys.argv[1][5:])])
    else: {"questions": test_questions, "complete": test_complete}[sys.argv[1]]()
