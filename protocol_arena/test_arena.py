"""Tests of arena.py and worker_arena.py on made-up battles: choice of pairs and battles, counts against a second program, both orders of the judge, a complete run and the frozen analysis.
usage: python test_arena.py choice | judge | complete | frozen      (four independent parts)"""
import collections, gzip, json, os, random, subprocess, sys, tempfile, types
import numpy as np
import arena as T
here = T.here

def made_up(seed=5, n=70000):
    """the two public sets with their column names; true strengths of the models; every kind of battle that has to be left out"""
    rng = random.Random(seed); out = {}
    for key in T.SETS:
        names = ["%s-%02d" % (key[0], i) for i in range(17)]; rng.shuffle(names); skill = {m: rng.gauss(0, .5) for m in names}; C = collections.defaultdict(list); near = [(a, b) for i, a in enumerate(names) for b in names[:i]]; weight = [rng.uniform(1, 4) for _ in near]
        for i in range(n):
            a, b = rng.choices(near, weight)[0]; a, b = (a, b) if rng.random() < .5 else (b, a); q = "".join(rng.choice("abcdefg ") for _ in range(rng.randint(1, 12))); q = q if rng.random() < .97 else rng.choice(["", " ", "x" * 2001, "y" * 2000]); word = lambda m: (m + " says %d" % i) if rng.random() < .97 else rng.choice([None if key == "learning" else "", "  ", "z" * 3001, "w" * 3000]); x, y = word(a), word(b); z = skill[a] - skill[b] + rng.gauss(0, 1); v = 0 if abs(z) < .4 else 1 if z > 0 else -1; turns = 1 if rng.random() < .9 else 2
            if key == "learning": r = dict(id=i, model_a=a, model_b=b, prompt=json.dumps([q] * turns), response_a=json.dumps([x] * turns), response_b=json.dumps([y] * turns), winner_model_a=int(v > 0), winner_model_b=int(v < 0), winner_tie=int(v == 0))
            else:
                part = lambda s: [dict(type="text", text=s[:3], image=None), dict(type="text", text=s[3:], image=None)]; talk = lambda s, q=q: [dict(role="user", content=part(q)), dict(role="assistant", content=part(s))] * turns
                r = dict(id="u%d" % i, model_a=a, model_b=b if rng.random() < .999 else a, winner={1: "model_a", -1: "model_b"}.get(v) or rng.choice(["tie", "both_bad"]), conversation_a=talk(x), conversation_b=talk(y, q if rng.random() < .99 else q + "?"))
            for c, w in r.items(): C[c].append(w)
        out[T.SETS[key][0]] = dict(C)
    d = types.ModuleType("datasets"); d.load_dataset = lambda name, split, revision: out[name] if split == "train" and revision == dict(T.SETS.values())[name] else 1 / 0; sys.modules["datasets"] = d; return out

def slow(D, key):
    """the usable battles by a second program: pair -> {id: (question, answer of the first name, answer of the second name, vote of the first name)}"""
    out = collections.defaultdict(dict)
    for z in range(len(D["id"])):
        r = {c: D[c][z] for c in D}; two = {"a", "b"}
        if key == "learning": q, x = json.loads(r["prompt"]), {s: json.loads(r["response_" + s]) for s in two}; one = len(q) == 1; q, x = q[0], {s: x[s][0] or "" for s in two}; w = "a" if r["winner_model_a"] else "b" if r["winner_model_b"] else None
        else:
            f = lambda m: "".join(p["text"] for p in m["content"]); c = {s: r["conversation_" + s] for s in two}; one = len(c["a"]) == 2 and f(c["a"][0]) == f(c["b"][0]); q, x = f(c["a"][0]), {s: f(c[s][1]) for s in two}; w = r["winner"][-1] if r["winner"].startswith("model") else None
        m = {s: r["model_" + s] for s in two}
        if not one or m["a"] == m["b"] or not q.strip() or len(q.strip()) > 2000 or any(not s.strip() or len(s.strip()) > 3000 for s in x.values()): continue
        s, t = sorted(two, key=lambda s: m[s]); out[m[s], m[t]][str(r["id"])] = (q.strip(), x[s].strip(), x[t].strip(), 0 if w is None else 1 if w == s else -1)
    return out

def choice():
    D = made_up()
    with tempfile.TemporaryDirectory() as d:
        T.select(d); votes, texts = json.load(open(d + "/votes.json")), json.load(gzip.open(d + "/texts.json.gz", "rt")); h = T.sha(d + "/texts.json.gz"); T.select(d + "/again"); assert h == T.sha(d + "/again/texts.json.gz") and T.sha(d + "/votes.json") == T.sha(d + "/again/votes.json")
    assert len(texts) == T.BLOCKS and all([p["set"] for p in k] == ["learning"] * 3 + ["test"] * 6 for k in texts); first = []
    for key in T.SETS:
        S = slow(D[T.SETS[key][0]], key); V = votes[key]; assert len(V) == T.BLOCKS * T.BLOCK[key]; size = sorted(map(len, S.values()), reverse=True); assert [len(p["ids"]) for p in V] == size[:len(V)] and len(V) < len(S)
        for n, p in enumerate(V):
            s = S[p["a"], p["b"]]; assert dict(zip(p["ids"], p["votes"])) == {i: z[3] for i, z in s.items()} and p["block"] == n // T.BLOCK[key]; t = next(x for x in texts[p["block"]] if (x["set"], x["a"], x["b"]) == (key, p["a"], p["b"])); assert len(t["items"]) == len({z[0] for z in t["items"]}) == T.JUDGED
            for i, q, x, y, f in t["items"]: assert (q, x, y) == s[i][:3] and f in (0, 1); first.append(f)
    assert abs(np.mean(first) - .5) < .02 and "vote" not in json.dumps(texts); print("PASS choice of pairs and battles")

STUB = '''import hashlib, sys, types, torch
d = types.ModuleType("datasets"); d.load_dataset = None; sys.modules["datasets"] = d
class Batch(dict):
    def to(self, where): return self
class Tok:
    pad_token_id = 0
    def encode(self, c, add_special_tokens=False): return [ord(c)]
    def __call__(self, P, return_tensors=None, padding=False, add_special_tokens=False):
        L = [list(p.encode()) for p in P]
        if return_tensors is None: return {"input_ids": L}
        n = max(map(len, L)); return Batch(input_ids=torch.tensor([[0] * (n - len(x)) + x for x in L]))
class Mod:
    """prefers the answer with the larger hash value, but the one shown first if the question starts with a, and is undecided if it starts with b"""
    config = types.SimpleNamespace(_commit_hash="abc")
    def __call__(self, input_ids, use_cache, logits_to_keep):
        z = torch.full((len(input_ids), 1, 128), -20.)
        for i, x in enumerate(input_ids):
            s = bytes(int(v) for v in x if v).decode(); q, r = s.split("Question:\\n")[1].split("\\n\\nResponse A:\\n"); a, b = r.split("\\n\\nReply with")[0].split("\\n\\nResponse B:\\n"); u, v = (hashlib.sha256(t.encode()).digest()[0] / 99 for t in (a, b)); z[i, 0, 65], z[i, 0, 66] = (3, 1) if q[0] == "a" else (2, 2) if q[0] == "b" else (u, v)
        return types.SimpleNamespace(logits=z)
torch.cuda.get_device_name = lambda i: "made-up"
import worker as W
W.load = lambda name: (Tok(), Mod()); W.chat = lambda tok, text: text; W.batches = (lambda f: lambda n, tokens, extra, most: f(n, 3000, extra, 7))(W.batches)
'''
def judge(run=None):
    """the judges' program with a made-up judge; preferences against the rule of this judge; a run that is cut off leaves only complete blocks"""
    import hashlib; where = next(p for p in (os.path.join(here, "..", "release", "kaggle", "lm_verdicts"), here) if os.path.exists(os.path.join(p, "worker_arena.py"))); rng = random.Random(3); T.JUDGED = 12; T.BLOCKS = 3; word = lambda: "".join(rng.choice("abcdefgh") for _ in range(rng.randint(1, 40)))
    texts = [[dict(set=k, a="m%d-%d" % (n, i), b="n%d-%d" % (n, i), items=[["%s%d-%d-%d" % (k, n, i, z), word(), word(), word(), rng.randrange(2)] for z in range(12)]) for i, k in enumerate(("learning", "test", "test"))] for n in range(3)]
    def start(name, budget, t, out): code = "import sys, runpy; sys.argv = %r\nsys.path.insert(0, %r)\n" % (["x", "0", name, str(budget), t, out], where) + STUB + "runpy.run_path(%r, run_name='__main__')" % os.path.join(where, "worker_arena.py"); r = subprocess.run([sys.executable, "-B", "-c", code], env=dict(os.environ, RUN_T0=str(__import__("time").time())), capture_output=True, text=True); print(r.stdout[-400:], r.stderr[-1500:] if r.returncode else ""); assert r.returncode == 0
    with tempfile.TemporaryDirectory() as d:
        with gzip.open(d + "/texts.json.gz", "wt") as f: json.dump(texts, f)
        for name in ("microsoft/Phi-4-mini-instruct", "Qwen/Qwen3-4B"): start(name, 3000, d + "/texts.json.gz", d + "/out")
        J, blocks = T.judged(texts, d + "/out"); assert blocks == 3 and set(J) == set(T.JUDGES); value = lambda s: hashlib.sha256(s.encode()).digest()[0]; seen = collections.Counter()
        for k in texts:
            for p in k:
                for i, q, x, y, _ in p["items"]: right = 0 if q[0] in "ab" else int(np.sign(value(x) - value(y))); assert all(J[j][p["set"], p["a"], p["b"]][i] == right for j in J); seen[right] += 1
        assert min(seen[v] for v in (-1, 0, 1)) > 5, seen; start("Qwen/Qwen3-4B", 0, d + "/texts.json.gz", d + "/cut"); assert os.listdir(d + "/cut") == []
        f = d + "/out/judge_Qwen3-4B_0%d.json.gz"; old = {k: open(f % k, "rb").read() for k in range(3)}; os.remove(f % 2); assert T.judged(texts, d + "/out")[1] == 2; os.remove(f % 1); start("Qwen/Qwen3-4B", 3000, d + "/texts.json.gz", d + "/out"); read = lambda b: json.loads(gzip.decompress(b)); assert open(f % 0, "rb").read() == old[0] and all(read(open(f % k, "rb").read()) == read(old[k]) for k in (1, 2)) and T.judged(texts, d + "/out") == (J, 3)                      # a second start judges what is missing
    print("PASS judges")

def small():
    """fewer and shorter designs, so that a complete analysis takes seconds"""
    import confirm as C, long_runs as V, stopping as P, describe_long as E, test_long_runs as X
    P.L.M_LIST[:] = [1, 9]; P.LOOKS, P.COSTS = (4,), P.COSTS[::3]; V.LENGTHS, V.GRID, V.STAGES, E.SLOTS = (4, 8), tuple(range(1, 13)) + (64,), ((4, 2),), (4, 6)
    for z in (C, V, P, E, T): z.ProcessPoolExecutor = X.Serial
def recorded(d, blocks=T.BLOCKS, seed=5):
    """made-up battles, their selection and made-up judges that agree with people only in part"""
    made_up(seed); T.select(d); votes, texts = json.load(open(d + "/votes.json")), json.load(gzip.open(d + "/texts.json.gz", "rt")); rng = np.random.default_rng(seed); os.makedirs(d + "/out"); names = {z for v in votes.values() for p in v for z in (p["a"], p["b"])}
    for j, name in enumerate(("microsoft/Phi-4-mini-instruct", "Qwen/Qwen3-4B")):
        like = {z: rng.normal(0, .4) for z in sorted(names)}
        for k in range(blocks + j):                                                                                                       # the second judge is one block ahead
            if k == len(texts): break
            M = np.zeros((len(texts[k]), T.JUDGED, 2, 2))
            for n, p in enumerate(texts[k]):
                human = next(dict(zip(x["ids"], x["votes"])) for x in votes[p["set"]] if (x["a"], x["b"]) == (p["a"], p["b"])); z = np.array([.5 * human[i[0]] + like[p["a"]] - like[p["b"]] for i in p["items"]]) + rng.normal(0, 1, T.JUDGED); first = np.array([i[4] for i in p["items"]])
                for o in (0, 1): side = np.where(first ^ o == 1, -1, 1); M[n, :, o, 0] = side * z + .5 + rng.normal(0, .3, T.JUDGED)
            with gzip.open(d + "/out/judge_%s_%02d.json.gz" % (name.split("/")[-1], k), "wt") as f: json.dump(dict(judge=name, revision="r", block=k, pairs=[[p["set"], p["a"], p["b"]] for p in texts[k]], logp_AB=M.tolist()), f)
    return votes, texts

def complete():
    """rows against direct counts; all analyses use the same pairs; contributions add up"""
    small()
    with tempfile.TemporaryDirectory() as d:
        votes, texts = recorded(d); J, blocks = T.judged(texts, d + "/out"); assert blocks == T.BLOCKS; R = T.rows(votes, J); T.describe(votes, J, R); raw = {(x["judge"].split("/")[-1], x["block"]): x for f in os.listdir(d + "/out") for x in [json.load(gzip.open(d + "/out/" + f, "rt"))]}
    assert len({(r["group"], r["task"], r["a"], r["b"]) for r in R}) == len(R); found = 0
    for key in T.SETS:
        for p in votes[key]:
            n, W, L = len(p["votes"]), p["votes"].count(1), p["votes"].count(-1); k = p["block"]; at = next(i for i, x in enumerate(texts[k]) if (x["set"], x["a"], x["b"]) == (key, p["a"], p["b"]))
            for j in T.JUDGES:
                r = [x for x in R if x["group"] == j and x["task"] == key and {x["a"], x["b"]} == {p["a"], p["b"]}]; assert len(r) == (abs(W - L) >= .02 * n)
                if not r: continue
                a = b = 0
                for (_, _, _, _, first), z in zip(texts[k][at]["items"], raw[j, k]["logp_AB"][at]):
                    shown = [("b", "a") if first else ("a", "b"), ("a", "b") if first else ("b", "a")]; says = {s[0 if u > v else 1] for s, (u, v) in zip(shown, z)}; a += says == {"a"}; b += says == {"b"}
                r = r[0]; good = r["a"] == p["a"]; assert good == (W > L); hi, lo = max(W, L), min(W, L); assert np.allclose((r["w"], r["l"], r["q"], r["e"], r["gap"], r["items"]), ((a if good else b) / T.JUDGED, (b if good else a) / T.JUDGED, (W + L) / n, lo / (W + L), (hi - lo) / n, n)); found += 1
    print("rows agree with direct counts:", found, "of", len(R)); assert found == len(R); keep = {z for i, z in enumerate(sorted({(r["task"], r["a"], r["b"]) for r in R})) if i % 4 == 0}; R = [r for r in R if (r["task"], r["a"], r["b"]) in keep]; out = json.loads(json.dumps(T.analyse(R))); test = sum(r["task"] == "test" for r in R)
    assert set(out["decisions"]) == {k for k in out["decisions"] if k[0] == "A"} and len(out["decisions"]) == 7 and out["slots"]["summary"]["cases"] == 2 * test and out["stopping"][T.TITLE]["pairs"] == out["length"][T.TITLE]["pairs"] == test // 2; x = out["pairs"][T.TITLE + ", 6 slots"]["classes"]; assert abs(x["all"]["contribution"]["mean"] - x["votes help"]["contribution"]["mean"] - x["votes mislead"]["contribution"]["mean"]) < 1e-9
    assert abs(out["length"][T.TITLE]["lengths"]["4"]["gain"]["mean"] - out["pairs"][T.TITLE + ", 4 slots"]["classes"]["all"]["contribution"]["mean"]) < 1e-9 and abs(out["length"][T.TITLE]["lengths"]["8"]["gain"]["mean"] - out["slots"]["average"]["8"]["difference"]["fixed_minus_adaptive"]["mean"]) < 1e-9; print("PASS complete analysis")

def frozen():
    """`final` runs once and refuses changed programs, changed inputs, a second run and too few blocks; every prediction can fail alone, and missing results count as failed"""
    from stopping import LIMIT; keep = T.analyse, T.here, T.BLOCKS, T.JUDGED
    try:
        T.analyse = lambda R: dict(rows_used=len(R), decisions=T.decisions({}))
        with tempfile.TemporaryDirectory() as d:
            recorded(d, 12); os.makedirs(d + "/p/x"); open(d + "/p/text", "w").write("frozen"); fr = dict(sha256={"text": T.sha(d + "/p/text")}, inputs={f: T.sha(d + "/" + f) for f in ("votes.json", "texts.json.gz")}); json.dump(fr, open(d + "/p/x/FREEZE.json", "w")); T.here = d + "/p/x"; go = lambda out: T.final(d + "/votes.json", d + "/texts.json.gz", d + "/out", d + "/" + out); go("a.json"); out = json.load(open(d + "/a.json")); assert out["blocks"] == 12 and not any(out["decisions"].values()) and len(out["decisions"]) == 7 and out["rows_used"] == len(out["rows"]); again = 0
            for change in (None, "/p/text", "/votes.json", "/texts.json.gz", "few"):
                f = change if change and change != "few" else None
                if f: old = open(d + f, "rb").read(); open(d + f, "ab").write(b" ")
                if change == "few": [os.remove(d + "/out/judge_Qwen3-4B_%02d.json.gz" % k) for k in range(9, 13)]
                try: go("a.json" if change is None else "b.json")
                except AssertionError: again += 1
                if f: open(d + f, "wb").write(old)
            assert again == 5 and not os.path.exists(d + "/b.json")
    finally: T.analyse, T.here, T.BLOCKS, T.JUDGED = keep
    t = T.TITLE; good = lambda: dict(slots=dict(summary={"8": dict(helps=40, one_is_enough=.95)}, average={"8": dict(difference=dict(adaptive_minus_fixed_plus_1=dict(ci=[.1, .9]), fixed_minus_adaptive=dict(ci=[-.4, .4])))}), stopping={t: {"at the error of 9 at once": dict(saves_per_cent=dict(order=dict(ci=[26, 40]), simple=dict(ci=[25.5, 40])), saved_by_choosing=dict(ci=[-.2, .2]))}},
        pairs={t + ", 64 slots": dict(classes={"votes help": dict(contribution=dict(ci=[-.4, .4]), fixed=5., adaptive=5.2), "votes mislead": dict(contribution=dict(ci=[-3, -1]), fixed=20., adaptive=23.)})}, length={t + LIMIT: dict(lengths={str(N): dict(worth=dict(ci=[-1., .099 * N])) for N in (16, 32, 64)})}); assert all(T.decisions(good()).values()); w = lambda x: x["stopping"][t]["at the error of 9 at once"]; c = lambda x: x["pairs"][t + ", 64 slots"]["classes"]; a = lambda x: x["slots"]["average"]["8"]["difference"]
    for i, change in [(0, lambda x: x["slots"]["summary"]["8"].update(one_is_enough=.949)), (0, lambda x: x["slots"]["summary"]["8"].update(helps=0)), (1, lambda x: a(x)["adaptive_minus_fixed_plus_1"].update(ci=[-.01, .5])), (2, lambda x: a(x)["fixed_minus_adaptive"].update(ci=[-.1, .51])), (2, lambda x: a(x)["fixed_minus_adaptive"].update(ci=[-.6, .1])), (3, lambda x: w(x)["saves_per_cent"]["simple"].update(ci=[24, 40])), (3, lambda x: w(x)["saves_per_cent"].pop("order")),
                      (4, lambda x: w(x)["saved_by_choosing"].update(ci=[0, .26])), (5, lambda x: c(x)["votes help"]["contribution"].update(ci=[-.51, .1])), (5, lambda x: c(x)["votes mislead"].update(adaptive=20.1)), (6, lambda x: x["length"][t + LIMIT]["lengths"]["32"]["worth"].update(ci=[0, 3.3]))]: x = good(); change(x); assert list(T.decisions(x).values()) == [j != i for j in range(7)], (i, T.decisions(x))
    print("PASS the frozen analysis and its decisions")

if __name__ == "__main__": {"choice": choice, "judge": judge, "complete": complete, "frozen": frozen}[sys.argv[1]]()
