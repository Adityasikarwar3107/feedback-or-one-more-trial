"""Exploratory: what is it worth to choose the order of two answers after every verdict?   (Article, paragraph after Theorem 4; technical report, Note 8, "Two arms, and a judge with an order effect")
Every judge saw every pair of answers in both orders.  For a judge and a pair of models let a be the share of its verdicts for the better model when the answer of that model comes first, and b the same share when it comes second.
A trial is one verdict on a random item in one of the two orders; both shares are known.  For every number n of trials the program computes, exactly, the least error of the plans that fix the numbers of both orders in advance and that of the best plan
that chooses the order after every verdict (error: mean over the two possible signs), and the number of additional trials with which a fixed plan is at least as good.  This analysis was written after the results of the frozen ones and is not a prediction.
usage: python order_of_answers.py test
       python order_of_answers.py OUT.json lm::NAME::FIRST::SECOND::TASK,TASK ... arena::NAME::VOTES.json::TEXTS.json.gz::FOLDER     (FIRST: folder with gen_* and judge_* files, SECOND: folder with swap_* files)"""
import collections, glob, gzip, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from math import comb, log
import numpy as np
SLOTS, TOP, MORE, MARGIN, TIE = (4, 8, 16, 32), 32, 12, .02, 1e-11
binomial = lambda n, p: np.array([comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])

def fixed(a, b, N):
    """least error of a fixed plan for every number of trials up to N, by summing over the counts of verdicts for the first model in both orders"""
    A = [(binomial(n, a), binomial(n, 1 - b)) for n in range(N + 1)]; B = [(binomial(n, b), binomial(n, 1 - a)) for n in range(N + 1)]
    return np.array([min(np.minimum(np.outer(A[k][0], B[n - k][0]), np.outer(A[k][1], B[n - k][1])).sum() for k in range(n + 1)) / 2 for n in range(N + 1)])

def adaptive(a, b, N):
    """least error of a plan that chooses the order after every verdict, by backward induction on the two net counts that determine the evidence"""
    u, v = log(a / (1 - b)), log((1 - a) / b); I = np.arange(-N, N + 1); g = np.minimum(np.exp(np.minimum(I[:, None] * u + I[None, :] * v, 0)), 1); out = [g[N, N] / 2]
    for m in range(1, N + 1):                                                  # the array loses its rim in every step; the middle stays the start of the experiment
        one = (1 - b) * g[2:, 1:-1] + b * g[1:-1, 2:]; two = (1 - a) * g[1:-1, :-2] + a * g[:-2, 1:-1]; g = np.minimum(one, two); out.append(g[N - m, N - m] / 2)
    return np.array(out)

def case(z):
    a, b = z; f, d = fixed(a, b, TOP + MORE), adaptive(a, b, TOP + MORE); need = [next(k for k in range(MORE + 1) if f[n + k] <= d[n] * (1 + TIE)) for n in range(1, TOP + 1)]; gain = [100 * (f[n] - d[n]) for n in range(1, TOP + 1)]
    return dict(a=a, b=b, need=need, gain=gain, error=[100 * f[n] for n in range(1, TOP + 1)])

# ---------------------------------------------------------------- recorded verdicts
def clip(k, n): return min(max(k / n, .5 / n), 1 - .5 / n)                      # a share of 0 or 1 is replaced by half a verdict
def lm(first, second, tasks):
    J = lambda f: json.load(gzip.open(f, "rt")); rows = []
    for t in tasks.split(","):
        ok = {}
        for f in glob.glob(f"{first}/gen_{t}_*.json.gz"): d = J(f); ok[d["model"].split("/")[-1]] = float(np.mean([r["ok"] for r in d["rows"]]))
        for f in sorted(glob.glob(f"{first}/judge_{t}_*.json.gz")):
            x, y = J(f), J(f"{second}/swap_{t}_" + os.path.basename(f).split("_", 2)[2]); assert x["complete"] and y["complete"] and x["judge"] == y["judge"]; V = collections.defaultdict(lambda: ([], []))
            for d in (x, y):
                for (a, b, i, swap), (p, q) in zip(d["pairs"], d["logp_AB"]):
                    gap = ok[a] - ok[b]; w = 1 if (gap > 0) != bool(swap) else 0                                   # 1: the answer of the better model comes first
                    V[(a, b) if gap > 0 else (b, a)][0 if w else 1].append(.5 if p == q else float((p > q) == bool(w)))
            for (a, b), (s, z) in V.items():
                assert len(s) == len(z) > 0
                if ok[a] - ok[b] >= MARGIN: rows.append(dict(judge=x["judge"].split("/")[-1], task=t, models=(a, b), items=len(s), shares=(clip(sum(s), len(s)), clip(sum(z), len(z))), extreme=sum(s) in (0, len(s)) or sum(z) in (0, len(z))))
    return rows
def arena(votes, texts, folder):
    V = {(p["a"], p["b"]): np.array(p["votes"]) for p in json.load(open(votes))["test"]}; T = json.load(gzip.open(texts, "rt")); rows = []
    for f in sorted(glob.glob(f"{folder}/judge_*.json.gz")):
        d = json.load(gzip.open(f, "rt"))
        for p, z in zip(T[d["block"]], np.array(d["logp_AB"])):
            if p["set"] != "test": continue
            v = V[p["a"], p["b"]]; gap = float(np.mean(np.sign(v))); a, b = (p["a"], p["b"]) if gap > 0 else (p["b"], p["a"]); s, y = [], []
            if abs(gap) < MARGIN: continue
            for i, q in zip(p["items"], z):
                for k in (0, 1):
                    first = p["b"] if i[4] ^ k else p["a"]; x = .5 if q[k][0] == q[k][1] else float((q[k][0] > q[k][1]) == (first == a)); (s if first == a else y).append(x)
            rows.append(dict(judge=d["judge"].split("/")[-1], task="arena", models=(a, b), items=len(s), shares=(clip(sum(s), len(s)), clip(sum(y), len(y))), extreme=sum(s) in (0, len(s)) or sum(y) in (0, len(y))))
    return rows

def describe(name, R, C):
    q = lambda x: " ".join("%.3f" % z for z in np.quantile(x, [.05, .25, .5, .75, .95])); a, b = np.array([c["a"] for c in C]), np.array([c["b"] for c in C]); out = dict(cases=len(C), misleading=int((a + b < 1).sum()), extreme=sum(r["extreme"] for r in R))
    print("SET", name, "| cases", len(C), "judges", len({r["judge"] for r in R}), "models", len({m for r in R for m in r["models"]}), "| verdicts of both orders together mislead in", out["misleading"], "| shares of 0 or 1:", out["extreme"], "| a - b, quantiles 5 25 50 75 95%:", q(a - b), "| its size:", q(abs(a - b)), flush=True)
    for n in SLOTS + ("all",):
        k = np.array([max(c["need"]) if n == "all" else c["need"][n - 1] for c in C]); g = np.array([max(c["gain"]) if n == "all" else c["gain"][n - 1] for c in C]); h = k > 0; o = out[str(n)] = dict(helps=int(h.sum()), needed={int(i): int(m) for i, m in sorted(collections.Counter(k[h].tolist()).items())}, median_gain=float(np.median(g[h])) if h.any() else 0., largest_gain=float(g.max()), one_is_enough=float((k[h] <= 1).mean()) if h.any() else 1.)
        print("   trials", "1 to %d" % TOP if n == "all" else n, "| choice helps in", o["helps"], "of", len(C), "| additional trials needed", o["needed"], "| one is enough: %.4f" % o["one_is_enough"], "| gain in points, median %.3f largest %.3f" % (o["median_gain"], o["largest_gain"]), flush=True)
    return out

def test():
    """against check 47 of the archive, against all plans for three trials and all histories, and symmetry"""
    for (a, b), most in (((.8, .6), 2), ((.9, .5), 3), ((.95, .3), 6), ((.7, .7), 0)): assert max(case((a, b))["need"]) <= most, (a, b)
    assert case((.9, .5))["need"][2] == 1 and abs(case((.9, .5))["gain"][2] - 2.0) < .005 and max(case((.7, .7))["need"]) == 0
    rng = np.random.default_rng(3)
    for _ in range(40):
        a, b = rng.uniform(.05, .95, 2)
        def best(P, Q, m):                                                      # masses of the two signs
            if m == 0: return min(P, Q) / 2
            return min(best(P * a, Q * (1 - b), m - 1) + best(P * (1 - a), Q * b, m - 1), best(P * b, Q * (1 - a), m - 1) + best(P * (1 - b), Q * a, m - 1))
        def plan(s):
            H = [(1., 1.)]
            for o in s: H = [z for P, Q in H for z in (((P * a, Q * (1 - b)), (P * (1 - a), Q * b)) if o == 0 else ((P * b, Q * (1 - a)), (P * (1 - b), Q * a)))]
            return sum(min(z) for z in H) / 2
        d, f = adaptive(a, b, 6), fixed(a, b, 6)
        for n in range(6): assert abs(d[n] - best(1., 1., n)) < 1e-14 and abs(f[n] - min(plan([0] * k + [1] * (n - k)) for k in range(n + 1))) < 1e-14
        c, e = case((a, b)), case((1 - b, 1 - a)); assert c["need"] == e["need"] and np.allclose(c["gain"], e["gain"], atol=1e-11)       # the same two arms, seen from the other model
    # made-up files: the better model is y (listed second); a judge is right in 9 of 10 items if its answer comes first and in 4 of 10 otherwise, one of the latter with equal probabilities
    import tempfile
    with tempfile.TemporaryDirectory() as D:
        W = lambda f, d: gzip.open(os.path.join(D, f), "wt").write(json.dumps(d)); swap = [int(z) for z in rng.integers(0, 2, 10)]
        for m, n in (("o/x", 3), ("o/y", 7)): W("gen_t_%s.json.gz" % m[2:], dict(model=m, rows=[dict(ok=i < n) for i in range(10)]))
        def verdict(i, first):                                                  # log-probabilities of A (first answer) and B
            right = i != 0 if first == "y" else i < 4; says_y = right; z = (-.1, -2.) if says_y == (first == "y") else (-2., -.1); return (-1., -1.) if first == "x" and i == 3 else z
        for name, flip in (("judge", 0), ("swap", 1)): W(name + "_t_J.json.gz", dict(judge="o/J", complete=True, pairs=[["x", "y", i, bool(z ^ flip)] for i, z in enumerate(swap)], logp_AB=[verdict(i, "y" if z ^ flip else "x") for i, z in enumerate(swap)]))
        R = lm(D, D, "t"); assert len(R) == 1 and R[0]["models"] == ("y", "x") and np.allclose(R[0]["shares"], (.9, .35)) and not R[0]["extreme"], R
        json.dump(dict(test=[dict(a="x", b="y", votes=[-1, -1, 1, 0])], learning=[]), open(os.path.join(D, "votes.json"), "w")); W("texts.json.gz", [[dict(set="test", a="x", b="y", items=[["id", "q", "ax", "ay", z] for z in swap])]]); os.remove(os.path.join(D, "judge_t_J.json.gz"))
        W("judge_J_00.json.gz", dict(judge="o/J", block=0, logp_AB=[[[verdict(i, "y" if z ^ k else "x") for k in (0, 1)] for i, z in enumerate(swap)]])); Q = arena(os.path.join(D, "votes.json"), os.path.join(D, "texts.json.gz"), D); assert len(Q) == 1 and Q[0]["models"] == ("y", "x") and np.allclose(Q[0]["shares"], (.9, .35)), Q
    print("PASS")

def main(target, *sets):
    out = {}; everything = [], []
    for s in sets:
        kind, name, *arg = s.split("::"); R = dict(lm=lm, arena=arena)[kind](*arg)
        with ProcessPoolExecutor() as pool: C = list(pool.map(case, [r["shares"] for r in R], chunksize=8))
        judge = {j: [z for z in zip(R, C) if z[0]["judge"] == j] for j in sorted({r["judge"] for r in R})}
        out[name] = dict(summary=describe(name, R, C), judges={j: describe(name + ", " + j, *map(list, zip(*z))) for j, z in judge.items()}, rows=[dict(r, **c) for r, c in zip(R, C)]); everything[0].extend(R); everything[1].extend(C)
    if len(sets) > 1: out["all"] = dict(summary=describe("all", *everything))
    json.dump(out, open(target, "w"))
if __name__ == "__main__": test() if sys.argv[1:] == ["test"] else main(*sys.argv[1:])
