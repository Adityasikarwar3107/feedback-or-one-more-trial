"""Three policies: which one is the best, and what is it worth to choose the next comparison after every outcome?   Exact computations, no simulation.
Three policies are in an unknown strict order, and all six orders are equally likely.  A trial compares two of them with one instrument, a vote or a confirmation, and ends with a win of the first, a win of the second or no report.
The probabilities depend on the instrument and on the ranks of the two policies.  A design names one policy after n trials and errs if this is not the best one.
  adaptive   pair and instrument are chosen after every outcome
  fixed      the number of trials of every pair and instrument is fixed in advance
  look k     as fixed, but with one decision about all the rest after the first k outcomes
A law is a list of pairs (win, loss), seen from the better policy: votes for the ranks (1,2), (1,3), (2,3), then, if both instruments are used, confirmations for the same ranks.
usage: python three.py explore|count|final FOLDER OUT.json      (inputs and predictions: PROTOCOL.md; count prints the numbers of triples of the later data and nothing else)"""
import collections, hashlib, itertools, json, multiprocessing, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import comb
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", f) for f in ("protocol_lm", "protocol_human", "protocol_confirm")]
PERM = tuple(itertools.permutations(range(3))); PAIRS = ((0, 1), (0, 2), (1, 2)); BEST = np.array([[s for s, p in enumerate(PERM) if p[d] == 0] for d in range(3)])   # PERM[s][label] = rank of this label under order s
TOP = np.array([[p[d] == 0 for p in PERM] for d in range(3)])                                                 # TOP[d, s]: label d is the best under order s
TIE, M_LIST = 1e-11, (1, 3, 5, 9, 15, 25)
_C = np.array([[comb(a, b) for b in range(19)] for a in range(60)], dtype=np.int64)

def table(law):
    """one row for every outcome (action a: rows 3a win of the first label, 3a+1 win of the second, 3a+2 no report), one column for every order"""
    P = np.empty((3 * len(law), 6))
    for a in range(len(law)):
        i, j = PAIRS[a % 3]
        for s, p in enumerate(PERM):
            x, y = p[i], p[j]; w, l = law[a // 3 * 3 + PAIRS.index((min(x, y), max(x, y)))]; w, l = (w, l) if x < y else (l, w); P[3 * a:3 * a + 3, s] = w, l, max(1 - w - l, 0)
    return P

# ---------------------------------------------------------------- states: how often each of K kinds of outcomes has occurred in t trials
@lru_cache(None)
def states(t, K):
    if K == 1: return np.array([[t]], dtype=np.int8)
    return np.concatenate([np.concatenate([np.full((len(z), 1), c, np.int8), z], 1) for c in range(t + 1) for z in (states(t - c, K - 1),)])
def rank(S):
    K = S.shape[1]; r = S.sum(1, dtype=np.int64); out = np.zeros(len(S), np.int64)
    for i in range(K - 1): c = S[:, i].astype(np.int64); k = K - 1 - i; out += _C[r + k, k] - _C[r - c + k, k]; r -= c
    return out
@lru_cache(None)
def succ(t, K):
    S = states(t, K).copy(); out = np.empty((K, len(S)), np.int32)
    for j in range(K): S[:, j] += 1; out[j] = rank(S); S[:, j] -= 1
    return out

def logs(T): return np.log(np.maximum(T, 1e-300))
@lru_cache(None)
def relabelled(n, K):
    """for every order s and state x the index of the state x' whose probability under the first order is that of x under s"""
    S = states(n, K); out = np.empty((6, len(S)), np.int32)
    for s, p in enumerate(PERM):
        X = np.empty_like(S)
        for c in range(K):
            a, o = divmod(c, 3); i, j = PAIRS[a % 3]; x, y = p[i], p[j]; X[:, 3 * (a // 3 * 3 + PAIRS.index((min(x, y), max(x, y)))) + (o if x < y or o == 2 else 1 - o)] = S[:, c]
        out[s] = rank(X)
    return out
def masses(n, T, chunk=40):
    """for every state after n trials and every label: probability of one sequence with these counts and of the event that this label is the best, averaged over the laws and the orders; T: list of tables"""
    K = len(T[0]); S = states(n, K).astype(np.float64); one = np.zeros(len(S)); L = logs(np.stack([t[:, 0] for t in T], 1)); R = relabelled(n, K)
    for c in range(0, len(T), chunk): X = S @ L[:, c:c + chunk]; one += np.exp(X, out=X).sum(1)
    return np.stack([sum(one[R[s]] for s in b) for b in BEST], 1) / (6 * len(T))

def step(V, t, K):
    """V: value after t + 1 trials; result (actions, states): value after t trials if the next one is this action"""
    I = succ(t, K); return np.stack([V[I[a]] + V[I[a + 1]] + V[I[a + 2]] for a in range(0, K, 3)])

def batches(V, n, stop, K):
    """V: value after n trials.  Yields for m = 1 ... n - stop the values after n - m trials of every batch of m further trials (sorted tuples of actions)"""
    F, names = V[None], [()]
    for m in range(1, n - stop + 1):
        G, new, I = [], [], succ(n - m, K)
        for a in range(K // 3): k = [i for i, x in enumerate(names) if not x or x[-1] <= a]; Z = F[k]; G.append(Z[:, I[3 * a]] + Z[:, I[3 * a + 1]] + Z[:, I[3 * a + 2]]); new += [names[i] + (a,) for i in k]
        F, names = np.concatenate(G), new; yield m, names, F

def adaptive(n, T, W=None, rule=True):
    """(error, dict(use: one array of actions for every number of trials so far, final: label that is named)) of the best adaptive design for the average of the laws"""
    K = len(T[0]); W = masses(n, T) if W is None else W; V, use = W.max(1), []
    for t in range(n - 1, -1, -1): Q = step(V, t, K); V = Q.max(0); use.append(Q.argmax(0).astype(np.int8) if rule else None)
    return 1 - float(V[0]), dict(n=n, use=use[::-1], final=W.argmax(1).astype(np.int8))

def look(n, k, T, W=None):
    """(error, dict(first batch, best second batch in every state after k trials, final)) of the best design with one decision after k trials"""
    K = len(T[0]); W = masses(n, T) if W is None else W
    for m, names, F in batches(W.max(1), n, k, K): pass
    second = [names[i] for i in F.argmax(0)]
    for m, names, G in batches(F.max(0), k, 0, K): pass
    i = int(np.argmax(G[:, 0])); return 1 - float(G[i, 0]), dict(n=n, k=k, first=names[i], second=second, final=W.argmax(1).astype(np.int8))

# ---------------------------------------------------------------- fixed designs, by summing over the outcomes of the three pairs
@lru_cache(None)
def multi(n): S = np.array([(a, b, n - a - b) for a in range(n + 1) for b in range(n + 1 - a)]); return S, np.array([comb(n, int(a)) * comb(n - int(a), int(b)) for a, b, _ in S], float)
class Fixed:
    """designs z = (x0, x1, x2), where xj = (votes, confirmations) or (trials,) on pair j"""
    def __init__(self, T): self.L = logs(np.concatenate(T, 1)); self.n = len(T); self.one, self.pair = {}, {}; self.cols = [np.concatenate([np.arange(self.n) * 6 + s for s in b]) for b in BEST]
    def cell(self, j, x):
        if (j, x) not in self.pair:
            X = np.ones((1, self.L.shape[1]))
            for i, n in enumerate(x):
                a = 3 * i + j
                if (a, n) not in self.one: S, M = multi(n); self.one[a, n] = M[:, None] * np.exp(S @ self.L[3 * a:3 * a + 3])
                X = (X[:, None] * self.one[a, n][None]).reshape(-1, self.L.shape[1])
            self.pair[j, x] = X
        return self.pair[j, x]
    def parts(self, z): o = sorted(range(3), key=lambda j: (np.prod([(n + 1) * (n + 2) for n in z[j]]), j)); X, Y, Z = (self.cell(j, z[j]) for j in o); return (X[:, None] * Y[None]).reshape(-1, X.shape[1]), Z
    def scores(self, z): XY, Z = self.parts(z); return np.stack([XY[:, c] @ Z[:, c].T for c in self.cols])
    def error(self, z): return 1 - float(self.scores(z).max(0).sum()) / (6 * self.n)
    def errors(self, z, final):
        """error of every law if the labels final[outcome] are named that another set of laws has chosen"""
        XY, Z = self.parts(z); out = np.zeros(self.n)
        for d, c in enumerate(self.cols): out += (((final == d).astype(float) @ Z[:, c]) * XY[:, c]).sum(0).reshape(len(BEST[d]), self.n).sum(0)
        return 1 - out / 6
@lru_cache(None)
def plans(N, kinds):
    """all fixed designs with N trials, up to a permutation of the pairs, the most even ones first"""
    c = [x for k in range(N + 1) for x in ([(k,)] if kinds == 1 else [(v, k - v) for v in range(k + 1)])]; Z = [(x, y, z) for x in c for y in c if y <= x and sum(x) + sum(y) <= N for z in c if z <= y and sum(x) + sum(y) + sum(z) == N]
    return sorted(Z, key=lambda z: max(map(sum, z)) - min(map(sum, z)))
def fixed(N, F, kinds, target=None):
    """(error, design) of the best fixed design with N trials; with a target the search ends as soon as one design reaches it"""
    b = (2., None)
    for z in plans(N, kinds):
        x = F.error(z)
        if x < b[0]: b = (x, z)
        if target is not None and b[0] <= target: break
    return b

# ---------------------------------------------------------------- known laws
def needed(goal, n, T, kinds, more):
    """(error of the best fixed design with n trials, number of additional trials with which a fixed design is at least as good as goal; more + 1 if this is not enough)"""
    F = Fixed(T); f = fixed(n, F, kinds)[0]; goal *= 1 + TIE; return f, 0 if f <= goal else next((k for k in range(1, more + 1) if fixed(n + k, F, kinds, goal)[0] <= goal), more + 1)
def known(law):
    """one triple with known laws; errors in per cent"""
    T = [table(law)]; out = {}
    for n in (4, 8): W = masses(n, T); a = adaptive(n, T, W, False)[0]; l = look(n, n // 2, T, W)[0]; f, k = needed(a, n, T, 2, 12); out[str(n)] = dict(adaptive=100 * a, look=100 * l, fixed=100 * f, more=k)
    for n in (4, 8, 16):
        best = min((adaptive(n, [table(law[i:i + 3])], None, False)[0], i) for i in (0, 3)); f, k = needed(best[0], n, [table(law[best[1]:best[1] + 3])], 1, 20); out["one instrument, %d" % n] = dict(adaptive=100 * best[0], fixed=100 * f, more=k, votes=best[1] == 0)
    return out

# ---------------------------------------------------------------- learned designs
def reach(d, K):
    """number of outcome sequences that lead to every state after n trials: dict state index -> number"""
    def move(N, t, act):
        I = succ(t, K); out = collections.defaultdict(float)
        for s, x in N.items():
            a = act(s)
            for j in range(3): out[int(I[3 * a + j, s])] += x
        return out
    N = {0: 1.}
    if "use" in d:
        for t in range(d["n"]): N = move(N, t, lambda s: int(d["use"][t][s]))
        return N
    for t, a in enumerate(d["first"]): N = move(N, t, lambda s: a)
    out = collections.defaultdict(float)
    for s, x in N.items():
        M = {s: x}
        for i, a in enumerate(d["second"][s]): M = move(M, d["k"] + i, lambda s: a)
        for z, y in M.items(): out[z] += y
    return out
def play(d, T):
    """error of a design with counts as states for every law"""
    K = len(T[0]); N = reach(d, K); s = np.array(sorted(N)); x = np.array([N[i] for i in s.tolist()]); P = np.exp(states(d["n"], K)[s].astype(float) @ logs(np.concatenate(T, 1))).reshape(len(s), len(T), 6); return 1 - np.einsum("s,slo,so->l", x, P, TOP[d["final"][s]].astype(float)) / 6
N, GRID = 8, tuple(range(5, 15))
at = lambda n: 2 + GRID.index(n)                                                                              # row of the fixed design with n trials
def learned(job):
    """designs with eight trials and fixed designs with 5 to 14, chosen for the average of the learning laws and applied unchanged to the test laws; errors in per cent, one column for every test law"""
    name, m, learning, test = job; A, B = [table(x) for x in learning], [table(x) for x in test]; W = masses(N, A); a, d = adaptive(N, A, W); l, e = look(N, N // 2, A, W); F, G = Fixed(A), Fixed(B); E = [play(d, B), play(e, B)]; L = [a, l]; use = []
    for n in GRID: x, z = fixed(n, F, 2); L.append(x); use.append(z); E.append(G.errors(z, F.scores(z).argmax(0)))
    return dict(name=name, m=m, errors=100 * np.array(E), learning=(100 * np.array(L)).tolist(), plans=use)

def worth(E):
    """E: errors (adaptive, look, fixed with GRID trials) x draws.  Number of trials with which the learned fixed design first has the error of each of the other two (linear between neighbouring numbers), minus N"""
    f = np.minimum.accumulate(E[2:], 0); out = []
    for goal in E[:2]: i = np.clip((f > goal).sum(0), 1, len(GRID) - 1); hi, lo = np.take_along_axis(f, i[None] - 1, 0)[0], np.take_along_axis(f, i[None], 0)[0]; out.append(GRID[0] + np.clip(i - 1 + (hi - goal) / np.maximum(hi - lo, 1e-12), 0, len(GRID) - 1) - N)
    return np.array(out)

def weights(who, draws=10000, seed=0x1354c16):
    """bootstrap over policies: a triple has the product of the numbers of copies of its three policies as weight; the first row is the sample itself"""
    names = sorted({x for w in who for x in w}); ix = {x: i for i, x in enumerate(names)}; c = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=draws); I = np.array([[ix[x] for x in w] for w in who]); w = (c[:, I[:, 0]] * c[:, I[:, 1]] * c[:, I[:, 2]]).astype(float); s = w.sum(1); return np.concatenate([np.full((1, len(who)), 1 / len(who)), w[s > 0] / s[s > 0][:, None]])
def ci(x): return dict(mean=float(x[0]), ci=[float(z) for z in np.quantile(x[1:], (.025, .975))])
def text(d): return "%.2f (%.2f to %.2f)" % (d["mean"], *d["ci"])

# ---------------------------------------------------------------- data
def law_of(rows, m):
    """law of a triple from the rows of its pairs (1,2), (1,3), (2,3), votes with m items; second value: whether all votes and confirmations are right more often than wrong"""
    import silent_analysis as A
    z = [A.law(r, m) for r in rows]; return [(s * p, s * (1 - p)) for s, p, q, e in z] + [(q * (1 - e), q * e) for s, p, q, e in z], all(p > .5 and e < .5 and min(s, q) > 0 for s, p, q, e in z)
def triples(rows, own=False):
    """(group, task) -> [(best, middle, worst), rows of the pairs (1,2), (1,3), (2,3)] for all triples of policies whose three pairs all have a clear winner and form an order; own: policies of different groups are different"""
    G = collections.defaultdict(dict); out = {}
    for r in rows: G[r["group"], r.get("task") or ""][r["a"], r["b"]] = r
    for k in sorted(G):
        R = G[k]; S = sorted({x for p in R for x in p}); name = (lambda x: k[0] + "/" + x) if own else (lambda x: x); out[k] = [((name(a), name(b), name(c)), (R[a, b], R[a, c], R[b, c])) for a in S for b in S if (a, b) in R for c in S if (b, c) in R and (a, c) in R]
    return out

CAP = 150
def cases(T):
    """known laws: at most CAP triples of every group and task, drawn at random; the numbers m take turns; triples with a vote or a confirmation that misleads are left out"""
    out = []
    for i, k in enumerate(sorted(T)):
        X = [(w, r, M_LIST[j % len(M_LIST)]) for j, (w, r) in enumerate(T[k])]; X = [(w, m, law_of(r, m)) for w, r, m in X]; X = [(w, m, z[0]) for w, m, z in X if z[1]]; pick = sorted(np.random.default_rng(0x1354c17 + i).permutation(len(X))[:CAP].tolist()); out += [dict(group=k[0], task=k[1], who=X[j][0], m=X[j][1], law=X[j][2]) for j in pick]
    return out

def describe(title, C, R):
    """summary of the cases with known laws"""
    w = weights([c["who"] for c in C]); out = dict(cases=len(C), triples_of=len({x for c in C for x in c["who"]})); print("KNOWN LAWS,", title, "| cases", len(C), "| policies", out["triples_of"], flush=True); f = lambda k, x: np.array([r[k][x] for r in R], float)
    for k in R[0]:
        more, gain = f(k, "more"), f(k, "fixed") - f(k, "adaptive"); o = out[k] = dict(more=dict(sorted(collections.Counter(more.astype(int).tolist()).items())), median=float(np.median(more)), at_least_two=ci(w @ (more >= 2)), mean_more=ci(w @ more), gain=ci(w @ gain), median_gain=float(np.median(gain)), smallest_gain=float(gain.min()), error=ci(w @ f(k, "adaptive")), share_of_error=ci((w @ gain) / (w @ f(k, "fixed"))))
        print("   %-18s adaptive %s | gain in points %s, median %.2f, smallest %.3f | additional trials %s, mean %s, median %.1f | at least two in %s" % (k, text(o["error"]), text(o["gain"]), o["median_gain"], o["smallest_gain"], o["more"], text(o["mean_more"]), o["median"], text(o["at_least_two"])), end="", flush=True)
        if "look" in R[0][k]: o["kept_by_one_look"] = ci((w @ (f(k, "fixed") - f(k, "look"))) / (w @ gain)); print(" | share of the gain kept with one decision after half of the trials", text(o["kept_by_one_look"]), end="")
        print(flush=True)
    d = f("one instrument, 8", "adaptive") - f("8", "adaptive"); o = out["choice of the instrument"] = dict(points=ci(w @ d), share=ci((w @ d) / (w @ (f("8", "fixed") - f("8", "adaptive"))))); print("   error of the best adaptive design with one instrument minus that with both, 8 trials:", text(o["points"]), "points", flush=True); return out

def average(title, R, who):
    """mean over the settings (judge or raters times m), all with the same test triples"""
    w = weights(who); E = np.mean([r["errors"] for r in R], 0) @ w.T; W = np.mean([worth(r["errors"] @ w.T) for r in R], 0); out = dict(settings=len(R), triples=len(who), error={k: ci(x) for k, x in zip(("adaptive", "look") + tuple("fixed %d" % n for n in GRID), E)}, worth=ci(W[0]), worth_of_one_look=ci(W[1]), gain=ci(E[at(N)] - E[0]), against_one_more=ci(E[at(N + 1)] - E[0]), against_two_more=ci(E[at(N + 2)] - E[0]), look_against_one_more=ci(E[at(N + 1)] - E[1]), kept_by_one_look=ci((E[at(N)] - E[1]) / (E[at(N)] - E[0])))
    print("LEARNED DESIGNS,", title, "| settings", len(R), "| test triples", len(who), "|", " ".join("%s %.2f" % (k, v["mean"]) for k, v in out["error"].items()), "\n   ", " | ".join("%s %s" % (k, text(out[k])) for k in ("gain", "against_one_more", "against_two_more", "worth", "worth_of_one_look", "look_against_one_more", "kept_by_one_look")), flush=True)
    for r in R: r["worth"] = worth(r["errors"].mean(1, keepdims=True))[:, 0].tolist(); print("      %-30s m %2d learning %s | test %s | worth %.2f, one look %.2f | fixed design %s" % (r["name"], r["m"], " ".join("%.2f" % r["learning"][i] for i in (0, 1, at(N), at(N + 1))), " ".join("%.2f" % x for x in r["errors"].mean(1)[[0, 1, at(N), at(N + 1)]]), *r["worth"], r["plans"][GRID.index(N)]), flush=True)
    out["per_setting"] = [dict(name=r["name"], m=r["m"], learning=r["learning"], test=r["errors"].mean(1).tolist(), worth=r["worth"], plans=r["plans"]) for r in R]; return out

# ---------------------------------------------------------------- the two stages
def flat(T): return [x for k in sorted(T) for x in T[k]]
def explore(folder):
    """title -> (triples for known laws, {setting name: (learning triples, test triples)})"""
    import human_ties as H
    J = lambda f: json.load(open(os.path.join(folder, f))); C = J("human_counts_ties.json"); dev, held = J("config_ties.json")["dev_rows"], J("lm_ties_heldout.json")["rows"]; f = H.H.DIMS; by = lambda R, j: [r for r in R if r["group"] == j]; one = lambda *a, **k: flat(triples(*a, **k)); judges = sorted({r["group"] for r in held}); D = {k: H.rows(k, C[k]) for k in ("ende", "zhen")}
    return {"translations 2020": (triples(D["ende"] + D["zhen"], True), {"raters": (one(D["ende"], True), one(D["zhen"], True))}),
            "summaries": (triples([r for d in f for r in H.rows(d, C[d + "/learn"], C[d + "/test"])]), {"raters": (one([r for d in f for r in H.rows(d, C[d + "/learn"])]), one([r for d in f for r in H.rows(d, C[d + "/test"])]))}),
            "first 12 models": (triples(held), {j: (one(by(dev, j)), one(by(held, j))) for j in judges})}
def later(folder):
    import human_ties as H
    J = lambda f: json.load(open(os.path.join(folder, f))); C = J("human_counts_ties.json"); dev, new, rate, chat = J("config_ties.json")["dev_rows"], J("confirm.json")["rows"], J("ratings_final.json")["rows"], J("arena.json")["rows"]; by = lambda R, j, t=None: [r for r in R if r["group"] == j and t in (None, r.get("task"))]; one = lambda *a, **k: flat(triples(*a, **k)); judges = sorted({r["group"] for r in new}); test = [r for r in chat if r["task"] == "test"]
    return {"later translations": (triples(rate, True), {"raters": (one(H.rows("ende", C["ende"]) + H.rows("zhen", C["zhen"]), True), one(rate, True))}),
            "20 new models": (triples(new), {j: (one(by(dev, j)), one(by(new, j))) for j in judges}),
            "chat models": (triples(test), {j: (one(by(chat, j, "learning")), one(by(chat, j, "test"))) for j in sorted({r["group"] for r in chat})})}

def main(stage, folder, target):
    t = time.time()
    if stage == "final":
        fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "the final analysis has already been run"; sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
        for f, h in fr["sha256"].items(): assert sha(os.path.join(here, "..", f)) == h, f"{f} differs from the frozen file"
        for f, h in fr["inputs"].items(): assert sha(os.path.join(folder, f)) == h, f"{f} differs from the frozen input"
    X = dict(explore=explore, count=later, final=later)[stage](folder)
    if stage == "count":
        out = {k: dict(triples={"/".join(filter(None, g)): len(x) for g, x in T.items()}, learning_and_test={j: (len(a), len(b)) for j, (a, b) in S.items()}) for k, (T, S) in X.items()}; print(json.dumps(out, indent=1), flush=True); json.dump(out, open(target, "w")); return
    C = {k: cases(T) for k, (T, _) in X.items()}; jobs = []; who = {}
    for k, (T, S) in X.items():
        print(k, "| triples", {"/".join(filter(None, g)): len(x) for g, x in T.items()}, "| learning and test triples", {j: (len(a), len(b)) for j, (a, b) in S.items()}, "| cases with known laws", len(C[k]), flush=True)
        W = [[w for w, _ in b] for _, b in S.values()]; assert all(w == W[0] for w in W); who[k] = W[0]; jobs += [(k + "::" + j, m, [law_of(r, m)[0] for _, r in a], [law_of(r, m)[0] for _, r in b]) for j, (a, b) in S.items() for m in M_LIST]
    [succ(i, 18) for i in range(N)]; [succ(i, 9) for i in range(16)]; [relabelled(*z) for z in ((4, 18), (N, 18), (4, 9), (8, 9), (16, 9))]; print("tables, %.0f s" % (time.time() - t), flush=True); out = {}
    with ProcessPoolExecutor(min(os.cpu_count(), 4), mp_context=multiprocessing.get_context("fork")) as pool:                # the tables are shared
        L = list(pool.map(learned, jobs)); print("learned designs, %.0f s" % (time.time() - t), flush=True)
        for k in X:
            R = [dict(r, name=r["name"].split("::")[1]) for r in L if r["name"].startswith(k + "::")]; out[k] = dict(learned=average(k, R, who[k]))
        for k in X: Z = list(pool.map(known, [c["law"] for c in C[k]], chunksize=4)); out[k]["known"] = describe(k, C[k], Z); out[k]["rows"] = [dict(c, out=z) for c, z in zip(C[k], Z)]; print("%.0f s" % (time.time() - t), flush=True)
    if stage == "final": out["decisions"] = decisions(out); print("DECISIONS", json.dumps(out["decisions"], indent=1), flush=True)
    json.dump(out, open(target, "w"))
def decisions(out):
    """the predictions U1 to U4 of PROTOCOL.md for every later set"""
    D = {}
    for k, r in out.items():
        x, l = r["known"], r["learned"]; more = x["8"]["more"]; assert sum(more.values()) == x["cases"]
        D[k] = dict(U1=sum(v for m, v in more.items() if m >= 2) >= .95 * x["cases"], U2=l["against_one_more"]["ci"][0] > 0, U3=l["against_two_more"]["ci"][0] > 0, U4=l["kept_by_one_look"]["ci"][0] > .5)
    return D
if __name__ == "__main__": main(*sys.argv[1:4])
