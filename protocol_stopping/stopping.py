"""Feedback for stopping and feedback for choosing, with designs that were learned on other pairs of systems.   Analysis of PROTOCOL.md in this folder, with the laws and rows of protocol_lm, protocol_human, protocol_confirm and protocol_ratings.
usage: python stopping.py explore FOLDER OUT.json      (first data: config.json, lm_heldout.json, config_ties.json, lm_ties_heldout.json, human_counts_ties.json as far as they exist)
       python stopping.py final FOLDER OUT.json        (once; needs FREEZE.json; config_ties.json with confirm.json, human_counts_ties.json with ratings_final.json)

A slot buys a vote or a test.  A law (s, p, q, e): a vote reports with probability s and is then right with probability p, a test reports with probability q and is then wrong with probability e.
Every design below is chosen on the learning pairs (equal weights, both signs equally likely) and applied unchanged to the test pairs, where its error and its mean number of slots are computed exactly.
at_once   n slots at once: the best number of tests and the best decision for every outcome (one design for every n)
lead      one instrument; stop as soon as one system leads by k reports.  Learned: the instrument and k
simple    votes and tests in a fixed proportion, spread evenly; every report counts once; stop as soon as one system leads by k reports.  Learned: the proportion (in eighths), which comes first, and k
order     the kind of every slot is fixed in advance, in an order found by local search; stop, and decide, as is best for the learning pairs given all counts so far
choice    after every slot the best of stopping, a vote and a test for the learning pairs, given all counts so far
order/b, simple/b      the same as order and simple, but the slots are sent in batches of b and the comparison can stop only after a complete batch
All but the first use at most MOST slots and minimise error + c * (mean number of slots); every c of COSTS gives one design.  Between two neighbouring designs a draw made in advance gives every point of the line between them.
"slots at the error of nine at once" is the mean number of slots at which this path, from large to small c, first has the error of at_once with n = 9 on the same test pairs.
Groups whose title ends in LIMIT choose the designs on the test pairs themselves: a limit for every way of learning one design for all pairs."""
import hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import comb
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm", "protocol_human")]
import lm_core as L, designs as D, silent as S, silent_analysis as A, confirm as C
MOST, COSTS, LEADS, AT_ONCE = 24, tuple(float(x) for x in np.geomspace(.1, .0005, 24)), 12, 13
CLASSES, LOOKS, LIMIT = ("lead", "simple", "order", "choice"), (2, 3, 4, 6), ", chosen on the test pairs"
FLOOR = 1e-9                                      # smallest probability of an outcome on the learning pairs: an outcome that none of them can have (a tie when votes always report) then carries no information

# ---------------------------------------------------------------- counts
@lru_cache(None)
def layer(n, k=6):
    """all k counts with sum n in lexicographic order"""
    z = np.zeros((1, 0), np.int64); left = np.array([n])
    for _ in range(k - 1): c = left + 1; i = np.repeat(np.arange(len(z)), c); a = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c); z = np.column_stack([z[i], a]); left = left[i] - a
    return np.column_stack([z, left])

B = np.array([[comb(a, b) for b in range(7)] for a in range(MOST + 12)], np.int64)
def rank(z):
    """position of the counts z in layer(sum)"""
    k = z.shape[1]; left = z.sum(1); out = np.zeros(len(z), np.int64)
    for i in range(k - 1): j = k - 1 - i; out += B[left + j, j] - B[left - z[:, i] + j, j]; left = left - z[:, i]
    return out

@lru_cache(None)
def succ(n, k=6): z = layer(n, k); return np.stack([rank(z + np.eye(k, dtype=np.int64)[j]) for j in range(k)], 1).astype(np.int32)

def logs(Z, sign=1, floor=1e-300):
    """laws x 6: logarithms of the probabilities of the six outcomes of a slot (vote right, wrong, silent, test right, wrong, silent) for the sign + (or -)"""
    x = np.log(np.maximum(np.array(S.parts(Z)).T, floor)); return x if sign > 0 else x[:, [1, 0, 2, 4, 3, 5]]

def decide(up, dn): return np.where(np.isclose(up, dn, rtol=1e-9, atol=0), .5, np.where(up > dn, 0., 1.))                    # error of the better decision if the sign is +

# ---------------------------------------------------------------- choice: everything depends on the counts so far
def masses(Z, most=MOST):
    """for every layer the mean probability of one ordered history under + and under -; the lower layers follow from the top one because the outcomes of a vote have total probability one"""
    z = layer(most); M = [np.zeros((len(z), 2))]
    for i in range(0, len(z), 20000):
        for j, sign in enumerate((1, -1)): M[0][i:i + 20000, j] = np.exp(z[i:i + 20000] @ logs(Z, sign, FLOOR).T).mean(1)
    for n in range(most - 1, -1, -1): M.append(M[-1][succ(n)[:, :3]].sum(1))
    return M[::-1]

def choice(M, c):
    """backward induction: value (error + c * slots on the learning pairs) and for every layer the action, 0 stop, 1 vote, 2 test"""
    V = M[-1].min(1) / 2; act = [np.zeros(len(V), np.int8)]
    for n in range(len(M) - 2, -1, -1):
        s, stop, pay = succ(n), M[n].min(1) / 2, c * M[n].sum(1) / 2; vote, test = V[s[:, :3]].sum(1), V[s[:, 3:]].sum(1); go = pay + np.minimum(vote, test); a = np.where(stop <= go * (1 + 1e-12), 0, np.where(vote <= test * (1 + 1e-12), 1, 2)); act.append(a.astype(np.int8)); V = np.where(a == 0, stop, go)
    return float(V[0]), act[::-1]

def play(M, act, Z):
    """exact error and mean number of slots of this design for every law in Z"""
    H = np.ones(1); keep = []
    for n, a in enumerate(act):
        f = decide(*M[n].T); x = np.flatnonzero(H); keep.append((layer(n)[x], np.where(a[x] == 0, H[x] * f[x], 0.), np.where(a[x] > 0, H[x], 0.)))
        if n + 1 < len(act): s = succ(n); H = sum(np.bincount(s[:, j], H * (a == 1 + (j > 2)), len(M[n + 1])) for j in range(6))
    z, err, use = (np.concatenate(x) for x in zip(*keep)); W = logs(Z).T; out = np.zeros((2, len(Z)))
    for i in range(0, len(z), 20000): P = np.exp(z[i:i + 20000] @ W); out += np.stack([err[i:i + 20000] @ P, use[i:i + 20000] @ P])
    return out

# ---------------------------------------------------------------- order: the kind of every slot is fixed in advance
class Orders:
    """designs whose kinds of slots are a word in 0 (vote) and 1 (test); they can stop only after a multiple of `look` slots"""
    def __init__(self, Z, most=MOST, look=1):
        self.most, self.look, self.w = most, look, [[np.exp(layer(n, 3) @ logs(Z, sign, FLOOR)[:, 3 * k:3 * k + 3].T) for sign in (1, -1)] for k in range(2) for n in range(most + 1)]; self.k, self.memo = len(Z), {}
    def mass(self, v, t):
        if (v, t) not in self.memo: self.memo[v, t] = tuple(self.w[v][i] @ self.w[self.most + 1 + t][i].T / self.k for i in range(2))
        return self.memo[v, t]
    def value(self, word, c, full=False):
        at = np.cumsum((0,) + tuple(word)); U = [self.mass(n - t, t) for n, t in enumerate(at)]; V = np.minimum(*U[-1]) / 2; go = [np.zeros(V.shape, bool)]
        for n in range(len(word) - 1, -1, -1):
            (up, dn), t = U[n], at[n]; stop = np.minimum(up, dn) / 2; more = c * (up + dn) / 2 + (V[:, succ(t, 3)].sum(2) if word[n] else V[succ(n - t, 3)].sum(1)); g = stop > more * (1 + 1e-12) if n % self.look == 0 else np.ones(stop.shape, bool); V = np.where(g, more, stop); go.append(g)
        return (float(V[0, 0]), go[::-1], [decide(*u) for u in U]) if full else float(V[0, 0])
    def search(self, c, start=()):
        """best word after neither another number of tests in one batch (for look = 1: the other kind in one slot) nor an exchange of two slots helps any more, from the best evenly spread word and from the words in `start`"""
        b, W = self.look, {}; same = lambda w: tuple(z for i in range(0, self.most, b) for z in sorted(w[i:i + b]))                        # the order within a batch does not matter
        def f(w):
            if w not in W: W[w] = self.value(w, c)
            return W[w]
        def near(w):
            for i in range(0, self.most, b):
                k = len(w[i:i + b])
                for t in range(k + 1): yield w[:i] + (0,) * (k - t) + (1,) * t + w[i + b:]
            for i in range(self.most):
                for j in range(i + 1, min(i + 7, self.most)):
                    if w[i] != w[j]: yield same(w[:i] + (w[j],) + w[i + 1:j] + (w[i],) + w[j + 1:])
        best = min(sorted({same(even(j, x, self.most)) for j in range(9) for x in (0, 1)} | {same(w) for w in start}), key=f); better = True
        while better:
            better = False
            for w in near(best):
                if f(w) < f(best) * (1 - 1e-10): best, better = w, True; break
        return best
    def play(self, word, c, Z):
        _, go, dec = self.value(word, c, True); at = np.cumsum((0,) + tuple(word)); W = logs(Z); H = np.ones((1, 1)); out = np.zeros((2, len(Z)))
        for n, t in enumerate(at):
            P, Q = np.exp(W[:, :3] @ layer(n - t, 3).T), np.exp(W[:, 3:] @ layer(t, 3).T); out += np.stack([((P @ (H * x)) * Q).sum(1) for x in (~go[n] * dec[n], go[n])])
            if n < len(word):
                G = H * go[n]; new = np.zeros((len(layer(n - t + 1 - word[n], 3)), len(layer(t + word[n], 3)))); s = succ(t, 3) if word[n] else succ(n - t, 3)
                for j in range(3):
                    if word[n]: np.add.at(new.T, s[:, j], G.T)
                    else: np.add.at(new, s[:, j], G)
                H = new
        return out

def even(j, first, most=MOST):
    """evenly spread word with j tests in eight slots; first = 1: the tests come as early as possible, first = 0: as late as possible"""
    x = (np.arange(most + 1) * j + first * (8 - 1)) // 8; return tuple(int(v) for v in np.diff(x))

# ---------------------------------------------------------------- lead and simple: every report counts once, stop at a lead of k
RULES = [(j, x) for j in range(9) for x in (0, 1) if x == 0 or 0 < j < 8]                          # tests in eight slots, which kind comes first
def leads(Z, most=MOST, look=1):
    """laws x RULES x LEADS x 2: exact error and mean number of slots; the lead is looked at only after a multiple of `look` slots"""
    s, p, q, e = np.asarray(Z, float).T; r = [(s * p, s * (1 - p)), (q * (1 - e), q * e)]; out = np.zeros((len(Z), len(RULES), LEADS, 2))
    for i, (j, x) in enumerate(RULES):
        for k in range(1, LEADS + 1):
            h = k - 1 + look; H = np.zeros((len(Z), 2 * h + 1)); H[:, h] = 1; o = out[:, i, k - 1]; far = np.abs(np.arange(-h, h + 1)) >= k
            for n, w in enumerate(even(j, x, most), 1):
                up, dn = r[w]; o[:, 1] += H.sum(1); N = H * (1 - up - dn)[:, None]; N[:, 1:] += H[:, :-1] * up[:, None]; N[:, :-1] += H[:, 1:] * dn[:, None]
                if n % look == 0: o[:, 0] += N[:, :h - k + 1].sum(1); N[:, far] = 0
                H = N
            o[:, 0] += H[:, :h].sum(1) + H[:, h] / 2
    return out

# ---------------------------------------------------------------- all slots at once
def at_once(Z, Y, n):
    """best number of tests and best decision table on the laws Z; number of tests, exact errors for the laws Y"""
    a, b, y = logs(Z, 1, FLOOR), logs(Z, -1, FLOOR), logs(Y); best = None
    for t in range(n + 1):
        v, w = layer(n - t, 3), layer(t, 3); m = np.outer(*([comb(x[0] + x[1] + x[2], x[0]) * comb(x[1] + x[2], x[1]) for x in u.tolist()] for u in (v, w))).astype(float)
        up, dn = (np.exp(v @ x[:, :3].T) @ np.exp(w @ x[:, 3:].T).T / len(Z) for x in (a, b)); f = float((m * np.minimum(up, dn)).sum() / 2)
        if best is None or f < best[0] - 1e-15: best = f, t, v, w, m * decide(up, dn)
    _, t, v, w, d = best; return t, ((np.exp(y[:, :3] @ v.T) @ d) * np.exp(y[:, 3:] @ w.T)).sum(1)

# ---------------------------------------------------------------- one setting
def setting(arg):
    """name, m, [(learning rows, test rows), ...], sizes of the batches, costs -> for every class pairs x costs x (error in per cent, slots); for at_once pairs x n (errors)"""
    name, m, parts, looks, costs = arg; out = {k: [] for k in CLASSES + tuple("%s/%d" % (k, b) for k in ("simple", "order") for b in looks)}; once, who, use = [], [], []
    for a, b in parts:
        Z, Y = [A.law(r, m) for r in a], [A.law(r, m) for r in b]; who += [(r["a"], r["b"]) for r in b]; F = [at_once(Z, Y, n) for n in range(1, AT_ONCE + 1)]; once.append(np.stack([x for _, x in F], 1)); note = dict(tests_at_once=[t for t, _ in F])
        pure, every = np.array([j in (0, 8) for j, _ in RULES]), np.ones(len(RULES), bool)
        for k, ok, b in [("lead", pure, 1), ("simple", every, 1)] + [("simple/%d" % b, every, b) for b in looks]:
            X, T = leads(Z, look=b).mean(0), leads(Y, look=b); ix = [np.unravel_index(int(np.argmin(np.where(ok[:, None], X[..., 0] + c * X[..., 1], 9.))), X.shape[:2]) for c in costs]; out[k].append(np.stack([T[:, i, j] for i, j in ix], 1)); note[k] = [(*RULES[i], int(j) + 1) for i, j in ix]
        M = masses(Z); F = [choice(M, c) for c in costs]; out["choice"].append(np.stack([play(M, act, Y).T for _, act in F], 1))
        for b in (1, *looks):
            O, word, G, k = Orders(Z, look=b), (), [], "order" if b == 1 else "order/%d" % b; note[k] = []; note["learning " + k] = []
            for c, (v, _) in zip(costs, F): word = O.search(c, (word,) if word else ()); G.append(O.play(word, c, Y).T); note[k].append("".join(map(str, word))); note["learning " + k].append((v, O.value(word, c)))
            out[k].append(np.stack(G, 1))
        use.append(note)
    X = {k: np.concatenate(v) * [100, 1] for k, v in out.items()}; return dict(name=name, m=m, who=who, use=use, at_once=100 * np.concatenate(once), **X)

# ---------------------------------------------------------------- comparison on the test pairs
def path(E, T): return np.concatenate([np.full((*E.shape[:-1], 1), 50.), E], -1), np.concatenate([np.zeros((*T.shape[:-1], 1)), T], -1)                    # starts with no slot at all
def slots_at(E, T, target):
    """mean number of slots at which the path first has this error; MOST if it never has"""
    E, T = path(E, T); ok = E <= target[..., None] + 1e-12; i = np.maximum(ok.argmax(-1), 1)[..., None]; g = lambda x, i: np.take_along_axis(x, i, -1)[..., 0]; a, b, u, v = g(E, i - 1), g(E, i), g(T, i - 1), g(T, i); w = np.where(a > b, (a - target) / np.where(a > b, a - b, 1), 0.); return np.where(ok.any(-1), u + np.clip(w, 0, 1) * (v - u), float(MOST))
def error_at(E, T, slots):
    """error of the path when it first has this mean number of slots"""
    E, T = path(E, T); ok = T >= slots; i = np.maximum(ok.argmax(-1), 1)[..., None]; g = lambda x, i: np.take_along_axis(x, i, -1)[..., 0]; a, b, u, v = g(E, i - 1), g(E, i), g(T, i - 1), g(T, i); w = np.where(v > u, (slots - u) / np.where(v > u, v - u, 1), 0.); return np.where(ok.any(-1), a + np.clip(w, 0, 1) * (b - a), g(E, np.full_like(i, E.shape[-1] - 1)))

TARGETS, MEAN = (5, 9, 13), 5.
def weights(who, draws=10000, seed=0x135296c):
    """first row: every pair once; then the numbers of copies of the pairs when the systems are drawn with replacement, as in protocol_lm/designs.py"""
    s = sorted({z for q in who for z in q}); rng = np.random.default_rng(seed); w = rng.multinomial(len(s), np.full(len(s), 1 / len(s)), size=draws); ix = {x: i for i, x in enumerate(s)}; W = (w[:, [ix[a] for a, _ in who]] * w[:, [ix[b] for _, b in who]]).astype(float); W = np.vstack([np.ones(len(who)), W[W.sum(1) > 0]]); return W / W.sum(1, keepdims=True)
def ci(x): return dict(mean=float(x[0]), ci=[float(v) for v in np.quantile(x[1:], (.025, .975))])
text = lambda d: "%.2f (%.2f to %.2f)" % (d["mean"], *d["ci"])

def compare(R, title):
    """means over the settings (equal weights) with intervals over systems"""
    who, names = R[0]["who"], [k for k in R[0] if k in CLASSES or "/" in k]; assert all(r["who"] == who for r in R); W = weights(who); once = [W @ r["at_once"] for r in R]; P = [{k: (W @ r[k][..., 0], W @ r[k][..., 1]) for k in names} for r in R]; out = dict(title=title, settings=len(R), pairs=len(who), at_once_error={n: ci(np.mean([o[:, n - 1] for o in once], 0)) for n in TARGETS})
    for n in TARGETS:
        Q = {k: [slots_at(*p[k], o[:, n - 1]) for p, o in zip(P, once)] for k in names}; T = {k: np.mean(v, 0) for k, v in Q.items()}; d = dict(slots={k: ci(v) for k, v in T.items()}, saved_by_stopping=ci(n - T["order"]), saved_by_stopping_per_cent=ci(100 * (1 - T["order"] / n)), saved_by_choosing=ci(T["order"] - T["choice"]), lost_by_simple=ci(T["simple"] - T["choice"]), lost_by_lead=ci(T["lead"] - T["choice"]),
            saves_per_cent={k: ci(100 * (1 - v / n)) for k, v in T.items()}, lost_by_batches={k: ci(v - T[k.split("/")[0]]) for k, v in T.items() if "/" in k}, not_reached={k: int(sum(x[0] >= MOST for x in v)) for k, v in Q.items()}, per_setting=[dict(name=r["name"], m=r["m"], error=float(o[0, n - 1]), **{k: float(Q[k][i][0]) for k in names}) for i, (r, o) in enumerate(zip(R, once))]); out["at the error of %d at once" % n] = d
        print("%s | settings %d pairs %d | error of %d at once %s | mean slots at this error: %s | saved by stopping %s, that is %s per cent | saved by choosing %s | simple minus choice %s | lead minus choice %s | not reached %s" % (title, len(R), len(who), n, text(out["at_once_error"][n]), ", ".join("%s %s" % (k, text(v)) for k, v in d["slots"].items()), text(d["saved_by_stopping"]), text(d["saved_by_stopping_per_cent"]), text(d["saved_by_choosing"]), text(d["lost_by_simple"]), text(d["lost_by_lead"]), {k: v for k, v in d["not_reached"].items() if v}), flush=True)
        print("    saved in per cent:", ", ".join("%s %s" % (k, text(v)) for k, v in d["saves_per_cent"].items()), flush=True)
    E = {k: np.mean([error_at(*p[k], MEAN) for p in P], 0) for k in names}; five = np.mean([o[:, int(MEAN) - 1] for o in once], 0); d = out["error with %g slots on average" % MEAN] = dict(error={**{k: ci(v) for k, v in E.items()}, "at_once": ci(five)}, stopping=ci(five - E["order"]), choosing=ci(E["order"] - E["choice"]), simple_minus_choice=ci(E["simple"] - E["choice"]))
    print("    error with %g slots on average: %s | stopping lowers it by %s | choosing by a further %s | simple minus choice %s" % (MEAN, ", ".join("%s %s" % (k, text(v)) for k, v in d["error"].items()), text(d["stopping"]), text(d["choosing"]), text(d["simple_minus_choice"])))
    for x, r in zip(out["at the error of 9 at once"]["per_setting"], R): i = min(range(len(COSTS)), key=lambda i: abs(np.mean(r["choice"][:, i, 1]) - x["choice"])); print("    %-28s m %2d error %.2f |" % (x["name"], x["m"], x["error"]), " ".join("%s %.2f" % (k, x[k]) for k in CLASSES), "| tests in 9 at once %s, simple %s, order %s" % ([u["tests_at_once"][8] for u in r["use"]], [u["simple"][i] for u in r["use"]], [u["order"][i][:12] for u in r["use"]]))
    return out

def run(groups):
    """groups: title -> {name: [(learning rows, test rows), ...]}"""
    out = {}
    with ProcessPoolExecutor() as pool:
        for title, parts in groups.items():
            t = time.time(); R = list(pool.map(setting, [(k, m, p, () if title.endswith(LIMIT) else LOOKS, COSTS) for k, p in parts.items() for m in L.M_LIST])); out[title] = dict(compare(R, title), designs=[dict(name=r["name"], m=r["m"], use=r["use"]) for r in R]); out[title]["largest excess of order over choice on the learning pairs"] = max(100 * (b - a) for r in R for u in r["use"] for a, b in u["learning order"]); print("    seconds %.0f" % (time.time() - t), flush=True)
    return out

def explore(folder, target):
    J = lambda f: json.load(open(os.path.join(folder, f))); has = lambda *f: all(os.path.exists(os.path.join(folder, x)) for x in f); by = lambda R, j: [r for r in R if r["group"] == j]; G = {}
    if has("human_counts_ties.json"):
        import human_ties as H; K = J("human_counts_ties.json"); G["translations"] = {"translations": [(H.rows("ende", K["ende"]), H.rows("zhen", K["zhen"]))]}; G["summaries"] = {"summaries": [(H.rows(d, K[d + "/learn"]), H.rows(d, K[d + "/test"])) for d in H.H.DIMS]}
    if has("config.json", "lm_heldout.json"): a, b = [C.always(r) for r in J("config.json")["dev_rows"]], [C.always(r) for t in J("lm_heldout.json")["tasks"].values() for r in t["rows"]]; G["judges asked once"] = {j: [(by(a, j), by(b, j))] for j in sorted({r["group"] for r in b})}
    if has("config_ties.json", "lm_ties_heldout.json"): a, b = J("config_ties.json")["dev_rows"], J("lm_ties_heldout.json")["rows"]; G["judges asked in both orders"] = {j: [(by(a, j), by(b, j))] for j in sorted({r["group"] for r in b})}
    json.dump(run(limit(G)), open(target, "w"))

def limit(G): return {**G, **{k + LIMIT: {j: [(b, b) for _, b in p] for j, p in v.items()} for k, v in G.items()}}

# ---------------------------------------------------------------- the frozen analysis: designs learned on the first data, applied to the new models and to the later translations
NEW, LATER, ONCE = "new models asked in both orders", "later translations", "new models asked once"
def groups(config, human, confirm, ratings):
    """learning rows and test rows as in confirm.py final and ratings.py final"""
    import human_ties as H; by = lambda R, j: [r for r in R if r["group"] == j]; a, b = config["dev_rows"], confirm["rows"]; judges = sorted({r["group"] for r in b}); assert sorted({r["group"] for r in a}) == judges
    G = {NEW: {j: [(by(a, j), by(b, j))] for j in judges}, LATER: {"translations": [(H.rows("ende", human["ende"]) + H.rows("zhen", human["zhen"]), ratings["rows"])]}}
    return {**limit(G), ONCE: {j: [([A.broken(r) for r in x], [A.broken(r) for r in y]) for x, y in v] for j, v in G[NEW].items()}}

def decisions(out):
    """the predictions of PROTOCOL.md; each has to hold for the new models and for the later translations"""
    at = lambda k: out[k]["at the error of 9 at once"]; more = lambda k, name, share: at(k)["saves_per_cent"][name]["ci"][0] > share; small = lambda k: -.25 < at(k)["saved_by_choosing"]["ci"][0] and at(k)["saved_by_choosing"]["ci"][1] < .25
    F = dict(F1_stopping_saves_more_than_a_quarter=lambda k: more(k, "order", 25), F2_choosing_changes_this_by_less_than_a_quarter_of_a_slot=small, F3_the_simple_rule_saves_more_than_a_quarter=lambda k: more(k, "simple", 25),
             F4_looking_after_every_fourth_slot_saves_more_than_a_fifth=lambda k: more(k, "order/4", 20), F5_choosing_is_worth_less_than_a_quarter_of_a_slot_with_known_laws=lambda k: small(k + LIMIT))
    return {f: dict({k: bool(g(k)) for k in (NEW, LATER)}, holds=all(g(k) for k in (NEW, LATER))) for f, g in F.items()}

def final(folder, target):
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "the final analysis has already been run"
    for f, h in fr["sha256"].items(): assert sha(os.path.join(here, "..", f)) == h, f"{f} differs from the frozen file"
    for f, h in fr["inputs"].items(): assert sha(os.path.join(folder, f)) == h, f"{f} differs from the frozen input"
    out = run(groups(*(json.load(open(os.path.join(folder, f))) for f in ("config_ties.json", "human_counts_ties.json", "confirm.json", "ratings_final.json")))); out["decisions"] = decisions(out)
    json.dump(out, open(target, "w")); print("DECISIONS", json.dumps(out["decisions"], indent=1), flush=True)

if __name__ == "__main__": t = time.time(); {"explore": explore, "final": final}[sys.argv[1]](*sys.argv[2:]); print("seconds %.0f" % (time.time() - t))
