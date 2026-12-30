"""What is choosing the next measurement worth in longer experiments, if the design has to be learned on other pairs?   Exact computations, no simulation.
usage: python long_runs.py explore FOLDER OUT.json [length|stop]      (first data: config.json, lm_heldout.json, config_ties.json, lm_ties_heldout.json, human_counts_ties.json as far as they exist)
       python long_runs.py final FOLDER OUT.json length|stop          (once; config_ties.json, human_counts_ties.json, confirm.json, ratings_final.json; needs FREEZE.json, see PROTOCOL.md)

Laws, designs and data are those of protocol_stopping/stopping.py, whose programs end at 24 slots.  Here a state is a pair of counts, (right, wrong, silent) for the votes and for the tests, so that all masses are matrix products and 64 slots can be treated.
adaptive N      after every slot the better of a vote and a test for the learning pairs, N slots in all
fixed n         n slots at once: best number of tests and best decision for every outcome on the learning pairs
look N k        the first k slots at once; then one decision on the kinds of all other slots, which also go at once.  Learned: everything
worth in slots  the number n at which the fixed schedule first has the error of adaptive N on the same test pairs (linear between neighbouring n), minus N
choice, even    at most TOP slots with free stopping, minimising error + c * (mean number of slots) on the learning pairs: every slot chosen, or the kinds fixed in one of the 16 evenly spread orders
Groups whose title ends in LIMIT choose the designs on the test pairs themselves: a limit for every way of learning one design for all pairs."""
import hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import comb
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm", "protocol_human", "protocol_stopping")]
import stopping as P
A, L, LIMIT = P.A, P.L, P.LIMIT
LENGTHS = (4, 8, 16, 32, 64)
GRID = tuple(range(1, 13)) + tuple(range(14, 21)) + (24,) + tuple(range(30, 37)) + (40, 48) + tuple(range(62, 69)) + (72, 80, 96)
STAGES = ((16, 4), (32, 4), (32, 8), (64, 4), (64, 8), (64, 16))
TOP, COSTS, AIMS = 64, tuple(float(x) for x in np.geomspace(.02, .0003, 12)), (17, 33)
JUDGED = (16, 32, 64)                              # lengths in the predictions

# ---------------------------------------------------------------- counts (right, wrong, silent) with a given sum
@lru_cache(None)
def layer(v): a = np.repeat(np.arange(v + 1), np.arange(v + 1, 0, -1)); b = np.concatenate([np.arange(v + 1 - i) for i in range(v + 1)]); return np.column_stack([a, b, v - a - b])
def at(a, b, v): return a * (v + 1) - a * (a - 1) // 2 + b                                            # position of (a, b, v - a - b) in layer(v)
@lru_cache(None)
def succ(v): a, b, _ = layer(v).T; return [at(a + 1, b, v + 1), at(a, b + 1, v + 1), at(a, b, v + 1)]
@lru_cache(None)
def pred(v): a, b, c = layer(v).T; return [np.where(ok, at(np.maximum(x, 0), np.maximum(y, 0), v - 1), -1) for x, y, ok in ((a - 1, b, a > 0), (a, b - 1, b > 0), (a, b, c > 0))]        # -1: no predecessor
@lru_cache(None)
def swap(v): a, b, _ = layer(v).T; return at(b, a, v)                                                   # right and wrong exchanged
@lru_cache(None)
def ways(v): return np.array([float(comb(v, a) * comb(v - a, b)) for a, b, _ in layer(v).tolist()])     # orders with these counts
@lru_cache(256)
def on(u, v):
    """matrix layer(u) x layer(v): number of ways to go from one count to the other"""
    d = layer(v)[None] - layer(u)[:, None]; ok = (d >= 0).all(2); out = np.zeros(ok.shape); a, b, _ = d[ok].T; out[ok] = ways(v - u)[at(a, b, v - u)]; return out

rows, cols = (lambda X, ix: X[ix[0]] + X[ix[1]] + X[ix[2]]), (lambda X, ix: np.take(X, ix[0], 1) + np.take(X, ix[1], 1) + np.take(X, ix[2], 1))
class Laws:
    """probabilities of ordered histories with given counts if the sign is +, for the laws Z = [(s, p, q, e), ...]"""
    def __init__(self, Z, floor=1e-300): self.x, self.k, self.memo = P.logs(Z, 1, floor), len(Z), {}
    def part(self, kind, v):
        if (kind, v) not in self.memo: self.memo[kind, v] = np.exp(layer(v) @ self.x[:, 3 * kind:3 * kind + 3].T)
        return self.memo[kind, v]
    def mass(self, v, t): return self.part(0, v) @ self.part(1, t).T / self.k                            # mean over the laws
    def both(self, v, t): u = self.mass(v, t); return u, u[swap(v)][:, swap(t)]                          # sign +, sign -
    def add(self, v, t, H): return np.einsum("ij,ij->j", self.part(0, v), H @ self.part(1, t))            # for every law the sum of H * probability

# ---------------------------------------------------------------- a given number of slots
def fixed(Z, Y, n):
    """best number of tests on the laws of Z; number, errors for the laws of Y"""
    best = None
    for t in range(n + 1):
        up, dn = Z.both(n - t, t); w = np.outer(ways(n - t), ways(t)); f = float((w * np.minimum(up, dn)).sum() / 2)
        if best is None or f < best[0] - 1e-15: best = f, t, w * P.decide(up, dn)
    f, t, H = best; return t, Y.add(n - t, t, H), f

def last(Z, N): U = [Z.both(N - t, t) for t in range(N + 1)]; return [np.minimum(*u) / 2 for u in U], [P.decide(*u) for u in U]

def adaptive(Y, N, leaves):
    """errors for the laws of Y of the design with N slots that is best for the learning laws; value there"""
    V, D = leaves; act = []
    for n in range(N - 1, -1, -1):
        new, now = [], []
        for t in range(n + 1): vote, test = rows(V[t], succ(n - t)), cols(V[t + 1], succ(t)); a = test < vote * (1 - 1e-12); now.append(a); new.append(np.where(a, test, vote))
        V = new; act.append(now)
    value, H = float(V[0][0, 0]), [np.ones((1, 1))]
    for n, now in enumerate(act[::-1]):
        new = [0.] * (n + 2)
        for t, a in enumerate(now): x, y = np.where(a, 0., H[t]), np.where(a, H[t], 0.); new[t] = new[t] + rows(np.pad(x, ((0, 1), (0, 0))), pred(n - t + 1)); new[t + 1] = new[t + 1] + cols(np.pad(y, ((0, 0), (0, 1))), pred(t + 1))
        H = new
    return sum(Y.add(N - t, t, H[t] * D[t]) for t in range(N + 1)), value

def look(Y, N, k, leaves):
    """the same for the best design with k slots at once and then N - k slots at once"""
    V, D = leaves; best = None
    for i in range(k + 1):                                                                              # tests in the first stage
        G = np.stack([on(k - i, N - t) @ V[t] @ on(i, t).T for t in range(i, N - k + i + 1)]); j = G.argmin(0); w = np.outer(ways(k - i), ways(i)); f = float((w * G.min(0)).sum())
        if best is None or f < best[0] - 1e-15: best = f, i, j, w
    f, i, j, w = best; return sum(Y.add(N - t, t, (on(k - i, N - t).T @ (w * (j == t - i)) @ on(i, t)) * D[t]) for t in range(i, N - k + i + 1) if (j == t - i).any()), f, i

# ---------------------------------------------------------------- free stopping
class Stop:
    """designs with at most `top` slots that minimise error + c * slots on the laws of Z"""
    def __init__(self, Z, top=TOP):
        self.top, self.U = top, []
        for n in range(top + 1):
            now = []
            for t in range(n + 1): up, dn = Z.both(n - t, t); now.append((np.minimum(up, dn) / 2, (up + dn) / 2, P.decide(up, dn)))
            self.U.append(now)
    def back(self, c, word=None):
        """value and actions (0 stop, 1 vote, 2 test); word: kinds of the slots fixed in advance"""
        U, seen = self.U, None if word is None else np.cumsum((0,) + tuple(word)); V = {t: U[-1][t][0] for t in (range(self.top + 1) if word is None else [seen[-1]])}; act = [{t: np.zeros(v.shape, np.int8) for t, v in V.items()}]
        for n in range(self.top - 1, -1, -1):
            new, now = {}, {}
            for t in (range(n + 1) if word is None else [seen[n]]):
                stop, m, _ = U[n][t]; vote = rows(V[t], succ(n - t)) if t in V else None; test = cols(V[t + 1], succ(t)) if t + 1 in V else None
                a, more = (1, vote) if test is None else (2, test) if vote is None else (np.where(vote <= test * (1 + 1e-12), 1, 2), np.minimum(vote, test)); more = c * m + more; go = stop > more * (1 + 1e-12); now[t] = np.where(go, a, 0).astype(np.int8); new[t] = np.where(go, more, stop)
            V = new; act.append(now)
        return float(V[0][0, 0]), act[::-1]
    def play(self, act, Y):
        """errors and mean numbers of slots for the laws of Y"""
        H, out = {0: np.ones((1, 1))}, np.zeros((2, Y.k))
        for n, now in enumerate(act):
            new = {}
            for t, h in H.items():
                a = now[t]; e = np.where(a == 0, h * self.U[n][t][2], 0.); g = np.where(a > 0, h, 0.)
                if e.any(): out[0] += Y.add(n - t, t, e)
                if not g.any(): continue
                out[1] += Y.add(n - t, t, g); x, y = np.where(a == 1, h, 0.), np.where(a == 2, h, 0.)
                if x.any(): new[t] = new.get(t, 0.) + rows(np.pad(x, ((0, 1), (0, 0))), pred(n - t + 1))
                if y.any(): new[t + 1] = new.get(t + 1, 0.) + cols(np.pad(y, ((0, 0), (0, 1))), pred(t + 1))
            H = new
        return out

def even(j, first, most): x = (np.arange(most + 1) * j + first * 7) // 8; return tuple(int(v) for v in np.diff(x))
WORDS = [(j, x) for j in range(9) for x in (0, 1) if x == 0 or 0 < j < 8]

# ---------------------------------------------------------------- one setting
def setting(arg):
    """name, m, [(learning rows, test rows), ...], what -> exact errors in per cent for every test pair"""
    name, m, parts, what = arg; who, F, G, S, C, E, note = [], [], [], [], [], [], []
    for a, b in parts:
        Z, Y = Laws([A.law(r, m) for r in a], P.FLOOR), Laws([A.law(r, m) for r in b]); who += [(r["a"], r["b"]) for r in b]; use = {}
        if what == "length":
            x = [fixed(Z, Y, n) for n in GRID]; F.append(np.stack([v[1] for v in x], 1)); use["tests"] = [v[0] for v in x]; g, s = [], []
            for N in LENGTHS:
                leaves = last(Z, N); g.append(adaptive(Y, N, leaves)[0])
                for n, k in STAGES:
                    if n == N: v = look(Y, N, k, leaves); s.append(v[0]); use["first stage %d of %d" % (k, N)] = v[2]
            G.append(np.stack(g, 1)); S.append(np.stack(s, 1))
        else:
            O = Stop(Z, TOP); F.append(np.stack([fixed(Z, Y, n)[1] for n in AIMS], 1)); c, e = [], []; use["words"] = []
            for cost in COSTS:
                c.append(O.play(O.back(cost)[1], Y).T); w = min(WORDS, key=lambda w: O.back(cost, even(*w, TOP))[0]); use["words"].append(w); e.append(O.play(O.back(cost, even(*w, TOP))[1], Y).T)
            C.append(np.stack(c, 1)); E.append(np.stack(e, 1))
        note.append(use)
    out = dict(name=name, m=m, who=who, use=note, fixed=100 * np.concatenate(F))
    if what == "length": return dict(out, adaptive=100 * np.concatenate(G), look=100 * np.concatenate(S))
    return dict(out, choice=np.concatenate(C) * [100, 1], even=np.concatenate(E) * [100, 1])

# ---------------------------------------------------------------- means over the settings
def reach(E, T, target, cap): return np.where((E <= target[..., None] + 1e-12).any(-1), P.slots_at(E, T, target), float(cap))          # mean number of slots at which a path first has the error `target`; cap if it never has
def compare_length(R, title):
    who = R[0]["who"]; assert all(r["who"] == who for r in R); W = P.weights(who); f, g, s = ([W @ r[k] for r in R] for k in ("fixed", "adaptive", "look")); T = np.array(GRID, float); out = dict(title=title, settings=len(R), pairs=len(who), lengths={})
    worth = lambda E, target: reach(E, np.broadcast_to(T, E.shape), target, GRID[-1])
    for i, N in enumerate(LENGTHS):
        w = [worth(a, b[:, i]) - N for a, b in zip(f, g)]; F = {n: np.mean([a[:, GRID.index(n)] for a in f], 0) for n in (N, N + 1)}; B = np.mean([b[:, i] for b in g], 0); d = out["lengths"][str(N)] = dict(adaptive=P.ci(B), fixed=P.ci(F[N]), one_more=P.ci(F[N + 1]), gain=P.ci(F[N] - B), against_one_more=P.ci(B - F[N + 1]), worth=P.ci(np.mean(w, 0)), settings_worth_more_than_one=int(sum(x[0] > 1 for x in w)), per_setting=[dict(name=r["name"], m=r["m"], adaptive=float(b[0, i]), fixed=float(a[0, GRID.index(N)]), worth=float(x[0])) for r, a, b, x in zip(R, f, g, w)], look={})
        print("%-45s %2d slots | adaptive %s fixed %s gain %s | worth in slots %s | more than one slot in %d of %d settings" % (title, N, P.text(d["adaptive"]), P.text(d["fixed"]), P.text(d["gain"]), P.text(d["worth"]), d["settings_worth_more_than_one"], len(R)), end="")
        for j, (n, k) in enumerate(STAGES):
            if n == N: B2 = np.mean([x[:, j] for x in s], 0); w2 = np.mean([worth(a, x[:, j]) - N for a, x in zip(f, s)], 0); d["look"][str(k)] = dict(error=P.ci(B2), gain=P.ci(F[N] - B2), worth=P.ci(w2)); print(" | one look after %d: gain %s worth %s" % (k, P.text(d["look"][str(k)]["gain"]), P.text(d["look"][str(k)]["worth"])), end="")
        print(flush=True)
    for r, *x in zip(R, *[[z["worth"] for z in out["lengths"][str(N)]["per_setting"]] for N in LENGTHS]): print("    %-28s m %2d worth in slots" % (r["name"], r["m"]), " ".join("%6.2f" % z for z in x), "| tests in 64 at once", [u["tests"][GRID.index(64)] for u in r["use"]], "first stages", [[v for k, v in u.items() if k.startswith("first")] for u in r["use"]])
    return out

def compare_stop(R, title):
    who = R[0]["who"]; assert all(r["who"] == who for r in R); W = P.weights(who); out = dict(title=title, settings=len(R), pairs=len(who), aims={})
    for i, n in enumerate(AIMS):
        aim = [W @ r["fixed"][:, i] for r in R]; T = {}
        for k in ("choice", "even"): T[k] = [reach(W @ r[k][..., 0], W @ r[k][..., 1], a, TOP) for r, a in zip(R, aim)]
        d = out["aims"][str(n)] = dict(error=P.ci(np.mean(aim, 0)), slots={k: P.ci(np.mean(v, 0)) for k, v in T.items()}, saved_by_choosing=P.ci(np.mean(T["even"], 0) - np.mean(T["choice"], 0)), per_setting=[dict(name=r["name"], m=r["m"], error=float(a[0]), choice=float(x[0]), even=float(y[0])) for r, a, x, y in zip(R, aim, T["choice"], T["even"])], reached={k: int(sum((W[0] @ r[k][..., 0]).min() <= a[0] for r, a in zip(R, aim))) for k in T})
        print("%-45s error of %d at once %s | slots with choice %s, evenly spread %s | saved by choosing %s | reached %s" % (title, n, P.text(d["error"]), P.text(d["slots"]["choice"]), P.text(d["slots"]["even"]), P.text(d["saved_by_choosing"]), d["reached"]), flush=True)
        for z in d["per_setting"]: print("    %-28s m %2d error %.2f choice %.2f even %.2f" % tuple(z.values()))
    return out

def run(groups, what):
    out = {}
    with ProcessPoolExecutor() as pool:
        for title, parts in groups.items(): t = time.time(); R = list(pool.map(setting, [(k, m, p, what) for k, p in parts.items() for m in L.M_LIST])); out[title] = (compare_length if what == "length" else compare_stop)(R, title); print("    seconds %.0f" % (time.time() - t), flush=True)
    return out

def first(folder):
    """the learning and test rows of `explore` in stopping.py"""
    keep = {}; run_, P.run = P.run, lambda G: keep.update(G) or {}
    try: P.explore(folder, os.devnull)
    finally: P.run = run_
    return keep

# ---------------------------------------------------------------- the frozen analysis: designs learned on the first data, applied to the new models and to the later translations
FILES = ("config_ties.json", "human_counts_ties.json", "confirm.json", "ratings_final.json")
def frozen(folder, target):
    """learning and test rows of stopping.py final, if nothing was changed and nothing has been run"""
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest(); fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "the final analysis has already been run"
    for f, h in fr["sha256"].items(): assert sha(os.path.join(here, "..", f)) == h, f"{f} differs from the frozen file"
    for f, h in fr["inputs"].items(): assert sha(os.path.join(folder, f)) == h, f"{f} differs from the frozen input"
    return P.groups(*(json.load(open(os.path.join(folder, f))) for f in FILES))

def judge(F):
    """each prediction has to hold for the new models and for the later translations"""
    return {f: dict({k: bool(g(k)) for k in (P.NEW, P.LATER)}, holds=all(g(k) for k in (P.NEW, P.LATER))) for f, g in F.items()}
def decisions(out, what):
    if what == "length": small = lambda k: all(out[k]["lengths"][str(N)]["worth"]["ci"][1] < N / 10 for N in JUDGED); return judge(dict(L1_learned_feedback_saves_less_than_a_tenth_of_the_slots=small, L2_so_does_the_best_common_adaptive_design_for_the_test_pairs=lambda k: small(k + LIMIT)))
    at = lambda k, n: out[k]["aims"][str(n)]; return judge(dict(L3_stopping_saves_more_than_a_third_of_the_slots=lambda k: all(at(k, n)["slots"]["even"]["ci"][1] < 2 * n / 3 for n in AIMS), L4_choosing_as_well_saves_less_than_a_tenth_of_the_slots=lambda k: all(at(k, n)["saved_by_choosing"]["ci"][1] < n / 10 for n in AIMS)))
def final(folder, target, what): out = run(frozen(folder, target), what); out["decisions"] = decisions(out, what); print("DECISIONS", json.dumps(out["decisions"], indent=1), flush=True); return out

if __name__ == "__main__":
    t = time.time(); what = sys.argv[4] if len(sys.argv) > 4 else "length"; assert what in ("length", "stop"); out = final(*sys.argv[2:4], what) if sys.argv[1] == "final" else run(first(sys.argv[2]), what); json.dump(out, open(sys.argv[3], "w")); print("seconds %.0f" % (time.time() - t))
