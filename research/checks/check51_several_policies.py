"""Check 51: several policies (technical report, Proposition 8.10; Supplement, Proposition 3.10).
bounds   random instruments with two or three outcomes, K = 3 and 4: the best fixed design errs at least as often as the bound from the pairs says, and the knockout tournament at most as often as its bound; a case in which reports are never wrong
growth   votes with the same accuracy for all pairs: number of additional trials with which a fixed design is at least as good as the best adaptive one, for two, three and four policies
stays    the rule in the proof of part (iii), in which the winner of a match stays: its exact error for votes against the bound given after the proof
wrong    the number of votes with which the best policy can always be found although some votes are wrong, from a search through the whole game, and the lower bound for the error of adaptive designs in the proof of part (iv)
All errors are sums over all outcomes or backward inductions; nothing is simulated.  Small errors are sums of positive terms, never differences.
usage: python check51_several_policies.py bounds|growth|stays|wrong|all [OUT.json]"""
import itertools, json, os, sys, time
from functools import lru_cache
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from math import comb, exp, factorial, log, sqrt
import numpy as np

# ---------------------------------------------------------------- any instruments, by going through all histories
def orders(K): return list(itertools.permutations(range(K)))                                                 # order s: s[i] is the rank of policy i
def tables(menu, K):
    """one array (outcomes x orders) for every instrument and ordered pair (i, j): the law is P if i is better and Q otherwise"""
    return {(l, i, j): np.array([P if s[i] < s[j] else Q for s in orders(K)]).T for l, (P, Q) in enumerate(menu) for i in range(K) for j in range(K) if i != j}
def outcomes(plan, T, M):
    H = [M]
    for a in plan: H = [h * x for h in H for x in T[a]]
    return H
def all_but_largest(groups):
    """sum of all entries but the largest one, without a difference"""
    low, tot = 0., 0.
    for i, g in enumerate(groups): low, tot = (np.minimum(low + g, tot) if i else 0. * g), tot + g
    return low
def loss(h, K): return all_but_largest(sum(h[k] for k, s in enumerate(orders(K)) if s[i] == 0) for i in range(K))
def fixed_error(K, n, T):
    M = np.full(len(orders(K)), 1 / len(orders(K))); return min(sum(loss(h, K) for h in outcomes(z, T, M)) for z in itertools.combinations_with_replacement(sorted(T), n))
def adaptive_error(K, n, T, M=None):
    M = np.full(len(orders(K)), 1 / len(orders(K))) if M is None else M
    if n == 0: return loss(M, K)
    return min(sum(adaptive_error(K, n - 1, T, M * x) for x in A) for A in T.values())
def splits(n, k):
    if k == 1: yield (n,); return
    for a in range(n + 1):
        for z in splits(n - a, k - 1): yield (a,) + z
def match(N, T2):
    """best fixed design for two policies with N trials: (error, plan, set of outcomes after which the first policy is named)"""
    best = (2., None, None)
    for z in itertools.combinations_with_replacement(sorted(T2), N):
        H = outcomes(z, T2, np.array([.5, .5])); e = sum(min(h) for h in H)
        if e < best[0] - 1e-15: best = (e, z, [h[0] >= h[1] for h in H])
    return best
def knockout(K, N, T, T2):
    """exact error of the tournament (0 against 1, 2 against 3, winners against each other; for K = 3 policy 2 waits) with N trials in every match, averaged over all orders"""
    _, plan, name = match(N, T2); S = orders(K); wins = {}
    for i, j in itertools.permutations(range(K), 2):
        w = np.zeros(len(S)); H = outcomes([(l, i if a == 0 else j, i if b == 0 else j) for l, a, b in plan], T, np.ones(len(S)))
        for h, x in zip(H, name): w += h * x
        wins[i, j] = w                                                          # probability that i wins against j under every order
    out = np.zeros(len(S)); one = np.ones(len(S))
    for a in (0, 1):
        for b in ((2,) if K == 3 else (2, 3)):
            first = wins[0, 1] if a == 0 else one - wins[0, 1]; second = one if K == 3 else (wins[2, 3] if b == 2 else one - wins[2, 3])
            for x, p in ((a, wins[a, b]), (b, one - wins[a, b])): out += first * second * p * np.array([s[x] == 0 for s in S])
    return 1 - out.mean()

MENUS = 60
def bounds():
    rng = np.random.default_rng(0x1354c18); t = time.time(); seen = dict(fixed=0, knockout=0, adaptive=0); tight = []
    for trial in range(MENUS):
        menu = []
        for _ in range(int(rng.integers(1, 3))): k = int(rng.integers(2, 4)); P, Q = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k)); menu.append((P, Q) if trial % 3 else (P, P[::-1]))
        T2 = tables(menu, 2); r = [.5] + [match(n, T2)[0] for n in (1, 2, 3, 4)]; assert all(x >= y - 1e-14 for x, y in zip(r, r[1:]))
        for K, top in ((3, 3 if len(menu) == 2 else 4), (4, 2)):
            T = tables(menu, K)
            if K == 4 and len(menu) == 2: continue
            pairs = K * (K - 1) // 2
            for n in range(1, top + 1):
                f = fixed_error(K, n, T); low = min(sum(r[x] for x in z) for z in splits(n, pairs)) / pairs; assert f >= low - 1e-13 and low >= r[2 * n // (K * (K - 1))] / pairs - 1e-13; seen["fixed"] += 1; tight.append(low / f)
                if K == 3 and n <= (3 if len(menu) == 1 else 2): a = adaptive_error(K, n, T); assert f >= a - 1e-13 and a >= adaptive_error(2, n, T2) - 1e-13; seen["adaptive"] += 1
            for N in (1, 2, 3): e = knockout(K, N, T, T2); assert e <= 2 * r[N] + 1e-13; seen["knockout"] += 1
    # reports that are never wrong: every report removes one policy from the list; the rule in the proof errs at most with the probability of fewer than K - 1 reports
    for q in (.15, .5):
        menu = [(np.array([q, 0, 1 - q]), np.array([0, q, 1 - q]))]
        for K, top in ((3, 4), (4, 2)):
            T = tables(menu, K); T = {k: v for k, v in T.items() if k[1] < k[2]}
            for n in range(1, top + 1): few = sum(comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(min(K - 1, n + 1))); a = adaptive_error(K, n, T); assert a <= few + 1e-13; x = min(sum((1 - q) ** k / 2 for k in z) for z in splits(n, K * (K - 1) // 2)) / (K * (K - 1) / 2); assert fixed_error(K, n, T) >= x - 1e-13
            if K == 3: assert all(abs(adaptive_error(3, n, T) - (2 / 3 * (1 - q) ** n + n * q * (1 - q) ** (n - 1) / 3)) < 1e-13 for n in range(1, 5))
    print("PASS bounds, %d fixed designs, %d adaptive, %d tournaments; bound over error between %.3f and %.3f, %.0f s" % (seen["fixed"], seen["adaptive"], seen["knockout"], min(tight), max(tight), time.time() - t), flush=True); return dict(menus=MENUS, **seen, bound_over_error=[min(tight), max(tight)])

# ---------------------------------------------------------------- votes with one accuracy, on net counts of votes for every pair
class Votes:
    def __init__(self, K, p): self.K, self.p, self.S = K, p, orders(K); self.pairs = list(itertools.combinations(range(K), 2)); self.sign = [[1 if s[i] < s[j] else -1 for i, j in self.pairs] for s in self.S]; self.best = [[k for k, s in enumerate(self.S) if s[i] == 0] for i in range(K)]
    def lost(self, W): return all_but_largest(sum(W[k] for k in b) for b in self.best)
    def adaptive(self, n):
        lam, D = log(self.p / (1 - self.p)) / 2, len(self.pairs); I = np.arange(-n, n + 1.); axis = [np.exp(lam * I), np.exp(-lam * I)]
        def W(g): x = np.ones((1,) * D); return [x := x * axis[z < 0].reshape([-1 if d == i else 1 for d in range(D)]) for i, z in enumerate(g)][-1]
        L = all_but_largest(sum(W(self.sign[k]) for k in b) for b in self.best); c, mid = (self.p * (1 - self.p)) ** .5, slice(1, -1)
        for _ in range(n): L = c * np.minimum.reduce([L[tuple(slice(2, None) if d == i else mid for d in range(D))] + L[tuple(slice(None, -2) if d == i else mid for d in range(D))] for i in range(D)])
        return float(L.reshape(-1)[0]) / len(self.S)
    def fixed(self, z):
        B = [np.array([comb(n, k) * self.p ** k * (1 - self.p) ** (n - k) for k in range(n + 1)]) for n in z]; W = []
        for g in self.sign:
            x = np.ones(1)
            for b, s in zip(B, g): x = np.multiply.outer(x, b if s > 0 else b[::-1]).reshape(-1)
            W.append(x)
        return float(self.lost(W).sum()) / len(self.S)
    def pair(self, n): return sum(comb(n, k) * min(self.p ** k * (1 - self.p) ** (n - k), (1 - self.p) ** k * self.p ** (n - k)) for k in range(n + 1)) / 2      # two policies
    def plans(self, N):
        """all fixed designs with N trials up to a renaming of the policies, with the lower bound for their errors, the smallest bound first"""
        ix = {q: i for i, q in enumerate(self.pairs)}; act = [[ix[tuple(sorted((s[i], s[j])))] for i, j in self.pairs] for s in self.S]; r = [self.pair(n) for n in range(N + 1)]
        return sorted((sum(r[x] for x in z) / len(z), z) for z in splits(N, len(self.pairs)) if all(z >= tuple(z[i] for i in a) for a in act))
    def best_fixed(self, N):
        best = (2., None)
        for low, z in self.plans(N):
            if low >= best[0]: break                                            # no further design can be better
            best = min(best, (self.fixed(z), z))
        return best

def grow(job):
    K, p, n = job; V = Votes(K, p); t = time.time(); a = V.adaptive(n); goal = a * (1 + 1e-11); lo, hi = n, K * (K - 1) // 2 * n + 3; f = V.best_fixed(n)
    if f[0] <= goal: hi = n
    else:
        while hi - lo > 1:                                                      # the error of the best fixed design falls with the number of trials
            m = (lo + hi) // 2
            if V.best_fixed(m)[0] <= goal: hi = m
            else: lo = m
    return dict(K=K, p=p, n=n, adaptive=a, fixed=f[0], plan=f[1], more=hi - n, seconds=round(time.time() - t, 1))

def growth():
    for K, p in ((3, .7), (4, .8)):                                             # against the recursion over all histories
        V = Votes(K, p); T = {k: v for k, v in tables([(np.array([p, 1 - p]), np.array([1 - p, p]))], K).items() if k[1] < k[2]}
        for n in (1, 2, 3): assert abs(V.adaptive(n) - adaptive_error(K, n, T)) < 1e-13 and abs(V.best_fixed(n)[0] - fixed_error(K, n, T)) < 1e-13
    jobs = [(3, p, n) for n in (64, 32, 16, 8, 4) for p in (.6, .65, .7, .8, .95, .999)] + [(4, p, n) for n in (6, 4) for p in (.6, .65, .7, .8, .95, .999)] + [(2, p, n) for n in (4, 8) for p in (.6, .8)]
    with ProcessPoolExecutor(min(3, os.cpu_count())) as pool: R = list(pool.map(grow, jobs))
    for r in sorted(R, key=lambda r: (r["K"], r["p"], r["n"])):
        assert r["more"] == 0 if r["K"] == 2 else r["more"] >= 1; print("K %d p %.2f n %2d | adaptive %.4g fixed %.4g with %s | additional trials %d, per trial %.2f | %.1f s" % (r["K"], r["p"], r["n"], r["adaptive"], r["fixed"], r["plan"], r["more"], r["more"] / r["n"], r["seconds"]))
    print("PASS growth", flush=True); return sorted(R, key=lambda r: (r["K"], r["p"], r["n"]))

# ---------------------------------------------------------------- the winner stays
def stay(K, p, s, top, L):
    """exact errors after 1, ..., top trials.  Votes arrive with probability s and are right with probability p.  Two policies are compared until one leads by L votes, the winner meets the next policy, and the last match gets all remaining trials; its lead decides, and a lot if it is zero.  If an earlier match is still running at the end, this counts as an error"""
    S = np.array(orders(K)); O = len(S); lose = S != 0; x = np.zeros((O, K - 1, K, 2 * L - 1)); y = np.zeros((O, K, 2 * top + 1)); up = np.zeros((O, K - 1, K)); out = []      # x: match, policy that has stayed, its lead; y: the last match
    for m in range(K - 1):
        for w in range(m + 1): up[:, m, w] = np.where(S[:, w] < S[:, m + 1], s * p, s * (1 - p))
    if K == 2: y[:, 0, top] = 1
    else: x[:, 0, 0, L - 1] = 1
    for t in range(top):
        z = x * (1 - s); z[..., 1:] += x[..., :-1] * up[..., None]; z[..., :-1] += x[..., 1:] * (s - up)[..., None]; a, b = x[..., -1] * up, x[..., 0] * (s - up)
        u = up[:, K - 2, :, None]; v = y * (1 - s); v[..., 1:] += y[..., :-1] * u; v[..., :-1] += y[..., 1:] * (s - u)
        for m in range(K - 2):
            if m == K - 3: v[:, :, top] += a[:, m]; v[:, m + 1, top] += b[:, m].sum(1)
            else: z[:, m + 1, :, L - 1] += a[:, m]; z[:, m + 1, m + 1, L - 1] += b[:, m].sum(1)
        x, y = z, v; new = lose[:, K - 1]
        out.append(float((x.sum((1, 2, 3)) + (y[..., top + 1:].sum(2) * lose).sum(1) + y[..., :top].sum((1, 2)) * new + (y[..., top] * (lose / 2. + new[:, None] / 2.)).sum(1)).mean()))
    return out
def stay_slowly(K, p, s, n, L):
    """the same error, by going through all histories"""
    def go(S, t, m, w, l):
        if t == n: return 0. if m < K - 2 else float(S[w] == 0) if l > 0 else float(S[m + 1] == 0) if l < 0 else ((S[w] == 0) + (S[m + 1] == 0)) / 2
        g = s * p if S[w] < S[m + 1] else s * (1 - p); r = (1 - s) * go(S, t + 1, m, w, l) if s < 1 else 0.
        for d, pr in ((1, g), (-1, s - g)): r += pr * (go(S, t + 1, m + 1, w if d > 0 else m + 1, 0) if m < K - 2 and abs(l + d) == L else go(S, t + 1, m, w, l + d))
        return r
    return 1 - sum(go(S, 0, 0, 0, 0) for S in orders(K)) / factorial(K)
def stays():
    t = time.time(); share, cases = [], 0
    for K, p, s, n, L in ((2, .7, 1., 5, 2), (3, .7, 1., 6, 2), (3, .8, .6, 5, 1), (4, .75, 1., 6, 1), (4, .75, .5, 5, 1)): assert abs(stay(K, p, s, n, L)[-1] - stay_slowly(K, p, s, n, L)) < 1e-13
    for K, top in ((3, 150), (4, 100), (5, 50)):
        for p in (.55, .65, .8, .95):
            for s in (1., .5):
                u, A = log(p / (1 - p)), 1 - s + 2 * s * sqrt(p * (1 - p))
                for L in (1, 2, 3, 5, 8, 12):
                    for n, e in enumerate(stay(K, p, s, top, L), 1): b = (K - 2) * exp(-L * u) + exp((K - 2) * L * u / 2) * A ** n; assert e <= b * (1 + 1e-9), (K, p, s, L, n, e, b); share.append(e / b); cases += 1
    print("PASS stays, %d cases, error at most %.3f of the bound, %.0f s" % (cases, max(share), time.time() - t), flush=True); return dict(cases=cases, largest_share=max(share))

# ---------------------------------------------------------------- wrong votes
def votes_needed(K, k):
    """number of votes with which the best policy can always be found if at most k of them are wrong.  State: for every pair the numbers of votes for either policy.  The search ends if all orders that contradict at most k votes have the same best policy"""
    P = list(itertools.combinations(range(K), 2)); right = [(s.index(0), [s[i] < s[j] for i, j in P]) for s in orders(K)]
    @lru_cache(None)
    def V(c):
        if len({i for i, g in right if sum(b if x else a for (a, b), x in zip(c, g)) <= k}) <= 1: return 0
        return min(1 + max(V(c[:d] + ((a + 1, b),) + c[d + 1:]), V(c[:d] + ((a, b + 1),) + c[d + 1:])) for d, (a, b) in enumerate(c) if a <= k and b <= k)      # a pair with more than k votes for one policy is settled
    return V(((0, 0),) * len(P))
def wrong():
    t = time.time(); games, share = [], []
    for K, k in ((2, 0), (2, 1), (2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3), (4, 0), (4, 1), (5, 0)): v = votes_needed(K, k); assert v == K * (k + 1) - 1, (K, k, v); games.append((K, k, v))
    for K, top in ((3, 16), (4, 6)):
        for p in (.6, .8, .95, .999):
            V = Votes(K, p)
            for n in range(1, top + 1): k = (n + 1) // K; share.append(p ** (n - k) * (1 - p) ** k / factorial(K) / V.adaptive(n)); assert share[-1] <= 1 + 1e-9
    print("PASS wrong, %d games, %d lower bounds, %.0f s" % (len(games), len(share), time.time() - t), flush=True); return dict(games=games, lower_bounds=len(share))
if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k, f in (("bounds", bounds), ("growth", growth), ("stays", stays), ("wrong", wrong)):
        if what in (k, "all"):
            r = f()
            if len(sys.argv) > 2: d = json.load(open(sys.argv[2])) if os.path.exists(sys.argv[2]) else {}; d[k] = r; json.dump(d, open(sys.argv[2], "w"), indent=0)
