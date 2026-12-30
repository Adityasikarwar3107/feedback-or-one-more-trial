"""Data behind Fig. 3 of the Article.
trials saved by feedback for five menus of votes (p = 0.6) and confirmations, with the functions of check 38, and the histories that end in a wrong decision for perfect flags and 256 trials
usage: python growth.py [OUT.json]            writes growth.json (about ten seconds on five cores)"""
import json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "checks")); import check38_bounded_savings as c38
NS = [2**k for k in range(3, 14)]; MENUS = {"never": (0, 1.), "one in a million": (34, 1.), "8 in 100": (6, 1.), "8 in 100, 15% rarer": (6, .85), "8 in 100, 15% more often": (6, 1.15)}
def job(a): return c38.saved((a[0], c38.law(.6, *a[1]), NS))

def corridor(n=256, p=.6, shown=14, seed=7):
    """perfect flags with the affinity of the votes: the rule, the exact law of the histories that end wrong if the first policy is better, and some of them drawn at random"""
    r = 1 - p; q = 1 - 2 * math.sqrt(p * r); K = n + 1; k = np.arange(-K, K + 1); lam = p / r; W = np.minimum(lam ** (k / 2.), lam ** (-k / 2.)); a = math.sqrt(p * r); end = W; edge = [None]; votes = [None]      # W: error over the square root of the likelihood ratio
    for t in range(1, n + 1):
        N = np.full_like(W, np.inf); N[1:-1] = a * (W[2:] + W[:-2]); E = (1 - q) * W; only = (1 - q) ** t * end; vote = np.minimum(N, E) < only * (1 - 1e-12); assert (N[vote] <= E[vote] * (1 + 1e-12)).all(); votes.append(vote); edge.append(int(np.flatnonzero(~vote & (k >= 0))[0] - K)); W = np.where(vote, N, only)      # a vote wherever votes can still help, then only confirmations
    B = [np.where(k < 0, 1., np.where(k == 0, .5, 0.))]                                                                                                                                       # probability of a wrong decision with t trials left
    for t in range(1, n + 1): b = B[-1]; N = np.zeros_like(b); N[1:-1] = p * b[2:] + r * b[:-2]; B.append(np.where(votes[t], N, (1 - q) * b))
    F = np.zeros(2 * K + 1); F[K] = 1; dens = []
    for j in range(n + 1):
        t = n - j; w = F * B[t]; dens.append((w / w.sum()).tolist())
        if t: v = np.where(votes[t], F, 0.); G = (1 - q) * np.where(votes[t], 0., F); G[1:] += p * v[:-1]; G[:-1] += r * v[1:]; F = G
    assert abs(B[n][K] - W[K] / 2) < 1e-12 and abs(sum(F * B[0]) - B[n][K]) < 1e-12; rng = np.random.default_rng(seed); paths = []
    for _ in range(shown):
        x = K; path = [0]
        for j in range(n):
            t = n - j
            if votes[t][x]: up = p * B[t - 1][x + 1]; x += 1 if rng.random() < up / (up + r * B[t - 1][x - 1]) else -1
            path.append(int(x - K))
        paths.append(path)
    keep = 26; mid = [d[K - keep:K + keep + 1] for d in dens]; return dict(n=n, p=p, q=q, error=float(B[n][K]), edge=edge[1:], evidence=list(range(-keep, keep + 1)), density=np.round(mid, 7).tolist(), outside=float(max(1 - sum(d) for d in mid)), paths=paths)

if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool: R = dict(zip(MENUS, pool.map(job, MENUS.items())))
    old = {z["name"]: z["saved"] for z in json.load(open(os.path.join(HERE, "..", "checks", "check38_bounded_savings.json"), encoding="utf-8"))["long"] if z["p"] == .6}
    for a, b in (("never", "perfect flags"), ("8 in 100", "equal affinity"), ("8 in 100, 15% rarer", "confirmations 15% less"), ("8 in 100, 15% more often", "confirmations 15% more")): assert R[a]["saved"] == old[b], (a, R[a]["saved"], old[b])
    C = corridor(); json.dump(dict(n=NS, menus=R, corridor=C), open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "growth.json"), "w", encoding="utf-8")); print({k: (round(v["q"], 5), "%.3g" % v["e"], v["saved"]) for k, v in R.items()}); print({k: v for k, v in C.items() if k in ("n", "q", "error", "outside")}, C["edge"][::25])
