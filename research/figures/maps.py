"""Exact maps behind Fig. 2 and Fig. 3 of the Article.
relief    gain of feedback, best fixed minus best adaptive W, for every vote accuracy and availability on a grid, by the recursion over net counts
region    which instrument is the better next one, for every evidence and every number of trials left
usage: python maps.py relief E N[,N...] K [OUT.npz]      writes relief_E.npz; with another file it compares the values at the common points with relief_E.npz
       python maps.py uniform E N[,N...] K     checks Theorem 2 on K x K laws; half a minute each for K = 150 and up to 16 trials"""
import math, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "checks")); from check29_critical_availability import critical
qc = lambda p, e: critical(p, e, math)[0]

def block(a):
    p, Q, e, ns = a; r = 1 - p; u = math.log(p / r); v = math.log((1 - e) / e); n = max(ns); k = n + 1; I, J = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1), indexing="ij")
    q = Q[None, None, :]; a, b = math.sqrt(p * r), math.sqrt(e * (1 - e)); end = np.exp(-abs(I * u + J * v) / 2)[:, :, None] * np.ones(len(Q))          # errors divided by the square root of the likelihood ratio
    def vote(V): A = np.zeros_like(V); A[1:-1] = a * (V[2:] + V[:-2]); return A
    def flag(V): B = np.zeros_like(V); B[:, 1:-1] = (1 - q) * V[:, 1:-1] + q * b * (V[:, 2:] + V[:, :-2]); return B
    V = end; best = {}
    for t in range(1, n + 1):
        V = np.minimum(vote(V), flag(V))
        if t in ns: best[t] = V[k, k] / 2
    fixed = {t: np.full(len(Q), 9.) for t in ns}; U = end
    for c in range(n + 1):
        W = U
        for m in range(n - c + 1):
            if c + m in ns: fixed[c + m] = np.minimum(fixed[c + m], W[k, k] / 2)
            if m < n - c: W = vote(W)
        U = flag(U)
    return {t: fixed[t] - best[t] for t in ns}

def uniform(e, ns, K):
    """Theorem 2 on a K x K grid of (p, q): no gain at or above the critical availability, a gain at every even n below it"""
    P = .5 + (1 - e - .5) * (np.arange(K) + .5) / K; Q = (np.arange(K) + .5) / K
    with ProcessPoolExecutor(6) as pool: R = list(pool.map(block, [(p, Q, e, ns) for p in P], chunksize=2))
    above = Q[None, :] >= np.array([qc(p, e) for p in P])[:, None]; out = {}
    for t in ns: g = np.array([r[t] for r in R]); assert abs(g[above]).max() < 1e-13 and (t % 2 or g[~above].min() > 0), t; out[t] = dict(laws=g.size, above=int(above.sum()), largest_gain_in_points=round(100 * float(g.max()), 3))
    print("PASS", out)

def relief(e, ns, K, out=None):
    """the gain below the coast, on lines q = v q_c(p), 0 <= v <= 1, along which it is smooth"""
    P = .5 + (1 - e - .5) * np.concatenate([[.004], (np.arange(1, K)) / K, [.996]]); v = np.linspace(0, 1, K // 2 + 1); C = np.array([qc(p, e) for p in P])
    with ProcessPoolExecutor(6) as pool: R = list(pool.map(block, [(p, v * c, e, ns) for p, c in zip(P, C)], chunksize=2))
    own = os.path.join(HERE, f"relief_{e}.npz"); np.savez_compressed(out or own, P=P, v=v, C=C, **{f"g{t}": np.array([r[t] for r in R]) for t in ns}); print({t: round(100 * float(max(r[t].max() for r in R)), 3) for t in ns})
    if out:
        old = np.load(own); i, j = (np.abs(old[k][:, None] - x).argmin(0) for k, x in (("P", P), ("v", v))); a, b = (np.flatnonzero(np.abs(old[k][z] - x) < 1e-12) for k, x, z in (("P", P, i), ("v", v, j)))
        for t in ns: assert np.abs(old[f"g{t}"][np.ix_(i[a], j[b])] - np.array([r[t] for r in R])[np.ix_(a, b)]).max() < 1e-12
        print("PASS", len(a) * len(b), "common points")

def rounded(p, e, M):
    """the error of a flag whose strength is a multiple of 1/M of a vote"""
    if e == 0: return 0.
    u = math.log(p / (1 - p)); return 1 / (1 + math.exp(round(math.log((1 - e) / e) / u * M) / M * u))

def region(p, q, e, T, M=80, show=9.):
    """relative advantage of the vote over the confirmation, D[t-1, z]: positive where a vote is the better next trial with t trials left.  Evidence z in votes, on a grid that
    contains all shifts (the strength of a flag is rounded to 1/M of a vote and its error adapted; see rounded()).  Beyond T flags nothing can change the decision, so that the values there are known exactly.  e = 0: perfect flags"""
    u = math.log(p / (1 - p)); H = round(math.log((1 - e) / e) / u * M) if e else 0; far = max(T * max(1., H / M) + 2, show + 1); assert far * u / 2 < 690; L = math.ceil(far * M); z = np.arange(-L, L + 1) / M; tail = np.exp(-u / 2 / M * np.arange(1, max(M, H) + 1)); V = np.exp(-abs(z) * u / 2); D = []
    e = rounded(p, e, M); a, b = math.sqrt(p * (1 - p)), math.sqrt(e * (1 - e)); keep = abs(z) <= show + 1e-9
    def sides(k): return np.concatenate([V[k:], V[-1] * tail[:k]]) + np.concatenate([V[0] * tail[:k][::-1], V[:-k]])
    for _ in range(T): A = a * sides(M); B = (1 - q) * V + (q * b * sides(H) if e else 0.); D.append(((B - A) / np.minimum(A, B))[keep]); V = np.minimum(A, B)
    return z[keep], np.array(D)

if __name__ == "__main__": dict(relief=relief, uniform=uniform)[sys.argv[1]](float(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), *sys.argv[5:])
