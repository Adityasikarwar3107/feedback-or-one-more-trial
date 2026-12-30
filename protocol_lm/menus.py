"""Engine for menus of several instruments that may all be silent (AMENDMENT_3.md).
A law is a list of (availability, error) pairs, one per instrument, in a fixed order.  Every error below is computed exactly from the laws; nothing is simulated."""
from functools import lru_cache
from itertools import combinations_with_replacement
from math import factorial, log
import numpy as np
TOL = 1e-12
edge = lambda i: i[0] * (1 - 2 * i[1])

def verdict(menu):
    """Proposition 19.15 for the instruments that report and err in fewer than half of their reports: (answer, their number, number that no other one dominates)"""
    M = [i for i in menu if i[0] > 0 and i[1] < .5]
    if not M: return "outside", 0, 0
    kept = [x for k, x in enumerate(M) if not any(j != k and edge(y) >= edge(x) - TOL and y[1] <= x[1] + TOL and (j < k or edge(y) > edge(x) + TOL or y[1] < x[1] - TOL) for j, y in enumerate(M))]
    if len(kept) == 1: return "one instrument dominates", len(M), 1
    lead = max(kept, key=edge); return ("feedback helps" if lead[0] < 1 - TOL else "open"), len(M), len(kept)

def errors(menu, n):
    """exact errors at a known law: best adaptive design, best fixed schedule, best design in which only the last slot reacts.  Instruments whose error is one half or more are not used"""
    M = [i for i in menu if i[0] > 0 and i[1] < .5]; k = len(M)
    if not k: return dict(adaptive=.5, fixed=.5, last=.5)
    I = np.arange(-n - 1, n + 2); x = sum(I.reshape([-1 if a == b else 1 for b in range(k)]) * log((1 - e) / e) for a, (_, e) in enumerate(M)); g = np.minimum(np.exp(np.clip(x, -700, 700)), 1.); o = (n + 1,) * k; inner = (slice(1, -1),) * k
    def step(f, a):
        q, e = M[a]; h = f.copy(); h[inner] = ((1 - q) * f + q * (e * np.roll(f, -1, a) + (1 - e) * np.roll(f, 1, a)))[inner]; return h
    best = lambda f: np.minimum.reduce([step(f, a) for a in range(k)]); G = g
    for t in range(n): G = best(G); one = G if t == 0 else one
    def fixed(f, slots, a=0):                                                                    # best fixed schedule of so many slots, instruments a, a+1, ..., followed by the value f
        if slots == 0: return f[o]
        if a == k - 1:
            for _ in range(slots): f = step(f, a)
            return f[o]
        v = np.inf
        for j in range(slots + 1): v = min(v, fixed(f, slots - j, a + 1)); f = step(f, a)
        return v
    return dict(adaptive=G[o] / 2, fixed=fixed(g, n) / 2, last=fixed(one, n - 1) / 2)

# ---------------------------------------------------------------- designs learned from a population of laws (equal weights, both signs equally likely)
@lru_cache(None)
def states(t, k):
    """counts (right, wrong, silent) of every instrument with total t"""
    S = [()]
    for _ in range(3 * k - 1): S = [z + (a,) for z in S for a in range(t + 1 - sum(z))]
    S = [z + (t - sum(z),) for z in S]; return np.array(S), {z: i for i, z in enumerate(S)}

@lru_cache(None)
def succ(t, k): ix = states(t + 1, k)[1]; return np.array([[ix[z[:j] + (z[j] + 1,) + z[j + 1:]] for j in range(3 * k)] for z in map(tuple, states(t, k)[0].tolist())])

def parts(Z): Z = np.asarray(Z, float); q, e = Z[:, :, 0], Z[:, :, 1]; return np.stack([q * (1 - e), q * e, 1 - q], 2).reshape(len(Z), -1)
def weight(S, Z, sign=1):
    """laws x states: probability of one ordered history with these counts if the sign is + (or -)"""
    c = parts(Z); c = c if sign > 0 else c[:, [3 * (j // 3) + (1, 0, 2)[j % 3] for j in range(c.shape[1])]]; out = np.ones((len(Z), len(S)))
    for j in range(c.shape[1]): out *= np.power(np.clip(c[:, j], 0, 1)[:, None], S[:, j][None, :])
    return out

def learn(Z, n):
    """best adaptive design and best fixed schedule for the equal mixture of the laws Z"""
    k = len(Z[0]); S = states(n, k)[0]; up, dn = weight(S, Z).mean(0), weight(S, Z, -1).mean(0); V = leaf = np.minimum(up, dn) / 2; A = {}
    for t in range(n - 1, -1, -1): c = succ(t, k); f = np.stack([V[c[:, 3 * a:3 * a + 3]].sum(1) for a in range(k)]); A[t] = np.argmin(f - 1e-15 * (np.arange(k) == 0)[:, None], 0); V = f.min(0)
    fac = np.array([factorial(i) for i in range(n + 1)], float); T = S.reshape(len(S), k, 3); used = T.sum(2); w = np.prod(fac[used] / fac[T].prod(2), 1); R = {}
    for s in combinations_with_replacement(range(k), n): c = tuple(s.count(a) for a in range(k)); on = (used == c).all(1); R[c] = float((w * leaf)[on].sum())
    c = min(R, key=lambda z: (round(R[z], 15), z)); return dict(n=n, k=k, decide=np.where(np.isclose(up, dn, rtol=1e-9, atol=0), .5, np.where(up > dn, 0., 1.)), policy=A, start=w * (used == c).all(1), fixed=c, error=dict(adaptive=float(V[0]), fixed=R[c]))

def evaluate(D, Z):
    """laws x 2 exact misranking probabilities of the learned designs (adaptive, fixed)"""
    n, k, c = D["n"], D["k"], parts(Z); M = np.ones((len(Z), 1))
    for t in range(n):
        s = succ(t, k); new = np.zeros((len(Z), len(states(t + 1, k)[0])))
        for j in range(3 * k): np.add.at(new.T, s[:, j], (M * (D["policy"][t] == j // 3) * c[:, j][:, None]).T)
        M = new
    return np.stack([M @ D["decide"], (weight(states(n, k)[0], Z) * D["start"]) @ D["decide"]], 1)
