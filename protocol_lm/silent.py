"""Engine for two instruments that may both be silent (AMENDMENT_2.md here and AMENDMENT_1.md of protocol_human).
A vote reports with probability s and is then right with probability p; a confirmation reports with probability q and is then wrong with probability e.
A law is the tuple (s, p, q, e).  Every error below is computed exactly from the laws; nothing is simulated."""
from functools import lru_cache
from math import comb, log
import numpy as np
import last_two as T
TOL = 1e-12

def majority(w, l, m):
    """sign of the sum of m independent entries that are +1 with probability w, -1 with probability l and 0 otherwise:
    probability that the sum is not zero, and that its sign is right if it is not zero"""
    d = np.array([1.0])
    for _ in range(m): d = np.convolve(d, [l, 1 - w - l, w])
    up, dn = float(d[m + 1:].sum()), float(d[:m].sum()); return (up + dn, up / (up + dn)) if up + dn > 0 else (0.0, .5)

def clip(s, p, q, e): return s, min(p, 1 - 1e-9), q, max(e, 1e-6)                                # keeps the log odds finite, as in PROTOCOL.md

def verdict(s, p, q, e):
    """Theorem 3 (the less reliable instrument always reports) or Corollary 1 (it can be silent).  Second value: availability of the more reliable
    instrument over s q_c, or None where one instrument dominates or a law lies outside the model"""
    r = 1 - p
    if p <= .5 or e >= .5 or min(s, q) <= 0: return "outside", None
    (a, x), (b, y) = ((q, e), (s, r)) if e < r else ((s, r), (q, e))                             # (a, x) errs less often than (b, y)
    if abs(e - r) <= TOL or a * (1 - 2 * x) >= b * (1 - 2 * y) - TOL: return "one instrument dominates", None
    ratio = a / (b * T.critical(1 - y, x))
    if b >= 1 - TOL: return ("fixed schedule is optimal" if ratio >= 1 else "feedback helps"), ratio
    return ("waiting for one report is optimal" if ratio >= 1 else "feedback helps beyond waiting"), ratio

# ---------------------------------------------------------------- known law
def errors(s, p, q, e, n, last=2):
    """exact errors: adaptive optimum, best fixed schedule, waiting rule (the less reliable instrument until it reports, then the other one),
    best design whose first n-last slots are fixed in advance"""
    r = 1 - p; I = np.arange(-n - 1, n + 2); o = n + 1; g = np.minimum(np.exp(I[:, None] * log(p / r) + I[None, :] * log((1 - e) / e)), 1.)      # masses (x, 1)
    def step(f, a, x, axis):                                                                    # one report of an instrument with availability a and error x
        h = f.copy(); up, dn = np.roll(f, -1, axis), np.roll(f, 1, axis); h[1:-1, 1:-1] = ((1 - a) * f + a * (x * up + (1 - x) * dn))[1:-1, 1:-1]; return h
    N, E = (lambda f, a=s: step(f, a, r, 0)), (lambda f, a=q: step(f, a, e, 1)); G = [g]
    for _ in range(n): G.append(np.minimum(N(G[-1]), E(G[-1])))
    def fixed(f, k):                                                                            # best fixed schedule of k slots followed by the value f
        best = np.inf
        for c in range(k + 1):
            z = f
            for _ in range(k - c): z = N(z)
            best = min(best, z[o, o]); f = E(f)
        return best
    wait, soft, hard, b = (0., N, E, s) if e < r - TOL else (0., E, N, q); z = soft(g, 1.)
    for k in range(n): wait += (1 - b) ** (n - 1 - k) * b * z[o, o]; z = hard(z)                # the report arrives with k slots left
    return dict(adaptive=G[n][o, o] / 2, fixed=fixed(g, n) / 2, waiting=(wait + (1 - b) ** n) / 2, last_two=fixed(G[last], n - last) / 2 if n > last else G[n][o, o] / 2)

# ---------------------------------------------------------------- designs learned from a population of laws (equal weights, both signs equally likely)
@lru_cache(None)
def states(t):
    """counts (right votes, wrong votes, silent votes, right confirmations, wrong confirmations, silent confirmations) with total t"""
    S = [()]
    for _ in range(5): S = [z + (a,) for z in S for a in range(t + 1 - sum(z))]
    S = [z + (t - sum(z),) for z in S]; return np.array(S), {z: i for i, z in enumerate(S)}

@lru_cache(None)
def succ(t):
    ix = states(t + 1)[1]; return np.array([[ix[z[:j] + (z[j] + 1,) + z[j + 1:]] for j in range(6)] for z in map(tuple, states(t)[0].tolist())])

def parts(Z): s, p, q, e = np.asarray(Z, float).T; return [s * p, s * (1 - p), 1 - s, q * (1 - e), q * e, 1 - q]
def weight(S, Z, sign=1):
    """laws x states: probability of one ordered history with these counts if the sign is + (or -)"""
    c = parts(Z); c = c if sign > 0 else [c[i] for i in (1, 0, 2, 4, 3, 5)]; out = np.ones((len(Z), len(S)))
    for j in range(6): out *= np.power(np.clip(c[j], 0, 1)[:, None], S[:, j][None, :])
    return out
def multiplicity(S): return np.array([comb(a + b + c, a) * comb(b + c, b) * comb(d + f + g, d) * comb(f + g, f) for a, b, c, d, f, g in S.tolist()], float)

def back(policy, n, V, stop=0, use=None):
    """backward induction from the leaves; use(t) fixes the action (True: confirmation), otherwise the better action is taken and stored in policy"""
    for t in range(n - 1, stop - 1, -1):
        c = succ(t); vote, conf = V[c[:, :3]].sum(1), V[c[:, 3:]].sum(1); policy[t] = conf < vote - 1e-15 if use is None else use(t); V = np.where(policy[t], conf, vote)
    return V

def learn(Z, n, last=2):
    """best adaptive design, best fixed number of confirmations, better of the two waiting rules, best design with `last` adaptive slots"""
    S = states(n)[0]; up, dn = weight(S, Z).mean(0), weight(S, Z, -1).mean(0); V = np.minimum(up, dn) / 2; out = dict(n=n, decide=np.where(np.isclose(up, dn, rtol=1e-9, atol=0), .5, np.where(up > dn, 0., 1.)))
    A = {}; out["adaptive"] = dict(start=np.ones(1), first=0, policy=A, error=float(back(A, n, V)[0]))
    def batch(k, V):                                                                             # best first batch of k slots in front of the value V
        B = states(k)[0]; w = multiplicity(B); tests = B[:, 3:].sum(1); f = np.array([(w * V)[tests == j].sum() for j in range(k + 1)]); j = int(np.argmin(f)); return dict(start=w * (tests == j), first=k, confirmations=j, error=float(f[j]))
    out["fixed"] = dict(batch(n, V), policy={}); W = []
    for side in (0, 3):                                                                          # wait for a report of the votes (0) or of the confirmations (3)
        pol = {}; v = back(pol, n, V, use=lambda t: ((states(t)[0][:, side] + states(t)[0][:, side + 1]) > 0) == (side == 0)); W.append(dict(start=np.ones(1), first=0, policy=pol, error=float(v[0]), wait_for="vote" if side == 0 else "confirmation"))
    out["waiting"] = min(W, key=lambda x: x["error"]); L2 = {}; v = back(L2, n, V, stop=max(n - last, 0)); out["last_two"] = dict(batch(max(n - last, 0), v), policy=L2); return out

NAMES = ("adaptive", "fixed", "waiting", "last_two")
def evaluate(D, Z):
    """laws x 4 exact misranking probabilities of the learned designs (order: NAMES)"""
    n = D["n"]; c = parts(Z); out = []
    for name in NAMES:
        d = D[name]; M = weight(states(d["first"])[0], Z) * d["start"]
        for t in range(d["first"], n):
            s, use = succ(t), d["policy"][t]; new = np.zeros((len(Z), len(states(t + 1)[0])))
            for j in range(6): np.add.at(new.T, s[:, j], (M * (use if j > 2 else ~use) * c[j][:, None]).T)
            M = new
        out.append(M @ D["decide"])
    return np.stack(out, 1)
