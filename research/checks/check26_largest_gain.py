"""Check 26: the largest reduction in worst-case error that feedback gives at horizon n, over all (p,q,e) (floating point, local search).
A numerical observation, not a bound.   usage: python check26_largest_gain.py N SECONDS OUT.json"""
import json, sys, time
import numpy as np
from scipy.special import expit, logit
from scipy.stats import binom
from scipy.optimize import minimize
def gain(p, q, e, n, full=False):
    r = 1 - p; u = np.log(p / r); v = np.log((1 - e) / e); I = np.arange(-n - 1, n + 2)
    x = I[:, None] * u + I[None, :] * v; P = expit(x); Q = expit(-x); G = np.minimum(P, Q)      # Bayes error at posterior odds x
    pu, pd = P * p + Q * r, P * r + Q * p; eu, ed = P * (1 - e) + Q * e, P * e + Q * (1 - e)
    for t in range(n):
        N = G.copy(); E = G.copy(); N[1:-1] = pu[1:-1] * G[2:] + pd[1:-1] * G[:-2]
        E[:, 1:-1] = (1 - q) * G[:, 1:-1] + q * (eu[:, 1:-1] * G[:, 2:] + ed[:, 1:-1] * G[:, :-2]); G = np.minimum(N, E)
    ad = G[n + 1, n + 1]; d = np.array([1.0]); best, kb = 1, 0
    for k in range(n + 1):
        a = n - k; s = (2 * np.arange(a + 1) - a)[:, None] * u + np.arange(-k, k + 1)[None, :] * v
        f = binom.pmf(np.arange(a + 1), a, p) @ np.where(s < -1e-12, 1., np.where(s > 1e-12, 0., .5)) @ d
        if f < best: best, kb = f, k
        m = np.zeros(len(d) + 2); m[1:-1] += (1 - q) * d; m[2:] += q * (1 - e) * d; m[:-2] += q * e * d; d = m
    return (100 * (best - ad), 100 * best, 100 * ad, kb) if full else 100 * (best - ad)
par = lambda z: (.5 + .5 * expit(z[0]), expit(z[1]), .5 * expit(z[2]))
if __name__ == "__main__":
    n = int(sys.argv[1]); rng = np.random.default_rng(n); t0 = time.time(); top = (0, None); c = np.sqrt(9 / n); starts = 0
    while time.time() - t0 < float(sys.argv[2]):
        z = [logit(2 * (min(.45, .12 * c * rng.uniform(.5, 1.8)))), logit(min(.95, .08 * c * c * rng.uniform(.4, 2.5))), logit(2 * rng.uniform(.0005, .2))]
        o = minimize(lambda z: -gain(*par(z), n), z, method="Nelder-Mead", options=dict(maxfev=90, xatol=1e-3, fatol=1e-5)); starts += 1
        if -o.fun > top[0]: top = (-o.fun, par(o.x))
    g = gain(*top[1], n, full=True); p, q, e = top[1]
    out = dict(n=n, starts=starts, largest_gain_pp=g[0], p=p, q=q, e=e, fixed_error=g[1], adaptive_error=g[2], confirmations=g[3]); json.dump(out, open(sys.argv[3], "w"), indent=1); print(json.dumps(out))
