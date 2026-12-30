"""Interval over models and the largest gain at a pair's own law.  Used by the held-out stage."""
import numpy as np
import lm_core as L

def dyadic(values, pairs, models, draws=10000, seed=0x135296c):
    """percentile interval for the mean over model pairs, resampling models; a pair has weight (copies of a)(copies of b)"""
    rng = np.random.default_rng(seed); w = rng.multinomial(len(models), np.full(len(models), 1 / len(models)), size=draws); ix = {m: i for i, m in enumerate(models)}
    a, b = np.array([ix[x] for x, _ in pairs]), np.array([ix[y] for _, y in pairs]); W = (w[:, a] * w[:, b]).astype(float); s = W.sum(1); ok = s > 0
    V = np.asarray(values, float).reshape(len(pairs), -1); z = np.quantile((W[ok] @ V) / s[ok][:, None], [.025, .975], axis=0); return (z if np.ndim(values) > 1 else z[:, 0]).tolist()

def own_gain(r, m, n):
    """best fixed minus best adaptive error in percentage points when the pair's own law is known (an upper limit for any calibration)"""
    p = min(L.majority(r["p1"], m), 1 - 1e-9); q, e = r["q"], max(r["e"], 1e-6); name, c = L.rule(p, q, e)      # keeps the log odds finite
    if name != "feedback helps": return name, c, 0.0
    use, W, k = L.design(p, q, e, n); u, v = np.log(p / (1 - p)), np.log((1 - e) / e)
    return name, c, 100 * float(L.fixed_errors(p, q, e, n).min() - L.propagate(use, W, n, [p], [q], [e], u, v)[0])
