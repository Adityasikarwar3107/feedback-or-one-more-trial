"""Theorem S14 of the technical report, Note 8 (Theorem 4 of the Article in an earlier version): feedback saves a bounded number of trials if one plan alone has the smallest affinity A, about (gamma - 1/2) log n / log(1/A) if several fallible plans
tie (gamma depends on the ratio of the variances of their evidence), and of the order n^(1/3) if a plan with perfect flags ties with a fallible one.  Notation: under the auxiliary law Q an instrument with availability q and error e moves the evidence S by +b or -b,
b = log((1-e)/e)/2, with probability rho/2 each, rho = 2 q sqrt(e(1-e))/a, a = 1-q+2q sqrt(e(1-e)); twice the error of a design is E_Q[prod a_i exp(-|S|)].
exponent  gamma from the nonlinear equation (shooting) and from the zeros of two solutions of Hermite's equation; gamma = 1/2 for equal variances, monotone, and at most half the ratio of the variances;
          predicted growth for the three ties of check 35
coupling  the steps of the proof of (a) on random menus: E exp(kappa D - |W|) >= 2^(-1/theta) for every rule, P(B_r) sqrt(n+1) stays away from zero, and the value is at least exp(-2r) 2^(-1/theta) P(B_r)
barrier   the comparison functions of the proof of (b): the inner and outer parts of the lower one and the upper one, for the three ties below
long      number of trials saved by a vote and a confirmation at 8 to 8,192 trials when a flag outweighs exactly h votes (the evidence then lives on a line): perfect flags of equal affinity, fallible ones of
          equal affinity, and confirmations 15% more or less available; growth of the error ratio against gamma - 1/2
direct    the recursions of `long` against the two-dimensional recursion of check 35 at up to 48 trials, and against a wider lattice
grid      the 840 held-out triples below the critical availability: largest number of trials saved at any horizon up to 96
usage: python check38_bounded_savings.py exponent | coupling | barrier | long | direct | grid | all        (`all` writes check38_bounded_savings.json; about a minute on 6 cores)"""
import json, math, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from check29_critical_availability import critical
from check32_silent_votes import heldout
from check35_trials_saved import errors, extra

# ---------------------------------------------------------------- the exponent gamma(r2), r2 = (smallest variance)/(largest variance)
def profile(g, lo, hi, top, h=2e-3, keep=False):
    """even solution of min(lo F'', hi F'')/2 + y F'/2 + g F = 0 with F(0) = 1 up to y = top; stops at the first zero"""
    acc = lambda y, F, D: (lambda w: w / lo if w > 0 else w / hi)(-y * D - 2 * g * F); F, D, y = 1., 0., 0.; out = [(0., 1., 0.)]
    while y < top and F > 0:
        a = acc(y, F, D); b = acc(y + h / 2, F + h / 2 * D, D + h / 2 * a); c = acc(y + h / 2, F + h / 2 * D + h * h / 4 * a, D + h / 2 * b); d = acc(y + h, F + h * D + h * h / 2 * b, D + h * c)
        F, D, y = F + h * D + h * h / 6 * (a + b + c), D + h / 6 * (a + 2 * b + 2 * c + d), y + h
        if keep: out.append((y, F, D))
        elif y > 3 * math.sqrt(hi) and -y * D < 2.5 * g * F: break                       # the algebraic tail y^(-2g) is reached: no zero
    return np.array(out) if keep else F <= 0
def shooting(r2):
    a, b = .5, 1 / r2
    while b - a > 2e-9: m = (a + b) / 2; a, b = (a, m) if profile(m, r2, 1., 40.) else (m, b)
    return (a + b) / 2
def hermite(r2):
    """sigma_-/sigma_+ = Y1(nu)/Y2(nu), nu = 2 gamma + 1: smallest zero of the even solution of w'' - y w' + nu w = 0 (power series), largest zero of the one that grows like y^nu (integrated from y = 14)"""
    def Y1(nu):
        def w(y):
            t = s = 1.; k = 0
            while abs(t) > 1e-18 or k < 5: t *= (2 * k - nu) / ((2 * k + 1) * (2 * k + 2)) * y * y; s += t; k += 1
            return s
        a = 0.; b = .01
        while w(b) > 0: a, b = b, b + .01
        for _ in range(50): m = (a + b) / 2; a, b = (m, b) if w(m) > 0 else (a, m)
        return a
    def Y2(nu, h=1e-3):
        y = 14.; c = [1., -nu * (nu - 1) / 2, nu * (nu - 1) * (nu - 2) * (nu - 3) / 8, -nu * (nu - 1) * (nu - 2) * (nu - 3) * (nu - 4) * (nu - 5) / 48]; w = sum(a * y ** (-2 * k) for k, a in enumerate(c)); d = sum(a * (nu - 2 * k) * y ** (-2 * k - 1) for k, a in enumerate(c)); f = lambda y, w, d: y * d - nu * w
        while True:
            a = f(y, w, d); b = f(y - h / 2, w - h / 2 * d, d - h / 2 * a); e = f(y - h / 2, w - h / 2 * d + h * h / 4 * a, d - h / 2 * b); g = f(y - h, w - h * d + h * h / 2 * b, d - h * e); w2 = w - h * d + h * h / 6 * (a + b + e); d2 = d - h / 6 * (a + 2 * b + 2 * e + g)
            if w2 <= 0: return y - h * w / (w - w2)
            y -= h; w, d = w2, d2
    a, b = 2., 3.
    while Y1(b) / Y2(b) > math.sqrt(r2): b += 1
    for _ in range(26): m = (a + b) / 2; a, b = (m, b) if Y1(m) / Y2(m) > math.sqrt(r2) else (a, m)
    return ((a + b) / 2 - 1) / 2
RATIOS = [1., .9, .75, .5, .25, .1]
def exponent(pool):
    A = list(pool.map(shooting, RATIOS)); B = list(pool.map(hermite, RATIOS)); assert max(abs(x - y) for x, y in zip(A, B)) < 3e-6 and abs(A[0] - .5) < 1e-6 and all(x < y for x, y in zip(A, A[1:])) and all(x <= .5 / r + 1e-6 for x, r in zip(A, RATIOS))
    # the ties of check 35, two of them with nearly perfect flags: predicted growth of the number of trials saved per doubling of the horizon
    T = [z for z in json.load(open(os.path.join(HERE, "check35_trials_saved.json")))["fallible"] if z["name"] == "equal affinity"]; ties = []
    for z in T:
        p, q, e = z["p"], z["q"], z["e"]; r = 1 - p; a = 2 * math.sqrt(p * r); f = 2 * q * math.sqrt(e * (1 - e)); assert abs(1 - q + f - a) < 1e-9; vN = math.log(p / r) ** 2 / 4; vE = math.log((1 - e) / e) ** 2 / 4 * f / a; x = min(vN / vE, vE / vN); g = shooting(x); assert abs(g - hermite(x)) < 3e-6
        ties.append(dict(p=p, e=e, ratio=round(x, 5), gamma=round(g, 5), per_doubling=round((g - .5) * math.log(2) / math.log(1 / a), 3), saved=z["saved"]))
    return dict(ratio=RATIOS, gamma=[round(x, 5) for x in A], largest_difference=max(abs(x - y) for x, y in zip(A, B)), earlier_ties=ties)

# ---------------------------------------------------------------- the coupling argument for one minimising plan
def step(V, h, x):
    """one step of size h (in lattice units) taken with probability x; V is kept constant beyond the lattice"""
    if h == 0: return V
    U = np.pad(V, h, mode="edge"); return (1 - x) * V + x / 2 * (U[2 * h:] + U[:-2 * h])
def coupling(seed, menus=8):
    rng = np.random.default_rng(seed); low = 1e9; keep = 1e9; ratio = 1e9
    for _ in range(menus):
        b = rng.uniform(.05, .6); h1 = int(rng.integers(1, 5)); x1 = rng.uniform(.1, 1); k = int(rng.integers(1, 4)); hs = rng.integers(0, 6, k); xs = rng.uniform(.05, 1, k); d = float(np.exp(rng.uniform(math.log(.02), 0))); kappa = math.log1p(d) / 2; H = b * max(h1, hs.max()); th = min(1, 2 * kappa / H ** 2)
        Z = 1500; s = b * np.arange(-Z, Z + 1); stop = np.exp(-np.abs(s)); v = stop.copy()                 # smallest E exp(kappa D - |W|) over all rules with at most 400 departures
        for _ in range(400): v = np.minimum(stop, math.exp(kappa) * np.min([step(v, int(h), x) for h, x in zip(hs, xs)], axis=0))
        low = min(low, float(v[Z]) * 2 ** (1 / th)); assert v[Z] >= 2 ** (-1 / th)
        T = 800; r = 4 * H + 6 * H * H / kappa; P = np.zeros(2 * Z + 1); P[Z] = 1; V = stop.copy(); w = []
        for j in range(1, T + 1):
            P = np.where(np.abs(s) <= r + kappa * j, (1 - x1) * P + x1 / 2 * (np.roll(P, h1) + np.roll(P, -h1)), 0); V = np.minimum(step(V, h1, x1), (1 + d) * np.min([step(V, int(h), x) for h, x in zip(hs, xs)], axis=0))
            if j in (50, 200, 800): B = float(P[np.abs(s) <= r].sum()); w.append(B * math.sqrt(j + 1)); assert V[Z] >= math.exp(-2 * r) * 2 ** (-1 / th) * B; ratio = min(ratio, float(V[Z]) * math.sqrt(j + 1))
        assert w[2] > .45 * w[1] > 0; keep = min(keep, w[2])
    return menus, low, keep, ratio

# ---------------------------------------------------------------- a vote and a confirmation on a line
def law(p, h, f):
    """a flag outweighs h votes; f = 1: equal affinities, otherwise f times that availability; h = 0: perfect flags of equal affinity"""
    r = 1 - p; lam = p / r; aN = 2 * math.sqrt(p * r); b = math.log(lam) / 2
    if h == 0: return dict(p=p, h=1, q=1 - aN, e=0., b=b, aN=aN, aE=aN, rho=0.)
    e = 1 / (1 + lam ** h); c = 2 * math.sqrt(e * (1 - e)); q = f * (1 - aN) / (1 - c); aE = 1 - q + q * c; return dict(p=p, h=h, q=q, e=e, b=b, aN=aN, aE=aN if f == 1 else aE, rho=q * c / aE)
def adaptive(L, tops, wide=9.):
    """log of twice the error of the best adaptive design, divided by A^n with A the smaller affinity"""
    A = min(L["aN"], L["aE"]); fN, fE = L["aN"] / A, L["aE"] / A; h, b, x = L["h"], L["b"], L["rho"]; n1 = max(tops); Z = int(min(h * n1, wide * math.sqrt(n1) * max(1, h * math.sqrt(x)) + 60 / b)) + 5 * h
    V = np.exp(-b * np.abs(np.arange(-Z, Z + 1))); out = {}; N = np.empty_like(V)
    for t in range(1, n1 + 1):
        N[1:-1] = (V[2:] + V[:-2]) / 2; N[0] = V[1]; N[-1] = V[-2]; E = (1 - x) * V; E[h:-h] += x / 2 * (V[2 * h:] + V[:-2 * h]); E[:h] += x * V[h:2 * h]; E[-h:] += x * V[-2 * h:-h]; V = np.minimum(fN * N, fE * E)
        if t in tops: out[t] = math.log(V[Z])
    return A, out
def fixed(L, M, A):
    """log of twice the error of the best fixed schedule with M trials, divided by A^M: Fourier integral of exp(-b|z|) against the characteristic function, over the number k of votes"""
    m = 4096 if M < 3000 else 16384; w = (np.arange(m) + .5) * math.pi / m; b = L["b"]; g = math.sinh(b) / (math.cosh(b) - np.cos(w)) / m; cN, cE = np.cos(w), 1 - L["rho"] + L["rho"] * np.cos(L["h"] * w); lN, lE = math.log(L["aN"] / A), math.log(L["aE"] / A); seen = {}
    def F(k):
        if k not in seen: seen[k] = math.log(max(float((g * cN ** k * cE ** (M - k)).sum()), 1e-300)) + k * lN + (M - k) * lE
        return seen[k]
    if L["rho"] == 0: k = M if M % 2 else M - 1; return F(k), k                                            # perfect flags: the largest odd number of votes (Note 8)
    n = max(1, M // 100); ks = set(range(min(M, 40) + 1)) | {M - j for j in range(min(M, 40) + 1)} | {j for i in range(0, M + 1, n) for j in (i, min(i + 1, M))}; k = min(ks, key=F); near = min(range(max(0, k - n), min(M, k + n) + 1), key=F); return F(near), near
def saved(a):
    name, L, tops = a; A, ad = adaptive(L, tops); m = []; ratio = []
    for n in tops:
        enough = lambda x: fixed(L, n + x, A)[0] + x * math.log(A) <= ad[n] + 1e-9
        if enough(0): x = 0
        else:
            lo, x = 0, 1
            while not enough(x): lo, x = x, 2 * x
            while x - lo > 1: mid = (lo + x) // 2; lo, x = (lo, mid) if enough(mid) else (mid, x)         # the best fixed error does not increase with the number of trials
        m.append(x); ratio.append(round(math.exp(fixed(L, n, A)[0] - ad[n]), 5))
    return dict(name=name, **{k: round(v, 6) if isinstance(v, float) else v for k, v in L.items()}, n=tops, saved=m, ratio=ratio)
KINDS = [("perfect flags", 0, 1.), ("equal affinity", None, 1.), ("confirmations 15% more", None, 1.15), ("confirmations 15% less", None, .85)]; VOTES = [(.8, 3), (.7, 2), (.6, 6)]
def variance_ratio(L): x = L["rho"] * L["h"] ** 2; return min(x, 1 / x)
def long_jobs():
    jobs = []
    for p, h in VOTES[::-1]:
        for nm, h0, f in KINDS: jobs.append((nm, law(p, h if h0 is None else 0, f), [2 ** k for k in range(3, 14)] if p == .6 else [8, 64, 512, 4096, 8192] if nm == "equal affinity" else [8, 64, 512, 4096]))
    return jobs
def long(R, pool):
    R = list(R); ties = [x for x in R if x["name"] == "equal affinity"]; G = list(pool.map(shooting, [variance_ratio(x) for x in ties]))
    for x, g in zip(ties, G): i, j = x["n"].index(4096), x["n"].index(8192); x["gamma"] = round(g, 5); x["measured"] = round(math.log(x["ratio"][j] / x["ratio"][i]) / math.log(2), 5); x["per_doubling"] = round((g - .5) * math.log(2) / math.log(1 / x["aN"]), 3); assert abs(x["measured"] - (g - .5)) < .03 * (g - .5) + 2e-4, x
    for x in R:
        k = [x["n"].index(n) for n in (64, 512, 4096)]; a, b, c = (x["ratio"][i] for i in k)
        if "15%" in x["name"]: assert abs(c - b) < max(abs(b - a) / 2, 5e-4), x                          # the ratio of the errors settles: eight times as many trials change it by less than half as much as before
        print("long:", x["name"], {k: x[k] for k in ("p", "h", "q", "e", "aN", "aE", "saved", "ratio", "gamma", "measured", "per_doubling") if k in x})
    return R
def direct(c):
    p, h, h0, f = c; L = law(p, h if h0 is None else 0, f); n = [2, 5, 8, 16, 31, 48]; A, v = adaptive(L, n); w = adaptive(L, [256], 9.)[1][256] - adaptive(L, [256], 18.)[1][256]; assert abs(w) < 1e-11
    if L["rho"] == 0: ad, fx = errors(1., p, L["q"], 1e-14, 48, 12); tol = 1e-5                              # flags that err with probability 1e-14 stand for perfect ones
    else: ad, fx = errors(1., p, L["q"], L["e"], 48, 12); tol = 1e-9
    d = max(max(abs(v[k] + k * math.log(A) - math.log(ad[k])), abs(fixed(L, k, A)[0] + k * math.log(A) - math.log(fx[k]))) for k in n); assert d < tol, (c, d); m = saved(("", L, n))["saved"]; assert m == [extra(ad, fx, k) for k in n], (m, c); return d

# ---------------------------------------------------------------- the comparison functions for ties
def barrier(c):
    p, h = c; L = law(p, h, 1.); b = L["b"]; var = [b * b, L["rho"] * (h * b) ** 2]; lo, hi = min(var), max(var); g0 = shooting(lo / hi); H = h * b; third = .05; plans = [(1, 1., 1.), (h, L["rho"], 1.), (0, 0., 1 + third)]     # the third plan has a larger affinity and no evidence on shared outcomes
    c0 = min(math.log(f * (1 + x * (k * b) ** 2 / 2)) for k, x, f in plans); lam = 1 / (2 * c0); worst = [1e9, 1e9, 1e9]
    def interpolate(T, y): h0 = T[1, 0]; y = np.abs(y); i = np.minimum((y / h0).astype(int), len(T) - 2); t = y / h0 - i; F, D = T[:, 1], T[:, 2] * h0; return (1 + 2 * t) * (1 - t) ** 2 * F[i] + t * (1 - t) ** 2 * D[i] + t * t * (3 - 2 * t) * F[i + 1] + t * t * (t - 1) * D[i + 1]
    for m in (10 ** 4, 10 ** 5, 10 ** 6):                                                                  # outer part: exp(-F_m), F_m(s) = max_v {vs - m v^2/(4 lam)}, for |s| >= H sqrt(m)
        G = lambda m, s: -np.where(np.abs(s) * 2 * lam <= m, lam * s * s / m, np.abs(s) - m / (4 * lam)); s = H * math.sqrt(m) + np.concatenate([np.linspace(0, 5, 50), np.geomspace(5, 3 * m, 2000)])
        for k, x, f in plans: v = np.log(f * ((1 - x) + x / 2 * (np.exp(G(m, s + k * b) - G(m, s)) + np.exp(G(m, s - k * b) - G(m, s))))) + G(m, s) - G(m + 1, s); worst[0] = min(worst[0], float(v.min()) * m); assert v.min() >= -1e-12 * m, (c, m, v.min())
    e = .04; T = profile(g0 + e / 2, lo, hi, 60., 1e-3, True)                                               # inner part: m^(-g0-e) F_(g0+e/2), up to its first zero
    y = np.linspace(0, T[-1, 0], 4000); y = y[interpolate(T, y) > .001]; U = profile(g0 - .02, lo, hi, 80., 1e-3, True); u = np.concatenate([np.linspace(0, 5, 2000), np.linspace(5, 70, 2000)])
    for m in (10 ** 6, 10 ** 7):
        q = lambda T, m, s, g: math.exp(-g * math.log(m / 1e6)) * interpolate(T, s / math.sqrt(m)); s = y * math.sqrt(m); g1 = g0 + e; new = q(T, m + 1, s, g1)
        for k, x, f in plans: v = f * ((1 - x) * q(T, m, s, g1) + x / 2 * (q(T, m, s + k * b, g1) + q(T, m, s - k * b, g1))) / new; worst[1] = min(worst[1], float((v - 1).min()) * m); assert v.min() > 1, (c, m, v.min())
        s = u * math.sqrt(m); g2 = g0 - .04; new = q(U, m + 1, s, g2); v = np.min([(1 - x) * q(U, m, s, g2) + x / 2 * (q(U, m, s + k * b, g2) + q(U, m, s - k * b, g2)) for k, x, f in plans[:2]], axis=0) / new; worst[2] = min(worst[2], float((1 - v).min()) * m); assert v.max() < 1, (c, m, v.max())
    return dict(p=p, h=h, gamma=round(g0, 5), first_zero=round(float(T[-1, 0]), 2), step=round(H, 3), margins=[round(x, 5) for x in worst])

def curve(p, q, e, n):
    """twice the error of the best adaptive design with 0..n trials; after t steps only the states within n - t of the origin are kept"""
    r = 1 - p; I = np.arange(-n, n + 1); f = np.exp(np.clip(np.minimum(I[:, None] * math.log(p / r) + I[None, :] * math.log((1 - e) / e), 0), -700, 0)); out = [1.]
    for t in range(1, n + 1): f = np.minimum(r * f[2:, 1:-1] + p * f[:-2, 1:-1], (1 - q) * f[1:-1, 1:-1] + q * e * f[1:-1, 2:] + q * (1 - e) * f[1:-1, :-2]); out.append(float(f[n - t, n - t]))
    return out
def grid_part(a):
    i, k = a; T = [(p, q, e) for p, q, e in heldout() if e < 1 - p and q * (1 - 2 * e) < 2 * p - 1 and q < critical(p, e, math)[0]]; out = []
    for j, (p, q, e) in enumerate(T[i::k]):
        ad = curve(p, q, e, 96); fx = errors(1., p, q, e, 0, 104)[1]
        if j < 1: assert max(abs(x - y) for x, y in zip(ad, errors(1., p, q, e, 96, 0)[0])) < 1e-13                      # the recursion of check 35
        m = [extra(ad, fx, n) for n in range(2, 97)]; out.append((max(m), max(fx[n] / ad[n] for n in range(2, 97))))
    return len(T), out
def grid(R):
    R = list(R); X = [y for x in R for y in x[1]]; assert len(X) == R[0][0]; top = [x[0] for x in X]
    return dict(triples=len(X), horizons=96, largest_saving={str(m): top.count(m) for m in sorted(set(top))}, largest_ratio=round(float(max(x[1] for x in X)), 4))

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"; on = lambda k: what in (k, "all"); res = {}
    with ProcessPoolExecutor(6) as pool:
        L = pool.map(saved, long_jobs(), chunksize=1) if on("long") else None; G = pool.map(grid_part, [(i, 24) for i in range(24)], chunksize=1) if on("grid") else None                      # the two long parts first
        J = [(p, h, h0, f) for p, h in VOTES for _, h0, f in KINDS]; D = pool.map(direct, J) if on("direct") else None; C = pool.map(coupling, range(1, 7)) if on("coupling") else None; B = pool.map(barrier, VOTES) if on("barrier") else None
        if on("exponent"): res["exponent"] = exponent(pool); print("exponent:", {k: v for k, v in res["exponent"].items() if k != "earlier_ties"}); print(*("tie of check 35: %s" % z for z in res["exponent"]["earlier_ties"]), sep="\n")
        if on("direct"): res["direct"] = dict(laws=len(J), largest_difference=max(D)); print("direct:", res["direct"])
        if on("coupling"): R = list(C); res["coupling"] = dict(menus=sum(x[0] for x in R), smallest_margin=min(x[1] for x in R), smallest_scaled_probability=min(x[2] for x in R), smallest_scaled_value=min(x[3] for x in R)); print("coupling:", res["coupling"])
        if on("barrier"):
            res["barrier"] = list(B)
            for x in res["barrier"]: print("barrier:", x)
        if on("grid"): res["grid"] = grid(G); print("grid:", res["grid"])
        if on("long"): res["long"] = long(L, pool)
    if what == "all": json.dump(res, open(os.path.join(HERE, "check38_bounded_savings.json"), "w"), indent=1)
    print("PASS")
