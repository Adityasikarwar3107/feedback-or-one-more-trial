"""Supplementary Proposition 8.4: if confirmations are rare, one additional vote (even n) or two (odd n) replace feedback at every horizon, whatever the flag error.

steps    every inequality of the proof at random p and q (perfect flags), the two facts on central binomial coefficients in exact arithmetic, and the elementary inequality behind the constant 6
table    for four vote accuracies the largest multiple of 0.001 (0.0001 for p = 0.6) below which the conclusion is proved at every horizon, by the recursion up to a horizon and the bound of the proof beyond it; the next multiple fails at long horizons
errors   random flag errors and q up to those limits: the adaptive optimum by backward induction against votes only, up to 60 trials; and laws at which one additional trial is not enough at odd n
usage: python check42_rare_confirmations.py steps [SECONDS SEED] | table [OUT.json] | errors [DRAWS SEED] | all [OUT.json]"""
import json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "tools")]

def beta(k):                                                                                                       # C(2k, k)/4^k, the largest probability of a fair walk after 2k or 2k - 1 steps
    b = np.ones(k + 1); m = np.arange(1, k + 1); b[1:] = np.cumprod((2 * m - 1) / (2 * m)); return b
def rate(p, q, half=False):
    """y with rho e^{-c} = y^... : for |s| in the region where flags are better with j trials left, rho^j e^{-|s|} <= y^j; half = True uses the exponent 1/2 of the text, otherwise the best one"""
    b = .5 * math.log(p / (1 - p)); L = math.log(math.cosh(b)) + math.log(1 - q)
    if half: return (1 + 1 / math.cosh(b)) / (2 * (1 - q))
    al = np.linspace(0, 1, 20001)[:-1]; return math.exp(-max((al * L - np.log(np.cosh(al * b))) / (1 - al)))
def recursion(p, q, n):
    """yields j, V_j, u_j and the gains d_j on the lattice i = 0, 1, ... (perfect flags; the affinity of a vote is divided out)"""
    b = .5 * math.log(p / (1 - p)); rho = (1 - q) * math.cosh(b); V = np.exp(-b * np.arange(n + 2)); u = V.copy(); T = lambda f: (f[1:] + np.concatenate([f[1:2], f[:-2]])) / 2
    for j in range(1, n + 1): one, two = T(V), rho * V[:-1]; d = np.maximum(one - two, 0); before = V; V = np.minimum(one, two); u = T(u); yield j, V, u, d, before

def steps(seconds=20., seed=42):
    rng = np.random.default_rng(seed); t = time.time(); N = 0; tight = 0.
    for K in range(1, 60):                                                                                         # exact: sum of beta_k for k < K is 2 K beta_K, and beta_K/beta_{K+1} = (2K+2)/(2K+1)
        B = [F(math.comb(2 * k, k), 4 ** k) for k in range(K + 2)]; assert sum(B[:K]) == 2 * K * B[K] and B[K] / B[K + 1] == F(2 * K + 2, 2 * K + 1)
        for z in (F(1, 7), F(1, 2), F(9, 10), F(99, 100)): assert sum(z ** l * B[K - l] for l in range(1, K + 1)) <= 2 * z / (1 - z) * B[K]
    w = [F(i, 1000) for i in range(1001)]; assert all(6 - 3 * x - 5 * x * x + 2 * x ** 3 >= 0 for x in w)               # decreasing on [0, 1] and zero at 1
    while time.time() - t < seconds:
        p = rng.uniform(.52, .99); a = 2 * math.sqrt(p * (1 - p)); eta = 2 * p - 1; q = (1 - a) ** 2 / 6 * rng.uniform(.3, 1); b = .5 * math.log(p / (1 - p)); rho = (1 - q) / a; n = 2 * int(rng.integers(3, 60)); y = rate(p, q, True); small = 1 + 1e-9
        assert p * q * (3 + a - 2 * q) <= (1 - a) * (1 - a - 2 * q) * (1 - q) ** 2 * small                         # the criterion follows from q <= (1 - a)^2/6
        B = beta(n); s = b * np.arange(n + 2); total = 0.
        for j, V, u, d, before in recursion(p, q, n):
            on = d > 1e-13 * V; i = np.nonzero(on)[0]
            assert np.allclose(V[on], rho ** j * np.exp(-s[i]), rtol=1e-10) and (rho ** j * np.exp(-s[i]) <= y ** j * small).all()                                        # (ii), (iii)
            assert (d <= (q * math.cosh(b) + 1e-12) * before[:-1]).all()                                             # (i)
            law = np.array([math.comb(n - j, (n - j + k) // 2) / 2. ** (n - j) if (n - j + k) % 2 == 0 and k <= n - j else 0. for k in range(len(d))]) * np.where(np.arange(len(d)) == 0, 1, 2); total += float(law @ d)
        gain = u[0] - V[0]; assert math.isclose(gain, total, rel_tol=1e-6, abs_tol=1e-12)                          # D_n(0) is the sum of the gains
        bound = 2 * p * q / (eta * (1 - q)) * y * (1 + y) / (1 - y); assert gain <= bound * B[n // 2] * small and bound <= eta * small; tight = max(tight, bound / eta); N += 1
    print("steps of the proof: %d random (p, q, n); largest (bound of the proof)/(gain of one more vote) %.3f" % (N, tight)); return N

def proved(p, q, J, N0):
    """True if at every even n one additional vote is at least as good as every adaptive design with perfect flags of rate q.  J < N0, both even"""
    eta = 2 * p - 1; B = beta(N0); pi = lambda m: B[(m + 1) // 2]; G = np.zeros(J + 1)
    for j, V, u, d, _ in recursion(p, q, N0):
        if j <= J: i = np.arange(len(d)); G[j] = float((d * np.where(i == 0, 1, 2))[i % 2 == j % 2].sum())
        if j % 2 == 0 and u[0] - V[0] > eta * pi(j) * (1 - 1e-9): return False                                     # n = j itself
    y = rate(p, q)
    if y >= 1: return False
    far = sum(pi(N0 - j) / pi(N0) * G[j] for j in range(1, J + 1)) + 2 * p * q / (eta * (1 - q)) * y ** J * pi(N0 - J) / pi(N0) * y * (1 + y) / (1 - y); return far <= eta * (1 - 1e-9)
def limit(p, q, J=1500):
    """limit for long horizons of (gain of feedback)/(gain of one more vote): the sum of the gains over all lattice points of one parity.  Above one the conclusion fails at every long even horizon"""
    return sum(float((d * np.where(np.arange(len(d)) == 0, 1, 2))[np.arange(len(d)) % 2 == j % 2].sum()) for j, V, u, d, _ in recursion(p, q, J)) / (2 * p - 1)
def row(a):
    p, J, N0, size = a; a = 2 * math.sqrt(p * (1 - p)); simple = (1 - a) ** 2 / 6; k = int(simple / size); step = 64
    while step: k, step = (k + step, step) if proved(p, (k + step) * size, J, N0) else (k, step // 2)
    q = k * size; assert proved(p, q, J, N0); x = limit(p, q), limit(p, q + size); assert x[0] < 1 < x[1]; return dict(p=p, simple=float("%.3g" % simple), proved=round(q, 6), cubed=round(q / (2 * p - 1) ** 3, 3), limit=round(x[0], 4), limit_of_the_next=round(x[1], 4))
def table():
    with ProcessPoolExecutor(4) as pool: out = list(pool.map(row, ((x, 1500, 20000, y) for x, y in ((.6, 1e-4), (.7, 1e-3), (.8, 1e-3), (.9, 1e-3)))))
    for r in out: print(r)
    return out

def errors(draws=60, seed=42, limits={.6: .0032, .7: .029, .8: .106, .9: .28}):
    from check35_trials_saved import errors as both
    rng = np.random.default_rng(seed); worst = 0.; two = 0
    for k in range(draws):
        if k % 2: p = float(rng.choice(list(limits))); q = limits[p] * rng.uniform(.5, 1)
        else: p = rng.uniform(.55, .97); q = (1 - 2 * math.sqrt(p * (1 - p))) ** 2 / 6 * rng.uniform(.3, 1)
        e = rng.choice([1e-9, 1e-4, .01, .1, .3]) * (1 - p) * 2; n = 60; ad, fx = both(1., p, q, float(e), n, 2); ad = np.asarray(ad, float); votes = [1.]
        for m in range(1, n + 3): votes.append(2 * sum(math.comb(m, i) * p ** (m - i) * (1 - p) ** i * (1 if 2 * i > m else .5 if 2 * i == m else 0) for i in range(m + 1)))
        for m in range(1, n + 1): x = votes[m + 1 + m % 2] / ad[m]; assert x <= 1 + 1e-10, (p, q, e, m, x); worst = max(worst, x); two += m % 2 == 1 and fx[m + 1] > ad[m] * (1 + 1e-10)
    print("random flag errors: %d laws, largest ratio of the errors (votes with the additional trials / best adaptive) %.6f; odd horizons at which one additional trial is not enough: %d" % (draws, worst, two)); assert two > 0; return dict(laws=draws, largest_ratio=round(worst, 6), odd_horizons_that_need_two=int(two))

if __name__ == "__main__":
    t = time.time(); what = sys.argv[1] if len(sys.argv) > 1 else "all"; out = {}; N = [float(x) for x in sys.argv[2:] if x.replace(".", "").isdigit()]
    if what in ("steps", "all"): steps(*(N[:1] or [12.]), *[int(x) for x in N[1:2]])
    if what in ("table", "all"): out["table"] = table()
    if what in ("errors", "all"): out["errors"] = errors(*[int(x) for x in N[:2]]) if what == "errors" else errors()
    if what in ("table", "all") and len(sys.argv) > 2 and sys.argv[-1].endswith(".json") or what == "all": json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "check42_rare_confirmations.json"), "w"), indent=1)
    print("PASS check 42 %s, %.0f s" % (what, time.time() - t))
