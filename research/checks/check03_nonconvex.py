"""Check 03: review counterexample to dropping convexity in Theorem 3 (D/N/E rows, t = 0.1).

K+ = {(1/2,t,0), (-1/2,t,0), (0,0,t)} (offsets from 1/2 on rows D, N, E), K- = -K+.
Fixed designs: exact prior-Bayes risk with the pair revealed after the schedule is fixed,
    L_n = min_{k} [B_k(t) + B_{n-k}(t)] / 2      (D slots carry no information about either pair),
a valid LOWER bound on the fixed minimax risk (same prior for every randomised schedule).
Adaptive rule: d = floor(n/4) D observations; if all agree use N, otherwise E; majority (fair ties)
on the remaining n-d slots.  EXACT worst-case risk over the six models:
    max{ B_{n-d}(t),  2^{-d} + (1 - 2^{1-d}) B_{n-d}(t) }.
Theorem 3's cube-root constant is evaluated at A = sqrt(1-4t^2) for comparison (it does not apply:
K+ is not convex).  Exact rational binomials (fractions) for every n listed.
"""
from fractions import Fraction as F
from math import comb, log, acosh, pi, sqrt, floor

t = F(1, 10)
def B(k):
    if k == 0:
        return F(1, 2)
    pp = F(1, 2) + t
    s = F(0)
    for z in range(k + 1):
        w = comb(k, z) * pp ** z * (1 - pp) ** (k - z)
        if 2 * z < k: s += w
        elif 2 * z == k: s += w / 2
    return s

A = sqrt(1 - 4 * float(t) ** 2)
C = (3 * pi ** 2 / 8 * acosh(1 / A) ** 2) ** (1 / 3)
print('A = %.6f   Theorem-5 constant C(A) = %.6f   linear slope log(1/A)/4 = %.6f' % (A, C, log(1 / A) / 4))
print('    n   fixed lower L_n   adaptive rule   log(L_n/R_ad)   /n^(1/3)   C(A)')
cache = {}
def Bc(k):
    if k not in cache: cache[k] = B(k)
    return cache[k]
for n in (16, 32, 64, 128, 200, 256, 400, 512, 800):
    L = min((Bc(k) + Bc(n - k)) / 2 for k in range(n // 2 - 2, n // 2 + 3))   # minimiser is near n/2 (convexity in k checked below)
    d = n // 4
    Bd = Bc(n - d)
    Rad = max(Bd, F(1, 2 ** d) + (1 - F(2, 2 ** d)) * Bd)
    lr = log(float(L)) - log(float(Rad))
    print('%5d   %.6e    %.6e    %+9.4f      %+7.4f   %.4f' % (n, float(L), float(Rad), lr, lr / n ** (1 / 3), C))
# sanity: at n = 64 the fixed minimiser over ALL k is the central one
n = 64
vals = [(Bc(k) + Bc(n - k)) / 2 for k in range(n + 1)]
assert min(vals) == min(vals[n // 2 - 2:n // 2 + 3])
print('n=64: minimum over all k equals the central search window: OK')
