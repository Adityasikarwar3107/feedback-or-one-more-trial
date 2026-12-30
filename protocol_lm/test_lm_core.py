"""checks of lm_core against the frozen engine of the earlier protocol and against exact fractions"""
import sys, os, math, random
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "protocol")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "checks"))
import lm_core as L, equal_cost_core_B as B
from fractions import Fraction as Fr
from check22_all_horizon_certificate import neither, c123
from check24_half_vote_theorem import bellman
rnd = random.Random(3); w1 = w2 = w3 = 0; k = 0; bad = 0; seen = {}
for _ in range(60):
    p, q, e = rnd.uniform(.53, .9), rnd.uniform(.02, .7), rnd.uniform(.01, .45); n = rnd.choice([4, 6, 8]); B.GEN["q"] = q
    use, W, kf = L.design(p, q, e, n); u, v = math.log(p / (1 - p)), math.log((1 - e) / e); tabs, W2, sc = B.advantage_tables(p, q, e, n)
    for t in range(1, n + 1):
        R = n - t; c1 = L.advantage(p, q, e, n)[0][t][W-R:W+R+1, W-R:W+R+1]; c2 = (tabs[t] / sc)[W2-R:W2+R+1, W2-R:W2+R+1]; w1 = max(w1, abs(c1 - c2).max())
    pt, qt, et = rnd.uniform(.4, .95), rnd.uniform(.02, .9), rnd.uniform(.01, .6)
    pol = lambda t, i, j: 'E' if use[t][i + W, j + W] else 'N'
    w2 = max(w2, abs(B.exact_error(pol, n, pt, qt, et, u, v) - L.propagate(use, W, n, [pt], [qt], [et], u, v)[0]))
m = 0
CASES = [(Fr(rnd.randint(21, 38), 40), Fr(rnd.randint(1, 38), 40), Fr(rnd.randint(1, 19), 40)) for _ in range(150)]                 # any regime
CASES += [(p, q, 1 - p) for p, q in ((Fr(7, 10), Fr(33, 40)), (Fr(3, 5), Fr(1, 2)), (Fr(9, 10), Fr(1, 5)))]                          # e = r exactly
CASES += [(p, (2 * p - 1) / (1 - 2 * e), e) for p, e in ((Fr(7, 10), Fr(1, 10)), (Fr(3, 5), Fr(3, 10)), (Fr(13, 20), Fr(1, 5)))]     # q(1-2e) = p-r exactly
for p, q, e in CASES:                                            # exact Bellman values
    m += 1; V = bellman(p, q, e, 6); n = 6; a, F = V[5]
    use, W, kf = L.design(float(p), float(q), float(e), n); u, v = math.log(p / (1 - p)), math.log((1 - e) / e)
    w3 = max(w3, abs(L.propagate(use, W, n, [float(p)], [float(q)], [float(e)], u, v)[0] - float(a) / 2), abs(L.fixed_errors(float(p), float(q), float(e), n) - np.array([float(x) / 2 for x in F])).max())
    s, c = L.rule(float(p), float(q), float(e)); seen[s] = seen.get(s, 0) + 1; g = a < min(F)
    bad += (s == "feedback helps") != g
print("advantage tables: max diff %.1e | policy error: %.1e | adaptive and fixed optima against exact Bellman: %.1e | rule against exact gain at n=6: %d wrong of %d" % (w1, w2, w3, bad, m), seen)
assert max(w1, w2, w3) < 1e-10 and bad == 0
