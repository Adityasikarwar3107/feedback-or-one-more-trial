"""menus.py against exact backward induction with fractions (research/checks/check33_menus.py), against silent.py for two instruments, and against enumeration of all histories.
usage: python test_menus.py [SEED]"""
import os, random, sys
from fractions import Fraction as F
from itertools import product
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, "..", "research", "checks")]
import check33_menus as C, menus as M, silent as S
rnd = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 3); w = dict.fromkeys(("own", "pair", "pair learned", "learned", "evaluated"), 0.); up = lambda k, x: w.__setitem__(k, max(w[k], abs(float(x)))); count = {}
for _ in range(150):                                                                         # known law, exact fractions; verdict against the errors
    menu = C.draw(rnd, 3); n = rnd.randint(2, 5); a, f, l = C.solve(menu, n); x = M.errors([tuple(map(float, i)) for i in menu], n); [up("own", x[k] - float(v)) for k, v in zip(("adaptive", "fixed", "last"), (a, f, l))]
    v = M.verdict([tuple(map(float, i)) for i in menu])[0]; count[v] = count.get(v, 0) + 1; assert not (v == "one instrument dominates" and a < f) and not (v == "feedback helps" and l >= f)
for _ in range(20):                                                                          # wrong-way and silent instruments are ignored; two instruments as in silent.py
    s, r, q, e = (rnd.uniform(.1, 1), rnd.uniform(.05, .45), rnd.uniform(.1, 1), rnd.uniform(.05, .45)); n = rnd.choice([4, 8]); x, y = M.errors([(s, r), (.7, .6), (q, e)], n), S.errors(s, 1 - r, q, e, n, last=1)
    for k, j in (("adaptive", "adaptive"), ("fixed", "fixed"), ("last", "last_two")): up("pair", x[k] - y[j])
law = lambda k: [(rnd.uniform(.2, 1), rnd.uniform(.05, .7)) for _ in range(k)]
for n in (4, 8):                                                                             # populations of two-instrument laws as in silent.py
    P, Q = [law(2) for _ in range(9)], [law(2) for _ in range(5)]; c = lambda Z: [(z[0][0], 1 - z[0][1], z[1][0], z[1][1]) for z in Z]; d, g = M.learn(P, n), S.learn(c(P), n); up("pair learned", d["error"]["adaptive"] - g["adaptive"]["error"]); up("pair learned", d["error"]["fixed"] - g["fixed"]["error"]); assert d["fixed"][1] == g["fixed"]["confirmations"]
    up("pair learned", np.abs(M.evaluate(d, Q) - S.evaluate(g, c(Q))[:, :2]).max())
for n in (2, 3):                                                                             # three instruments: every history in turn
    P, Q = [law(3) for _ in range(6)], [law(3) for _ in range(4)]; d = M.learn(P, n); pr = lambda Z, i, a, o: Z[:, a, 0] * np.where(o == 0, 1 - Z[:, a, 1], Z[:, a, 1]) if o < 2 else 1 - Z[:, a, 0]; flip = (1, 0, 2); P, Q = np.array(P), np.array(Q); both = np.stack([M.evaluate(d, Q)[:, 0], M.evaluate(d, Q)[:, 1]], 1)
    def run(h, u, v, q):                                                                     # h = counts so far, u and v = weights of the learning laws under both signs, q = of the test laws under +; returns (value, errors of the learned policy)
        t = sum(h)
        if t == n: i = M.states(n, 3)[1][h]; return min(u.mean(), v.mean()) / 2, q * d["decide"][i]
        X = []
        for a in range(3): z = [run(h[:3 * a + o] + (h[3 * a + o] + 1,) + h[3 * a + o + 1:], u * pr(P, 0, a, o), v * pr(P, 0, a, flip[o]), q * pr(Q, 0, a, o)) for o in range(3)]; X.append((sum(y[0] for y in z), sum(y[1] for y in z)))
        return min(x[0] for x in X), X[int(d["policy"][t][M.states(t, 3)[1][h]])][1]
    x, y = run((0,) * 9, np.ones(6), np.ones(6), np.ones(4)); up("learned", x - d["error"]["adaptive"]); up("evaluated", np.abs(y - both[:, 0]).max()); R = []
    for c in product(range(3), repeat=n):
        if list(c) != sorted(c): continue
        e = 0; f = np.zeros(4)
        for o in product(range(3), repeat=n):
            u, v, q, h = np.ones(6), np.ones(6), np.ones(4), [0] * 9
            for a, z in zip(c, o): u = u * pr(P, 0, a, z); v = v * pr(P, 0, a, flip[z]); q = q * pr(Q, 0, a, z); h[3 * a + z] += 1
            e += min(u.mean(), v.mean()) / 2; f += q * d["decide"][M.states(n, 3)[1][tuple(h)]]
        R.append((e, tuple(c.count(a) for a in range(3)), f))
    e, c, f = min(R, key=lambda z: z[0]); up("learned", e - d["error"]["fixed"]); assert abs(next(z for z in R if z[1] == d["fixed"])[0] - e) < 1e-12; up("evaluated", np.abs(next(z for z in R if z[1] == d["fixed"])[2] - both[:, 1]).max())
print("largest differences", {k: "%.1e" % x for k, x in w.items()}, "| verdicts", count); assert max(w.values()) < 1e-11; print("PASS")
