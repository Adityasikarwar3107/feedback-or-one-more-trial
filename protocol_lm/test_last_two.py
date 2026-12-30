"""Tests of last_two.py: against brute force over all outcome sequences, against population.py and against the look-up in tools/feedback_rule.py."""
import itertools, os, random, sys
import numpy as np
import lm_core as L, population as P, last_two as T
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")); from feedback_rule import critical
rng = random.Random(5); worst = 0
def rows(k): return [dict(judge="j", a="a", b="b", p1=rng.uniform(.45, .8), q=rng.uniform(.05, .5), e=rng.uniform(.02, .4)) for _ in range(k)]
def law(z, m): p, q, e = L.majority(z["p1"], m), z["q"], z["e"]; return [p, 1 - p, q * (1 - e), q * e, 1 - q]
def brute(R, m, n):
    """best design with a fixed batch of n-2 slots and two adaptive slots, by enumeration of ordered outcome sequences"""
    C = [law(z, m) for z in R]; F = [[c[1], c[0], c[3], c[2], c[4]] for c in C]; best = 9
    def err(h): return min(sum(np.prod([c[o] for o in h]) for c in X) / len(X) for X in (C, F)) / 2
    def go(h, left): return err(h) if left == 0 else min(sum(go(h + (o,), left - 1) for o in s) for s in ((0, 1), (2, 3, 4)))
    for a in range(n - 1): best = min(best, sum(go(h, 2) for h in itertools.product(*([(0, 1)] * a + [(2, 3, 4)] * (n - 2 - a)))))
    return best
for n, m in ((3, 1), (4, 3), (5, 1)):
    R = rows(3); d = T.learn_last(R, m, n); worst = max(worst, abs(d["error"] - brute(R, m, n)), abs(np.mean((T.evaluate_last(d, R))) - d["error"]))
for n in (4, 8, 16):
    R = rows(12); d, full = T.learn_last(R, 3, n), P.learn(R, 3, n); assert full["adaptive_error"] <= d["error"] + 1e-15 and d["error"] <= full["fixed_errors"].min() + 1e-15
    worst = max(worst, abs(T.learn_last(R, 3, n, last=n)["error"] - full["adaptive_error"]), abs(np.mean(T.evaluate_last(T.learn_last(R, 3, n, last=n), R)) - full["adaptive_error"]))
for _ in range(2000):
    p = rng.uniform(.51, .98); e = rng.uniform(1e-4, 1 - 1e-4) * (1 - p); worst = max(worst, abs(T.critical(p, e) - critical(p, e)))
assert worst < 1e-12, worst; print("last-two designs agree with brute force and with the other programs; largest difference %.1e" % worst)
