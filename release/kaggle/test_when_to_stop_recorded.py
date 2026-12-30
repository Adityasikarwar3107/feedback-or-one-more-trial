"""when_to_stop_recorded.py against the enumeration of all histories, for made-up laws and small numbers of slots; the errors against the engine of protocol_lm.   usage: python test_when_to_stop_recorded.py"""
import itertools, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import when_to_stop_recorded as W, silent as S, confirm as C
rng = random.Random(5); law = lambda silent: (rng.uniform(.3, .95) if silent else 1., rng.uniform(.55, .9), rng.uniform(.1, .6), rng.uniform(.02, .4))

def brute(use, decide, n, z, possible):
    """follow every history of the design; settled = all completions of the history lead to the same decision"""
    p = [float(x[0]) for x in S.parts([z])]
    def ends(c, t): return {float(decide[S.states(n)[1][c]])} if t == n else set().union(*(ends(c[:j] + (c[j] + 1,) + c[j + 1:], t + 1) for j in ((3, 4, 5) if np.broadcast_to(use(t), len(S.succ(t)))[S.states(t)[1][c]] else (0, 1, 2)) if possible[j]))
    def walk(c, t, w, stopped):
        if t == n: return w * float(decide[S.states(n)[1][c]]), 0.
        stopped = stopped or len(ends(c, t)) == 1; e = 0.; k = 0. if stopped else w
        for j in ((3, 4, 5) if np.broadcast_to(use(t), len(S.succ(t)))[S.states(t)[1][c]] else (0, 1, 2)):
            if p[j] > 0: a, b = walk(c[:j] + (c[j] + 1,) + c[j + 1:], t + 1, w * p[j], stopped); e += a; k += b
        return e, k
    return walk((0,) * 6, 0, 1., False)

worst = 0.
for trial in range(8):
    silent = trial % 2 == 0; Z, Y = [law(silent) for _ in range(5)], [law(silent) for _ in range(3)]; ok = np.array([x.max() > 0 for x in S.parts(Z + Y)])
    for n in (2, 4):
        d = W.designs(Z, n); full = 100 * S.evaluate(S.learn(Z, n), Y)[:, 0]; assert np.allclose(100 * W.run(*d["adaptive"], Y, ok)[0], full, atol=1e-10)
        for k in (0, 1): f = C.learn_fixed(Z, n + k); assert np.allclose(W.run(*d["fixed" if k == 0 else "fixed_plus_1"], Y, ok)[0], C.fixed_error(f, f["best"], Y), atol=1e-12)
        for x in d.values():
            e, t = W.run(*x, Y, ok); assert (t <= x[2] + 1e-12).all()
            for i, z in enumerate(Y): a, b = brute(*x, z, ok); worst = max(worst, abs(a - e[i]), abs(b - t[i]))
assert worst < 1e-10; print("PASS: errors and mean numbers of slots agree with the enumeration of all histories, largest difference %.1e" % worst)
Z = [law(True) for _ in range(20)]; d = W.designs(Z, 8); ok = np.ones(6, bool); print("made-up laws, 8 slots:", {k: ["%.2f" % v.mean() for v in (100 * W.run(*x, Z, ok)[0], W.run(*x, Z, ok)[1])] for k, x in d.items()})
