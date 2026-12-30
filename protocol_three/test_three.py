"""Tests of three.py: brute force over all rules and all histories, closed forms, reading of the rows.   usage: python -B test_three.py"""
import itertools, sys
import numpy as np
import three as T
rng = np.random.default_rng(5)
def law(kinds=2):
    out = []
    for _ in range(3 * kinds): s, e = rng.uniform(.2, 1), rng.uniform(.02, .6); out.append((s * (1 - e), s * e))
    return out

def brute(P, n):
    """best adaptive error by recursion over histories; P: outcomes x 6 with the average over laws taken outside"""
    def best(M, m):                                                              # M: laws x 6, masses of the laws and orders after a history
        if m == 0: return max(M[:, b].sum() for b in T.BEST)
        return max(sum(best(M * P[:, 3 * a + j], m - 1) for j in range(3)) for a in range(P.shape[1] // 3))
    return 1 - best(np.full((len(P), 6), 1 / (6 * len(P))), n)
def batch(P, M, acts):
    """value of a batch of trials from the masses M"""
    H = [M]
    for a in acts: H = [h * P[:, 3 * a + j] for h in H for j in range(3)]
    return sum(max(h[:, b].sum() for b in T.BEST) for h in H)
def play(use, final, P, n):
    """error of a rule for one law by going through all histories; use(counts, t) -> action, final(counts) -> label"""
    err = 0.
    def go(M, c, t):
        nonlocal err
        if t == n: err += M.sum() - M[T.BEST[final(c)]].sum(); return
        a = use(c, t)
        for j in range(3): d = list(c); d[3 * a + j] += 1; go(M * P[3 * a + j], tuple(d), t + 1)
    go(np.full(6, 1 / 6), (0,) * len(P), 0); return err
index = lambda c: int(T.rank(np.array([c], dtype=np.int8))[0])

for kinds in (1, 2):
    for laws in (1, 3):
        A = [T.table(law(kinds)) for _ in range(laws)]; P = np.stack(A); K = 9 * kinds; acts = range(3 * kinds); start = np.full((laws, 6), 1 / (6 * laws))
        assert np.allclose(P.reshape(laws, 3 * kinds, 3, 6).sum(2), 1)
        for n in (1, 2, 3): assert abs(T.adaptive(n, A)[0] - brute(P, n)) < 1e-13
        S = T.states(3, K).astype(float); assert np.allclose(T.masses(3, A), np.stack([np.exp(S @ T.logs(np.concatenate(A, 1))).reshape(len(S), laws, 6)[:, :, b].sum((1, 2)) for b in T.BEST], 1) / (6 * laws), rtol=1e-11)
        F = T.Fixed(A)
        for n in (2, 3, 4) if kinds == 1 else (2, 3):
            every = 1 - max(batch(P, start, z) for z in itertools.combinations_with_replacement(acts, n)); x, z = T.fixed(n, F, kinds); assert abs(x - every) < 1e-13 and abs(F.errors(z, F.scores(z).argmax(0)).mean() - x) < 1e-13
            for m, names, G in T.batches(T.masses(n, A).max(1), n, 0, K): pass
            assert abs(1 - G.max() - x) < 1e-13 and T.fixed(n, F, kinds, x)[0] <= x + 1e-15
        def second(first, r):
            H = [start]
            for a in first: H = [h * P[:, 3 * a + j] for h in H for j in range(3)]
            return sum(max(batch(P, h, z) for z in itertools.combinations_with_replacement(acts, r)) for h in H)
        for n, k in ((3, 1), (3, 2)): x, d = T.look(n, k, A); assert abs(x - 1 + max(second(z, n - k) for z in itertools.combinations_with_replacement(acts, k))) < 1e-13 and abs(T.play(d, A).mean() - x) < 1e-13
        # the learned rule, applied to other laws, against all histories
        x, d = T.adaptive(4, A); B = [T.table(law(kinds)) for _ in range(2)]; assert abs(T.play(d, A).mean() - x) < 1e-13
        assert np.allclose(T.play(d, B), [play(lambda c, t: int(d["use"][t][index(c)]), lambda c: int(d["final"][index(c)]), Q, 4) for Q in B], atol=1e-13)
        x, d = T.look(4, 2, A)
        for Q, e in zip(B, T.play(d, B)):
            memo = {}
            def use(c, t):                                                       # the second batch belongs to the state after two trials
                if t < 2: return d["first"][t]
                if t == 2: memo["z"] = d["second"][index(c)]
                return memo["z"][t - 2]
            assert abs(play(use, lambda c: int(d["final"][index(c)]), Q, 4) - e) < 1e-13
# reports that are never wrong: a silent trial changes nothing, and the first report leaves two candidates
for q in (.2, .55):
    U = [T.table([(q, 0.)] * 3)]
    for n in (1, 3, 6): assert abs(T.adaptive(n, U)[0] - (2 / 3 * (1 - q) ** n + n * q * (1 - q) ** (n - 1) / 3)) < 1e-13
    for m in (1, 2, 5): x = (1 - q) ** m; assert abs(T.Fixed(U).error(((m,),) * 3) - (2 / 3 * x ** 3 + x * x * (1 - x) + x * (1 - x) ** 2 / 2)) < 1e-13
# numbers of additional trials, and the learned designs of one setting
L = [(.5, .3), (.7, .2), (.5, .3), (.2, .03), (.3, .01), (.2, .03)]; t = [T.table(L)]; a = T.adaptive(4, t)[0]; f, k = T.needed(a, 4, t, 2, 6); F = T.Fixed(t); assert k > 0 and T.fixed(4 + k, F, 2)[0] <= a < T.fixed(3 + k, F, 2)[0] and f == T.fixed(4, F, 2)[0]
G = [9., 8., 7., 6., 5., 4.5, 3.5, 2., 1., .5]
for goal, look, w in ((3., 4., [3 + 1 / 3, 2.5]), (7.5, .1, [-1.5, 6]), (9.5, 6.1, [-3, -.1])): assert np.allclose(T.worth(np.array([[goal], [look]] + [[x] for x in G]))[:, 0], w), (goal, T.worth(np.array([[goal], [look]] + [[x] for x in G])))
# triples: one pair without a clear winner and one cycle are left out
row = lambda a, b, g="g", **k: dict(group=g, task="t", a=a, b=b, w=.5, l=.2, q=.4, e=.1, **k); R = [row(*x) for x in ("ab", "ac", "bc", "ad", "db", "ea", "be", "ce")]; X = T.triples(R)["g", "t"]; assert [w for w, _ in X] == [("a", "b", "c"), ("a", "d", "b"), ("b", "c", "e")], X
assert X[0][1] == (R[0], R[1], R[2]) and T.triples(R, True)["g", "t"][0][0] == ("g/a", "g/b", "g/c")
z, ok = T.law_of(X[0][1], 1); assert ok and np.allclose(z, [(.5, .2)] * 3 + [(.36, .04)] * 3); z, ok = T.law_of([dict(R[0], w=.2, l=.5)] + list(X[0][1][1:]), 3); assert not ok
C = T.cases({("g", "t"): X * 80}); assert len(C) == 150 and {c["m"] for c in C} == set(T.M_LIST)
w = T.weights([("a", "b", "c"), ("a", "b", "d")], draws=500); assert np.allclose(w.sum(1), 1) and w[0].tolist() == [.5, .5]
# the decisions: every prediction at its limit, on both sides
def outcome(more, nine, ten, kept): return dict(known={"cases": sum(more.values()), "8": dict(more=more)}, learned=dict(against_one_more=dict(ci=nine), against_two_more=dict(ci=ten), kept_by_one_look=dict(ci=kept)))
assert T.decisions(dict(a=outcome({0: 1, 1: 4, 2: 90, 5: 5}, [.01, 1], [.01, 1], [.51, .9]), b=outcome({1: 6, 2: 94}, [0., 1], [-.1, 1], [.5, .9]))) == dict(a=dict.fromkeys(("U1", "U2", "U3", "U4"), True), b=dict.fromkeys(("U1", "U2", "U3", "U4"), False))
print("PASS")
