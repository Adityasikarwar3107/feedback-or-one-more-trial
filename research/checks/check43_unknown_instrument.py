"""Supplementary Proposition 20.1: how many trials can feedback save if the laws of the instruments are unknown?

count    exact arithmetic: if one of two instruments reports always and the other never, a fixed schedule needs exactly 2n - 2 trials to match the best adaptive design with n; the facts on the majority error used in the proof
design   exact arithmetic: the same adaptive optimum by backward induction over all outcomes, silence included
bound    exact arithmetic, random sets of up to three laws with two or three instruments: a schedule with n trials of the first instrument and n - 1 of every other one is at least as good as every adaptive design that starts with this instrument
random   double precision: the instrument without information answers at random instead of being silent; additional trials for n = 2 to 20
usage: python check43_unknown_instrument.py count | design | bound [SECONDS SEED] | random | all [OUT.json]"""
import itertools, json, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from math import comb
import numpy as np

@lru_cache(None)
def E(p, k):
    """error of the majority of k reports of accuracy p, a fair coin at ties"""
    return sum(comb(k, i) * p ** i * (1 - p) ** (k - i) * (1 if 2 * i < k else F(1, 2) if 2 * i == k else 0) for i in range(k + 1))

def count(last=30):
    for p in (F(51, 100), F(11, 20), F(3, 5), F(2, 3), F(4, 5), F(9, 10), F(19, 20)):
        r = 1 - p; drop = [(p - r) / 2] + [(p - r) * comb(2 * j - 1, j) * (p * r) ** j for j in range(1, last + 1)]; assert E(p, 0) == F(1, 2) and all(a > b > 0 for a, b in zip(drop, drop[1:]))
        assert E(p, 0) - E(p, 1) == drop[0] and all(E(p, 2 * j) == E(p, 2 * j - 1) and E(p, 2 * j - 1) - E(p, 2 * j + 1) == drop[j] for j in range(1, last + 1))
        for n in range(2, last + 1): best = E(p, n) + E(p, n - 1); assert min(t for t in range(2 * n) if min(E(p, k) + E(p, t - k) for k in range(t + 1)) <= best) == 2 * n - 2, (p, n)
    print("count: 7 accuracies, n = 2 to %d: always n - 2 additional trials" % last)

def weights(laws, state):
    """joint weights of the outcome counts under both signs.  law = (weight, ((report, accuracy), ...)); state = ((right for plus, wrong for plus, silent), ...)"""
    up = dn = F(0)
    for w, L in laws:
        x = y = w / 2
        for (s, p), (a, b, c) in zip(L, state): x *= (s * p) ** a * (s * (1 - p)) ** b * (1 - s) ** c; y *= (s * p) ** b * (s * (1 - p)) ** a * (1 - s) ** c
        up += x; dn += y
    return up, dn
def adaptive(laws, n, first=None):
    """least mean error of the designs with n trials (whose first trial is given)"""
    J = len(laws[0][1])
    @lru_cache(None)
    def V(state, left):
        if not left: return min(weights(laws, state))
        return min(use(state, left, i) for i in range(J))
    def use(state, left, i): return sum(V(state[:i] + (tuple(x + (k == j) for k, x in enumerate(state[i])),) + state[i + 1:], left - 1) for j in range(3))
    zero = ((0, 0, 0),) * J; return V(zero, n) if first is None else use(zero, n, first)
def fixed(laws, trials):
    out = lambda k: [(a, b, k - a - b) for a in range(k + 1) for b in range(k + 1 - a)]; many = lambda o: comb(sum(o), o[0]) * comb(o[1] + o[2], o[1]); total = F(0)
    for z in itertools.product(*map(out, trials)):
        c = 1
        for o in z: c *= many(o)
        total += c * min(weights(laws, z))
    return total

def design():
    for p in (F(3, 5), F(4, 5), F(19, 20)):
        laws = [(F(1, 2), ((F(1), p), (F(0), p))), (F(1, 2), ((F(0), p), (F(1), p)))]
        for n in range(1, 7): assert adaptive(laws, n) == (E(p, n) + E(p, n - 1)) / 2
        for k, l in itertools.product(range(5), repeat=2): assert fixed(laws, (k, l)) == (E(p, k) + E(p, l)) / 2
    print("design: backward induction agrees for 3 accuracies up to six trials")

def bound(seconds=20., seed=43):
    g = random.Random(seed); t = time.time(); N = 0; equal = 0; largest = 0
    while time.time() - t < seconds:
        J = g.choice((2, 2, 3)); n = g.randint(2, 4 if J == 2 else 2); q = [F(g.randint(1, 9)) for _ in range(g.randint(1, 3))]
        laws = [(w / sum(q), tuple((F(g.choice((0, 10, g.randint(0, 10))), 10), F(g.randint(1, 19), 20)) for _ in range(J))) for w in q]
        for i in range(J): a, b = adaptive(laws, n, i), fixed(laws, [n if j == i else n - 1 for j in range(J)]); assert b <= a, (laws, n, i); equal += a == b; N += 1
    print("bound: %d random problems, never violated, equality in %d" % (N, equal)); return N

def common(n, laws):
    """adaptive optimum for instruments that always report; law = (weight, accuracy of the first, accuracy of the second)"""
    g = np.arange(n + 1); I, J, K, L = np.meshgrid(g, g, g, g, indexing="ij"); T = I + J + K + L; f = lambda i, j, k, l: sum(w / 2 * a ** i * (1 - a) ** j * b ** k * (1 - b) ** l for w, a, b in laws); V = np.minimum(f(I, J, K, L), f(J, I, L, K))
    for t in range(n - 1, -1, -1): A, B = np.full_like(V, np.inf), np.full_like(V, np.inf); A[:-1, :-1] = V[1:, :-1] + V[:-1, 1:]; B[:, :, :-1, :-1] = V[:, :, 1:, :-1] + V[:, :, :-1, 1:]; V = np.where(T == t, np.minimum(A, B), V)
    return float(V[0, 0, 0, 0])
def schedule(k, l, laws):
    i, j = np.arange(k + 1.), np.arange(l + 1.); c = np.outer([comb(k, x) for x in range(k + 1)], [comb(l, x) for x in range(l + 1)]).astype(float); h = lambda a, x, m: a ** x * (1 - a) ** (m - x)
    up, dn = (sum(w / 2 * np.outer(h(u(a), i, k), h(u(b), j, l)) for w, a, b in laws) for u in (lambda z: z, lambda z: 1 - z)); return float((c * np.minimum(up, dn)).sum())
def more(arg):
    n, laws = arg; a = common(n, laws); return next(m for m in range(n) if min(schedule(k, n + m - k, laws) for k in range(n + m + 1)) <= a * (1 + 1e-10))
def at_random(last=20):
    a, b = F(7, 10), F(1, 2); z = [(F(1, 2), ((F(1), a), (F(1), b))), (F(1, 2), ((F(1), b), (F(1), a)))]; w = [(.5, .7, .5), (.5, .5, .7)]
    for n in range(1, 6): assert abs(common(n, w) - float(adaptive(z, n))) < 1e-14
    for k, l in ((2, 3), (4, 1), (0, 3)): assert abs(schedule(k, l, w) - float(fixed(z, (k, l)))) < 1e-14
    P = (.6, .7, .8, .9); job = [(n, [(.5, p, .5), (.5, .5, p)]) for p in P for n in range(2, last + 1)]
    with ProcessPoolExecutor() as pool: R = list(pool.map(more, job))
    out = {str(p): R[i * (last - 1):(i + 1) * (last - 1)] for i, p in enumerate(P)}
    for p, x in out.items(): print("random answers, accuracy %s: additional trials for n = 2 to %d:" % (p, last), *x)
    return out

if __name__ == "__main__":
    t = time.time(); part = sys.argv[1] if len(sys.argv) > 1 else "all"; more_args = sys.argv[2:]; out = {}
    if part in ("count", "all"): count()
    if part in ("design", "all"): design()
    if part in ("bound", "all"): out["random_problems"] = bound(*(f(x) for f, x in zip((float, int), more_args if part == "bound" else ())))
    if part in ("random", "all"): out["additional_trials_if_the_useless_instrument_answers_at_random"] = at_random()
    if part == "all" and more_args: json.dump(out, open(more_args[0], "w"), indent=1)
    print("PASS  %.0f s" % (time.time() - t))
