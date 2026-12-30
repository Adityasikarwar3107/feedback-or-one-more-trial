"""Check 33 (Supplementary Proposition 19.15): menus with any number of instruments.

Instrument i reports with probability q_i, whatever the sign, and is then wrong with probability e_i < 1/2.  Its edge is q_i(1-2e_i).
Let instrument 1 have the largest edge and, among those with this edge, the smallest error.
  (a) If no instrument has a smaller error, instrument 1 alone is optimal.
  (b) Otherwise, if q_1 < 1, a design that adapts only its last trial is better than every fixed schedule, at every n >= 2.
  (c) At n = 2 feedback lowers the error by less than 1/32, whatever the menu.
Errors come from plain backward induction on the two unnormalised likelihoods in rational arithmetic, over all multisets for fixed schedules.
Nothing from the proof is used except in the part that tests the identities of its last step.
sizes: gains on a grid of menus without a useless instrument (availability 0.1-0.9, error 0.05-0.45), by number of instruments (float64; protocol_lm/menus.py)
usage: python -B check33_menus.py random [DRAWS [SEED]] | two [DRAWS [SEED]] | sizes K N | largest K N [SECONDS [SEED]] | all     (all writes check33_menus.json)
"""
import json, os, random, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement

def trial(i, x, f):
    """expected value of f after one trial of instrument i, x = mass of plus relative to minus; f is homogeneous of degree one, given at (x, 1)"""
    q, e = i; k = (1 - e) / e; return (0 if q == 1 else (1 - q) * f(x)) + q * (e * f(x * k) + (1 - e) * f(x / k))

def solve(menu, n):
    """errors at equal priors: best adaptive design, best fixed schedule, best design that adapts only its last trial"""
    end = lambda x: min(x, F(1))
    @lru_cache(None)
    def value(t, x): return end(x) if t == 0 else min(trial(i, x, lambda y: value(t - 1, y)) for i in menu)
    def run(s, last):
        @lru_cache(None)
        def go(k, x): return last(x) if k == len(s) else trial(s[k], x, lambda y: go(k + 1, y))
        return go(0, F(1)) / 2
    return value(n, F(1)) / 2, min(run(s, end) for s in combinations_with_replacement(menu, n)), min(run(s, lambda x: value(1, x)) for s in combinations_with_replacement(menu, n - 1))

def leader(menu): return max(menu, key=lambda i: (i[0] * (1 - 2 * i[1]), -i[1]))

def draw(rnd, k):
    """random menus, a part of them with ties between edges or errors and with instruments that always report"""
    d = rnd.choice([10, 20, 40]); m = [(F(rnd.randint(1, d), d), F(rnd.randint(1, d // 2 - 1), d)) for _ in range(k)]
    if rnd.random() < .2: m[1] = (m[0][0], m[1][1])
    if rnd.random() < .2: m[1] = (m[1][0], m[0][1])
    if rnd.random() < .2:                                                                   # same edge, different error
        e = m[1][1]; q = m[0][0] * (1 - 2 * m[0][1]) / (1 - 2 * e); m[1] = (q, e) if q <= 1 else m[1]
    return tuple(dict.fromkeys(m))

def part_random(arg):
    seed, draws = arg; rnd = random.Random(seed); c = Counter()
    while c["draws"] < draws:
        k = rnd.choice([2, 3, 3, 4]); menu = draw(rnd, k); n = rnd.randint(2, 5 if k < 4 else 4); a, f, l = solve(menu, n); q1, e1 = leader(menu); assert a <= l <= f
        if all(e >= e1 for _, e in menu): kind = "one instrument dominates"; assert a == f == solve(((q1, e1),), n)[1]
        elif q1 < 1: kind = "largest edge can be silent"; assert l < f
        else: kind = "largest edge always reports"; c[kind + ", feedback helps"] += a < f
        c["draws"] += 1; c[kind] += 1; c["%d instruments" % len(menu)] += 1
        if n == 2: c["two trials"] += 1; assert f - a < F(1, 32)
    return dict(c)

def pair(a, b):
    """error of the fixed schedule with one trial of each"""
    (s, r), (q, e) = sorted((a, b), key=lambda i: -i[1]); return ((1 - s) * (1 - q * (1 - 2 * e)) + s * 2 * r) / 2 - s * q * (r - e)

def part_two(arg):
    """n = 2: closed forms of the proof, and the bound"""
    seed, draws = arg; rnd = random.Random(seed); c = Counter(); top = F(0)
    for _ in range(draws):
        menu = draw(rnd, rnd.randint(2, 6)); edge = lambda i: i[0] * (1 - 2 * i[1]); one = leader(menu); after = lambda a: max(menu, key=lambda j: j[0] * max(a[1] - j[1], 0))
        E = edge(one); und = [a for a in menu if not any(edge(j) >= edge(a) and j[1] <= a[1] and j != a for j in menu)]
        err = lambda a: (1 - (1 - a[0]) * E - edge(a)) / 2 - a[0] * after(a)[0] * max(a[1] - after(a)[1], 0); a = min(und, key=err); A = err(a); f = min(pair(x, y) for x, y in combinations_with_replacement(menu, 2))
        if c["draws"] < 400: x = solve(menu, 2); assert (A, f) == x[:2]                    # against backward induction
        j = after(a); (s, r), (q, e) = a, j; gain = f - A; top = max(top, gain); assert 0 <= gain < F(1, 32); c["draws"] += 1; c["first trial not the largest edge"] += a != one
        if e < r:
            assert q < s and pair(a, one) - A <= s * q * (r - e) and 2 * (pair(one, j) - A) == (1 - s) * (edge(a) - edge(j)) - (s - q) * (E - edge(a)) and gain <= min(s * q * (r - e), (1 - s) * (edge(a) - edge(j)) / 2); c["identities"] += 1
        else: assert gain == 0
    return dict(c, largest_gain_pp=float(100 * top))

def largest(k, n, seconds, seed):
    """numerical search for the largest gain in percentage points (a lower estimate of the maximum)"""
    import numpy as np
    from scipy.optimize import differential_evolution, minimize
    counts = list(combinations_with_replacement(range(k), n))
    def gain(z):
        q = np.clip(z[:k], 1e-6, 1); e = np.clip(z[k:], 1e-6, .5 - 1e-9); mu = np.log((1 - e) / e); memo = {}
        def value(t, c):                                                                     # c = net reports of each instrument
            x = float(np.exp(sum(a * b for a, b in zip(c, mu))))
            if t == 0: return min(x, 1.)
            if (t, c) in memo: return memo[t, c]
            best = min((1 - q[i]) * value(t - 1, c) + q[i] * (e[i] * value(t - 1, c[:i] + (c[i] + 1,) + c[i + 1:]) + (1 - e[i]) * value(t - 1, c[:i] + (c[i] - 1,) + c[i + 1:])) for i in range(k)); memo[t, c] = best; return best
        def fixed(s):
            d = {(0,) * k: 1.}
            for i in s:
                g = {}
                for c, w in d.items():                                                       # w = mass under minus
                    for step, pr in ((0, 1 - q[i]), (1, q[i] * e[i]), (-1, q[i] * (1 - e[i]))): u = c[:i] + (c[i] + step,) + c[i + 1:]; g[u] = g.get(u, 0) + w * pr
                d = g
            return sum(w * min(1., float(np.exp(sum(a * b for a, b in zip(c, mu))))) for c, w in d.items())
        return (min(fixed(s) for s in counts) - value(n, (0,) * k)) / 2
    rng = np.random.default_rng(seed); best = (0, None); t = time.time(); f = lambda z: -gain(z)
    while time.time() - t < seconds:
        z = np.r_[rng.uniform(0, 1, k), rng.uniform(0, .5, k)]
        for _ in range(3): z = minimize(f, z, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-9, fatol=1e-13)).x
        if gain(z) > best[0]: best = (gain(z), z)
    return dict(instruments=k, trials=n, gain_pp=100 * float(best[0]), q=np.clip(best[1][:k], 0, 1).round(4).tolist(), e=np.clip(best[1][k:], 0, .5).round(4).tolist())

def sizes(k, n, cap=1500):
    """all menus of k instruments of the grid in which none dominates another one, or a random sample of them: quantiles of the gain in percentage points and share kept by the last trial"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "protocol_lm")); import numpy as np; from menus import errors
    I = [(F(a, 10), F(b, 20)) for a in range(1, 10) for b in range(1, 10)]; ok = lambda x, y: (x[0] * (1 - 2 * x[1]) - y[0] * (1 - 2 * y[1])) * (x[1] - y[1]) > 0; I.sort(key=lambda i: i[1]); C = [()]
    for _ in range(k): C = [c + (i,) for c in C for i in I if not c or i[1] > c[-1][1] and ok(i, c[-1])]                      # both the edge and the error increase along the menu
    count = len(C); C = C if count <= cap else random.Random(7).sample(C, cap); g = []
    for c in C: x = errors([tuple(map(float, i)) for i in c], n); g.append((100 * (x["fixed"] - x["adaptive"]), 100 * (x["fixed"] - x["last"]), 100 * x["fixed"]))
    g = np.array(g); assert g[:, 1].min() > 0; return dict(instruments=k, trials=n, menus=count, evaluated=len(C), median=float(np.median(g[:, 0])), ninetieth=float(np.quantile(g[:, 0], .9)), largest=float(g[:, 0].max()), at_least_one_point=float((g[:, 0] >= 1).mean()), relative_median=float(np.median(g[:, 0] / g[:, 2])), kept_by_last_trial=float(g[:, 1].sum() / g[:, 0].sum()))

def total(R):
    c = Counter()
    for r in R: c.update({k: v for k, v in r.items() if k != "largest_gain_pp"})
    out = dict(c)
    if "largest_gain_pp" in R[0]: out["largest_gain_pp"] = max(r["largest_gain_pp"] for r in R)
    return out

if __name__ == "__main__":
    a = sys.argv[1:]; what = a[0] if a else "all"
    if what == "random": print(part_random((int(a[2]) if len(a) > 2 else 1, int(a[1]) if len(a) > 1 else 300))); print("PASS")
    elif what == "two": print(part_two((int(a[2]) if len(a) > 2 else 1, int(a[1]) if len(a) > 1 else 3000))); print("PASS")
    elif what == "sizes": print(sizes(int(a[1]), int(a[2])))
    elif what == "largest": print(largest(int(a[1]), int(a[2]), float(a[3]) if len(a) > 3 else 30, int(a[4]) if len(a) > 4 else 1))
    else:
        with ProcessPoolExecutor(6) as pool: x = pool.map(part_random, [(s, 500) for s in range(1, 7)]); y = pool.map(part_two, [(s, 5000) for s in range(1, 7)]); z = pool.map(sizes, (2, 3, 4, 2, 3, 4, 2, 3), (2, 2, 2, 4, 4, 4, 8, 8)); out = dict(random=total(list(x)), two=total(list(y)), sizes=list(z))
        json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check33_menus.json"), "w"), indent=1); print(json.dumps(out, indent=1)); print("PASS")
