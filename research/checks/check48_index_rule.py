"""Check 48 (Supplementary Proposition 19.15(iv); in the short Supplement 2.15(iv)): menus of any size whose leading instrument always reports.

Instrument i reports with probability q_i, whatever the sign, and is then wrong with probability e_i < 1/2.  Instrument 1 has the largest edge q_i(1-2e_i), always reports and errs with probability r.
Let a have the smallest error (among equals the largest q).  Index of an instrument with e_i < r:  k_i = q_i (r - e_i) / (1 - q_i).
  If a has the largest index, the instruments 1 and a suffice, for fixed schedules and for adaptive designs, and Theorem 2 decides.
  Otherwise a design that adapts only its last two trials is better than every fixed schedule at every even n >= 2, and at every odd n >= 3 unless n trials of instrument 1 are optimal;
  the latter requires q_a < q_c and n <= (h+1)/(h-1) for the instruments 1 and a.
identities  exact arithmetic: the identity of the proof, the garbling of a random choice between 1 and a, the errors of the two plans for two trials
exact       exact arithmetic, backward induction over all designs and all multisets for fixed schedules (nothing from the proof is used): menus of 3 to 5 instruments at 2 to 5 trials,
            a third of them near the border of the index condition, a part exactly on it, some with instruments that are dominated or have equal errors
long        float64, another program (arrays over the net reports of three or four instruments): horizons up to TOP
sizes       how often the cases occur on a grid of menus of a vote and two confirmations, and how large the gains are
usage: python -B check48_index_rule.py identities|exact|long|sizes|all   (all writes check48_index_rule.json)
"""
import json, math, os, random, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement, product
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from check33_menus import trial, leader
import check29_critical_availability as closed

edge = lambda i: i[0] * (1 - 2 * i[1])
best = lambda C: min(C, key=lambda i: (i[1], -i[0]))                                        # smallest error, then largest availability
index = lambda i, r: i[0] * (r - i[1]) / (1 - i[0])

def solve(menu, n, last=2):
    """errors at equal priors: best adaptive design, best fixed schedule, best design that adapts only its last trials; the best fixed schedules"""
    end = lambda x: min(x, F(1)); last = min(last, n)
    @lru_cache(None)
    def value(t, x): return end(x) if t == 0 else min(trial(i, x, lambda y: value(t - 1, y)) for i in menu)
    def run(s, f):
        @lru_cache(None)
        def go(k, x): return f(x) if k == len(s) else trial(s[k], x, lambda y: go(k + 1, y))
        return go(0, F(1)) / 2
    fixed = {s: run(s, end) for s in combinations_with_replacement(menu, n)}; f = min(fixed.values())
    return value(n, F(1)) / 2, f, min(run(s, lambda x: value(last, x)) for s in combinations_with_replacement(menu, n - last)), [s for s, x in fixed.items() if x == f]

def draw(rnd, k):
    """a vote that always reports and k-1 other instruments with smaller edges"""
    while True:
        d = rnd.choice([20, 40, 60]); r = F(rnd.randint(2, d // 2 - 1), d); menu = [(F(1), r)]; kind = rnd.choice(["any", "near", "near", "on"])
        while len(menu) < k:
            e = r * F(rnd.randint(1, 39), 40) if rnd.random() < .9 else F(rnd.randint(1, d // 2 - 1), d); top = min(F(1), (1 - 2 * r) / (1 - 2 * e)); q = top * F(rnd.randint(1, 59), 60); C = [i for i in menu[1:] if i[1] < r]
            if kind != "any" and C and e < r:
                a = best(C)
                if e > a[1]: x = index(a, r) * (1 if kind == "on" else rnd.choice([F(49, 50), F(51, 50)])); q = x / (x + r - e)
                if q >= top: break
            if rnd.random() < .05 and C: e = C[0][1]; q = min(q, (1 - 2 * r) / (1 - 2 * e) * F(59, 60))
            menu.append((q, e))
        if len(menu) == k and leader(menu) == menu[0]: return tuple(dict.fromkeys(menu))

def part_identities(draws=20000, seed=1):
    rnd = random.Random(seed); c = Counter()
    for _ in range(draws):
        r = F(rnd.randint(2, 499), 1000); ea, ei = sorted(r * F(x, 1000) for x in rnd.sample(range(1, 1000), 2)); qa, qi = F(rnd.randint(1, 999), 1000), F(rnd.randint(1, 999), 1000); ka, ki = index((qa, ea), r), index((qi, ei), r)
        d = qi * (1 - qa) * (r - ei) - qa * (1 - qi) * (r - ea); assert d == (1 - qa) * (1 - qi) * (ki - ka)
        plain = (1 - qa) * r + qa * ea; other = (1 - qi) * r + qi * ((1 - qa) * ei + qa * ea); assert plain - other == d; c["draws"] += 1
        # the same two errors by backward induction from a likelihood ratio of one
        end = lambda x: min(x, F(1)); one, A, I = (F(1), r), (qa, ea), (qi, ei)
        if c["draws"] <= 2000:
            assert trial(one, F(1), lambda x: trial(A, x, end)) / 2 == plain
            assert ((1 - qi) * trial(one, F(1), end) + qi * (ei * trial(A, (1 - ei) / ei, end) + (1 - ei) * trial(A, ei / (1 - ei), end))) / 2 == other; c["by backward induction"] += 1
        if ki <= ka:                                                                          # instrument i from a random choice between 1 (probability w) and a
            w = 1 - qi * (r - ei) / (qa * (r - ea)); keep = qi * (ei - ea) / (w * (r - ea)); assert 0 < w <= 1 and 0 < keep <= 1
            assert (1 - w) * qa + w * keep == qi and (1 - w) * qa * ea + w * keep * r == qi * ei; c["garblings"] += 1
        # one trial left: i beats both 1 and a at the lead at which these two are equally useful, exactly if its index is larger (for edges below that of 1)
        if edge(A) < edge(one) and edge(I) < edge(one):
            x = (1 - r - qa * (1 - ea)) / (r - qa * ea); use = lambda z: max(z[0] * (1 - z[1] - z[1] * x), 0); assert 1 < x < (1 - r) / r and use(one) == use(A) > 0 and (use(I) > use(A)) == (ki > ka); c["break-even leads"] += 1
    return dict(c)

def part_exact(arg):
    seed, draws = arg; rnd = random.Random(seed); c = Counter()
    for _ in range(draws):
        k = rnd.choice([3, 3, 3, 4, 4, 5]); menu = draw(rnd, k); n = rnd.choice({3: [2, 3, 4, 4, 5], 4: [2, 3, 4], 5: [2, 3]}.get(len(menu), [2, 3, 4])); r = menu[0][1]; C = [i for i in menu[1:] if i[1] < r]; a, f, l, S = solve(menu, n); c["menus"] += 1; c["%d instruments" % len(menu)] += 1
        assert a <= l <= f
        if not C: assert a == f; c["no smaller error"] += 1; continue
        A = best(C); K = max(index(i, r) for i in C); qc = closed.critical(float(1 - r), float(A[1]), math)[0]; assert abs(float(A[0]) - qc) > 1e-9; h = math.log((1 - A[1]) / A[1]) / math.log((1 - r) / r)
        if K == index(A, r):
            x = solve((menu[0], A), n); assert (a, f, l) == x[:3]; c["two instruments suffice"] += 1; c["on the border"] += sum(index(i, r) == K for i in C) > 1
            if A[0] >= qc: assert a == f; c["   feedback never helps"] += 1
            elif n % 2 == 0 and n >= 4: assert l < f; c["   feedback helps, even n"] += 1
        elif n % 2 == 0: assert l < f; c["more than two matter, even n"] += 1; c["   change of the last trial alone does not help"] += solve(menu, n, 1)[2] == f
        else:
            one = (menu[0],) * n; c["more than two matter, odd n"] += 1
            if one not in S: assert l < f
            elif a == f: assert A[0] < qc and n <= (h + 1) / (h - 1) + 1e-9; c["   n trials of instrument 1 are optimal"] += 1
    return dict(c)

def law(n, q, e):
    d = np.array([1.]); step = np.array([q * (1 - e), 1 - q, q * e])                         # net number of reports for plus under minus
    for _ in range(n): d = np.convolve(d, step)
    return d

def errors(menu, N):
    """float64: errors of the best adaptive design and of the best fixed schedule for n = 1..N, and that schedule; arrays over the net reports of every instrument"""
    J = len(menu); mu = [math.log((1 - e) / e) for _, e in menu]; I = np.arange(-N, N + 1); g = 0
    for j in range(J): g = g + (I * mu[j]).reshape([-1 if i == j else 1 for i in range(J)])
    G = np.minimum(1, np.exp(np.minimum(g, 0))); V = G; ad, fx, arg = [], [], []; T = [[law(k, q, e) for k in range(N + 1)] for q, e in menu]
    for m in range(1, N + 1):                                                               # np.roll spoils only the rim, which never reaches the middle in N steps
        V = np.min([(1 - q) * V + q * (e * np.roll(V, -1, j) + (1 - e) * np.roll(V, 1, j)) for j, (q, e) in enumerate(menu)], axis=0); ad.append(V[(N,) * J] / 2); b = (9., None)
        for ks in product(range(m + 1), repeat=J - 1):
            if sum(ks) <= m:
                K = (m - sum(ks),) + ks; x = G[tuple(slice(N - k, N + k + 1) for k in K)]
                for j in range(J - 1, -1, -1): x = x @ T[j][K[j]]
                b = min(b, (float(x) / 2, K))
        fx.append(b[0]); arg.append(b[1])
    return np.array(ad), np.array(fx), arg

def part_long(arg):
    seed, draws, J, top = arg; rnd = random.Random(seed); c = Counter(); low = 1.
    for _ in range(draws):
        menu = draw(rnd, J); r = menu[0][1]; C = [i for i in menu[1:] if i[1] < r]
        if not C or len(menu) < J: continue
        A = best(C); two = max(index(i, r) for i in C) == index(A, r); qc = closed.critical(float(1 - r), float(A[1]), math)[0]; h = math.log((1 - A[1]) / A[1]) / math.log((1 - r) / r); ad, fx, arg_ = errors([(float(q), float(e)) for q, e in menu], top); c["menus"] += 1
        for n in range(1, top + 1):
            gain = (fx[n - 1] - ad[n - 1]) / fx[n - 1]; yes = gain > 1e-12; one = arg_[n - 1][0] == n; c["comparisons"] += 1
            if n == 1 or two and (A[0] >= qc or n == 2): assert not yes, (menu, n, gain); c["no gain"] += 1
            elif n % 2 == 0: assert yes, (menu, n, gain); c["gain, even n"] += 1; low = min(low, gain)
            elif yes: c["gain, odd n"] += 1
            else: assert one and A[0] < qc and n <= (h + 1) / (h - 1) + 1e-9, (menu, n, gain); c["n trials of instrument 1 optimal"] += 1
    return dict(c, smallest_relative_gain=low)

def part_sizes(arg):
    """votes with p = 0.60, 0.65, ..., 0.90 and two confirmations of the grid q = 0.1, ..., 0.9, e = 0.025, 0.05, ..., with smaller edges and errors than the vote, none dominated by one other instrument"""
    p, n = arg; r = 1 - p; I = [(F(a, 10), F(b, 40)) for a in range(1, 10) for b in range(1, 20)]; I = [i for i in I if i[1] < r and edge(i) < edge((1, r))]; out = []
    for x in I:
        for y in I:
            if x[1] < y[1] and edge(x) < edge(y):                                           # x more accurate, y with the larger edge
                two = index(y, r) <= index(x, r); qc = closed.critical(float(p), float(x[1]), math)[0]; z = errors([(1., float(r)), tuple(map(float, x)), tuple(map(float, y))], n + 6); f, a = z[1], z[0][n - 1]
                need = next((m for m in range(7) if f[n - 1 + m] <= a * (1 + 1e-12)), 7); out.append(("two suffice, never" if two and x[0] >= qc else "two suffice, helps" if two else "all three matter", 100 * (f[n - 1] - a), need))
    return out

def total(R):
    c = Counter(); low = min((x.pop("smallest_relative_gain") for x in R if "smallest_relative_gain" in x), default=None)
    for x in R: c.update(x)
    return dict(c, **({} if low is None else dict(smallest_relative_gain=low)))

def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"; quick = "quick" in sys.argv; out = {}; m = 1 if quick else 6
    with ProcessPoolExecutor(6) as pool:
        i = pool.submit(part_identities) if what in ("identities", "all") else None
        x = pool.map(part_exact, [(s, 25) for s in range(1, 6 * m + 1)]) if what in ("exact", "all") else None
        y = pool.map(part_long, [(100 + s, 40, 3, 10) for s in range(2 * m)] + [(200 + s, 8, 4, 6) for s in range(2 * m)]) if what in ("long", "all") else None
        P = [F(k, 20) for k in range(12, 19)]; z = list(pool.map(part_sizes, [(p, 8) for p in P])) if what in ("sizes", "all") and not quick else None
        if i: out["identities"] = i.result()
        if x: out["exact"] = total(list(x))
        if y: out["long"] = total(list(y))
        if z:
            R = [u for v in z for u in v]; out["sizes"] = {k: dict(menus=len(g), median=float(np.median(g)), ninetieth=float(np.quantile(g, .9)), largest=float(max(g)), additional_trials=dict(sorted(Counter(u[2] for u in R if u[0] == k).items()))) for k in ("two suffice, never", "two suffice, helps", "all three matter") for g in [[u[1] for u in R if u[0] == k]]}
    print(json.dumps(out, indent=1))
    if what == "all" and not quick: json.dump(out, open(os.path.join(here, "check48_index_rule.json"), "w"), indent=1)
    print("PASS")

if __name__ == "__main__": main()
