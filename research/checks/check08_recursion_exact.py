"""Check 08: claim-by-claim exact verification of Supplementary Note 19 (Lemmas 19.1-19.5, Theorem 2).

Everything uses exact rationals.  The reference for optimal values and action values is the direct Bellman recursion
of research/scripts/exact_solver.py (value per unit minus mass, minimum over the two actions); the advantage recursion of
Lemma 19.1 is checked against it, and every other claim is then checked against the Bellman values, not against the
recursion being proved.  Fixed schedules use core.Model.fixed_from (convolution order irrelevant).

usage: python check08_recursion_exact.py <out.json> [n_random_triples] [seed]
"""
import json, os, random, sys, time
from fractions import Fraction as F
from itertools import product
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
from exact_solver import Model

OUT = sys.argv[1]
NTRI = int(sys.argv[2]) if len(sys.argv) > 2 else 400
SEED = int(sys.argv[3], 0) if len(sys.argv) > 3 else 81
rng = random.Random(SEED)
fails = {}
counts = {}


def ok(name, cond, info=None):
    counts[name] = counts.get(name, 0) + 1
    if not cond:
        fails.setdefault(name, []).append(info)


def rand_triple(regime):
    while True:
        p = F(rng.randint(52, 98), 100) if rng.random() < 0.5 else F(rng.randint(510, 990), 1000)
        r = 1 - p
        e = F(rng.randint(1, 499), 1000)
        q = F(rng.randint(1, 1000), 1000)
        neither = e < r and q * (1 - 2 * e) < p - r
        reg = 'N' if e >= r else ('E' if q * (1 - 2 * e) >= p - r else 'neither')
        if reg == regime:
            return p, q, e


def d_fun(p, q, e, x):
    r = 1 - p
    rho, sc = (x, F(1)) if x >= 1 else (1 / x, x)
    return sc * (q * max((1 - e) - e * rho, 0) - max(p - r * rho, 0))


def D(m, t, i, j):
    vn, ve = m.action_values(t, i, j)
    return vn - ve                     # Bellman: N-first value minus E-first value


class Rec:                             # advantage recursion of Lemma 19.1, independent implementation
    def __init__(self, p, q, e):
        self.p, self.q, self.e, self.r = p, q, e, 1 - p
        self.lam, self.mu = p / (1 - p), (1 - e) / e
        self.memo = {}

    def __call__(self, t, i, j):
        k = (t, i, j)
        if k not in self.memo:
            if t == 1:
                v = d_fun(self.p, self.q, self.e, self.lam ** i * self.mu ** j)
            else:
                P = lambda a, b: max(self(t - 1, a, b), 0)
                N = lambda a, b: max(-self(t - 1, a, b), 0)
                q, e, r, p = self.q, self.e, self.r, self.p
                v = q * e * P(i, j + 1) + q * (1 - e) * P(i, j - 1) + (1 - q) * P(i, j) - r * N(i + 1, j) - p * N(i - 1, j)
            self.memo[k] = v
        return self.memo[k]


t0 = time.time()
# ---------------------------------------------------------------- dominance (Lemma 19.2)
for reg in ('N', 'E'):
    for _ in range(NTRI // 4):
        p, q, e = rand_triple(reg)
        m = Model(p, q, e)
        for n in range(1, 8):
            ad = m.adaptive(n)
            best = m.fixed_from(n, 0) if reg == 'N' else m.fixed_from(0, n)
            ok('L19.2 dominance: all-dominant schedule attains the adaptive optimum', ad == best, (str(p), str(q), str(e), n))
        # garbling constructions
        r = 1 - p
        if reg == 'N':
            dlt = (e - r) / (1 - 2 * r)
            ok('L19.2 garbling N->E has flag error e', 0 <= dlt < F(1, 2) and r * (1 - dlt) + p * dlt == e, (str(p), str(e)))
        else:
            dlt = (1 - (p - r) / (q * (1 - 2 * e))) / 2
            adv = (1 - q) * F(1, 2) + q * ((1 - e) * (1 - dlt) + e * dlt) - F(1, 2)
            ok('L19.2 garbling E->N has accuracy p', 0 <= dlt <= F(1, 2) and adv == (p - r) / 2, (str(p), str(q), str(e)))

# ---------------------------------------------------------------- non-dominated regime
for _ in range(NTRI):
    p, q, e = rand_triple('neither')
    r = 1 - p
    lam, mu = p / r, (1 - e) / e
    m = Model(p, q, e)
    rec = Rec(p, q, e)
    key = (str(p), str(q), str(e))
    ok('setting: q < 1 in the non-dominated regime', q < 1, key)
    ok('setting: 1 < lambda < mu', 1 < lam < mu, key)
    # one-step advantage, rho*
    rs = (p - q * (1 - e)) / (r - q * e)
    ok('one-step: 1 < rho* < lambda', 1 < rs < lam, key)
    for i in range(-4, 5):
        for j in range(-4, 5):
            x = lam ** i * mu ** j
            d1 = D(m, 1, i, j)
            ok('one-step: D_1 = d(x)', d1 == d_fun(p, q, e, x), key + (i, j))
            rho = x if x >= 1 else 1 / x
            ok('one-step: d<0 iff rho<rho*', (d1 < 0) == (rho < rs), key + (i, j))
    # Lemma 19.1: recursion and reflection versus Bellman
    for t in range(1, 6):
        for i in range(-3, 4):
            for j in range(-3, 4):
                b = D(m, t, i, j)
                ok('L19.1 recursion equals Bellman advantage', b == rec(t, i, j), key + (t, i, j))
                x = lam ** i * mu ** j
                ok('L19.1 reflection D_t(-i,-j) = D_t(i,j)/x', D(m, t, -i, -j) == b / x, key + (t, i, j))
    # Lemma 19.5 first layers (Bellman values)
    alpha = (1 - e) - e * lam
    ok('L19.5 D_1(1,0) = q alpha > 0', D(m, 1, 1, 0) == q * alpha and alpha > 0, key)
    for j in list(range(1, 5)) + list(range(-5, -1)):
        ok('L19.5 D_1(1,j) = 0 for j>=1 and j<=-2', D(m, 1, 1, j) == 0, key + (j,))
    d11 = D(m, 1, 1, -1)
    ok('L19.5 D_1(1,-1) = qe(lam-1) - (p lam/mu - r)_+', d11 == q * e * (lam - 1) - max(p * lam / mu - r, 0), key)
    if d11 < 0:
        ok('L19.5 D_1(1,-1) < 0 only if h < 2 (mu < lam^2)', mu < lam ** 2, key)
    for j in range(1, 5):
        ok('L19.5 D_2(1,j) >= 0 for j >= 1', D(m, 2, 1, j) >= 0, key + (j,))
    ok('L19.5 D_2(0,0) = 0', D(m, 2, 0, 0) == 0, key)
    ok('L19.5 D_2(2,0) >= 0', D(m, 2, 2, 0) >= 0, key)
    ok('L19.5 D_3(1,0) >= 0', D(m, 3, 1, 0) >= 0, key)
    dlm = d_fun(p, q, e, lam / mu)
    ok('L19.5 formula D_2(1,0)', D(m, 2, 1, 0) == q * (1 - e) * max(dlm, 0) + q * (1 - q) * alpha - p * ((p - r) - q * (1 - 2 * e)), key)
    ok('L19.5 formula D_2(1,-1)', D(m, 2, 1, -1) == q * q * e * alpha + (1 - q) * max(dlm, 0) - r * max(-d_fun(p, q, e, lam ** 2 / mu), 0), key)
    ok('L19.5 d(lam^3) >= 0 (the printed ">" is corrected to ">=")', d_fun(p, q, e, lam ** 3) >= 0, key)
    C1, C2, C3 = D(m, 2, 1, 0) >= 0, d11 >= 0, D(m, 2, 1, -1) >= 0
    # Methods closed form of C2
    thr = (e * p * p - (1 - e) * r * r) / (e * (1 - e) * (p - r))
    ok('Methods: C2 iff q >= {ep^2-(1-e)r^2}/{e(1-e)(p-r)}', C2 == (q >= thr), key)
    if not C2:
        ok('binding: C2 fails only if h < 2', mu < lam ** 2, key)
    if not C3:
        ok('binding: C3 fails only if 1 < h < 3', lam < mu < lam ** 3, key)
    for n in range(1, 8):
        ad = m.adaptive(n)
        fx = [m.fixed_from(n - k, k) for k in range(n + 1)]
        # Lemma 19.3: only m=1 (k=n-1) and, for odd n, m=n (k=0) can attain the optimum
        for k, v in enumerate(fx):
            mm = n - k
            allowed = (mm == 1) or (k == 0 and n % 2 == 1)
            if not allowed:
                ok('L19.3 other fixed schedules are strictly worse', v > ad, key + (n, k))
        # Lemma 19.4 certificate (Bellman action values, not the recursion)
        cert = all(D(m, t, 1, j) >= 0 for t in range(1, n) for j in range(-(n - 1 - t), n - t))
        ok('L19.4 E^{n-1}N optimal iff certificate cells >= 0', (fx[n - 1] == ad) == cert, key + (n,))
        strict = min(fx) > ad
        if n <= 2:
            ok('Thm 3(c) no gain for n <= 2', not strict, key + (n,))
        if n == 3:
            h_gt2 = mu > lam ** 2
            pred = (h_gt2 and not C1) or ((not h_gt2) and (not C2) and D(m, 2, 1, 0) > 0)
            ok('Thm 3(c) n = 3 classification', strict == pred, key)
            n3 = (fx[0] == ad)
            ok('proof of 3(c): N^3 optimal iff D_2(1,0) <= 0 and h <= 2', n3 == (D(m, 2, 1, 0) <= 0 and mu <= lam ** 2), key)
            ok('proof of 3(c): D_3(0,0) <= 0', D(m, 3, 0, 0) <= 0, key)
        if n == 4:
            ok('Thm 3(c) n = 4 classification', strict == (not (C1 and C2 and C3)), key)
        if not (C1 and C2 and C3) and n >= 4:
            if n % 2 == 0:
                ok('Thm 3(d) gain at every even n >= 4', strict, key + (n,))
            else:
                k_ = (n - 1) // 2
                if mu ** k_ > lam ** (k_ + 1):           # h > (n+1)/(n-1)
                    ok('Thm 3(d) gain at odd n >= 5 with n > (h+1)/(h-1)', strict, key + (n,))

# ---------------------------------------------------------------- Theorem S6 (relation h = 2)
for _ in range(NTRI // 2):
    p = F(rng.randint(51, 99), 100)
    r = 1 - p
    a = p * p + r * r
    e = r * r / a
    q = F(rng.randint(1, 999), 1000)
    if not (q * (1 - 2 * e) < p - r):
        continue
    m = Model(p, q, e)
    C1, C2, C3 = D(m, 2, 1, 0) >= 0, D(m, 1, 1, -1) >= 0, D(m, 2, 1, -1) >= 0
    s3 = 3 * p * r
    ge_qstar = (a - q <= 0) or (s3 * q * q >= (a - q) ** 2)
    ok('Thm 3(e) C1-C3 iff q >= q* on h = 2', (C1 and C2 and C3) == ge_qstar, (str(p), str(q)))
    ok('Thm 3(e) D_2(1,-1) = (r/p) D_2(1,0) on h = 2', D(m, 2, 1, -1) == (r / p) * D(m, 2, 1, 0), (str(p), str(q)))
    ok('Thm 3(e) bracket form of D_2(1,0)', D(m, 2, 1, 0) == p * (p - r) / a ** 2 * (q * q * p * r + (2 * q - q * q) * a - a * a), (str(p), str(q)))

# ---------------------------------------------------------------- targeted: the band where only C3 fails
def conds_exact(p, q, e):
    m = Model(p, q, e)
    return D(m, 2, 1, 0) >= 0, D(m, 1, 1, -1) >= 0, D(m, 2, 1, -1) >= 0
band = 0
tries = 0
while band < NTRI // 10 and tries < 50 * NTRI:
    tries += 1
    pf = rng.uniform(0.55, 0.95)
    hf = rng.uniform(1.75, 1.99)
    lamf = pf / (1 - pf)
    ef = 1 / (1 + lamf ** hf)
    p = F(pf).limit_denominator(2000); e = F(ef).limit_denominator(10 ** 6); r = 1 - p
    if not (e < r):
        continue
    qd = (p - r) / (1 - 2 * e)
    lo, hi = F(1, 10 ** 6), min(qd, F(1)) * (1 - F(1, 10 ** 9))
    def c12(q):
        c1, c2, _ = conds_exact(p, q, e); return c1 and c2
    def c123(q):
        return all(conds_exact(p, q, e))
    if not c123(hi) or c12(lo):
        continue
    a, b = lo, hi                  # bisect the C1&C2 boundary
    for _ in range(30):
        mid = (a + b) / 2
        a, b = (a, mid) if c12(mid) else (mid, b)
    q12 = b
    a, b = q12, hi                 # bisect the C1&C2&C3 boundary above it
    for _ in range(30):
        mid = (a + b) / 2
        a, b = (a, mid) if c123(mid) else (mid, b)
    q123 = b
    if q123 <= q12:
        continue
    q = F((q12 + q123) / 2).limit_denominator(10 ** 9)
    c1, c2, c3 = conds_exact(p, q, e)
    if not (c1 and c2 and not c3) or not (q * (1 - 2 * e) < p - r):
        continue
    band += 1
    m = Model(p, q, e)
    key = ('C3band', str(p), str(q), str(e))
    for n in range(1, 9):
        ad = m.adaptive(n)
        fx = [m.fixed_from(n - k, k) for k in range(n + 1)]
        strict = min(fx) > ad
        if n <= 3:
            ok('C3-band: no gain for n <= 3 (C1 and C2 hold)', not strict, key + (n,))
        elif n % 2 == 0:
            ok('C3-band: gain at every even n >= 4', strict, key + (n,))
        else:
            k_ = (n - 1) // 2
            lam, mu = p / r, (1 - e) / e
            if mu ** k_ > lam ** (k_ + 1):
                ok('C3-band: gain at odd n with n > (h+1)/(h-1)', strict, key + (n,))
        cert = all(D(m, t, 1, j) >= 0 for t in range(1, n) for j in range(-(n - 1 - t), n - t))
        ok('C3-band: L19.4 certificate equivalence', (fx[n - 1] == ad) == cert, key + (n,))
counts['C3-band triples constructed'] = band

res = dict(seed=SEED, n_random_triples=NTRI, checks={k: dict(n=v, failures=len(fails.get(k, []))) for k, v in sorted(counts.items())},
           failure_examples={k: v[:5] for k, v in fails.items()}, all_passed=not fails, seconds=round(time.time() - t0, 1))
json.dump(res, open(OUT, 'w'), indent=1)
print('checks:', len(counts), '| total assertions:', sum(counts.values()), '| failed kinds:', len(fails), '| seconds', res['seconds'])
for k, v in sorted(counts.items()):
    print('  %-75s %7d  %s' % (k, v, 'OK' if k not in fails else 'FAIL %d' % len(fails[k])))
