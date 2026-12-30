r"""Theorem 4 of the Article (any two known hypotheses; technical report, Note 8): the statement and every step of its proof, tested numerically.

Instrument e has outcomes y with probabilities P_e(y) and P'_e(y) under the two hypotheses, u_e = log P_e/P'_e on shared outcomes, rho_e(t) = sum P_e^t P'_e^(1-t), A the least value of all rho_e on [0, 1].
A^m g_m(S) is the least error mass of a design with m trials if the hypotheses have masses e^S and 1:   g_0 = min(e^S, 1),   g_{m+1} = min_e T_e g_m,   T_e G(S) = sum P'_e(y) G(S + u_e(y)) / A.
All log ratios of a menu are multiples of a step beta, so that the recursion runs on a lattice.  Values are stored relative to an upper bound of the form exp(tS), which keeps them between 0 and 1.

parts   formula     the recursion against the sum over all histories, and the change of measure in the proof of (a)
        alone       (a) random menus with one best instrument: the ratio of the errors of repetition and of the best adaptive design settles
        departures  (a) the inequality for the product of two logistic functions
        comparison  (b), (c) the comparison functions, with the constants of the proof, satisfy the recursion inequality
        fixed       every fixed design has at least c (N+1)^(-1/2) A^N
        sharp       two best instruments with different points in (0, 1): the comparison functions that give the exponent 3/2 (Proposition 8.8)
        rules       (b), (c) the two rules used for the lower bounds, and the orders of growth
        judge       a judge who prefers the answer shown first, asked in either order: trials saved by choosing the order after every answer
usage:  python check47_two_hypotheses.py [part ...] [quick]       without an argument all parts run and check47_two_hypotheses.json is written
"""
import json, os, sys
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import brentq, minimize_scalar


# ---------------------------------------------------------------- instruments:  (P, P', b) on shared outcomes, u = b * beta;  missing mass reveals the hypothesis
def rho(E, t): return float((E[0] ** t * E[1] ** (1 - t)).sum())


def least(E):
    """least value of rho on [0, 1] and where it is attained"""
    r = minimize_scalar(lambda t: rho(E, t), bounds=(0, 1), method='bounded', options=dict(xatol=1e-13)); return min((rho(E, t), t) for t in (0., float(r.x), 1.))


def draw(rng, beta, top, size=None):
    """random instrument with log ratios b * beta, |b| <= top, both signs"""
    while True:
        b = rng.choice(np.arange(-top, top + 1), size=size or int(rng.integers(2, 4)), replace=False)
        if b.min() < 0 < b.max(): break
    g = rng.dirichlet(np.ones(len(b))); M = lambda t: (g * np.exp(t * b)).sum()
    t = brentq(lambda t: M(t + beta) - M(t), -60, 60); return g * np.exp((t + beta) * b) / M(t + beta), g * np.exp(t * b) / M(t), b


def binary(x, y, beta):
    """two outcomes with log ratios x beta and -y beta"""
    b = (1 - np.exp(-y * beta)) / (np.exp(x * beta) - np.exp(-y * beta)); return np.array([b * np.exp(x * beta), 1 - b * np.exp(x * beta)]), np.array([b, 1 - b]), np.array([x, -y])


def quiet(E, w): return np.append(E[0] * w, 1 - w), np.append(E[1] * w, 1 - w), np.append(E[2], 0)           # reports with probability w only


def onesided(k, beta, first=True):
    """can prove one hypothesis only: silent with probability exp(-k beta) under this hypothesis and always under the other"""
    r = np.array([np.exp(-k * beta)]), np.array([1.]); return (r[0], r[1], np.array([-k])) if first else (r[1], r[0], np.array([k]))


def neutral(A): return np.array([A]), np.array([A]), np.array([0])


def tie(Es, A=None):
    """add silence so that all instruments have the same least affinity"""
    c = [least(E)[0] for E in Es]; A = A or max(c); assert A >= max(c) - 1e-12; return [quiet(E, (1 - A) / (1 - a)) for E, a in zip(Es, c)], A


# ---------------------------------------------------------------- recursion
def shift(v, b):
    if b == 0: return v
    o = np.empty_like(v)
    if b > 0: o[:-b] = v[b:]; o[-b:] = v[-1]
    else: o[-b:] = v[:b]; o[:-b] = v[0]
    return o


class Lattice:
    """functions of S = k beta, |k| <= R, stored as G(S) / exp(L(S)) with L(S) = min(z0 S, z1 S)"""
    def __init__(self, menu, A, beta, z0, z1, R):
        self.k = np.arange(-R, R + 1); self.R, self.beta = R, beta; self.L = lambda k: np.minimum(z0 * beta * k, z1 * beta * k); L = self.L(self.k)
        self.start = np.exp(np.minimum(beta * self.k, 0.) - L)
        self.w = [[(int(b), q / A * np.exp(self.L(self.k + b) - L)) for q, b in zip(E[1], E[2])] for E in menu]

    def T(self, e, v): return sum(c * shift(v, b) for b, c in self.w[e])

    def run(self, n, rule=None, marks=()):
        """value at S = 0 after n steps (and at the marks): the optimum over all instruments, or the rule e = rule(k) -> array of instruments"""
        v = self.start.copy(); out = {}
        if rule is not None: r = rule(self.k)
        for m in range(1, n + 1):
            c = [self.T(e, v) for e in (range(len(self.w)) if rule is None else np.unique(r))]
            v = np.minimum.reduce(c) if rule is None else np.choose(np.searchsorted(np.unique(r), r), c)
            if m in marks: out[m] = float(v[self.R])
        return out if marks else float(v[self.R])


def repeat(E, A, beta, n, marks, R=None):
    """n repetitions of one instrument"""
    t = least(E)[1]; return Lattice([E], A, beta, t, t, R or 40 + int(max(abs(E[2])) * 6 * np.sqrt(n))).run(n, marks=marks)


# ---------------------------------------------------------------- parts
def formula(full):
    """R = A^n g_n(0) against the least sum of errors over all adaptive designs by plain recursion on probabilities, and the identity  sum min(P, P') = E_W[prod A_e exp min(L, L')]"""
    rng = np.random.default_rng(1); worst = worst2 = 0.; N = 5
    for _ in range(60 if full else 15):
        beta = rng.uniform(.2, .9); menu = [draw(rng, beta, 3) for _ in range(2)]
        if rng.random() < .5: menu[0] = quiet(menu[0], rng.uniform(.2, .9))
        if rng.random() < .5: menu.append(onesided(int(rng.integers(1, 3)), beta, rng.random() < .5))
        c = [least(E) for E in menu]; A = min(x[0] for x in c); t = min(c)[1]
        def plain(x, y, m): return min(x, y) if m == 0 else min(sum(plain(x * p, y * q, m - 1) for p, q in zip(E[0], E[1])) for E in menu)
        a = plain(1., 1., N); g = Lattice(menu, A, beta, t, t, 60).run(N) * A ** N; worst = max(worst, abs(g / a - 1))
        # the change of measure for a random design:  the instrument is a function of the history
        choice = {}; lhs = rhs = 0.
        def walk(h, x, y, w, prod, l, l1):
            nonlocal lhs, rhs
            if len(h) == N: lhs += min(x, y); rhs += w * prod * np.exp(min(l, l1)); return
            e = choice.setdefault(h, int(rng.integers(len(menu)))); E = menu[e]; Ae, te = c[e]
            for i, (p, q, b) in enumerate(zip(*E)): walk(h + ((e, i),), x * p, y * q, w * p ** te * q ** (1 - te) / Ae, prod * Ae, l + (1 - te) * b * beta, l1 - te * b * beta)
        walk((), 1., 1., 1., 1., 0., 0.); worst2 = max(worst2, abs(rhs / lhs - 1))
        for (Ae, te), E in zip(c, menu):                                      # both parts of the increment have means >= 0 under W
            w = E[0] ** te * E[1] ** (1 - te) / Ae; assert abs(w.sum() - 1) < 1e-9 and min((1 - te) * (w * E[2]).sum(), -te * (w * E[2]).sum()) > -1e-5, (te, w)
    assert worst < 1e-9 and worst2 < 1e-9; return dict(largest_relative_difference_recursion=worst, largest_relative_difference_change_of_measure=worst2)


def alone(full):
    """menus with exactly one best instrument, also asymmetric and one-sided ones.  A departure at distance x from zero can gain at most |difference of the points| x in the exponent and costs the gap per trial, so that
    departures pay for about T = (|difference| sigma / gap)^2 trials, where sigma is the larger standard deviation of the two scores.  Only menus with n >= 40 T are used;  the choice does not look at the result."""
    rng = np.random.default_rng(2); rows = []; n = 3200 if full else 800; want = 40 if full else 10
    while len(rows) < want:
        beta = rng.uniform(.25, .6); menu = [draw(rng, beta, 4) for _ in range(int(rng.integers(2, 4)))]
        if rng.random() < .3: menu.append(onesided(int(rng.integers(1, 3)), beta, rng.random() < .5))
        if rng.random() < .2: menu.append(neutral(rng.uniform(.75, .95)))
        c = [least(E)[0] for E in menu]; top = max(c)
        if rng.random() < .7: menu = [quiet(E, min(1., (1 - top) / (1 - a) * rng.uniform(.9, 1.))) for E, a in zip(menu, c)]       # silence brings the instruments close to each other
        c = [least(E) for E in menu]; o = np.argsort([x[0] for x in c]); menu = [menu[i] for i in o]; c = [c[i] for i in o]; A, t = c[0]; gap = float(np.log(c[1][0] / A))
        if not (.7 < A < .97 and gap > 1e-3): continue
        sd = [np.sqrt(((e[0] ** x * e[1] ** (1 - x) / a) * (e[2] * beta) ** 2).sum()) for e, (a, x) in zip(menu, c)]; flat = [not (np.asarray(e[2]) != 0).any() for e in menu]          # flat: neutral, every point is least
        T = max(((max(x, 1 - x) if flat[0] else max(t, 1 - t) if g else abs(x - t)) * max(sd[0], y) / np.log(a / A)) ** 2 for (a, x), y, g in zip(c[1:], sd[1:], flat[1:]))
        if 40 * T > n: continue
        marks = range(1, n + 1); L = Lattice(menu, A, beta, t, t, 60 + int(24 * np.sqrt(n))); a = L.run(n, marks=marks); f = repeat(menu[0], A, beta, n, marks, L.R); r = np.array([f[m] / a[m] for m in marks])
        rows.append(dict(A=A, point=None if flat[0] else t, gap=gap, time_scale=float(T), largest_ratio=float(r.max()), growth=float(r.max() / r[:n // 4].max()), additional=int(np.ceil(np.log(r.max()) / np.log(1 / A) - 1e-9)))); assert r.min() > 1 - 1e-9
    assert max(x['growth'] for x in rows) < 1.025, max(x['growth'] for x in rows)
    return dict(menus=len(rows), trials=n, best_instrument_neutral=sum(x['point'] is None for x in rows), best_point_at_an_end=sum(x['point'] is not None and min(x['point'], 1 - x['point']) < 1e-6 for x in rows), gaps=[min(x['gap'] for x in rows), max(x['gap'] for x in rows)], menus_with_a_ratio_above_1_01=sum(x['largest_ratio'] > 1.01 for x in rows), largest_ratio=max(x['largest_ratio'] for x in rows),
                largest_growth_of_the_largest_ratio_after_a_quarter_of_the_trials=max(x['growth'] for x in rows), largest_number_of_additional_trials=max(x['additional'] for x in rows))


def departures(full):
    """E F(y + v) >= exp(-theta kappa) F(y) for F = f f, f logistic with slope theta, every v = ((1-t) u, -t u) with means >= 0, |u| <= H"""
    rng = np.random.default_rng(3); low = np.inf; steps = []
    for _ in range(4000 if full else 600):
        H, kappa = rng.uniform(.2, 4), 10 ** rng.uniform(-3, 0); ok = lambda th: 1 - th ** 2 * H ** 2 * np.exp(th * H) / 2 >= np.exp(-th * kappa)
        th = 1.
        while not ok(th): th *= .8
        steps.append(th); u = rng.uniform(-H, H, 3); w = rng.dirichlet(np.ones(3)); m = (w * u).sum(); t = rng.uniform(0, 1)
        if rng.random() < .25: t = float(m < 0)                               # least affinity at an end of [0, 1]: a mean of the right sign is allowed
        else: u = u - m; H2 = abs(u).max(); u = u * min(1, H / H2)
        assert min((1 - t) * (w * u).sum(), -t * (w * u).sum()) > -1e-12
        y = rng.uniform(-30, 30, (50, 2)) / rng.choice([1, th]); f = lambda x: 1 / (1 + np.exp(-th * x)); F = lambda y: f(y[..., 0]) * f(y[..., 1])
        val = sum(wi * F(y + np.array([(1 - t) * ui, -t * ui])) for wi, ui in zip(w, u)) / F(y) * np.exp(th * kappa); low = min(low, float(val.min()))
        assert (F(y) <= np.exp(th * np.minimum(y[:, 0], y[:, 1])) * (1 + 1e-12)).all()
    assert low >= 1 - 1e-9; return dict(laws=len(steps), least_ratio_to_the_bound=low, theta_from=min(steps), theta_to=max(steps))


class Profile:
    """Psi'' = 1 / (eps (phi + om)), phi(t) = min((t - t1)^2, (t - t2)^2), Psi(t0) = Psi'(t0) = 0 at the midpoint t0;  chi(S) = min over t in [0, 1] of t S + Psi(t).  More than two points are allowed for the static function."""
    def __init__(self, pts, eps, om, t0=None):
        self.p = np.array(sorted(pts)); self.eps, self.om = eps, om; self.t0 = .5 * (self.p[0] + self.p[-1]) if t0 is None else t0
        self.cut = np.concatenate([[-np.inf], (self.p[1:] + self.p[:-1]) / 2, [np.inf]]); q = np.sqrt(om)
        self.F1 = lambda x: np.arctan(x / q) / q; self.F2 = lambda x: x * np.arctan(x / q) / q - .5 * np.log1p(x * x / om)      # first and second integral of 1 / (x^2 + om)
        self.a, self.b = [], []                                               # Psi' = (F1(t - p_i) + a_i) / eps, Psi = (F2(t - p_i) + a_i t + b_i) / eps on cell i
        for i, p in enumerate(self.p):
            if i == 0: self.a.append(0.); self.b.append(0.); continue
            c, o = self.cut[i], self.p[i - 1]; a = self.F1(c - o) + self.a[-1] - self.F1(c - p); self.b.append(self.F2(c - o) + self.a[-1] * c + self.b[-1] - self.F2(c - p) - a * c); self.a.append(a)
        self.a, self.b = np.array(self.a), np.array(self.b); d = self.raw1(self.t0); self.a = self.a - d; v = self.raw(self.t0); self.b = self.b - v

    def cell(self, t): return np.clip(np.searchsorted(self.cut, t, side='right') - 1, 0, len(self.p) - 1)
    def raw1(self, t): i = self.cell(t); return self.F1(t - self.p[i]) + self.a[i]
    def raw(self, t): i = self.cell(t); return self.F2(t - self.p[i]) + self.a[i] * t + self.b[i]
    def phi(self, t): return np.min([(np.asarray(t) - p) ** 2 for p in self.p], axis=0)
    def Psi(self, t): return self.raw(np.asarray(t, float)) / self.eps

    def chi(self, S):
        S = np.asarray(S, float); lo, hi = np.zeros_like(S), np.ones_like(S)
        for _ in range(60):                                                   # t S + Psi(t) is convex in t with derivative S + Psi'(t)
            mid = (lo + hi) / 2; up = S + self.raw1(mid) / self.eps > 0; hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
        t = (lo + hi) / 2; return t * S + self.Psi(t), t


def constants(menu, A, pts):
    """c with log(rho_e / A) >= c phi for all instruments that are not neutral and best, and eps as in the proof"""
    t = np.linspace(0, 1, 4001); phi = np.min([(t - p) ** 2 for p in pts], axis=0); H = max(1e-9, max(float(abs(E[2]).max()) for E in menu)); c = np.inf
    for E in menu:
        if (np.asarray(E[2]) == 0).all() and abs(E[0].sum() - A) < 1e-9: continue
        lr = np.log(sum(p ** t * q ** (1 - t) for p, q in zip(E[0], E[1])) / A); ok = phi > 1e-6; c = min(c, float((lr[ok] / phi[ok]).min()))
    return c, H


def comparison(full):
    """T_e G_k >= G_{k+1} for the comparison functions of the proof, on a grid of S and of k"""
    rng = np.random.default_rng(4); low = np.inf; low_static = np.inf; ps = []; cases = dict(one=0, two=0, neutral=0, three=0); want = 28 if full else 12; ks = [0, 1, 2, 5, 10, 30, 100, 1000, 10 ** 5]
    for j in range(want):
        beta = rng.uniform(.2, .6); kind = ('one', 'two', 'neutral', 'three')[j % 4]; E = draw(rng, beta, 3); mir = (E[1], E[0], -E[2])
        if kind == 'one': menu, A = tie([E, draw(rng, beta, 3)]); menu[1] = quiet(menu[1], .9); A = least(menu[0])[0]
        if kind == 'two': menu, A = tie([E, mir])
        if kind == 'neutral':
            k = int(rng.integers(1, 4)); A = float(np.exp(-k * beta)); menu = [onesided(k, beta), neutral(A)] + ([onesided(k, beta, False)] if rng.random() < .5 else [])
        if kind == 'three': menu, A = tie([E, mir, draw(rng, beta, 3)]); menu += [neutral(A)] if rng.random() < .5 else []
        best = [least(x) for x in menu]; tilts = sorted({round(t, 9) for x, (a, t) in zip(menu, best) if abs(a - A) < 1e-9 and (np.asarray(x[2]) != 0).any()}); cases[kind] += 1
        isn = [(np.asarray(x[2]) == 0).all() and abs(x[0].sum() - A) < 1e-9 for x in menu]; u = [np.asarray(x[2]) * beta for x in menu]
        def slack(S, now, then, extra):                                       # min over e and S of  log T_e exp(chi) - chi_then - extra
            c0 = now.chi(S)[0]; c1 = then.chi(S)[0]; m = np.inf
            for x, ue in zip(menu, u): m = min(m, float((np.log(sum(q / A * np.exp(now.chi(S + b)[0] - c0) for q, b in zip(x[1], ue))) + c0 - c1 - extra).min()))
            return m
        # static function, every menu
        c, H = constants(menu, A, tilts); H *= beta; eps = min(c / (4 * H ** 2), 1 / (2 * np.sqrt(2) * H))
        for w in (2., 10., 100.):
            f = Profile(tilts, eps, w ** -2); e0, e1 = f.Psi(np.array([0., 1.])); S = np.linspace(-1.05 * max(1, abs(f.raw1(1.)) / eps), 1.05 * max(1, abs(f.raw1(0.)) / eps), 1501); S = np.concatenate([S, np.linspace(-30, 30, 601)])
            low_static = min(low_static, slack(S, f, f, -eps * H ** 2 / w ** 2)); assert (f.chi(S)[0] <= max(e0, e1) + np.minimum(0, S) + 1e-9).all() and abs(f.chi(0.)[0]) < 1e-9 and max(e0, e1) <= len(tilts) * np.pi * w / eps
        if kind == 'three': continue
        # polynomial function:  no point strictly between the ends of Z
        pts = [0., 1.] if kind == 'neutral' else [tilts[0], tilts[-1]]; c, H = constants(menu, A, pts); H *= beta; eps = min(c / (4 * H ** 2), 1 / (2 * np.sqrt(2) * H)); C1 = 1 / (2 * eps) + np.pi ** 2 / (4 * eps ** 2 * c); p = 2 * (C1 + eps * H ** 2); ps.append(p)
        for k in ks:
            now, then = Profile(pts, eps, 1 / (k + 1)), Profile(pts, eps, 1 / (k + 2)); a, b = abs(now.raw1(1.)) / eps, abs(now.raw1(0.)) / eps
            S = np.concatenate([np.linspace(-1.05 * max(1, a), 1.05 * max(1, b), 1501), np.linspace(-30, 30, 601)]); low = min(low, slack(S, now, then, -p * np.log((k + 2) / (k + 1))))
    assert low >= -1e-9 and low_static >= -1e-9, (low, low_static); return dict(menus=cases, least_slack_polynomial=low, least_slack_static=low_static, exponents_p=[min(ps), max(ps)])


def splits(menu, A, beta, N, z):
    """scaled errors g of all fixed designs with N trials, by the numbers of uses"""
    L = Lattice(menu, A, beta, z, z, 40 + int(max(int(abs(E[2]).max()) for E in menu) * N)); layer = {tuple([0] * len(menu)): L.start}
    for _ in range(N):
        new = {}
        for c, v in layer.items():
            for e in range(max([i for i, x in enumerate(c) if x], default=0), len(menu)): d = list(c); d[e] += 1; new[tuple(d)] = L.T(e, v)
        layer = new
    return {c: float(v[L.R]) for c, v in layer.items()}


def fixed(full):
    """(N + 1)^(1/2) g is bounded below over all splits;  the minimum over splits at growing N"""
    rng = np.random.default_rng(5); out = []; Ns = (6, 12, 24, 48) if full else (6, 12, 24)
    for j in range(16 if full else 5):
        beta = rng.uniform(.25, .6); E = draw(rng, beta, 3); menu, A = tie([E, (E[1], E[0], -E[2])] if j % 2 else [E, draw(rng, beta, 3)])
        if j % 4 == 3: A = float(np.exp(-beta)); menu = [onesided(1, beta), onesided(1, beta, False)]
        out.append([min(splits(menu, A, beta, N, .5).values()) * np.sqrt(N + 1) for N in Ns])
    x = np.array(out); assert (x[:, -1] > .9 * x[:, -2]).all() and x.min() > .2; return dict(menus=len(out), N=list(Ns), least_scaled_error=[float(v) for v in x.min(0)])


class Side:
    """comparison function of Proposition 8.8 for S >= 0:  slopes t_m(S) = t_0(S) - 2 lam S / m up to delta m, from there falling at the rate delta^3 to zero;  t_0 falls from the middle to tau, first linearly and then like (1 + eta) / (S - a)"""
    def __init__(self, tau, mid, var, eta, v1, delta):
        self.tau, self.mid, self.eta, self.v1, self.d = tau, mid, eta, v1, delta; self.lam = (1 + eta) / (2 * var); self.Sa = (mid - tau - v1) * (1 + eta) / v1 ** 2; self.a = self.Sa - (1 + eta) / v1

    def t0(self, S): return np.where(S <= self.Sa, self.mid - self.v1 ** 2 * S / (1 + self.eta), self.tau + (1 + self.eta) / np.maximum(S - self.a, 1e-9))
    def chi0(self, S): e = 1 + self.eta; return np.where(S <= self.Sa, self.mid * S - self.v1 ** 2 * S ** 2 / (2 * e), self.mid * self.Sa - self.v1 ** 2 * self.Sa ** 2 / (2 * e) + self.tau * (S - self.Sa) + e * np.log(np.maximum(S - self.a, 1e-9) / (self.Sa - self.a)))
    def end(self, m): B = self.d * m; return B, float(self.t0(B)) - 2 * self.lam * self.d

    def chi(self, S, m):
        B, t = self.end(m); x = np.clip(S - B, 0, t / self.d ** 3); y = np.minimum(S, B); return self.chi0(y) - self.lam * y ** 2 / m + t * x - self.d ** 3 * x ** 2 / 2

    def step(self, S, u, m):
        """chi_m(S + u) - chi_m(S), without cancellation where the function is curved least"""
        B, t = self.end(m); far = (np.minimum(S, S + u) > self.Sa) & (np.maximum(S, S + u) < B)
        return np.where(far, self.tau * u + (1 + self.eta) * np.log1p(u / np.maximum(S - self.a, 1e-9)) - self.lam * (2 * S * u + u * u) / m, self.chi(np.maximum(S + u, 0), m) - self.chi(S, m))

    def later(self, S, m): return np.where(S <= self.d * m, self.lam * S ** 2 / (m * (m + 1)), self.chi(S, m + 1) - self.chi(S, m))


def sharp(full):
    """G_m = m^(-q) exp(chi_m) with q = (1 + eta)(3 + 2 eta)/2 + eta satisfies G_{m+1} <= T_e G_m for all e and S once m is large.  Reported: m times the least value of  log T_e exp(chi_m) - chi_{m+1} + q log(1 + 1/m).
    For small eta the terms of order 1/m in the proof add up to eta + eta (1 + eta) at the worst S."""
    rng = np.random.default_rng(6); res = {}; done = 0
    plan = {.5: (1e3, 1e4, 1e5, 1e6, 1e7), .2: (1e3, 1e4, 1e5, 1e6, 1e7), .05: (1e8, 1e9)} if full else {.5: (1e3, 1e5, 1e7), .2: (1e3, 1e5, 1e7)}
    while done < (12 if full else 4):
        beta = rng.uniform(.3, 1.); E = draw(rng, beta, 3); menu, A = tie([E, (E[1], E[0], -E[2])] if done % 2 else [E, draw(rng, beta, 3)]); c = [least(x) for x in menu]
        if abs(c[0][1] - c[1][1]) < .08: continue
        if c[0][1] > c[1][1]: menu = menu[::-1]
        x = draw(rng, beta, 3); w = (1 - A) / (1 - least(x)[0]) * .9
        if w < 1: menu.append(quiet(x, w))                                    # a third instrument that is not best
        done += 1; H = float(max(abs(x[2]).max() for x in menu)) * beta
        T = [brentq(lambda t: (E[0] ** t * E[1] ** (1 - t) * E[2]).sum(), 0, 1, xtol=1e-15) for E in menu[:2]]; var = [float((E[0] ** t * E[1] ** (1 - t) / A * (E[2] * beta) ** 2).sum()) for E, t in zip(menu, T)]; mid = sum(T) / 2
        for eta, ms in plan.items():
            q = (1 + eta) * (3 + 2 * eta) / 2 + eta; v1 = min(eta / (2 * H), (T[1] - T[0]) / 4); d = .1 * eta * min(1, 1 / H); right, left = Side(T[0], mid, var[0], eta, v1, d), Side(1 - T[1], 1 - mid, var[1], eta, v1, d)
            for m in ms:
                low = np.inf
                for side, other, flip in ((right, left, False), (left, right, True)):              # S <= 0 is the same problem with the hypotheses exchanged
                    B, t = side.end(m); S = np.concatenate([np.linspace(0, 3 * side.Sa + 20, 1500), np.geomspace(side.Sa + 1, B, 3000), B + np.linspace(-15, 15, 301), B + np.linspace(0, t / d ** 3 + 20, 1500)]); S = np.unique(S[S >= 0])
                    for E in menu:
                        P, Q, u = (E[1], E[0], -E[2] * beta) if flip else (E[0], E[1], E[2] * beta); w = P ** side.tau * Q ** (1 - side.tau) / A; tot = w.sum() - 1
                        for wi, ui in zip(w, u): y = S + ui; tot = tot + wi * np.expm1(np.where(y >= 0, side.step(S, ui, m), other.chi(np.maximum(-y, 0), m) + y - side.chi(S, m)) - side.tau * ui)
                        low = min(low, float((np.log1p(tot) - side.later(S, m) + q * np.log1p(1 / m)).min()) * m)
                res.setdefault('%g' % eta, {}).setdefault('%g' % m, []).append(low)
    out = {e: {m: [min(v), max(v)] for m, v in r.items()} for e, r in res.items()}; assert min(v[0] for r in out.values() for v in r.values()) > 0, out
    return dict(menus=done, least_scaled_slack_from_to=out, predicted_for_large_m={'%g' % e: e * (2 + e) for e in plan})


def rules(full):
    """two different points: change once from e1 to e2;  a point between two others: e2 until the boundary, then e1 or e3.  Growth of the savings."""
    beta = 1.; n = 12800 if full else 1600; marks = [n // 64, n // 16, n // 4, n]; res = {}
    a, m = binary(1, 9, beta), binary(9, 1, beta); menu, A = tie([a, m, binary(2, 2, beta)]); c = [least(E) for E in menu]; lo, hi = (0, 1) if c[0][1] < c[1][1] else (1, 0); t = sorted(x[1] for x in c[:2]); R = 100 + int(18 * np.sqrt(n))
    pair = [menu[lo], menu[hi]]; L = Lattice(pair, A, beta, t[0], t[1], R); ad = L.run(n, marks=marks); fx = repeat(pair[0], A, beta, n, marks, R); one = {}
    for N in marks:                                                           # rule: e1 (smaller point) until S <= -b, then e2 for good
        b = 1.5 / (t[1] - t[0]) * np.log(N); B = int(np.ceil(b / beta)); inner = L.start.copy(); v2 = Lattice([pair[1]], A, beta, t[1], t[1], R); y = v2.start.copy()          # relative to exp(t2 S), the common bound for S <= 0
        for _ in range(N): new = L.T(0, np.where(L.k <= -B, y, inner)); y = v2.T(0, y); inner = new
        one[N] = float(inner[R])
    res['two points'] = dict(A=A, points=t, n=marks, adaptive=[ad[k] for k in marks], change_once=[one[k] for k in marks], one_instrument=[fx[k] for k in marks],
        change_once_times_n_3_2_over_log2=[one[k] * k ** 1.5 / np.log(k) ** 2 for k in marks], local_powers_adaptive=[float(np.log(ad[y] / ad[x]) / np.log(y / x)) for x, y in zip(marks, marks[1:])], local_powers_one_instrument=[float(np.log(fx[y] / fx[x]) / np.log(y / x)) for x, y in zip(marks, marks[1:])],
        trials_saved=[float(np.log(fx[k] / ad[k]) / np.log(1 / A)) for k in marks])
    assert all(ad[k] <= one[k] * (1 + 1e-9) for k in marks) and abs(res['two points']['local_powers_one_instrument'][-1] + .5) < .01 and res['two points']['local_powers_adaptive'][-1] < -1.2
    for name, men, z in (('a point between two others', [menu[lo], menu[2], menu[hi]], t), ('with a neutral instrument', [menu[lo], neutral(A)], [0., 1.])):
        L = Lattice(men, A, beta, z[0], z[1], R); ad = L.run(n, marks=marks); mid = 1 if len(men) == 3 else 0; tau, E = least(men[mid])[1], men[mid]; w = E[0] ** tau * E[1] ** (1 - tau) / A; var = float((w * (E[2] * beta) ** 2).sum()); zeta = (tau - z[0]) * (z[1] - tau) / (z[1] - z[0]); C = (1.5 * np.pi ** 2 * var * zeta ** 2) ** (1 / 3); rule = {}           # limit for the optimum by heuristics;  with a boundary that does not move the best constant is C / 3^(1/3)
        for N in marks:
            b = (C ** 3 / 3 * N) ** (1 / 3); right, left = b / (tau - z[0]), b / (z[1] - tau); k = L.k * beta
            # the instrument used outside is kept for good;  its values are relative to its own exponential, the common bound on its side
            outside = [Lattice([men[e]], A, beta, zz, zz, R) for e, zz in zip((0, 2) if len(men) == 3 else (1, 1), z)]; y = [x.start.copy() for x in outside]; v = L.start.copy()
            for _ in range(N): full_v = np.where(k >= right, y[0], np.where(k <= -left, y[1], v)); v = L.T(mid, full_v); y = [x.T(0, q) for x, q in zip(outside, y)]
            rule[N] = float(v[R])
        fx = [repeat(E, A, beta, n, marks, R) for E in men]; fx = {k: min(x[k] for x in fx) for k in marks}
        res[name] = dict(A=A, point=tau, ends=list(z), n=marks, constant_of_the_heuristic_limit=C, constant_of_the_rule=C / 3 ** (1 / 3), adaptive_scaled_log=[float(-np.log(ad[k]) / k ** (1 / 3)) for k in marks], rule_scaled_log=[float(-np.log(rule[k]) / k ** (1 / 3)) for k in marks], trials_saved=[float(np.log(fx[k] / ad[k]) / np.log(1 / A)) for k in marks])
        assert all(ad[k] <= rule[k] * (1 + 1e-9) for k in marks)
    return res


def judge(full):
    """right with probability a if the better answer is shown first and with probability b otherwise.  Two instruments, the two orders; laws known.  Best fixed numbers of both orders against the best choice after every answer."""
    out = []; top = 60 if full else 24
    for a, b in ((.8, .6), (.9, .5), (.95, .3), (.7, .7)):
        E = np.array([a, 1 - a]), np.array([1 - b, b]); u = np.log(E[0] / E[1]); M = [(E[0], E[1], u), (E[1][::-1], E[0][::-1], -u[::-1])]
        # after x more answers of log ratio u0 than of -u0 and y more of u1 than of -u1 the log ratio is x u0 + y u1:  order 1 gives u0 or u1, order 2 gives -u1 or -u0
        N = top + 12
        X, Y = np.meshgrid(np.arange(-N - 1, N + 2), np.arange(-N - 1, N + 2), indexing='ij'); S = X * u[0] + Y * u[1]; v = np.minimum(np.exp(np.clip(S, -700, 0)), 1.); ad = [v[N + 1, N + 1]]; lay = [v]; fx = [v[N + 1, N + 1]]
        def T(v, e):
            o = v.copy()                                                      # mass of the second hypothesis: order 1: P'(u0) = 1 - b, P'(u1) = b;  order 2: P'(-u1) = 1 - a, P'(-u0) = a
            if e == 0: o[1:-1, 1:-1] = (1 - b) * v[2:, 1:-1] + b * v[1:-1, 2:]
            else: o[1:-1, 1:-1] = (1 - a) * v[1:-1, :-2] + a * v[:-2, 1:-1]
            return o
        for m in range(1, N + 1):
            v = np.minimum(T(v, 0), T(v, 1)); ad.append(v[N + 1, N + 1]); lay = [T(lay[0], 1)] + [T(x, 0) for x in lay]; fx.append(min(x[N + 1, N + 1] for x in lay))
        save = [next(k for k in range(N - n + 1) if fx[n + k] <= ad[n] * (1 + 1e-12)) for n in range(1, top + 1)]; A = least((E[0], E[1], u)); gain = [50 * (fx[n] - ad[n]) for n in range(1, top + 1)]
        out.append(dict(right_if_better_is_first=a, right_if_better_is_second=b, point=A[1], A=A[0], horizons_to=top, largest_number_of_additional_trials=max(save), largest_gain_in_points=max(gain), at_n=1 + int(np.argmax(gain)), error_there_in_per_cent=50 * fx[1 + int(np.argmax(gain))]))
    return out


PARTS = dict(formula=formula, alone=alone, departures=departures, comparison=comparison, fixed=fixed, sharp=sharp, rules=rules, judge=judge)
if __name__ == '__main__':
    arg = sys.argv[1:]; full = 'quick' not in arg; names = [x for x in arg if x != 'quick'] or list(PARTS); out = {}
    if len(names) == 1: out[names[0]] = PARTS[names[0]](full)
    else:
        with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as pool: out = {k: f.result() for k, f in [(k, pool.submit(PARTS[k], full)) for k in names]}
    for k in names: print(k, json.dumps(out[k])[:2400], flush=True)
    if not arg: json.dump(out, open(os.path.splitext(os.path.abspath(__file__))[0] + '.json', 'w', encoding='utf-8'), indent=1)
    print('PASS')
