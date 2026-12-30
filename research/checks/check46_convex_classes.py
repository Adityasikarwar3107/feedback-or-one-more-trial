r"""Theorem S14 of the technical report (Theorem 5 of the build numbering, Theorem 4 of the Article in an earlier version) for every compact convex class: numerical test of the step that is new against the singleton case.

Setting.  Rows i with probabilities d_i under a design that draws every plan independently from the optimal weights, hardest vector x*, scores b_i = atanh(2 x*_i), affinity A.
The largest class for which x* maximises the affinity of this design is H = {x in [-1/2, 1/2]^R : sum_i d_i sinh(b_i) (x_i - x*_i) >= 0}.  If a bound holds on H, it holds for every smaller convex class with the same x*.

1. Lemma 8.1(iii): the largest risk of the design on H is at most a constant times its risk at x*, which is of the order A^n (n + 1)^(-1/2).  The proof tilts the law of one score under x; the tilted law has mass M(x)/A <= 1 on H and is never
   concentrated at one value where M(x) = A.  By the local limit theorem the ratio of the two risks tends to sqrt(v(x*) / min v(x)), where v is the variance of the tilted score and the minimum is over all x in H with M(x) = A and tilted mean zero.
   This is a linear programme.  The check compares the largest ratio among many models, including the solution of the programme, with this limit.
2. Part (a): one plan minimises the affinity at x*, all others have a larger one.  m such that sup over H of the risk of n + m repetitions of this plan is at most the adaptive optimum for the pair x*, -x* with n episodes: bounded in n.
3. Part (d), classes with a corner: if |x_i| >= |x*_i| with the sign of x*_i in every row, the minimax risks are those at x*, by the finite form of Theorem 1 (Supplementary Note 13 [1]).  The check computes the Bayes-optimal adaptive design at x*
   (and random sequences fixed in advance) by backward induction and evaluates it when an adversary draws another model of the class at every history: no conditional error may exceed the nominal one, at any history and for either sign.
   As a control, models with smaller effects must be able to raise the error.

Risks are computed from the convolution powers of the tilted law of one score, on a lattice.  usage: python check46_convex_classes.py [CASES]   (without a number: 100 designs, and the summary is saved next to this file)"""
import json, math, os, sys, time
import numpy as np
from scipy.optimize import linprog
rng = np.random.default_rng(20261246); T0 = time.time()


def risks(d, b, neutral, X, ns, beta):
    """risk / A^n of n episodes for all rows of X (models), with integer scores b (multiples of beta); neutral = probability of a row with score zero"""
    b = np.asarray(b); A = float((d / np.cosh(beta * b)).sum() + neutral); top = int(b.max()); out = []
    for n in ns:
        size = 1 << int(np.ceil(np.log2(2 * n * top + 2))); ker = np.zeros((len(X), size))
        for i, bi in enumerate(b):
            ker[:, bi % size] += d[i] * (.5 + X[:, i]) * math.exp(-beta * bi) / A; ker[:, -bi % size] += d[i] * (.5 - X[:, i]) * math.exp(beta * bi) / A
        ker[:, 0] += neutral / A; mass = ker.sum(1); u = np.fft.irfft(np.fft.rfft(ker, axis=1) ** n, n=size, axis=1); s = np.arange(1, n * top + 1)
        out.append(.5 * u[:, 0] + (u[:, -s] * np.exp(-beta * s)).sum(1)); assert mass.max() < 1 + 1e-9, mass.max()
    return A, np.array(out), mass


def boundary(d, b, beta, k):
    """points of the hyperplane sum d_i sinh(b_i) (x_i - x*_i) = 0 inside the cube: x* itself, points close to it and points far away"""
    x = np.tanh(beta * np.asarray(b)) / 2; c = d * np.sinh(beta * np.asarray(b)); R = len(b); pts = [x]
    while len(pts) < k:
        v = rng.normal(size=R); v -= c * (v @ c) / (c @ c)
        if np.abs(v).max() < 1e-9: return np.array([x])                       # one row: the hyperplane is the point
        lim = min(((.5 if vi > 0 else -.5) - xi) / vi for xi, vi in zip(x, v) if abs(vi) > 1e-12); pts.append(x + v * lim * (rng.random() if len(pts) % 2 else 10 ** rng.uniform(-3, 0)))
    return np.clip(np.array(pts), -.5, .5)


def limit(d, b, beta):
    """solution x of the linear programme and sqrt(v(x*)/v(x))"""
    B = beta * np.asarray(b); x = np.tanh(B) / 2; v = lambda y: float((d * B ** 2 * (np.cosh(B) - 2 * y * np.sinh(B))).sum()); E = np.array([d * np.sinh(B), d * B * np.cosh(B)])
    s = linprog(-2 * d * B ** 2 * np.sinh(B), A_eq=E, b_eq=E @ x, bounds=[(-.5, .5)] * len(B), method='highs'); assert s.status == 0, s.message; assert v(s.x) > 0
    return s.x, math.sqrt(v(x) / v(s.x))


def adaptive(plans, b, A, beta, ns):
    """V_n(0) with V_{m+1}(s) = min_e (a_e/A) E_Q V_m(s + U_e); plans = list of (d, neutral)"""
    top = int(max(b)); N = max(ns); W = N * top; s = np.arange(-W - top, W + top + 1); V = np.exp(-beta * np.abs(s)); out = {}
    for m in range(1, N + 1):
        best = None
        for d, neutral in plans:
            new = neutral * V[top:-top]
            for di, bi in zip(d, b): w = di / math.cosh(beta * bi) / 2; new = new + w * (V[top + bi:len(V) - top + bi] + V[top - bi:len(V) - top - bi])
            best = new / A if best is None else np.minimum(best, new / A)
        V[top:-top] = best
        if m in ns: out[m] = float(V[W + top])
    return out


def corner(plans, b, beta, n, order, larger):
    """largest excess of a conditional error of the design that is optimal at x*, if a new model is drawn at every history.   Score s = half the log likelihood ratio, in units of beta; the likelihood ratio is exp(2 beta s)"""
    top = n * max(1, int(abs(b).max())); s = np.arange(-top, top + 1); x = np.tanh(beta * b) / 2; u = 1 / (1 + np.exp(-2 * beta * s)); ends = (s < 0) + .5 * (s == 0)
    nominal = [ends, 1 - ends]; actual = [ends, 1 - ends]; worst, count = -1., 0; idx = np.arange(len(s))
    def step(E, d, z, X, sign):
        out = z * E                                                            # row without evidence; the rest of the mass reveals the sign
        for i, bi in enumerate(b): up, down = E[np.clip(idx + bi, 0, 2 * top)], E[np.clip(idx - bi, 0, 2 * top)]; out = out + d[i] * ((.5 + sign * X[i]) * up + (.5 - sign * X[i]) * down)
        return out
    for t in range(1, n + 1):
        N = [[step(nominal[k], d, z, x, sg) for d, z in plans] for k, sg in ((0, 1), (1, -1))]
        pick = np.argmin([u * p + (1 - u) * m for p, m in zip(*N)], axis=0) if order is None else np.full(len(s), order[t - 1]); new = []
        for k, sg in ((0, 1), (1, -1)):
            r = rng.random((len(b), len(s))) * rng.integers(0, 2, size=(len(b), len(s))); X = np.sign(x)[:, None] * (np.abs(x)[:, None] + r * (.5 - np.abs(x)[:, None]) if larger else np.abs(x)[:, None] * (1 - r))
            new.append(np.choose(pick, [step(actual[k], d, z, X, sg) for d, z in plans]))
        nominal = [np.choose(pick, N[k]) for k in (0, 1)]; actual = new; reach = np.abs(s) <= (n - t) * max(1, int(abs(b).max()))      # histories that the first n - t episodes can produce
        worst = max(worst, *((a - m)[reach].max() for a, m in zip(actual, nominal))); count += 2 * int(reach.sum())
    return worst, count


def main(cases):
    ns = [8, 32, 128, 512, 2048]; ratio = []; lim = []; at = []
    for c in range(cases):                                                     # 1. the design on the whole half space
        R = int(rng.integers(1, 6)); beta = float(rng.uniform(.1, .5)); b = rng.integers(1, 5, size=R); w = rng.dirichlet(np.ones(R + 2)); d, neutral = w[:R], float(w[R]); X = boundary(d, b, beta, 40); y, rho = limit(d, b, beta)
        inner = X + rng.random((len(X), 1)) * (.5 - X) * rng.random(X.shape)    # points inside H: every coordinate moves up
        A, r, mass = risks(d, b, neutral, np.vstack([X, y[None], inner]), ns, beta); k = len(X) + 1; assert abs(mass[:k] - 1).max() < 1e-9 and mass[k:].max() <= 1 + 1e-9
        ratio.append(r.max(1) / r[:, 0]); lim.append(rho); at.append(r[:, k - 1] / r[:, 0])
    ratio, lim, at = np.array(ratio), np.array(lim), np.array(at); q = ratio / lim[:, None]; assert (q[:, -1] < 1.02).all() and (q[:, 2:] < 1.1).all(), q[(q[:, 2:] >= 1.1).any(1) | (q[:, -1] >= 1.02)]
    print('PASS largest risk on the half space / risk at x*:', cases, 'designs, limits', np.round(np.quantile(lim, [0, .5, .9, 1]), 3).tolist(), '(quantiles 0, 50, 90, 100%); largest ratio divided by its limit at n =', ns, np.round(q.max(0), 3).tolist(), '; at the solution of the programme', np.round(np.median(at / lim[:, None], 0), 4).tolist(), '(medians)', flush=True)
    N = [8, 32, 128, 512]; saved = []; tried = 0
    while len(saved) < max(4, cases // 4):                                     # 2. one minimising plan, other plans with a larger affinity
        R = int(rng.integers(2, 4)); beta = float(rng.uniform(.1, .5)); b = rng.integers(1, 5, size=R); tried += 1; plans = []
        for e in range(3): w = rng.dirichlet(np.ones(R + 2)); plans.append((w[:R], float(w[R])))      # the rest of the mass reveals the sign
        a = [float((d / np.cosh(beta * b)).sum() + z) for d, z in plans]; o = np.argsort(a); plans = [plans[i] for i in o]; a = sorted(a)
        if a[1] / a[0] < 1.01 or a[0] > .97: continue
        V = adaptive(plans, b, a[0], beta, N); X = boundary(plans[0][0], b, beta, 40); ms = []
        for n in N:
            m = 0
            while True:
                A, r, _ = risks(plans[0][0], b, plans[0][1], X, [n + m], beta)
                if r.max() * A ** m <= V[n] / 2 * (1 + 1e-9): break
                m += 1; assert m < 400
            ms.append(m)
        saved.append(ms)
    saved = np.array(saved); assert (saved[:, 3] <= saved[:, 2] + 1).all(), saved[saved[:, 3] > saved[:, 2] + 1]
    print('PASS one minimising plan:', len(saved), 'menus of three plans; additional episodes of the best plan that are enough on the whole half space at n =', N, ': medians', np.median(saved, 0).tolist(), 'largest', saved.max(0).tolist(), 'largest increase from 128 to 512:', int((saved[:, 3] - saved[:, 2]).max()), flush=True)
    worst, control, histories = -1., 0, 0; laws = 4 * cases                    # 3. classes with a corner
    for k in range(laws):
        R = int(rng.integers(1, 4)); beta = float(rng.uniform(.05, .6)); b = rng.integers(-4, 5, size=R); n = int(rng.integers(2, 13)); plans = []
        for e in range(int(rng.integers(2, 4))): w = rng.dirichlet(np.full(R + 2, .7)); plans.append((w[:R], float(w[R])))
        order = rng.integers(0, len(plans), size=n) if k % 3 == 0 else None    # every third time a sequence fixed in advance
        for larger in (True, False):
            d, h = corner(plans, b, beta, n, order, larger)
            if larger: worst = max(worst, d); histories += h
            else: control += d > 1e-9
    assert worst < 1e-12 and control > laws / 2, (worst, control)
    print('PASS classes with a corner:', laws, 'menus, 2 to 12 episodes,', histories, 'histories and signs; largest excess of a conditional error over its nominal value %.1e' % worst, '; with smaller effects the error rises in', control, 'menus', flush=True)
    if len(sys.argv) == 1: json.dump(dict(designs=cases, n=ns, limits=np.quantile(lim, [0, .5, .9, 1]).tolist(), ratio_over_limit=q.max(0).tolist(), menus=len(saved), episodes=N, additional=dict(median=np.median(saved, 0).tolist(), largest=saved.max(0).tolist()), corner=dict(menus=laws, histories=histories, largest_excess=float(worst), control=int(control))),
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check46_convex_classes.json'), 'w'), indent=1)
    print('done', round(time.time() - T0), 's')


if __name__ == '__main__': main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
