"""How many additional trials replace feedback, however long the experiment is?

For a vote (right with probability p, tied with probability 1 - s) and a confirmation (answers with probability q, then wrong with
probability at most e) the program looks for a number m such that, for EVERY number n of trials, some schedule of n + m trials that is
fixed in advance is at least as good as every adaptive design with n trials.  It proves m by a finite computation:

  n < J    direct comparison by backward induction;
  n >= J   the certificate of Supplementary Proposition 3.3 (8.3 in the technical report): a function L below the adaptive value with J trials left for which the
           instrument with the smaller affinity is nowhere worse than the other one.  A linear programme proposes L.  The conditions of
           the proposition are then verified directly, in double precision with margins far above the rounding errors.

  python every_horizon.py P Q E              for example  python every_horizon.py 0.7 0.15 0.05
  python every_horizon.py P Q E --ties 0.3   a vote is a tie with probability 0.3

A certificate needs that the instrument with the smaller affinity also has the larger Kullback-Leibler divergence.  Otherwise, and
sometimes if two affinities or two divergences are nearly equal, the program finds none and reports the direct comparison only.
Needs NumPy and SciPy and usually takes a second, close to such a tie some minutes.
As a module:  from every_horizon import trials, many, summary
"""
import argparse, collections, math, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
from feedback_rule import verdict

PLAN = ((16, .8), (32, .8), (32, .95), (64, .95))                                     # trials J, and share of the difference of the affinities that the lattice keeps
LATER, CHECK = 256, (0, 1, 2, 3, 6, 7, 14, 15, 30, 31, 62, 63, 126, 127, 254, 255) # further trials with the first instrument after which the partial sums are tested
MOST, SWITCH, TIE = 6, 6, 1e-10                                                       # largest m; largest number of uses of the second instrument in the fixed schedules of the certificate; equality of two errors


def affinity(s, b, t=1.):
    """factor of exp(-t|x|) under one use of an instrument that reports with probability s and evidence b; t = 0 gives the affinity itself, t = 1 gives one"""
    return 1 - s + s * math.cosh(t * b) / math.cosh(b)


def rates_of(s1, b1, s2, b2):
    """rates t for which exp(-t|x|) is reduced less by instrument 1 than by instrument 2 away from the origin.  The difference g of the two factors is negative at t = 0 and zero at t = 1.
    If instrument 1 has the larger evidence, g > 0 for all t > 1.  Otherwise g > 0 exactly between 1 and one other zero, which may be on either side of 1"""
    g = lambda t: affinity(s1, b1, t) - affinity(s2, b2, t)
    if b1 > b2: return np.array([1.01, 1.03, 1.07, 1.15, 1.3, 1.6, 2.])
    slope = s1 * b1 * math.tanh(b1) - s2 * b2 * math.tanh(b2)                                                          # derivative of g at 1
    if slope < 0: a, b = 0., 1 - 1e-9                                                                                  # g > 0 just below 1
    else:
        a, b = 1 + 1e-9, 2.
        while g(b) > 0: b *= 2
    inner = b if slope < 0 else a; outer = a if slope < 0 else b
    if g(inner) <= 0: return np.array([])
    for _ in range(80): m = (inner + outer) / 2; inner, outer = (m, outer) if g(m) > 0 else (inner, m)
    return 1 + (inner - 1) * np.array([.04, .12, .25, .4, .55, .7, .84, .95])


def lattice(s1, b1, s2, b2, keep):
    """smallest b1/den on which instrument 2 can be replaced by a slightly better one of evidence b1 num/den >= b2 that keeps the share `keep` of the difference of the affinities"""
    a1, a2 = affinity(s1, b1, 0.), affinity(s2, b2, 0.); best = None
    for den in range(1, 161):
        num = math.ceil(den * b2 / b1 * (1 + 1e-13))
        if affinity(s2, b1 * num / den, 0.) - a1 >= keep * (a2 - a1) and (best is None or max(num, den) < max(best)): best = num, den
    return best


def below(s1, b1, s2, b2, J, keep, limit, rates=None):
    """the function L = V - D of the proposition on the lattice, D from a linear programme; None if there is none.  All conditions on L are verified here"""
    z = lattice(s1, b1, s2, b2, keep)
    if z is None: return None
    num, den = z; d = b1 / den; c2 = b1 * num / den; h = max(num, den); M = (J + 2) * h; j = np.arange(M + h + 1); inside = np.arange(M + 1); V = np.exp(-d * j)
    use = ((s1, den, s1 / (2 * math.cosh(b1))), (s2, num, s2 / (2 * math.cosh(c2))))
    def T(f, i): s, k, c = use[i]; return (1 - s) * f[inside] + c * (f[inside + k] + f[np.abs(inside - k)])           # one use of instrument i, for even functions
    for _ in range(J): V[:M + 1] = np.minimum(T(V, 0), T(V, 1))                                                       # beyond J h no sequence of J trials reverses the sign, and V = exp(-|x|)
    one, two = T(V, 0), T(V, 1); near = inside < (J + 1) * h; excess = np.where(near, one - two, 0.)                  # beyond (J + 1) h both are equal to exp(-|x|)
    rates = rates_of(s1, b1, s2, c2) if rates is None else np.array(rates)
    if not len(rates) or min(affinity(s1, b1, t) - affinity(s2, c2, t) for t in rates) < 1e-9: return None
    X = (J + 1) * h; n = X + 1; m = X + h + 1; E = np.exp(-d * np.outer(j, rates) + d * X * (rates - 1)); row, col, val = [], [], []              # unknowns: D/V up to X, then the weights of the tails
    for (s, k, c), sign in zip(use, (1., -1.)):
        i = np.arange(m)
        for to, w in ((i, 1 - s), (i + k, c), (np.abs(i - k), c)):
            if w == 0: continue
            a = to <= X; row.append(i[a]); col.append(to[a]); val.append(sign * w * V[to[a]] / one[i[a]])
            for t in range(len(rates)): row.append(i[~a]); col.append(np.full((~a).sum(), n + t)); val.append(sign * w * E[to[~a], t] / one[i[~a]])
    A = sp.csr_matrix((np.concatenate(val), (np.concatenate(row), np.concatenate(col))), shape=(m, n + len(rates))); cost = np.concatenate([V[:n] * np.where(np.arange(n) % den == 0, 1., .02), 1e-3 + E[X + 1:].sum(0)])
    for method in ("highs-ds", "highs-ipm"):
        r = linprog(cost, A_ub=-A, b_ub=-1e5 * (excess / one + 2e-9)[:m], bounds=(0, None), method=method, options=dict(time_limit=limit))
        if r.status == 0: break
    else: return None
    y = np.maximum(r.x, 0) / 1e5; D = np.concatenate([y[:n] * V[:n], E[n:] @ y[n:]]); weight = y[n:] * np.exp(d * X * (rates - 1)); u, v = T(D, 0), T(D, 1)
    if (u - v - excess - 1e-12 * (np.where(near, one + two, 0.) + u + v))[:m].min() < 0: return None                  # T1 L <= T2' L, with a margin; for larger x it holds because D is a sum of the tails
    return dict(V=V, D=D, weight=weight, rates=rates, num=num, den=den, M=M)


def certificate(s1, b1, s2, b2, J, keep, need, limit=20.):
    """instrument 1 has the smaller affinity.  Smallest m for all n >= J, and the numbers n - J from which the two parities of n - J are settled by partial sums; None if nothing is proved.
    need[n - 1] is the number of additional trials for n trials, known from the direct comparison"""
    z = below(s1, b1, s2, b2, J, keep, limit)
    if z is None: return None
    den, M, t = z["den"], z["M"], z["rates"]; I = max(J + MOST + math.ceil(SWITCH * b2 / b1), M // den) + 2; i = np.arange(I + LATER + 2); at = i * den; tail = np.exp(-np.outer(i * b1, t)) * z["weight"]
    L = np.where(at <= M, (z["V"] - z["D"])[np.minimum(at, M)], np.exp(-i * b1) - tail.sum(1))
    g = np.arange(-i[-1] - 1, i[-1] + 2); lead = np.arange(-SWITCH, SWITCH + 1); G = np.exp(-np.abs(g[None] * b1 + lead[:, None] * b2)); after = {}; c = s1 / (2 * math.cosh(b1))                  # far out both sides are exp(-|x|)
    for N in range(1, J + MOST + 1):
        G[:, 1:-1] = (1 - s1) * G[:, 1:-1] + c * (G[:, 2:] + G[:, :-2])
        if N >= J - SWITCH: after[N] = G[:, i[-1] + 1:-1].copy()
    step = np.array([s2 / (2 * math.cosh(b2)), 1 - s2, s2 / (2 * math.cosh(b2))]); law = [np.array([1.])]
    for k in range(SWITCH): law.append(np.convolve(law[-1], step))
    a1 = affinity(s1, b1, 0.); grow = np.array([affinity(s1, b1, x) for x in t]) / a1; twice = np.where(i == 0, 1., 2.); ks = range(min(SWITCH, J) + 1)
    for m in range(MOST + 1):
        F = np.array([(law[k][:, None] * after[J + m - k][SWITCH - k:SWITCH + k + 1]).sum(0) for k in ks]); size = 1e-11 * (F * twice).sum(1); d = L - F; settled = {}
        for later in range(LATER + 1):                                                                                # d = T1^later (L - F) / a1^later at the points i b1, i = 0, 1, ...
            R = d.shape[1] - 1
            if later % 2 not in settled and not (d[:, 0] >= size).any() and not (J + later <= len(need) and need[J + later - 1] <= m): break                                                      # n = J + later itself is not proved
            if later in CHECK:
                good = []
                for q in (0, 1):
                    S = np.cumsum((d * twice[:R + 1])[:, q::2], 1); f = R + 1 + (R + 1 - q) % 2; rest = 2 * float((np.exp(-t * f * b1) / (1 - np.exp(-2 * t * b1)) * z["weight"]) @ grow ** later); good.append((S.min(1) >= size) & (S[:, -1] - rest >= size))
                if s1 == 1: [settled.setdefault((later + q) % 2, later) for q in (0, 1) if good[q].any()]              # the parity of the number of further reports is known
                elif (good[0] & good[1]).any(): settled = {0: later, 1: later}
            if len(settled) == 2: return dict(limit=m, settled=[settled[0], settled[1]], lattice=[z["num"], z["den"]])
            d = np.concatenate([(1 - s1) * d[:, :1] + 2 * c * d[:, 1:2], (1 - s1) * d[:, 1:-1] + c * (d[:, 2:] + d[:, :-2])], 1) / a1
    return None


def short(s, p, q, e, n, more=MOST):
    """numbers of additional trials for 1, ..., n trials by backward induction over the numbers of reports, and the smallest relative margin of the inequality"""
    N = n + more; r = 1 - p; k = np.arange(-N, N + 1); x = k[:, None] * math.log(p / r) + k[None] * math.log((1 - e) / e); f = np.exp(np.clip(-np.maximum(x, 0), -700, 0)); adaptive = [1.]                      # f: twice the error, seen from the option that x favours when positive
    def lead(a, w, N): P = np.zeros((N + 1, 2 * N + 1)); P[0, N] = 1; [P.__setitem__(t + 1, (1 - a) * P[t] + a * (1 - w) * np.roll(P[t], 1) + a * w * np.roll(P[t], -1)) for t in range(N)]; return P
    K = lead(s, r, N) @ f @ lead(q, e, N).T; fixed = [min(K[a, m - a] for a in range(m + 1)) for m in range(N + 1)]
    for _ in range(n):
        v = (1 - s) * f; v[1:-1] += s * (p * f[2:] + r * f[:-2]); c = (1 - q) * f; c[:, 1:-1] += q * ((1 - e) * f[:, 2:] + e * f[:, :-2]); f = np.minimum(v, c); adaptive.append(float(f[N, N]))
    m = [next((m for m in range(more + 1) if fixed[t + m] <= adaptive[t] * (1 + TIE)), more + 1) for t in range(1, n + 1)]; return m, min([1 - fixed[t + a] / adaptive[t] for t, a in enumerate(m, 1) if 0 < a <= more], default=None)


def ordered(p, q, e, s=1.):
    """has the instrument with the smaller affinity also the larger Kullback-Leibler divergence?"""
    a = lambda s, r: 1 - s + 2 * s * math.sqrt(r * (1 - r)); k = lambda s, r: s * (1 - 2 * r) * math.log((1 - r) / r); return (a(s, 1 - p) < a(q, e)) == (k(s, 1 - p) > k(q, e))


def trials(p, q, e, s=1., plan=PLAN, limit=20.):
    """smallest m that this program can prove for every number of trials (None if it finds no certificate), with the parts of the proof"""
    if verdict(p, q, e, s)["answer"] == "never": return dict(m=0, J=None, attained=True, largest_seen=0)               # Theorem 2(a), (b) and Corollary 1(a), in exact arithmetic
    p, q, e, s = (float(x) for x in (p, q, e, s)); bN, bE = .5 * math.log(p / (1 - p)), .5 * math.log((1 - e) / e); aN, aE = affinity(s, bN, 0.), affinity(q, bE, 0.); law = (s, bN, q, bE) if aN < aE else (q, bE, s, bN); best = None; need, margin = short(s, p, q, e, max(J for J, _ in plan) - 1)
    for J, keep in plan if ordered(p, q, e, s) else ():
        c = certificate(*law, J, keep, need, limit)
        if c:
            early = max(need[:J - 1]); m = max(early, c["limit"])
            if m <= MOST and (best is None or m < best["m"]): best = dict(m=m, J=J, keep=keep, below_J=early, **c)
            if best and best["m"] == max(need): break                                                                 # a larger J cannot give less
    return dict(best or dict(m=None), attained=bool(best) and max(need) >= best["m"], largest_seen=max(need), affinities=[aN, aE], margin=margin)


def _one(a): t = time.time(); return dict(law=a[0], ordered=ordered(*a[0]), **trials(*a[0], limit=a[1]), seconds=round(time.time() - t, 2))
def many(laws, limit=60., workers=None):
    """trials() for a list of laws (p, q, e, s), in parallel; laws that occur several times are solved once"""
    D = {}
    with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
        for f in as_completed([pool.submit(_one, (z, limit)) for z in dict.fromkeys(map(tuple, laws))]): r = f.result(); D[r["law"]] = r
    return [D[tuple(z)] for z in laws]


def summary(R):
    """counts for the results of many(); `helps` counts the laws at which feedback helps at some number of trials"""
    H = [r for r in R if r["m"] != 0]; none = [r for r in H if r["m"] is None]; count = lambda v: {str(k): n for k, n in sorted(collections.Counter(v).items())}
    return dict(laws=len(R), helps=len(H), enough=count(r["m"] for r in H if r["m"] is not None), smallest_possible=sum(r["attained"] for r in H), without_certificate=len(none), of_these_ordered=sum(r["ordered"] for r in none),
                seen_without_certificate=count(r["largest_seen"] for r in none), margin=min((float(r["margin"]) for r in H if r.get("margin")), default=None))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x, y in (("P", "accuracy of a vote that is not a tie"), ("Q", "probability that a confirmation answers"), ("E", "largest error of an answer, above 0")): a.add_argument(x, type=float, help=y)
    a.add_argument("--ties", type=float, default=0.); z = a.parse_args()
    if not (.5 < z.P < 1 and 0 < z.Q <= 1 and 0 < z.E < .5 and 0 <= z.ties < 1): a.error("needs 1/2 < P < 1, 0 < Q <= 1, 0 < E < 1/2 and ties below 1")
    r = trials(z.P, z.Q, z.E, 1 - z.ties)
    if r["m"] == 0: return print("Feedback never helps: a schedule fixed in advance is as good at every number of trials (Theorem 2).")
    print("affinities: vote %.5f, confirmation %.5f (the smaller one reduces the error faster)" % tuple(r["affinities"]))
    if r["m"] is None: return print("No certificate%s. For fewer than %d trials at most %d additional trial(s) are needed." % (" found" if ordered(z.P, z.Q, z.E, 1 - z.ties) else ": the instrument with the smaller affinity has the smaller divergence", max(J for J, _ in PLAN), r["largest_seen"]))
    print("A schedule fixed in advance with %d more trial%s is at least as good as every adaptive design, for every number of trials%s." % (r["m"], "s" if r["m"] > 1 else "", "; fewer are not always enough" if r["attained"] else ""))
    print("Proof: backward induction for fewer than %d trials, certificate of Supplementary Proposition 3.3 from there on." % r["J"])


if __name__ == "__main__": main()
