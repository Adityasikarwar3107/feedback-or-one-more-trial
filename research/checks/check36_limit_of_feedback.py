"""Check 36: a computer-assisted upper bound for the gain of feedback with two instruments that may both be silent (Supplementary Proposition 19.16).
Claim for a horizon n and a bound c: for ALL s, q in [0,1], p in [1/2,1] and e in [0,1/2] the error of the best fixed schedule exceeds that of the best adaptive design by less than c.
Second claim, with a smaller bound: the same for s = 1, that is, if one of the two instruments always reports and is the less reliable one.
Method.  An instrument that reports more often, or errs less often, is more informative in Blackwell's sense, so both errors fall when s, p or q rises and when e falls.  In a box of laws the gain is
therefore at most F(worst corner) - V(best corner), with F the best fixed and V the best adaptive error.  Boxes whose bound is not below c are halved; the program ends when none is left.
The names of the instruments can be exchanged, so only boxes that contain a law with e <= 1-p are examined.
A box is also accepted if e <= 1-p and q(1-2e) >= s(2p-1) hold in all of it, because one instrument then dominates and there is no gain (Corollary 19.14(i)).
Arithmetic: double precision.  All steps are convex combinations of numbers in [0,1]; p = 1 and e = 0 are replaced by 1-1e-12 and 1e-12, which changes an error by at most n 1e-12.  A box is accepted only
if its bound is below c - 1e-9.
usage: python check36_limit_of_feedback.py box N BOUND_IN_POINTS any|one [PART PARTS [SECONDS]]     one horizon (any: all s; one: s = 1); exit code 0 only if every box of the part was accepted
       python check36_limit_of_feedback.py exact N BOUND_IN_POINTS any|one [PART PARTS]            the same, and every accepted box is checked again in exact rational arithmetic (small N)
       python check36_limit_of_feedback.py all OUT.json [LAST [EXACT]]                             horizons 2 to LAST (24) with 3.5 points for all s and 2.5 points for s = 1; exact up to EXACT (4)
       python check36_limit_of_feedback.py test                                                    F and V against exact rational arithmetic, monotonicity, and a bound that is too small"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import lcm, prod
from fractions import Fraction as Q
import numpy as np
TINY = 1e-12

def walks(a, x, n):
    """law of the net number of wrong reports after 0..n uses: lists of arrays (boxes, 2t+1)"""
    d = [np.ones((len(a), 1))]
    for t in range(n):
        o = d[-1]; z = np.zeros((len(a), 2 * t + 3)); z[:, 1:-1] = (1 - a)[:, None] * o; z[:, 2:] += (a * x)[:, None] * o; z[:, :-2] += (a * (1 - x))[:, None] * o; d.append(z)
    return d

def end(p, e, n):
    """min(likelihood ratio, 1) at net counts -n..n of votes and confirmations"""
    I = np.arange(-n, n + 1); u, v = np.log(p / (1 - p)), np.log((1 - e) / e); return np.exp(np.minimum(I[None, :, None] * u[:, None, None] + I[None, None, :] * v[:, None, None], 0.))

def clean(L): s, p, q, e = L.T; return s, np.minimum(p, 1 - TINY), q, np.maximum(e, TINY)
def fixed(L, n):
    """error of the best fixed schedule of n trials"""
    s, p, q, e = clean(L); g = end(p, e, n); A, B = walks(s, 1 - p, n), walks(q, e, n); best = np.full(len(L), np.inf)
    for k in range(n + 1): best = np.minimum(best, np.einsum("bi,bij,bj->b", A[n - k], g[:, k:2 * n + 1 - k, n - k:n + k + 1], B[k], optimize=True))
    return best / 2

def adaptive(L, n):
    """error of the best adaptive design of n trials (Bellman recursion)"""
    s, p, q, e = clean(L); f = end(p, e, n); c = lambda x: x[:, None, None]; a0, a1, a2, b0, b1, b2 = map(c, (1 - s, s * (1 - p), s * p, 1 - q, q * e, q * (1 - e)))
    for _ in range(n): m = f[:, 1:-1, 1:-1]; f = np.minimum(a0 * m + a1 * f[:, 2:, 1:-1] + a2 * f[:, :-2, 1:-1], b0 * m + b1 * f[:, 1:-1, 2:] + b2 * f[:, 1:-1, :-2])
    return f[:, 0, 0] / 2

UP = np.array([1, 1, 1, 0])                                                # the upper end is the better one for s, p and q, the lower end for e
def corners(X): lo, hi = X[:, :, 0], X[:, :, 1]; return np.where(UP, lo, hi), np.where(UP, hi, lo)

def dominated(X): return (X[:, 2, 0] * (1 - 2 * X[:, 3, 1]) >= X[:, 0, 1] * (2 * X[:, 1, 1] - 1) + 1e-12) & (X[:, 3, 1] <= 1 - X[:, 1, 1] - 1e-12)

def cover(n, c, kind="any", part=0, parts=1, seconds=1e9, batch=3000, leaves=None):
    """bisection of the set of all laws; leaves, if given, collects the accepted boxes with the reason"""
    start = [np.linspace(0, 1, 9), np.linspace(.5, 1, 9), np.linspace(0, 1, 9), np.linspace(0, .5, 9)]; G = [np.stack([a[:-1], a[1:]], 1) for a in start]
    if kind == "one": G[0] = np.array([[1., 1.]])
    I = np.stack(np.meshgrid(*[np.arange(len(g)) for g in G], indexing="ij"), -1).reshape(-1, 4); X = np.stack([G[d][I[:, d]] for d in range(4)], 1)[np.random.default_rng(0).permutation(len(I))[part::parts]]
    stack = [X]; t0 = time.time(); seen = done = 0; tight, smallest = -1., 1.
    def accept(X, why):
        if leaves is not None and len(X): leaves.extend((why, x) for x in X)
        return len(X)
    while stack and time.time() - t0 < seconds:
        X = stack.pop()
        if len(X) > batch: stack.append(X[batch:]); X = X[:batch]
        seen += len(X); o = X[:, 3, 0] > 1 - X[:, 1, 0]; done += accept(X[o], "exchange"); X = X[~o]; o = dominated(X); done += accept(X[o], "dominated"); X = X[~o]
        if not len(X): continue
        bad, good = corners(X); F = fixed(bad, n); o = F < c - 1e-9; done += accept(X[o], "small"); X, bad, good, F = X[~o], bad[~o], good[~o], F[~o]
        if not len(X): continue
        b = F - adaptive(good, n); o = b < c - 1e-9; done += accept(X[o], "gain"); tight = max(tight, float(b[o].max(initial=-1.))); X, bad, good, F = X[~o], bad[~o], good[~o], F[~o]
        if not len(X): continue
        g0 = fixed(good, n); drop = np.stack([F - fixed(np.where(np.arange(4) == d, good, bad), n) + fixed(np.where(np.arange(4) == d, bad, good), n) - g0 for d in range(4)], 1)      # effect of each side at both corners
        d = np.where(drop.max(1) > 1e-9, drop.argmax(1), (X[:, :, 1] - X[:, :, 0]).argmax(1)); k = np.arange(len(X)); mid = X[k, d].mean(1); a, z = X.copy(), X.copy(); a[k, d, 1] = mid; z[k, d, 0] = mid; stack.append(np.concatenate([a, z])); smallest = min(smallest, float((X[k, d, 1] - X[k, d, 0]).min() / 2))
    left = sum(map(len, stack)); return dict(n=n, bound=100 * c, kind=kind, part=part, parts=parts, examined=seen, accepted=done, left=left, largest_accepted=100 * tight, smallest_side=smallest, seconds=round(time.time() - t0, 1), proved=left == 0)

# ---------------------------------------------------------------- the accepted boxes once more, in exact rational arithmetic and with another recursion
def rational(z, n, want):
    """want = "fixed" or "adaptive": the exact error, from the joint probabilities of the counts of right, wrong and silent reports under both signs (integers over one common denominator)"""
    s, p, q, e = z; O = ((s * p, s * (1 - p)), (s * (1 - p), s * p), (1 - s, 1 - s), (q * (1 - e), q * e), (q * e, q * (1 - e)), (1 - q, 1 - q)); D = lcm(*[Q(x).denominator for o in O for x in o])
    P = [[[int(o[sign] * D) ** k for k in range(n + 1)] for o in O] for sign in (0, 1)]
    def value(act):
        @lru_cache(None)
        def f(c):
            t = sum(c)
            if t == n: return min(prod(P[0][j][c[j]] for j in range(6)), prod(P[1][j][c[j]] for j in range(6)))
            return min(sum(f(c[:j] + (c[j] + 1,) + c[j + 1:]) for j in range(3 * i, 3 * i + 3)) for i in act(t))
        return f((0,) * 6)
    return Q(value(lambda t: (0, 1)) if want == "adaptive" else min(value(lambda t, k=k: (int(t < k),)) for k in range(n + 1)), 2 * D ** n)

def volume(X): return sum((Q(float(x[0, 1])) - Q(float(x[0, 0])) or 1) * (Q(float(x[1, 1])) - Q(float(x[1, 0]))) * (Q(float(x[2, 1])) - Q(float(x[2, 0]))) * (Q(float(x[3, 1])) - Q(float(x[3, 0]))) for x in X)
def recheck(n, c, kind, part=0, parts=1):
    """the corners of the boxes are dyadic numbers, so that all comparisons can be exact; the boxes must also have the total volume of the boxes at the start"""
    leaves = []; out = cover(n, c, kind, part, parts, leaves=leaves); assert out["proved"]; c = Q(c).limit_denominator(10 ** 6); F, V, count = lru_cache(None)(lambda z: rational(z, n, "fixed")), lru_cache(None)(lambda z: rational(z, n, "adaptive")), {}
    for why, x in leaves:
        lo, hi = [Q(float(v)) for v in x[:, 0]], [Q(float(v)) for v in x[:, 1]]; bad, good = (lo[0], lo[1], lo[2], hi[3]), (hi[0], hi[1], hi[2], lo[3]); count[why] = count.get(why, 0) + 1
        ok = dict(exchange=lambda: lo[3] > 1 - lo[1], dominated=lambda: lo[2] * (1 - 2 * hi[3]) >= hi[0] * (2 * hi[1] - 1) and hi[3] <= 1 - hi[1], small=lambda: F(bad) < c, gain=lambda: F(bad) - V(good) < c)[why](); assert ok, (why, x)
    size = 8 ** 4 if kind == "any" else 8 ** 3; mine = len(range(part, size, parts)); assert volume([x for _, x in leaves]) == mine * (Q(1, 8) if kind == "any" else 1) * Q(1, 16) * Q(1, 8) * Q(1, 16)
    return dict(out, exact=True, reasons=count)

def job(x): n, c, kind, part, parts, ex = x; return recheck(n, c, kind, part, parts) if ex else cover(n, c, kind, part, parts)
def everything(target, last=24, exact_up_to=4):
    jobs = [(n, c, kind, k, P, n <= exact_up_to) for n in range(last, 1, -1) for kind, c, P in (("any", .035, 256 if n > 16 else 64), ("one", .025, 8)) for k in range(P)]; R = {}; t0 = time.time(); open_parts = {}
    for n, c, kind, k, P, ex in jobs: open_parts[n, kind] = open_parts.get((n, kind), 0) + 1
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for x in pool.map(job, jobs):
            r = R.setdefault("%s %d" % (x["kind"], x["n"]), dict(n=x["n"], kind=x["kind"], bound=x["bound"], parts=0, examined=0, accepted=0, largest_accepted=-1., smallest_side=1., seconds=0., proved=True, exact=True)); r["parts"] += 1; r["proved"] &= x["proved"]; r["exact"] &= x.get("exact", False)
            for k in ("examined", "accepted", "seconds"): r[k] += x[k]
            r["largest_accepted"] = max(r["largest_accepted"], x["largest_accepted"]); r["smallest_side"] = min(r["smallest_side"], x["smallest_side"]); open_parts[x["n"], x["kind"]] -= 1
            if not open_parts[x["n"], x["kind"]]: print("%7.0f s" % (time.time() - t0), json.dumps(r), flush=True)
    ok = all(r["proved"] for r in R.values()) and not any(open_parts.values()) and len(R) == 2 * (last - 1); json.dump(dict(last=last, exact_up_to=exact_up_to, proved=ok, rows=list(R.values())), open(target, "w"), indent=1); print("ALL BOXES ACCEPTED" if ok else "NOT PROVED", "horizons 2 to", last, "boxes", sum(r["accepted"] for r in R.values())); return ok

def test():
    rng = np.random.default_rng(1); worst = 0.
    for _ in range(60):
        n = int(rng.integers(2, 6)); z = [Q(int(rng.integers(1, 101)), 100), Q(int(rng.integers(51, 100)), 100), Q(int(rng.integers(1, 101)), 100), Q(int(rng.integers(1, 50)), 100)]; L = np.array([[float(x) for x in z]]); F, V = rational(z, n, "fixed"), rational(z, n, "adaptive"); worst = max(worst, abs(float(F) - fixed(L, n)[0]), abs(float(V) - adaptive(L, n)[0]))
    assert worst < 1e-13, worst; print("largest difference from exact rational arithmetic in 60 laws: %.1e" % worst)
    for n in (2, 5, 9, 12):
        A = np.stack([rng.random(4000), .5 + .5 * rng.random(4000), rng.random(4000), .5 * rng.random(4000)], 1); B = A.copy(); w = rng.random((4000, 4)) ** 2; B = np.where(UP, A + w * (np.array([1, 1, 1, 0]) - A), A * (1 - w)); assert (fixed(B, n) <= fixed(A, n) + 1e-13).all() and (adaptive(B, n) <= adaptive(A, n) + 1e-13).all() and (adaptive(A, n) <= fixed(A, n) + 1e-13).all()
    print("both errors are monotone in 16,000 random pairs of laws"); L = np.array([[.25514, 1., .75292, .16263], [.67422, .78628, .20483, 0.]]); print("gain at the best laws found by search, 2 and 3 trials: %.4f %.4f points" % tuple(100 * (fixed(L[i:i + 1], n) - adaptive(L[i:i + 1], n))[0] for i, n in enumerate((2, 3))))
    x = cover(2, .031, seconds=8); assert not x["proved"]; print("a bound of 3.1 points at two trials, which is false, is not accepted:", x["left"], "boxes left"); x = recheck(2, .035, "any", 0, 16); print(x); x = recheck(3, .025, "one", 0, 4); print(x); print("PASS")

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "test": test()
    elif a[0] == "all": sys.exit(0 if everything(a[1], *map(int, a[2:])) else 1)
    else:
        f = cover if a[0] == "box" else recheck; x = f(int(a[1]), float(a[2]) / 100, a[3], *map(int, a[4:6]), *map(float, a[6:7])); print(json.dumps(x), flush=True); sys.exit(0 if x["proved"] else 1)
