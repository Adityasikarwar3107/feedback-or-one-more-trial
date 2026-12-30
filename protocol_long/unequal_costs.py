"""What is choosing the next measurement worth if a confirmation costs as much as c votes and a budget can be split in any way?   Exact computations, no simulation.
usage: python unequal_costs.py explore FOLDER OUT.json          (first data, files as in long_runs.py)
       python unequal_costs.py grid GRID.csv OUT.json           (held-out parameter triples)
       python unequal_costs.py final FOLDER OUT.json            (once; files as in long_runs.py final; needs FREEZE.json, see PROTOCOL.md)

A vote costs 1 and compares one quick verdict (m = 1 in the other programs), a confirmation costs c.  A design with budget B can buy any sequence of votes and confirmations whose total cost is at most B.
adaptive B      after every report the better of a vote and a confirmation that can still be paid
fixed B         t confirmations and B - c t votes, all at once, with the best t
worth           the additional budget with which the fixed split first has the error of adaptive B, divided by c: the number of confirmations that feedback is worth
Known laws: every pair has its own designs.  Learned designs: one design for all learning pairs, applied unchanged to the test pairs; groups and test pairs are those of protocol_stopping/stopping.py.
Laws are (s, p, q, e): a vote reports with probability s and is then right with probability p, a confirmation reports with probability q and is then wrong with probability e."""
import collections, csv, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm", "protocol_human", "protocol_stopping")]
import long_runs as R
A, P, LIMIT = R.A, R.P, R.LIMIT
RATIOS, SIZES, MORE, TOL = (3, 5, 9, 15, 25), (4, 8, 16), 4, 1e-11                                 # costs of a confirmation; budgets in confirmations; largest additional budget that is tried; relative tolerance for "less than"

# ---------------------------------------------------------------- known laws
def parts(s, p, q, e):
    """silent weight, weight of either report and half log likelihood ratio of both instruments under the law proportional to the root of the product of the two laws (equation (7) of the Article)"""
    r = 1 - p; return (1 - s, s * (p * r) ** .5, .5 * np.log(p / r) if r > 0 else 0.), (1 - q, q * (e * (1 - e)) ** .5, .5 * np.log((1 - e) / e) if e > 0 else 0.)
def adaptive(z, c, top):
    """least errors of adaptive designs with the budgets 0, ..., top.  V[b] is the least loss with budget b left, on the lattice of net votes and net confirmations that can be reached"""
    (n0, n1, u), (e0, e1, w) = parts(*z); K = [(top - b) // c for b in range(top + 1)]; d, k = np.arange(-top, top + 1)[:, None], np.arange(-K[0], K[0] + 1)[None]; V = {0: np.exp(-abs(d * u + k * w))}; out = [.5]
    for b in range(1, top + 1):
        x, i = V[b - 1], K[b - 1] - K[b]; x = x[:, i:x.shape[1] - i]; v = n0 * x[1:-1] + n1 * (x[:-2] + x[2:])
        if b >= c: y = V.pop(b - c)[c:-c]; i = K[b - c] - K[b] - 1; y = y[:, i:y.shape[1] - i]; v = np.minimum(v, e0 * y[:, 1:-1] + e1 * (y[:, :-2] + y[:, 2:]))
        V[b] = v; out.append(float(v[top - b, K[b]]) / 2)
    return np.array(out)
def walk(zero, one, N):
    """weights of the net number of reports after 0, ..., N uses"""
    x = np.zeros((N + 1, 2 * N + 1)); x[0, N] = 1
    for t in range(N): x[t + 1] = zero * x[t]; x[t + 1, 1:] += one * x[t, :-1]; x[t + 1, :-1] += one * x[t, 1:]
    return x
def fixed(z, c, top):
    """least errors of fixed splits with the budgets 0, ..., top, and the best numbers of confirmations"""
    (n0, n1, u), (e0, e1, w) = parts(*z); T = top // c; d, k = np.arange(-top, top + 1), np.arange(-T, T + 1); F = walk(n0, n1, top) @ np.exp(-abs(d[:, None] * u + k[None] * w)) @ walk(e0, e1, T).T / 2                # errors of (votes, confirmations)
    E = np.full((top + 1, T + 1), np.inf)
    for t in range(T + 1): E[c * t:, t] = F[:top + 1 - c * t, t]
    return E.min(1), E.argmin(1)
def own(z, c, sizes=SIZES, more=MORE):
    """size -> (gain of feedback in percentage points, additional budget with which the fixed split is as good, in votes; error of the fixed split in per cent, its number of confirmations)"""
    top = c * max(sizes); a = adaptive(z, c, top); f, t = fixed(z, c, top + more * c); out = {}
    for g in sizes:
        b = g * c; x = 0 if f[b] <= a[b] * (1 + TOL) else next((i for i in range(1, more * c + 1) if f[b + i] <= a[b] * (1 + TOL)), None); out[g] = (100 * float(f[b] - a[b]) if x != 0 else 0., x, 100 * float(f[b]), int(t[b]))
    return out
def job(arg): info, z, c = arg; return dict(info, c=c, law=list(z), out={str(k): v for k, v in own(z, c).items()})

def summary(X, title):
    """how often feedback helps, by how much, and how much additional budget replaces it"""
    out = {}
    for c in sorted({r["c"] for r in X}) + [None]:
        Y = [r for r in X if c is None or r["c"] == c]
        for g in map(str, SIZES):
            H = [r["out"][g] for r in Y if r["out"][g][1] != 0]; w = np.array([MORE if x[1] is None else x[1] / r["c"] for r, x in ((r, r["out"][g]) for r in Y) if x[1] != 0]); d = out["%s, budget %s" % ("all" if c is None else "c = %d" % c, g)] = dict(cases=len(Y), helps=len(H))
            if H: d.update(largest_gain=max(x[0] for x in H), median_gain=float(np.median([x[0] for x in H])), enough={str(t): float(np.mean(w <= t + 1e-9)) for t in (.5, 1, 2)}, median_worth=float(np.median(w)), largest_worth=float(w.max()), not_replaced=sum(x[1] is None for x in H))
            print("%-34s %-8s budget %2s c | cases %5d, feedback helps %5d" % (title, "all" if c is None else "c = %d" % c, g, len(Y), len(H)) + ("" if not H else " | gain median %.3f largest %.2f | additional budget at most c/2 %.1f%%, c %.1f%%, 2c %.1f%% | median %.2f c, largest %.2f c%s" % (d["median_gain"], d["largest_gain"], 100 * d["enough"]["0.5"], 100 * d["enough"]["1"], 100 * d["enough"]["2"], d["median_worth"], d["largest_worth"], ", more than %d c in %d" % (MORE, d["not_replaced"]) if d["not_replaced"] else "")), flush=True)
    return out

def grid(path):
    """the held-out parameter triples without a dominant instrument, with votes that always arrive and with votes that are silent in one fifth of the cases"""
    Z = sorted({tuple(float(Fraction(r[k])) for k in "pqe") for r in csv.DictReader(open(path, newline=""))}); out = {}
    with ProcessPoolExecutor() as pool:
        for s in (1., .8): X = list(pool.map(job, [(dict(), (s, p, q, e), c) for p, q, e in Z if e < 1 - p for c in RATIOS], chunksize=16)); out["s = %g" % s] = dict(summary=summary(X, "s = %g" % s), rows=X)
    return out

# ---------------------------------------------------------------- learned designs: one design for all learning pairs, applied unchanged to the test pairs
def split(Z, Y, c, B, only=None):
    """best number of confirmations for the laws of Z with the budget B (or only the numbers `only`); number, errors for the laws of Y"""
    best = None
    for t in range(B // c + 1) if only is None else only:
        up, dn = Z.both(B - c * t, t); w = np.outer(R.ways(B - c * t), R.ways(t)); f = float((w * np.minimum(up, dn)).sum() / 2)
        if best is None or f < best[0] - 1e-15: best = f, t, w * P.decide(up, dn)
    f, t, H = best; return t, Y.add(B - c * t, t, H), f
def learned(Z, Y, c, B):
    """errors for the laws of Y of the adaptive design with budget B that is best for the laws of Z; value there.  A state is the numbers of right, wrong and silent votes and confirmations"""
    end = [(lambda up, dn: (np.minimum(up, dn) / 2, P.decide(up, dn)))(*Z.both(B - c * t, t)) for t in range(B // c + 1)]; act, below = {}, {}
    for v in range(B, -1, -1):
        now = {}
        for t in range((B - v) // c, -1, -1):
            if v + c * t == B: now[t] = end[t][0]; continue
            x = R.rows(below[t], R.succ(v))
            if t + 1 in now: y = R.cols(now[t + 1], R.succ(t)); act[v, t] = a = y < x * (1 - 1e-12); x = np.where(a, y, x)
            now[t] = x
        below = now
    out, votes = 0., {0: np.ones((1, 1))}
    for v in range(B + 1):
        new, tests = {}, None
        for t in range((B - v) // c + 1):
            h = (R.rows(np.pad(votes[t], ((0, 1), (0, 0))), R.pred(v)) if v else votes[t]) if t in votes else np.zeros((len(R.layer(v)), len(R.layer(t))))
            if tests is not None: h = h + R.cols(np.pad(tests, ((0, 0), (0, 1))), R.pred(t))
            tests = None
            if v + c * t == B: out = out + Y.add(v, t, h * end[t][1]); continue
            if (v, t) in act: a = act[v, t]; tests = np.where(a, h, 0.); h = np.where(a, 0., h)
            new[t] = h
        votes = new
    return out, float(below[0][0, 0])
LEARNED = (4, 8)                                                                                     # budgets in confirmations
def budgets(c): return np.arange(2 * c, max(LEARNED) * c + MORE * c + 1, max(1, c // 5))
def setting(arg):
    """name, c, [(learning rows, test rows), ...] -> exact errors in per cent for every test pair"""
    name, c, pieces = arg; T = budgets(c); who, F, G, O, use = [], [], [], [], []
    for a, b in pieces:
        Z, Y = R.Laws([A.law(r, 1) for r in a], P.FLOOR), R.Laws([A.law(r, 1) for r in b]); who += [(r["a"], r["b"]) for r in b]; x = [split(Z, Y, c, int(B)) for B in T]; F.append(np.stack([v[1] for v in x], 1)); use.append([int(v[0]) for v in x])
        G.append(np.stack([learned(Z, Y, c, g * c)[0] for g in LEARNED], 1)); O.append(np.stack([split(Z, Y, c, g * c, (0, g))[1] for g in LEARNED], 1))
    return dict(name=name, c=c, who=who, use=use, fixed=100 * np.concatenate(F), adaptive=100 * np.concatenate(G), single=100 * np.concatenate(O))
def compare(X, title):
    """means over the settings with 95% intervals over models or systems"""
    who = X[0]["who"]; assert all(x["who"] == who for x in X); W = P.weights(who); out = dict(title=title, settings=len(X), pairs=len(who))
    for i, g in enumerate(LEARNED):
        at = [int(np.flatnonzero(budgets(x["c"]) == g * x["c"])[0]) for x in X]; more = [int(np.flatnonzero(budgets(x["c"]) == (g + 1) * x["c"])[0]) for x in X]; f, f1, a, o = ([W @ v for v in V] for V in ([x["fixed"][:, j] for x, j in zip(X, at)], [x["fixed"][:, j] for x, j in zip(X, more)], [x["adaptive"][:, i] for x in X], [x["single"][:, i] for x in X]))
        path = [W @ x["fixed"] for x in X]; w = [R.reach(E, np.broadcast_to(budgets(x["c"]).astype(float), E.shape), b, budgets(x["c"])[-1]) / x["c"] - g for x, E, b in zip(X, path, a)]; m = lambda V: np.mean(V, 0)
        d = out["budget %d" % g] = dict(adaptive=P.ci(m(a)), fixed=P.ci(m(f)), one_more=P.ci(m(f1)), single=P.ci(m(o)), gain=P.ci(m(f) - m(a)), against_one_more=P.ci(m(a) - m(f1)), mixing=P.ci(m(o) - m(f)), worth=P.ci(m(w)), per_setting=[dict(name=x["name"], c=x["c"], adaptive=float(b[0]), fixed=float(e[0]), one_more=float(h[0]), single=float(k[0]), worth=float(z[0]), confirmations=[u[j] for u in x["use"]]) for x, b, e, h, k, z, j in zip(X, a, f, f1, o, w, at)])
        print("%-45s budget %d c | adaptive %s fixed %s gain %s | worth %s c | adaptive minus fixed with one more %s | better single instrument minus fixed %s" % (title, g, *(P.text(d[k]) for k in ("adaptive", "fixed", "gain", "worth", "against_one_more", "mixing"))), flush=True)
        for z in d["per_setting"]: print("    %-28s c %2d adaptive %.2f fixed %.2f one more %.2f single %.2f worth %.2f c, confirmations %s" % tuple(z.values()))
    return out

def run(G):
    """G: title -> group -> [(learning rows, test rows), ...]; known laws for all rows of the human ratings and the test rows of the judges"""
    out = {}
    with ProcessPoolExecutor() as pool:
        for title, parts_ in G.items():
            t = time.time(); out[title] = dict(learned=compare(list(pool.map(setting, [(k, c, p) for k, p in parts_.items() for c in RATIOS])), title)); print("    seconds %.0f" % (time.time() - t), flush=True)
            if title.endswith(LIMIT): continue
            rows = [r for p in parts_.values() for a, b in p for r in (a + b if title in ("translations", "summaries") else b)]; Z = [(dict(group=r["group"], a=r["a"], b=r["b"]), A.law(r, 1)) for r in rows]; X = list(pool.map(job, [(i, z, c) for i, z in Z if A.S.verdict(*z)[0] != "outside" for c in RATIOS], chunksize=8)); out[title].update(known=summary(X, title), rows=X, pairs=len(rows), misleading=sum(A.S.verdict(*z)[0] == "outside" for _, z in Z)); print("    pairs %d, votes that mislead %d, seconds %.0f" % (len(rows), out[title]["misleading"], time.time() - t), flush=True)
    return out

def decisions(out):
    """the predictions on prices in PROTOCOL.md; budgets of eight confirmations"""
    known, new = lambda k: out[k]["known"]["all, budget 8"], lambda k: out[k]["learned"]["budget 8"]
    return R.judge(dict(K1_the_price_of_one_more_confirmation_replaces_feedback_in_95_per_cent=lambda k: known(k)["helps"] > 0 and known(k)["enough"]["1"] >= .95, K2_learned_feedback_errs_more_than_one_more_confirmation=lambda k: new(k)["against_one_more"]["ci"][0] > 0,
                        K3_learned_feedback_gains_less_than_half_a_point=lambda k: new(k)["gain"]["ci"][1] < .5, K4_the_best_common_adaptive_design_errs_more_than_one_more_confirmation=lambda k: new(k + LIMIT)["against_one_more"]["ci"][0] > 0))
def final(folder, target): out = run(R.frozen(folder, target)); out["decisions"] = decisions(out); print("DECISIONS", json.dumps(out["decisions"], indent=1), flush=True); return out

if __name__ == "__main__":
    t = time.time(); what, source, target = sys.argv[1:4]; json.dump(grid(source) if what == "grid" else final(source, target) if what == "final" else run(R.first(source)), open(target, "w")); print("seconds %.0f" % (time.time() - t))
