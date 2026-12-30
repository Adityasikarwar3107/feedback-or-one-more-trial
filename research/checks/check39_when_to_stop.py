"""Proposition 19.18 (when to stop): a fixed schedule whose decision is settled can stop.  T is the first trial after which the remaining ones cannot change the decision (T = n if there is none).
one     n times one instrument that reports with probability s and errs with conditional probability at most e, edge E = s(1-2e): (n - 2e/(1-2e))/(1+E) <= mean of T at the constant ceiling, and
        the largest mean over all history-dependent error laws in [0, e] is at most (n+2)/(1+E); exact rational arithmetic, backward induction over the net number of right reports
mixed   n-1 confirmations followed by one vote, e < r: largest mean at most (n+1)/(1+q(1-2e)); the decision of the stopped schedule equals that of the full one on every path (enumeration, n <= 6)
table   mean of T for the schedules of Table 1 with eight trials, and the share of the trials that remains at longer horizons next to 1/(1+E)
usage: python check39_when_to_stop.py one SEED | mixed SEED | table | all        (`all` writes check39_when_to_stop.json; a few seconds)"""
import itertools, json, os, random, sys
from fractions import Fraction as F
HERE = os.path.dirname(os.path.abspath(__file__))


def mean(n, s, e, worst=False, last=None):
    """mean of T for n trials of one instrument (last=None), or for n-1 of them and then one vote that is needed only if the net count is 0 (last=1); worst: nature picks each error in [0, e]"""
    k = n - (last or 0); V = {x: (F(last or 0) if x == 0 else F(0)) if isinstance(s, F) else float((last or 0) if x == 0 else 0) for x in range(-k, k + 1)}
    for t in range(k - 1, -1, -1):
        new = {}
        for x in range(-t, t + 1):
            if abs(x) > k - t: new[x] = V[x] * 0; continue
            f = lambda err: 1 + s * ((1 - err) * V[x + 1] + err * V[x - 1]) + (1 - s) * V[x]
            new[x] = max(f(e), f(e * 0)) if worst else f(e)
        V = new
    return V[0]


def one(seed, draws=400):
    rng = random.Random(seed); slack = []
    for _ in range(draws):
        d = rng.choice((7, 20, 97)); s = F(rng.randint(1, d), d); e = F(rng.randint(0, d - 1), 2 * d); n = rng.randint(1, 14); E = s * (1 - 2 * e); a, b = mean(n, s, e), mean(n, s, e, True)
        assert (n - 2 * e / (1 - 2 * e)) / (1 + E) <= a <= b <= (n + 2) / (1 + E), (n, s, e); slack.append(float((n + 2) / (1 + E) - b))
    print("one: PASS", draws, "random instruments, smallest and largest distance to the bound %.4f %.4f" % (min(slack), max(slack)), flush=True); return dict(draws=draws, smallest=min(slack), largest=max(slack))


def mixed(seed, draws=400):
    rng = random.Random(seed); paths = 0
    for _ in range(draws):
        d = rng.choice((7, 20, 97)); q = F(rng.randint(1, d), d); e = F(rng.randint(0, d - 1), 2 * d); n = rng.randint(2, 14); a, b = mean(n, q, e, last=1), mean(n, q, e, True, last=1); assert a <= b <= (n + 1) / (1 + q * (1 - 2 * e)), (n, q, e)
    for n in range(2, 7):                                                      # a flag outweighs a vote: the sign of the net flags decides, the vote only if it is zero
        for y in itertools.product((1, -1, 0), repeat=n - 1):
            for v in (1, -1):
                end = sum(y) or v; x, k = 0, n - 1
                for t in range(k + 1):
                    if abs(x) > k - t: assert (x > 0) == (end > 0); break
                    if t < k: x += y[t]
                paths += 1
    print("mixed: PASS", draws, "random laws,", paths, "paths decided as by the full schedule", flush=True); return dict(draws=draws, paths=paths)


def table():
    out = []
    for name, s, e, last in (("confirmations only, q=0.5, e=0.05", .5, .05, None), ("one vote and confirmations, q=0.3, e=0.05", .3, .05, 1), ("votes only, p=0.7", 1., .3, None), ("votes only, p=0.9", 1., .1, None)):
        E = s * (1 - 2 * e); r = dict(schedule=name, edge=E, limit=1 / (1 + E), mean={n: mean(n, s, e, last=last) for n in (8, 9, 16, 64, 256)}); r["bound"] = {n: (n + (1 if last else 2)) / (1 + E) for n in r["mean"]}; out.append(r)
        print("table:", name, "| edge %.3f" % E, "| mean number of trials", " ".join("%d: %.2f (at most %.2f)" % (n, r["mean"][n], r["bound"][n]) for n in r["mean"]), "| share at 256 %.3f, limit %.3f" % (r["mean"][256] / 256, r["limit"]), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    if a[0] == "all": json.dump(dict(one=one(1), mixed=mixed(1), table=table()), open(os.path.join(HERE, "check39_when_to_stop.json"), "w"), indent=1); print("PASS")
    else: {"one": lambda: one(int(a[1])), "mixed": lambda: mixed(int(a[1])), "table": table}[a[0]](); print("PASS")
