"""Should the next measurement depend on earlier outcomes, or can the schedule be fixed in advance?

A vote reports the better option with probability p.  A confirmation answers with probability q and is then wrong with probability
at most e.  Every trial is one vote or one confirmation.  By Theorem 2 of the article there is a critical availability q_c(p,e).  If q is
at least q_c, the schedule can be fixed in advance without loss, for any number of trials.  If q is smaller, reacting to earlier
outcomes lowers the worst-case error at every even number of trials from four, even if all trials but the last two are fixed in advance and
run at once.  Votes may also end in a tie (option --ties).  Then, by Corollary 1, feedback helps at any number of trials from two unless one
instrument dominates, and if q is at least (1 - ties) q_c the best design asks for votes until one is not a tie and then only for
confirmations.  By Supplementary Proposition 2.17 (19.17 in the technical report) a few more trials, all run at once, are then at least as good as every adaptive design.
A schedule whose trials run one after the other can stop as soon as the remaining ones cannot change the decision (Proposition 19.18 of the technical report).
If a comparison may stop at any time (option --error), one instrument and a lead at which to stop are enough: choosing between the instruments
saves at most a bounded number of trials, however small the error has to be (Supplementary Proposition 2.19, 19.19 in the report).
All decisions are made in exact arithmetic.

  python feedback_rule.py P Q E                      verdict and critical availability
  python feedback_rule.py P Q E -n 8                 also the best designs for 8 trials and their errors
  python feedback_rule.py P Q E -n 8 --policy        also the adaptive rule, state by state
  python feedback_rule.py P Q E --ties 0.3           a vote is a tie with probability 0.3 and otherwise right with probability P
  python feedback_rule.py P Q E -m 5                 one trial buys the majority of 5 independent votes (or ratings, with --ties) or one confirmation
  python feedback_rule.py P Q E --error 0.05         also the instrument and the lead at which to stop if the comparison may stop at any time
  python feedback_rule.py --pilot 88 120 60 14 1     P, Q, E from a labelled pilot: 88 of 120 votes right, 60 confirmations, 14 answers, 1 wrong
P, Q and E may be decimals or fractions such as 7/10.  With --pilot, P is a lower and E an upper confidence bound (jointly 95%); by
Theorem 1 the designs then protect against every instrument at least this reliable.  Leave tied votes out of the pilot and give their share
with --ties.  Only the Python standard library is needed.
The program every_horizon.py says with how many more trials a fixed schedule replaces feedback for every number of trials at once.
As a module:  from feedback_rule import verdict, gains_at, designs, additional_trials, one_round, settled, until_lead        (s=1-ties)
"""
import argparse, math
from fractions import Fraction as F
from functools import lru_cache

# ------------------------------------------------------------------------------------------------ Theorem 2
def _conditions(p, q, e):
    """signs of the three conditions: C2 is q>=q_2, and under C2 the conditions C1 and C3 are q>=q_1 and q>=q_3 (Supplementary Lemma 2.11, 19.11 in the report)"""
    r = 1 - p; lam, mu = p / r, (1 - e) / e; al = 1 - e - e * lam; de = max(p * lam / mu - r, 0); k = lam ** 2 / mu
    c2 = q * e * (lam - 1) >= de
    c1 = (e * (1 - e) * (lam - 1) - al) * q ** 2 + (al + p * (1 - 2 * e) - (1 - e) * de) * q >= p * (p - r)
    c3 = k <= 1 or e * (al - lam + 1) * q ** 2 + (e * (lam - 1) + de + r * (1 - e - e * k)) * q >= de + r * (p - r * k)
    return c1, c2, c3

def critical(p, e):
    """the critical availability q_c(p,e) as a floating-point number, for e < 1-p"""
    p, e = float(p), float(e); r = 1 - p; lam, mu = p / r, (1 - e) / e; al = 1 - e - e * lam; de = max(p * lam / mu - r, 0); k = lam ** 2 / mu
    def root(a, b, c): return 2 * c / (b + math.sqrt(b * b + 4 * a * c))
    q = [root(e * (1 - e) * (lam - 1) - al, al + p * (1 - 2 * e) - (1 - e) * de, p * (p - r)), de / (e * (lam - 1))]
    if k > 1: q.append(root(e * (al - lam + 1), e * (lam - 1) + de + r * (1 - e - e * k), de + r * (p - r * k)))
    return max(q)

def verdict(p, q, e, s=1):
    """returns a dictionary: regime, answer ("never" or "helps"), reason, critical (q_c, times s if votes can be silent), edge (edge of a confirmation
    divided by that of a vote), strength (votes per flag) and lead (break-even lead in votes); for s < 1 also waiting (is it optimal to ask for votes
    until one arrives and then only for confirmations?) and exchanged (True if the confirmation errs more often than the vote, so that they swap roles)"""
    if F(s) != 1: return _verdict_ties(*(F(x) for x in (p, q, e, s)))
    p, q, e = F(p), F(q), F(e); r = 1 - p
    if not (F(1, 2) < p < 1 and 0 < q <= 1 and 0 < e < F(1, 2)): raise ValueError("need 1/2 < p < 1, 0 < q <= 1 and 0 < e < 1/2")
    lam, mu = p / r, (1 - e) / e; out = dict(strength=math.log(mu) / math.log(lam), lead=None, critical=None, edge=float(q * (1 - 2 * e) / (p - r)))
    if e >= r: return dict(out, regime="votes dominate", answer="never", reason="a flag is no more reliable than a vote: use votes only")
    out["critical"] = critical(p, e)
    if q * (1 - 2 * e) >= p - r: return dict(out, regime="confirmations dominate", answer="never", reason="a confirmation has at least the edge of a vote: use confirmations only")
    out.update(regime="neither dominates", lead=math.log((p - q * (1 - e)) / (r - q * e)) / math.log(lam))
    if all(_conditions(p, q, e)): return dict(out, answer="never", reason="confirmations are at least as available as q_c: one vote, otherwise confirmations")
    return dict(out, answer="helps", reason="confirmations are less available than q_c")

def _verdict_ties(p, q, e, s):
    """Corollary 1: a vote arrives with probability s < 1"""
    r = 1 - p
    if not (F(1, 2) < p < 1 and 0 < q <= 1 and 0 < e < F(1, 2) and 0 < s < 1): raise ValueError("need 1/2 < p < 1, 0 < q <= 1, 0 < e < 1/2 and ties below 1")
    out = dict(strength=math.log((1 - e) / e) / math.log(p / r), lead=None, critical=None, edge=float(q * (1 - 2 * e) / (s * (p - r))), waiting=False, exchanged=False)
    if e >= r and q <= s: return dict(out, regime="votes dominate", answer="never", reason="a confirmation answers no more often and errs no less often than a vote: use votes only")
    if e <= r and q * (1 - 2 * e) >= s * (p - r): return dict(out, regime="confirmations dominate", answer="never", reason="a confirmation has at least the edge of a vote: use confirmations only")
    if e > r: return dict(verdict(1 - e, s, r, q), exchanged=True)                    # the vote is the more reliable but rarer instrument
    ok = all(_conditions(p, q / s, e)); return dict(out, regime="neither dominates", answer="helps", waiting=ok, critical=float(s) * critical(p, e),
        reason="votes can end in a tie and neither instrument dominates")

def last_vote_horizon(p, q, e, top=25):
    """the largest odd n <= top for which votes alone are optimal (1 if there is none from three on).  It never exceeds (h+1)/(h-1)."""
    p, q, e = F(p), F(q), F(e); r = 1 - p; lam, mu = p / r, (1 - e) / e; h = math.log(mu) / math.log(lam)
    top = min(top, int((h + 1) / (h - 1) + 1e-9)) if h > 1 else top; top -= 1 - top % 2
    def d(i, j):
        x = lam ** i * mu ** j; y = max(x, 1 / x); return min(1, x) * (q * max(1 - e - e * y, 0) - max(p - r * y, 0))
    D = [None, {(i, j): d(i, j) for i in range(-top, top + 1) for j in range(-top + abs(i), top - abs(i) + 1)}]
    for t in range(2, top + 1):                                                     # the advantage recursion of the article (Methods)
        g, m = D[-1], top + 1 - t
        D.append({(i, j): q * e * max(g[i, j + 1], 0) + q * (1 - e) * max(g[i, j - 1], 0) + (1 - q) * max(g[i, j], 0) + r * min(g[i + 1, j], 0) + p * min(g[i - 1, j], 0)
                  for i in range(-m, m + 1) for j in range(-m + abs(i), m - abs(i) + 1)})
    n = 1
    while n + 2 <= top and all(D[t][i, 0] <= 0 for t in range(1, n + 3) for i in range(n + 3 - t) if (n + 2 - t - i) % 2 == 0): n += 2
    return n

def gains_at(p, q, e, n, s=1):
    """does feedback strictly lower the worst-case error with n trials?"""
    if F(s) != 1:
        v = verdict(p, q, e, s); return gains_at(1 - F(e), s, 1 - F(p), n) if v["exchanged"] and F(q) == 1 else v["answer"] == "helps" and n >= 2
    if verdict(p, q, e)["answer"] == "never" or n <= 2: return False
    if n % 2 == 0: return True
    c1, c2, _ = _conditions(F(p), F(q), F(e)); return (n > 3 or not (c1 and c2)) and last_vote_horizon(p, q, e, n) < n

# ------------------------------------------------------------------------------------------------ designs for n trials
def designs(p, q, e, n, exact=None, s=1):
    """errors of the best fixed design, of the best adaptive design, of the best design in which only the last two trials react to the data and
    of the rule "votes until one arrives, then confirmations".  Exact fractions by default up to 12 trials, floating point beyond."""
    exact = n <= 12 if exact is None else exact; num = F if exact else float; p, q, e, s = (num(F(x)) for x in (p, q, e, s)); r = 1 - p
    lp = [math.log(z) for z in (p, r, 1 - e, e)]; half = num(1) / 2; eps = 0 if exact else 1e-15
    @lru_cache(None)
    def post(i, j):
        """posterior probability that the option in front is the better one, for net votes i and net flags j"""
        if exact: a = p ** max(i, 0) * r ** max(-i, 0) * (1 - e) ** max(j, 0) * e ** max(-j, 0); b = r ** max(i, 0) * p ** max(-i, 0) * e ** max(j, 0) * (1 - e) ** max(-j, 0); return a / (a + b)
        return 1 / (1 + math.exp(-max(-700, min(700, i * (lp[0] - lp[1]) + j * (lp[2] - lp[3])))))
    def after(i, j, V):
        w = post(i, j); up, fl = w * p + (1 - w) * r, w * (1 - e) + (1 - w) * e
        return (1 - s) * V[i, j] + s * (up * V[i + 1, j] + (1 - up) * V[i - 1, j]), (1 - q) * V[i, j] + q * (fl * V[i, j + 1] + (1 - fl) * V[i, j - 1])
    end = {(i, j): min(post(i, j), 1 - post(i, j)) for i in range(-n, n + 1) for j in range(-n + abs(i), n - abs(i) + 1)}
    V, rule = dict(end), {}
    for t in range(1, n + 1):
        W = {}
        for i in range(-(n - t), n - t + 1):
            for j in range(-(n - t) + abs(i), n - t - abs(i) + 1):
                a, b = after(i, j, V); W[i, j] = min(a, b); rule[t, i, j] = "either" if abs(a - b) <= eps else "vote" if a < b else "confirmation"
        V = W
        if t == min(2, n): two = W
    late = []
    for a in range(max(n - 1, 1)):                                                # a votes and n-2-a confirmations at once, then the last two trials one by one
        U = two
        for t in range(3, n + 1):
            U = {(i, j): after(i, j, U)[0 if t - 2 <= a else 1] for i in range(-(n - t), n - t + 1) for j in range(-(n - t) + abs(i), n - t - abs(i) + 1)}
        late.append(U[0, 0])
    a = next(a for a, x in enumerate(late) if x <= min(late) + eps)
    fixed = []
    for k in range(n + 1):                                                        # k confirmations and n-k votes; the order is irrelevant
        U = dict(end)
        for t in range(1, n + 1):
            U = {(i, j): after(i, j, U)[1 if t <= k else 0] for i in range(-(n - t), n - t + 1) for j in range(-(n - t) + abs(i), n - t - abs(i) + 1)}
        fixed.append(U[0, 0])
    best = min(fixed); k = next(k for k, x in enumerate(fixed) if x <= best + eps)
    U, wait = {j: end[1, j] for j in range(1 - n, n)}, (1 - s) ** n * half                                 # the first vote arrives with t trials left, then confirmations
    for t in range(n):
        wait += (1 - s) ** (n - 1 - t) * s * U[0]; f = {j: post(1, j) * (1 - e) + (1 - post(1, j)) * e for j in U}
        U = {j: (1 - q) * U[j] + q * (f[j] * U[j + 1] + (1 - f[j]) * U[j - 1]) for j in U if j - 1 in U and j + 1 in U}
    return dict(waiting_error=wait, n=n, confirmations=k, votes=n - k, fixed_error=best, adaptive_error=V[0, 0], gain=best - V[0, 0], rule=rule,
                last_two=dict(votes=a, confirmations=max(n - 2, 0) - a, error=late[a]))

def _net(up, down, count, one):
    """distributions of the net number of reports for the better option after 0, 1, ..., count uses of an instrument"""
    out = [{0: one}]
    for _ in range(count):
        new = {}
        for i, x in out[-1].items():
            for step, w in ((1, up), (-1, down), (0, 1 - up - down)):
                if w: new[i + step] = new.get(i + step, 0) + x * w
        out.append(new)
    return out

def _error(V, C): return sum(min(x * y, V.get(-i, 0) * C.get(-j, 0)) for i, x in V.items() for j, y in C.items()) / 2

def fixed_error(p, q, e, n, s=1, exact=None):
    """worst-case error of the best schedule of n trials that is fixed in advance"""
    exact = n <= 24 if exact is None else exact; num = F if exact else float; p, q, e, s = (num(F(x)) for x in (p, q, e, s)); V, C = _net(s * p, s * (1 - p), n, num(1)), _net(q * (1 - e), q * e, n, num(1))
    return min(_error(V[a], C[n - a]) for a in range(n + 1))

def one_round(p, q, e, s, most=40):
    """If it is optimal to ask for votes until one arrives and then only for confirmations (verdict(...)["waiting"]): the smallest k that passes condition (i) of Supplementary Proposition 2.17 (19.17 in the report).
    For every n > k, k votes and n confirmations run at once are then at least as good as every adaptive design with n trials.  None if no k up to `most` passes"""
    if not verdict(p, q, e, s).get("waiting"): raise ValueError("the proposition needs votes that can tie and an optimal waiting rule")
    p, q, e, s = (F(x) for x in (p, q, e, s)); C = _net(q * (1 - e), q * e, most + 1, F(1)); one = {1: p, -1: 1 - p}; V = None; after = []              # after[j-1]: error after one vote that has arrived and j confirmations
    for k in range(1, most + 1):
        V = V or _net(s * p, s * (1 - p), most, F(1)); after.append(_error(one, C[k])); bound = sum(s * (1 - s) ** (t - 1) * after[k - t] for t in range(1, k + 1)) + (1 - s) ** k * (1 - p)
        if _error(V[k], C[k + 1]) <= bound: return k

def additional_trials(p, q, e, n, s=1, adaptive=None):
    """smallest number of additional trials with which a schedule fixed in advance is at least as good as the best adaptive design with n trials
    (never more than n, because n uses of each instrument contain every adaptive design; Theorem 4 describes long horizons)"""
    exact = n <= 12; ad = designs(p, q, e, n, exact=exact, s=s)["adaptive_error"] if adaptive is None else adaptive
    return next(m for m in range(n + 1) if fixed_error(p, q, e, n + m, s, exact) <= ad + (0 if exact else 1e-13 * ad))

def best_schedule(p, q, e, n, s=1):
    """numbers of confirmations and votes in the best schedule of n trials that is fixed in advance (floating point; the smallest number of votes among equals)"""
    p, q, e, s = (float(x) for x in (p, q, e, s)); V, C = _net(s * p, s * (1 - p), n, 1.), _net(q * (1 - e), q * e, n, 1.); f = [_error(V[a], C[n - a]) for a in range(n + 1)]; a = next(a for a in range(n + 1) if f[a] <= min(f) + 1e-14); return n - a, a

def settled(p, q, e, confirmations, votes, s=1):
    """A fixed schedule that is run one trial after the other can stop, with the same decision, as soon as the remaining trials cannot change it (Proposition 19.18 of the technical report).
    Returns the better of the two orders (what comes first) and the mean number of trials that are carried out, for errors at their largest values"""
    p, q, e, s = (float(x) for x in (p, q, e, s)); u = math.log(p / (1 - p)); v = math.log((1 - e) / e) if e else math.inf; best = None
    for first in ("confirmations", "votes"):
        order = "C" * confirmations + "V" * votes; order = order if first == "confirmations" else order[::-1]; W, mean = {(0, 0): 1.}, 0.
        for t, kind in enumerate(order):
            b = order.count("C", t); a = len(order) - t - b; new = {}
            for (i, j), w in W.items():
                if (j and not e) or abs(i * u + (j * v if j else 0)) > a * u + (b * v if b else 0) + 1e-12: continue
                mean += w
                for step, x in ((1, s * p), (-1, s * (1 - p)), (0, 1 - s)) if kind == "V" else ((1, q * (1 - e)), (-1, q * e), (0, 1 - q)):
                    if x > 0: k = (i + step, j) if kind == "V" else (i, j + step); new[k] = new.get(k, 0.) + w * x
            W = new
        if best is None or mean < best[1] - 1e-12: best = first, mean
    return best

def until_lead(p, q, e, error, s=1):
    """A comparison that may stop at any time (Supplementary Proposition 2.19, 19.19 in the report): use one instrument and stop as soon as one option leads by k reports.
    For both instruments the smallest lead k whose error 1/(1+rho^k), rho the odds of a correct report, is at most `error`; the mean number of trials at these values (`mean`) and its largest value for
    every instrument that is at least as reliable (`most`).  `use` is the instrument with the smaller mean, `least` a mean number that no design with this error can go below, however adaptive"""
    p, q, e, s, error = (float(x) for x in (p, q, e, s, error)); d = lambda z: (1 - 2 * z) * math.log((1 - z) / z); out = {}
    if not (0 < error < .5 and .5 < p < 1 and 0 < e < .5 and q > 0 and s > 0): raise ValueError("need 1/2 < p < 1, 0 < e < 1/2 and an error between 0 and 1/2")
    for name, a, x in (("votes", s, 1 - p), ("confirmations", q, e)):
        h, edge = math.log((1 - x) / x), a * (1 - 2 * x); k = max(1, math.ceil(math.log((1 - error) / error) / h - 1e-9)); z = 1 / (1 + math.exp(k * h)); out[name] = dict(lead=k, error=z, mean=k * (1 - 2 * z) / edge, most=k / edge, least=d(error) / (edge * h))
    return dict(out, use=min(("votes", "confirmations"), key=lambda i: out[i]["mean"]), least=min(out[i]["least"] for i in ("votes", "confirmations")))

def at_once(p, q, e, error, s=1, most=400):
    """smallest number of trials with which some schedule that is fixed in advance and sent at once has a worst-case error of at most `error` (floating point); None if `most` trials are not enough"""
    p, q, e, s = (float(x) for x in (p, q, e, s)); u, v = math.log(p / (1 - p)), math.log((1 - e) / e); top = 8
    def wrong(V, C, b):                                                               # error of the likelihood decision for these distributions of net votes and net confirmations
        low, x = [0.], 0.
        for j in range(-b, b + 1): x += C.get(j, 0.); low.append(x)
        out = 0.
        for i, w in V.items():
            t = -i * u / v; j = math.ceil(t - 1e-9); half = C.get(j, 0.) / 2 if abs(t - j) <= 1e-9 else 0.; out += w * (low[min(max(j + b, 0), 2 * b + 1)] + half)
        return out
    while True:
        V, C = _net(s * p, s * (1 - p), top, 1.), _net(q * (1 - e), q * e, top, 1.); f = lambda n: any(wrong(V[n - b], C[b], b) <= error * (1 + 1e-12) for b in range(n + 1))
        if f(top) or top == most: break
        top = min(2 * top, most)
    if not f(top): return None
    lo, hi = 0, top
    while hi - lo > 1: mid = (lo + hi) // 2; lo, hi = (lo, mid) if f(mid) else (mid, hi)
    return hi

def majority(p, m, s=1):
    """accuracy of the majority of m votes; with s < 1 (each vote arrives with probability s) the pair (rate at which the majority is not a tie, its accuracy)"""
    p, s = F(p), F(s)
    if m < 1 or s == 1 and m % 2 == 0: raise ValueError("m must be odd, or votes must be able to tie")
    if s == 1: return sum(math.comb(m, k) * p ** k * (1 - p) ** (m - k) for k in range(m // 2 + 1, m + 1))
    f = lambda a, b: math.comb(m, a) * math.comb(m - a, b) * (s * p) ** a * (s * (1 - p)) ** b * (1 - s) ** (m - a - b)
    up = sum(f(a, b) for a in range(m + 1) for b in range(min(a, m - a + 1))); down = sum(f(a, b) for b in range(m + 1) for a in range(min(b, m - b + 1))); return up + down, up / (up + down)

def pilot(right, votes, confirmations, answers, wrong, level=.95):
    """(p, q, e): a lower bound for p and an upper bound for e (Clopper-Pearson, jointly at the given level) and the observed rate of answers"""
    if not (0 <= right <= votes and 0 <= wrong <= answers <= confirmations and votes and answers): raise ValueError("the pilot counts are inconsistent")
    def lower(k, n, a):                                                             # largest x with P(Binomial(n,x) >= k) <= a, rounded down to four decimals
        if k == 0: return F(0)
        lo, hi = 0, 10000
        while hi - lo > 1:
            m = (lo + hi) // 2; x = m / 10000
            if sum(math.comb(n, i) * x ** i * (1 - x) ** (n - i) for i in range(k, n + 1)) <= a: lo = m
            else: hi = m
        return F(lo, 10000)
    a = (1 - level) / 2; return lower(right, votes, a), F(answers, confirmations), 1 - lower(answers - wrong, answers, a)

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x, y in (("P", "accuracy of a vote"), ("Q", "probability that a confirmation answers"), ("E", "largest error of an answer")): a.add_argument(x, type=F, help=y, nargs="?")
    a.add_argument("--pilot", type=int, nargs=5, metavar=("RIGHT", "VOTES", "CONFIRMATIONS", "ANSWERS", "WRONG"), help="labelled pilot instead of P Q E")
    a.add_argument("-n", type=int, help="number of trials"); a.add_argument("-m", type=int, default=1, help="votes bought by one trial (odd unless votes can tie)"); a.add_argument("--policy", action="store_true")
    a.add_argument("--ties", type=F, default=F(0), help="probability that a vote is a tie"); a.add_argument("--error", type=F, help="largest error you accept if the comparison may stop at any time, such as 0.05")
    z = a.parse_args()
    if z.pilot:
        z.P, z.Q, z.E = pilot(*z.pilot); print(f"pilot: P >= {float(z.P):.4f} and E <= {float(z.E):.4f} (jointly 95%), Q = {float(z.Q):.4f}")
        if z.P <= F(1, 2) or z.E >= F(1, 2): return print("The pilot is too small: the bounds do not show that votes and answers beat guessing.")
    if z.E is None: a.error("give P Q E or --pilot")
    s = 1 - z.ties; p = z.P
    if z.m > 1 or s == 1:
        p = majority(z.P, z.m, s)
        if s != 1: s, p = p
    if z.m > 1: print(f"accuracy of a majority of {z.m} votes: {float(p):.4f}" + (f", and it is a tie with probability {float(1 - s):.4f}" if s != 1 else ""))
    v = verdict(p, z.Q, z.E, s); stop = [p, z.Q, z.E, z.error, s] if z.error else None
    if v.get("exchanged"): print("A confirmation answers more often but errs more often than a vote, so the two exchange roles: below, 'vote' means your confirmation and 'confirmation' your vote."); p, z.Q, z.E, s = 1 - z.E, s, 1 - p, z.Q
    print(f"regime: {v['regime']}; a flag is worth {v['strength']:.3f} votes; a confirmation has {100 * v['edge']:.1f}% of the edge of a vote" + (f"; critical availability {v['critical']:.4f}" if v["critical"] else ""))
    if v["answer"] == "never": print(f"Fix the schedule in advance: feedback cannot lower the worst-case error at any number of trials ({v['reason']}).")
    elif s != 1:
        print(f"React to earlier outcomes: this lowers the worst-case error at every number of trials from two ({v['reason']}).")
        k = one_round(p, z.Q, z.E, s) if v["waiting"] else None
        print("Ask for votes until one is not a tie, then only for confirmations: no design is better, at any number of trials." + (f" Without waiting: for every n > {k}, {k} vote{'s' if k > 1 else ''} and n confirmations run at once are at least as good as every adaptive design with n trials." if k else "") if v["waiting"] else "Confirmations are less available than the critical value, so the simple rule 'votes until one is not a tie, then confirmations' need not be optimal.")
    else:
        k = last_vote_horizon(p, z.Q, z.E); print(f"React to earlier outcomes: this lowers the worst-case error at every even number of trials from four ({v['reason']})."
              + (f" At odd numbers up to {k}{' and possibly beyond' if k == 25 else ''}, votes alone are as good." if k > 1 else ""))
    if z.n:
        d = designs(p, z.Q, z.E, z.n, s=s); print(f"{z.n} trials: best fixed schedule {d['confirmations']} confirmations and {d['votes']} votes, error {100 * float(d['fixed_error']):.4f}%; "
              f"best adaptive design {100 * float(d['adaptive_error']):.4f}%; gain {100 * float(d['gain']):.4f} percentage points")
        first, t = settled(p, z.Q, z.E, d["confirmations"], d["votes"], s); print(f"One after the other{', ' + first + ' first,' if d['confirmations'] and d['votes'] else ','} the fixed schedule is settled after {t:.2f} of its {z.n} trials on average; stopping then changes no decision")
        w = d["last_two"]
        if s != 1 and d["gain"] > 0: print(f"Votes until one is not a tie, then confirmations: error {100 * float(d['waiting_error']):.4f}%, {100 * max(0., float((d['fixed_error'] - d['waiting_error']) / d['gain'])):.0f}% of the gain")
        if d["gain"] > 0 and z.n > 2:
            print(f"Almost as fast as a fixed schedule: run {w['confirmations']} confirmations and {w['votes']} votes at once, then choose the last two trials after seeing the results; "
                  f"error {100 * float(w['error']):.4f}%, {100 * float((d['fixed_error'] - w['error']) / d['gain']):.0f}% of the gain")
        if d["gain"] > (0 if z.n <= 12 else 1e-15):
            k = additional_trials(p, z.Q, z.E, z.n, s, d["adaptive_error"]); print(f"Without feedback: a fixed schedule with {k} more trial{'s' if k > 1 else ''} ({z.n + k} in all) is at least as good as the best adaptive design with {z.n}; stopped when settled it takes {settled(p, z.Q, z.E, *best_schedule(p, z.Q, z.E, z.n + k, s), s)[1]:.2f} trials on average")
        if z.policy:
            print("trials left, net votes, net flags -> next measurement (by symmetry only states that favour the leading option)")
            for (t, i, j), x in sorted(d["rule"].items(), key=lambda y: (-y[0][0], y[0][1:])):
                if i * math.log(p / (1 - p)) + j * math.log((1 - z.E) / z.E) >= -1e-12: print(f"{t:3d} {i:4d} {j:4d}   {x}")
    if stop:
        if v.get("exchanged"): print("In the following lines a vote and a confirmation have their original meaning again.")
        f = until_lead(*stop); i = f["use"]; j = "votes" if i == "confirmations" else "confirmations"; x, y = f[i], f[j]; n = at_once(*stop); show = lambda z: f"{100 * z:.2g}%"
        print(f"If the comparison may stop at any time and may err in at most {show(float(z.error))} of the cases: use {i} only and stop as soon as one option leads by {x['lead']} report{'s' if x['lead'] > 1 else ''}. "
              f"Error at most {show(x['error'])}; {x['mean']:.2f} trials on average at these values and at most {x['most']:.2f} for every instrument that is at least as reliable. A single comparison can take longer.")
        print(f"For comparison: {j} only, up to a lead of {y['lead']}, {y['mean']:.2f} trials on average; all trials at once, " + (f"{n} trials" if n else "more than 400 trials") + f"; no design with an error of at most {show(float(z.error))}, however adaptive, needs fewer than {f['least']:.2f} on average.")

if __name__ == "__main__": main()
