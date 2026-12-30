"""Which of several instruments should measure next, and is it worth reacting to earlier outcomes?

An instrument Q:E reports with probability Q, whichever option is better, and a report is then wrong with probability at most E.  Its edge is Q(1-2E).
Supplementary Proposition 2.15 (19.15 in the technical report): take the instrument with the largest edge (among equals, the one with the smallest error).
If no other instrument has a smaller error, use only this one.  Its trials can all run at once, and feedback never helps.
If another one has a smaller error and the first can be silent (Q < 1), feedback lowers the worst-case error at every number of trials from two, even if
only the last trial reacts to earlier outcomes.  If the first always reports, with error r, compare the index Q(r-E)/(1-Q) of the instruments with E < r.
If the one with the smallest error has the largest index, only this one and the first are needed, and Theorem 2 decides (feedback_rule.py).
Otherwise feedback lowers the worst-case error at every even number of trials from two.

  python feedback_menu.py 0.8:0.3 0.5:0.2 0.2:0.05            three instruments: an easy one, a better one and a rare, reliable one
  python feedback_menu.py 0.8:0.3 0.5:0.2 0.2:0.05 -n 6       also the best designs for 6 trials and their errors
Q and E may be decimals or fractions.  Only the Python standard library is needed.   As a module:  from feedback_menu import answer, designs, replacement
"""
import argparse, math
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement
import feedback_rule

def check(menu):
    menu = [(F(q), F(e)) for q, e in menu]
    if not menu or any(not (0 < q <= 1 and 0 < e < F(1, 2)) for q, e in menu): raise ValueError("need 0 < Q <= 1 and 0 < E < 1/2 for every instrument")
    return menu

def edge(i): return i[0] * (1 - 2 * i[1])

def answer(menu):
    """dictionary: leader (position of the instrument with the largest edge), useful (positions of the instruments that the rules do not exclude),
    answer ("never" or "helps") and reason"""
    menu = check(menu); k = max(range(len(menu)), key=lambda i: (edge(menu[i]), -menu[i][1], -i)); lead = menu[k]; kept = []
    for i, x in enumerate(menu):
        if not any(edge(y) >= edge(x) and y[1] <= x[1] and (y != x or j < i) for j, y in enumerate(menu) if j != i): kept.append(i)
    out = dict(leader=k, useful=kept)
    if len(kept) == 1: return dict(out, answer="never", reason="one instrument has both the largest edge and the smallest error")
    if lead[0] < 1: return dict(out, answer="helps", reason="another instrument errs less often, and the one with the largest edge can be silent")
    index = lambda i: menu[i][0] * (lead[1] - menu[i][1]) / (1 - menu[i][0]); rest = [i for i in kept if i != k]; best = min(rest, key=lambda i: menu[i][1])          # the others err less often than the leader, each with a different error
    more = [i for i in rest if index(i) > index(best)]; out["useful"] = sorted([k, best] + more)               # the others are garblings of a random choice between the leader and the best
    if more: return dict(out, answer="helps", reason="the leading instrument always reports, and the one with the smallest error does not have the largest index")
    q, e = menu[best]; v = feedback_rule.verdict(1 - lead[1], q, e)
    return dict(out, answer=v["answer"], reason="the leading instrument always reports, so Theorem 2 decides: the one with the smallest error reports with probability %.4g, and the critical value is %.4g" % (q, v["critical"]))

def designs(menu, n):
    """floating-point errors of the best fixed schedule, of the best adaptive design and of the best design in which only the last trial reacts"""
    menu = [(float(q), float(e)) for q, e in check(menu)]; mu = [math.log((1 - e) / e) for _, e in menu]; k = len(menu); end = lambda c: min(1., math.exp(max(-700., min(700., sum(a * b for a, b in zip(c, mu))))))
    step = lambda i, c, f: (0. if menu[i][0] == 1 else (1 - menu[i][0]) * f(c)) + menu[i][0] * (menu[i][1] * f(c[:i] + (c[i] + 1,) + c[i + 1:]) + (1 - menu[i][1]) * f(c[:i] + (c[i] - 1,) + c[i + 1:]))
    @lru_cache(None)
    def value(t, c): return end(c) if t == 0 else min(step(i, c, lambda d: value(t - 1, d)) for i in range(k))
    def run(s, last):
        law = {(0,) * k: 1.}                                                                       # mass under the worse option in front; c = net reports of each instrument
        for i in s:
            new = {}
            for c, w in law.items():
                for d, x in ((0, 1 - menu[i][0]), (1, menu[i][0] * menu[i][1]), (-1, menu[i][0] * (1 - menu[i][1]))):
                    if x: z = c[:i] + (c[i] + d,) + c[i + 1:]; new[z] = new.get(z, 0.) + w * x
            law = new
        return sum(w * last(c) for c, w in law.items()) / 2
    f, s = min((run(s, end), s) for s in combinations_with_replacement(range(k), n)); g, u = min((run(s, lambda c: value(1, c)), s) for s in combinations_with_replacement(range(k), n - 1)); a = value(n, (0,) * k) / 2
    count = lambda s: [s.count(i) for i in range(k)]; return dict(n=n, fixed_error=f, fixed=count(s), adaptive_error=a, last_trial_error=g, last_trial=count(u), first=min(range(k), key=lambda i: step(i, (0,) * k, lambda d: value(n - 1, d))))

def replacement(menu, n, target):
    """the fixed schedule with the fewest trials, from n on, whose error is at most `target`, such as the error of the best adaptive design with n trials"""
    menu = [(float(q), float(e)) for q, e in check(menu)]
    def net(q, e, c):                                                                              # law of the net number of right reports after c trials, from -c to c
        d = [1.]
        for _ in range(c):
            f = [0.] * (len(d) + 2)
            for i, x in enumerate(d): f[i] += q * e * x; f[i + 1] += (1 - q) * x; f[i + 2] += q * (1 - e) * x
            d = f
        return d
    def error(counts):
        law = [(1., 1.)]
        for (q, e), c in zip(menu, counts): d = net(q, e, c); law = [(a * x, b * y) for a, b in law for x, y in zip(d, reversed(d))]
        return sum(map(min, law)) / 2
    for more in range(n + 1):
        f, c = min((error(c), c) for c in ([s.count(i) for i in range(len(menu))] for s in combinations_with_replacement(range(len(menu)), n + more)))
        if f <= target * (1 + 1e-11): return dict(more=more, error=f, fixed=c)

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("instrument", nargs="+", metavar="Q:E"); a.add_argument("-n", type=int, help="number of trials (2 to about 10)"); z = a.parse_args()
    menu = [tuple(F(x) for x in i.split(":")) for i in z.instrument]; v = answer(menu); name = lambda i: "instrument %d (%s)" % (i + 1, z.instrument[i])
    print("largest edge: %s, %.4g" % (name(v["leader"]), edge(menu[v["leader"]]))); out = [i for i in range(len(menu)) if i not in v["useful"]]
    if out: print("never needed, because another instrument, or a random choice between two others, is at least as informative: " + ", ".join(name(i) for i in out))
    print({"never": "Fix the schedule in advance: feedback cannot lower the worst-case error at any number of trials", "helps": "React to earlier outcomes: this lowers the worst-case error" + (" at every number of trials from two" if menu[v["leader"]][0] < 1 else " at every even number of trials from " + ("two" if len(v["useful"]) > 2 else "four"))}[v["answer"]] + " (" + v["reason"] + ").")
    if z.n:
        if z.n < 2: a.error("-n must be at least 2")
        used = [menu[i] for i in v["useful"]]; back = lambda c: [c[v["useful"].index(i)] if i in v["useful"] else 0 for i in range(len(menu))]
        d = designs(menu, z.n); show = lambda c: ", ".join("%d x instrument %d" % (x, i + 1) for i, x in enumerate(c) if x)
        print("%d trials: best fixed schedule %s, error %.4f%%; best adaptive design %.4f%%, starting with instrument %d" % (z.n, show(d["fixed"]), 100 * d["fixed_error"], 100 * d["adaptive_error"], d["first"] + 1))
        if d["fixed_error"] - d["adaptive_error"] > 1e-12: print("Run %s at once and choose only the last trial after seeing the results: error %.4f%%, %.0f%% of the gain" % (show(d["last_trial"]), 100 * d["last_trial_error"], 100 * (d["fixed_error"] - d["last_trial_error"]) / (d["fixed_error"] - d["adaptive_error"])))
        if d["fixed_error"] - d["adaptive_error"] > 1e-12: x = replacement(used, z.n, d["adaptive_error"]); print("%d more trial%s at once replace%s feedback: %s, error %.4f%%" % (x["more"], "s"[:x["more"] != 1], "s"[:x["more"] == 1], show(back(x["fixed"])), 100 * x["error"]))

if __name__ == "__main__": main()
