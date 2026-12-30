"""Which of three candidates A, B and C is the best?  Which two should be compared next, and how much does it help to decide this from the outcomes so far?

  python three_candidates.py 0.7 0.25 0.05 -n 8                               votes are right with probability 0.7; a confirmation reports with probability 0.25 and then errs with probability 0.05; eight trials
  python three_candidates.py 0.7 0.25 0.05 -n 8 --ties 0.2                    a vote ends in a tie with probability 0.2
  python three_candidates.py 0.7 0.25 0.05 -n 8 --seen vA>B vA>C cA=B vB>C    what to do after these outcomes: v a vote, c a confirmation, A>B a win of A over B, A=B no report
  python three_candidates.py 0.7 -n 12                                        votes only (up to 16 trials; with both instruments up to 8)

Every trial compares two candidates with one of the two instruments.  The three stand in an unknown order, all six orders are equally likely at first, and the rates are the same for every pair.  The error is the probability that
the candidate named at the end is not the best one.  The program compares three ways to spend the trials:
  at once       the numbers of trials of every pair and instrument are fixed in advance
  one look      half of the trials are sent at once; the rest is chosen as a whole when their outcomes are known
  one by one    every trial is chosen after all earlier outcomes
With --seen it gives the probability that each candidate is the best, the best next trial, and the best way to send all remaining trials at once.  All values are exact.  Needs numpy and the folder protocol_three of this package."""
import argparse, os, re, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", "protocol_three"))
import three as T
NAME, KIND = "ABC", ("vote", "confirmation")

def law(p, q=None, e=None, ties=0.):
    """list of pairs (win, loss) as in protocol_three: votes for the three pairs, then confirmations"""
    L = [((1 - ties) * p, (1 - ties) * (1 - p))] * 3; return L if q is None else L + [(q * (1 - e), q * e)] * 3
def pair(a): i, j = T.PAIRS[a % 3]; return NAME[i] + NAME[j]
def batch(actions):
    """a batch of trials in words, for example '2 votes AB, 1 confirmation AC'"""
    c = {}
    for a in actions: c[a] = c.get(a, 0) + 1
    return ", ".join("%d %s%s %s" % (k, KIND[a // 3], "s" * (k > 1), pair(a)) for a, k in sorted(c.items()))
def read(words, kinds):
    """outcomes such as 'vA>B' as numbers of the 9 or 18 kinds of outcomes"""
    out = []
    for w in words:
        m = re.fullmatch(r"([vc])([ABC])([>=])([ABC])", w.strip(), re.I)
        if not m or m[2].upper() == m[4].upper(): raise SystemExit("cannot read the outcome %r; write for example vA>B, cB>C or cA=B" % w)
        k, x, y = "vc".index(m[1].lower()), NAME.index(m[2].upper()), NAME.index(m[4].upper())
        if k >= kinds: raise SystemExit("%r is a confirmation, but only the accuracy of votes was given" % w)
        out.append(3 * (3 * k + T.PAIRS.index((min(x, y), max(x, y)))) + (2 if m[3] == "=" else 0 if x < y else 1))
    return out

class Plan:
    """designs for n trials"""
    def __init__(self, L, n):
        self.L, self.n, self.tab = L, n, [T.table(L)]; self.K = 3 * len(L); self.kinds = len(L) // 3; self.W = T.masses(n, self.tab); self.error, self.rule = T.adaptive(n, self.tab, self.W)
    def one_look(self): return T.look(self.n, self.n // 2, self.tab, self.W)
    def at_once(self, more=12):
        """(error and design of the best fixed plan with n trials, number of additional trials with which a fixed plan is as good as the best adaptive one, or None)"""
        F = T.Fixed(self.tab); e, z = T.fixed(self.n, F, self.kinds); goal = self.error * (1 + T.TIE)
        return e, z, 0 if e <= goal else next((k for k in range(1, more + 1) if T.fixed(self.n + k, F, self.kinds, goal)[0] <= goal), None)
    def after(self, seen):
        """after the outcomes seen: (probability of being the best for each candidate, next action, error if one goes on one by one, best batch of all remaining trials, its error)"""
        t = len(seen); S = np.bincount(seen, minlength=self.K)[None].astype(np.int8); P = np.prod(self.tab[0][seen], axis=0) / 6; best = np.array([P[b].sum() for b in T.BEST]) / P.sum(); s = int(T.rank(S)[0])
        if t == self.n: return best, None, 1 - best.max(), (), 1 - best.max()
        V = self.W.max(1)
        for m, names, F in T.batches(V, self.n, t, self.K): pass
        i = int(np.argmax(F[:, s])); together = 1 - float(F[i, s]) / P.sum()
        for u in range(self.n - 1, t, -1): V = T.step(V, u, self.K).max(0)
        Q = T.step(V, t, self.K)[:, s]; a = int(np.argmax(Q)); return best, a, 1 - float(Q[a]) / P.sum(), names[i], together

def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("accuracy", type=float); a.add_argument("available", type=float, nargs="?"); a.add_argument("error", type=float, nargs="?"); a.add_argument("-n", type=int, default=8); a.add_argument("--ties", type=float, default=0.); a.add_argument("--seen", nargs="*")
    x = a.parse_args(argv); both = x.available is not None
    if both and x.error is None: raise SystemExit("give the rate and the error of the confirmations, or neither")
    if not .5 < x.accuracy <= 1 or not 0 <= x.ties < 1 or both and not (0 < x.available <= 1 and 0 <= x.error < .5): raise SystemExit("needed: 1/2 < accuracy <= 1, 0 <= ties < 1, 0 < rate <= 1, 0 <= error < 1/2")
    top = 8 if both else 16
    if not 2 <= x.n <= top: raise SystemExit("between 2 and %d trials%s" % (top, " with two instruments; with one instrument up to 16" if both else ""))
    P = Plan(law(x.accuracy, x.available, x.error, x.ties), x.n)
    if x.seen is not None:
        s = read(x.seen, P.kinds)
        if len(s) > x.n: raise SystemExit("more outcomes than trials")
        best, act, one, rest, together = P.after(s); left = x.n - len(s)
        print("After %d of %d trials the best candidate is " % (len(s), x.n) + ", ".join("%s with probability %.3f" % (NAME[i], best[i]) for i in np.argsort(-best, kind="stable")) + ".")
        if not left: print("Name %s. It is not the best with probability %.4f." % (NAME[int(best.argmax())], one)); return
        print("Best next trial:                      %s   (one by one: final error %.4f)" % (batch([act]), one)); print("Best way to send the other %d at once:  %s   (final error %.4f)" % (left, batch(rest), together)); return
    e, z, k = P.at_once(); l, d = P.one_look(); first = [j + 3 * i for j, c in enumerate(z) for i, m in enumerate(c) for _ in range(m)]
    print("%d trials, three candidates in an unknown order. Probability of not naming the best:" % x.n)
    print("  at once      %.4f   %s" % (e, batch(first))); print("  one look     %.4f   first %s; then as --seen tells" % (l, batch(d["first"]))); print("  one by one   %.4f   first %s; then as --seen tells" % (P.error, batch([int(P.rule["use"][0][0])])))
    print("Sent at once, " + ("no additional trial is needed" if k == 0 else "%d additional trial%s needed" % (k, " is" if k == 1 else "s are") if k else "more than 12 additional trials are needed") + " to be as good as one by one.")
if __name__ == "__main__": main()
