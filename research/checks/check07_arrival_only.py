"""Check 07: which feedback produces the gain?  Arrival-only adaptation versus full outcome feedback.

An *arrival-only* design may choose the next instrument after seeing which earlier confirmations arrived (flag or
silence), but not the signs of votes or flags.  Arrivals have the same law under both signs, so such a design gains
information only by spending its remaining trials differently.  Under the ceiling law the final Bayes error depends
only on the numbers of votes m and of arrived flags b, so the optimal arrival-only value is the exact DP
    V(t, m, b) = min{ V(t-1, m+1, b),  q V(t-1, m, b+1) + (1-q) V(t-1, m, b) },   V(0, m, b) = err(m, b),
where err(m, b) is the equal-prior Bayes error of m votes and b flags (exact rationals, core.Model with q = 1).
Compared on the frozen held-out triples without a dominant instrument with the best fixed schedule F and the full
adaptive optimum A (both exact, from research/results/heldout/heldout_rows.csv).

usage: python check07_arrival_only.py <heldout_rows.csv> <out.json>
"""
import csv, json, os, sys, time
from fractions import Fraction as F
from functools import lru_cache
from collections import Counter, defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from exact_solver import Model

SRC, OUT = sys.argv[1], sys.argv[2]
NS = [int(x) for x in os.environ.get('CHECK07_NS', '3,4,5,6,7,8').split(',')]
rows = [r for r in csv.DictReader(open(SRC, newline='')) if r['regime'] == 'neither' and int(r['n']) in NS]
by = defaultdict(dict)
for r in rows:
    by[(r['p'], r['q'], r['e'])][int(r['n'])] = r
t0 = time.time()
res = Counter(); share = defaultdict(list); ex = []
for (ps, qs, es), d in by.items():
    p, q, e = F(ps), F(qs), F(es)
    m1 = Model(p, F(1), e)                     # flags always arrive: err(m, b) = fixed_from(m, b) / 2
    err = lambda m, b: m1.fixed_from(m, b) / 2

    @lru_cache(maxsize=None)
    def V(t, m, b):
        if t == 0:
            return err(m, b)
        return min(V(t - 1, m + 1, b), q * V(t - 1, m, b + 1) + (1 - q) * V(t - 1, m, b))
    for n, r in d.items():
        Fx, Ad = F(r['fixed_err']), F(r['adaptive_err'])
        Rv = V(n, 0, 0)
        assert Ad <= Rv <= Fx, (ps, qs, es, n)
        if Fx == Ad:
            cls = 'tie'
        elif Rv == Fx:
            cls = 'gain needs outcome feedback'
        elif Rv == Ad:
            cls = 'arrivals alone capture the gain'
        else:
            cls = 'arrivals capture part'
        res[(n, cls)] += 1
        if Fx > Ad:
            share[n].append(float((Fx - Rv) / (Fx - Ad)))
            if Rv < Fx and len(ex) < 6:
                ex.append(dict(p=ps, q=qs, e=es, n=n, fixed=float(Fx), arrival_only=float(Rv), adaptive=float(Ad)))
    V.cache_clear()
out = dict(ns=NS, triples=len(by), counts={'%d|%s' % k: v for k, v in sorted(res.items())},
           share_of_gain_captured_by_arrivals={n: dict(strict=len(v), zero=sum(1 for x in v if x == 0),
                                                        full=sum(1 for x in v if x == 1),
                                                        mean=(sum(v) / len(v) if v else None)) for n, v in sorted(share.items())},
           examples_with_arrival_gain=ex, seconds=round(time.time() - t0, 1))
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps(out, indent=1))
