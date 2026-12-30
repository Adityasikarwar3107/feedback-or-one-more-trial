"""Exploration 4 (development, floats): search for LATE failures of the
confirmation-last schedule E^{n-1}N.

By the advantage recursion, E^{n-1}N is optimal among adaptive designs at
horizon n iff D_t(1,j) >= 0 for all 1<=t<=n-1 and |j|<=n-1-t.
Conditions with t<=2 are the n<=4 conditions.  This script samples parameters
at and just above the smallest q satisfying the t<=2 conditions and reports
any case where some D_t(1,j) with 3<=t<=TMAX is negative ('late failure').
Floats only: hits must be confirmed exactly (see confirm()).

usage: python late_failures.py <out.csv> [NSAMP] [TMAX] [SEED]
"""
import sys, os, math, csv, time, random
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from advantage_recursion import float_fields

NSAMP = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
TMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 9
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0x1352962
R, S = 12, 20
JW = 8          # read row-1 states with |j|<=JW  (light cone: S-(TMAX-1) >= JW)
TOL = 1e-11


def row1_min(p, q, e, tmax):
    D, s = float_fields(p, q, e, tmax, R=R, S=S)
    out = []
    for t in range(1, tmax + 1):
        seg = D[t][R + 1, S - JW:S + JW + 1]
        out.append(float(seg.min()))
    return out


def ok_upto2(p, q, e):
    m = row1_min(p, q, e, 2)
    return m[0] >= -TOL and m[1] >= -TOL


def main():
    rng = random.Random(SEED)
    t0 = time.time()
    rows = []
    nlate = 0
    for it in range(NSAMP):
        p = rng.uniform(0.52, 0.97)
        r = 1 - p
        lam = p / r
        # emphasise evidence ratios near small rationals I/J where near-ties occur
        if rng.random() < 0.6:
            I, J = rng.choice([(3, 1), (3, 2), (4, 1), (4, 3), (5, 2), (5, 3), (5, 1), (5, 4), (7, 2), (7, 3), (2, 1)])
            h = I / J + rng.uniform(-0.12, 0.12)
        else:
            h = rng.uniform(1.02, 6.0)
        if h <= 1.005:
            continue
        mu = lam ** h
        e = 1 / (1 + mu)
        qd = (p - r) / (1 - 2 * e)
        hi = min(qd, 1.0) * (1 - 1e-9)
        if not ok_upto2(p, hi, e):
            continue
        lo = 1e-6
        if ok_upto2(p, lo, e):
            continue
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if ok_upto2(p, mid, e):
                hi = mid
            else:
                lo = mid
        q4 = hi
        for d in (1e-7, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1):
            q = q4 + d * (qd - q4)
            if q >= qd or q >= 1:
                continue
            mins = row1_min(p, q, e, TMAX)
            if mins[0] < -TOL or mins[1] < -TOL:
                continue                     # not monotone in q here; skip (recorded below)
            late = [t for t in range(3, TMAX + 1) if mins[t - 1] < -1e-10]
            if late:
                nlate += 1
                rows.append(dict(p=p, q=q, e=e, h=h, q4=q4, qdom=qd, rel=d, first_t=late[0],
                                 minD=min(mins[2:])))
    with open(sys.argv[1], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['p', 'q', 'e', 'h', 'q4', 'qdom', 'rel', 'first_t', 'minD'])
        w.writeheader(); w.writerows(rows)
    print('samples', NSAMP, 'TMAX', TMAX, 'late failures (float):', nlate, 'time %.1fs' % (time.time() - t0))
    for r_ in sorted(rows, key=lambda z: z['minD'])[:15]:
        print({k: (round(v, 8) if isinstance(v, float) else v) for k, v in r_.items()})


if __name__ == '__main__':
    main()
