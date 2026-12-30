"""Exploration 2 (development grid only): horizon stability, parity and witnesses.

For every development-grid triple in the 'neither dominates' regime and every
horizon n = 2..NMAX (both parities) record
  - strict gain or tie (exact),
  - which fixed counts k attain the fixed optimum,
  - which fixed counts k are adaptive-optimal (F_k == adaptive value),
  - for strict rows: a minimal-depth witness for the best fixed schedule, i.e.
    the smallest number t of remaining slots at which some reachable state of
    some ordering has a strictly better adaptive continuation.

usage: python development_horizons.py <out_rows.csv> [NMAX]
Single process; intended to be run at low priority.
"""
import csv, sys, time, os
from fractions import Fraction as F
from math import comb
sys.path.insert(0, os.path.dirname(__file__))
from exact_solver import Model

NMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 13
P = [F(k, 20) for k in (12, 14, 15, 16, 18)]
Q = [F(i, 20) for i in range(1, 20)]
E = [F(j, 50) for j in range(1, 25)]


def fixed_table(m, nmax):
    """F[n][k] = 2*Bayes error of N^{n-k}E^k from the root, by convolution."""
    p, r, q, e = m.p, m.r, m.q, m.e
    PN = [{0: F(1)}]
    PE = [{0: F(1)}]
    for _ in range(nmax):
        d = {}
        for i, w in PN[-1].items():
            d[i + 1] = d.get(i + 1, 0) + w * p
            d[i - 1] = d.get(i - 1, 0) + w * r
        PN.append(d)
        d = {}
        for j, w in PE[-1].items():
            d[j + 1] = d.get(j + 1, 0) + w * q * (1 - e)
            d[j - 1] = d.get(j - 1, 0) + w * q * e
            if q < 1:
                d[j] = d.get(j, 0) + w * (1 - q)
        PE.append(d)
    lam_inv = [F(1)]
    mu_inv = [F(1)]
    for _ in range(nmax):
        lam_inv.append(lam_inv[-1] / m.lam)
        mu_inv.append(mu_inv[-1] / m.mu)

    def ratio(i, j):          # P-/P+ at net counts (i,j)
        x = lam_inv[abs(i)] if i >= 0 else 1 / lam_inv[abs(i)]
        y = mu_inv[abs(j)] if j >= 0 else 1 / mu_inv[abs(j)]
        return x * y
    out = {}
    for n in range(1, nmax + 1):
        row = []
        for k in range(n + 1):
            s = F(0)
            for i, w in PN[n - k].items():
                for j, v in PE[k].items():
                    rt = ratio(i, j)
                    s += w * v * (rt if rt < 1 else 1)
            row.append(s)
        out[n] = row
    return out


def witness(m, n, k):
    """minimal-depth strict deviation for schedule N^{n-k}E^k, or None."""
    mN = n - k
    for t in range(1, n + 1):
        for kk in range(max(0, t - mN), min(k, t) + 1):
            mm = t - kk
            usedN, usedE = mN - mm, k - kk
            for i in range(-usedN, usedN + 1, 2):
                jr = range(-usedE, usedE + 1, 2) if m.q == 1 else range(-usedE, usedE + 1)
                for j in jr:
                    # canonical representative: non-negative log odds
                    x = m.lam ** i * m.mu ** j
                    if x < 1:
                        continue
                    fx = m.fixed_from(mm, kk, i, j)
                    gv = m.g(t, i, j)
                    if gv < fx:
                        vn, ve = m.action_values(t, i, j)
                        act = 'N' if vn < ve else ('E' if ve < vn else 'NE')
                        return (t, mm, kk, i, j, act)
    return None


def main():
    dst = sys.argv[1]
    t0 = time.time()
    fields = ['p', 'q', 'e', 'n', 'lattice2', 'strict', 'kbest', 'kopt', 'gap', 'fixed', 'w_t', 'w_remN', 'w_remE',
              'w_i', 'w_j', 'w_act']
    cnt = 0
    with open(dst, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for p in P:
            for e in E:
                for q in Q:
                    m = Model(p, q, e)
                    if m.regime() != 'neither':
                        continue
                    cnt += 1
                    FT = fixed_table(m, NMAX)
                    lat = int(m.mu == m.lam ** 2)
                    for n in range(2, NMAX + 1):
                        ad = m.adaptive(n)
                        fx = FT[n]
                        fb = min(fx)
                        assert ad <= fb
                        kbest = [k for k, v in enumerate(fx) if v == fb]
                        kopt = [k for k, v in enumerate(fx) if v == ad]
                        row = dict(p=p, q=q, e=e, n=n, lattice2=lat, strict=int(ad < fb),
                                   kbest='|'.join(map(str, kbest)), kopt='|'.join(map(str, kopt)),
                                   gap=float((fb - ad) / 2), fixed=float(fb / 2))
                        if ad < fb and n <= 9:
                            wt = witness(m, n, kbest[0])
                            row.update(w_t=wt[0], w_remN=wt[1], w_remE=wt[2], w_i=wt[3], w_j=wt[4], w_act=wt[5])
                        w.writerow(row)
                    f.flush()
    print('triples', cnt, 'NMAX', NMAX, 'time %.1fs' % (time.time() - t0))


if __name__ == '__main__':
    main()
