"""Score a frozen classification statement on a frozen grid.  Exact arithmetic.

usage:
  python evaluate_statement.py <grid.csv> <out_rows.csv> <out_summary.json> [--procs K]

grid.csv has columns p,q,e,n (rationals as a/b).  Truth is computed by an exact
Bellman recursion (adaptive) and exact convolution over every fixed count.
The statement module is imported from the same directory (statement_v1).
Rows are never dropped.  Output rows carry: truth, prediction, status, the set
of fixed counts that are optimal among adaptive designs, and the exact gap.
"""
import csv, json, sys, os, time, hashlib
from fractions import Fraction as F
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import statement_v1 as S


class Solver:
    """g_t(i,j) = min(T g_{t-1}, U g_{t-1}),  g_0 = min(lam^i mu^j, 1)."""

    def __init__(self, p, q, e):
        self.p, self.q, self.e = p, q, e
        self.r = 1 - p
        self.lam = p / self.r
        self.mu = (1 - e) / e
        self.memo = {}

    def g(self, t, i, j):
        k = (t, i, j)
        v = self.memo.get(k)
        if v is None:
            if t == 0:
                x = self.lam ** i * self.mu ** j
                v = x if x < 1 else F(1)
            else:
                p, q, e, r = self.p, self.q, self.e, self.r
                vn = r * self.g(t - 1, i + 1, j) + p * self.g(t - 1, i - 1, j)
                ve = q * e * self.g(t - 1, i, j + 1) + q * (1 - e) * self.g(t - 1, i, j - 1)
                if q < 1:
                    ve += (1 - q) * self.g(t - 1, i, j)
                v = vn if vn <= ve else ve
            self.memo[k] = v
        return v

    def fixed_table(self, nmax):
        p, r, q, e = self.p, self.r, self.q, self.e
        PN, PE = [{0: F(1)}], [{0: F(1)}]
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
        li = {i: self.lam ** (-i) for i in range(-nmax, nmax + 1)}
        mj = {j: self.mu ** (-j) for j in range(-nmax, nmax + 1)}
        out = {}
        for n in range(1, nmax + 1):
            row = []
            for k in range(n + 1):
                s = F(0)
                for i, w in PN[n - k].items():
                    a = w * li[i]
                    for j, v in PE[k].items():
                        rt = li[i] * mj[j]
                        s += w * v * (rt if rt < 1 else 1)
                row.append(s)
            out[n] = row
        return out


def work(item):
    (ps, qs, es), ns = item
    p, q, e = F(ps), F(qs), F(es)
    sv = Solver(p, q, e)
    FT = sv.fixed_table(max(ns))
    res = []
    for n in ns:
        ad = sv.g(n, 0, 0)
        fx = FT[n]
        fb = min(fx)
        assert ad <= fb
        kopt = [k for k, v in enumerate(fx) if v == ad]
        kbest = [k for k, v in enumerate(fx) if v == fb]
        truth = 'strict' if ad < fb else 'tie'
        lab, st = S.predict(p, q, e, n)
        res.append(dict(p=ps, q=qs, e=es, n=n, regime=S.regime(p, q, e), truth=truth,
                        pred=lab if lab else '', status=st,
                        kopt='|'.join(map(str, kopt)), kbest='|'.join(map(str, kbest)),
                        fixed_err=str(fb / 2), adaptive_err=str(ad / 2),
                        gap_pp=repr(float(100 * (fb - ad) / 2)),
                        rel_gain=repr(float((fb - ad) / fb)) if fb else '0'))
    return res


def main():
    grid, out_rows, out_sum = sys.argv[1:4]
    procs = int(sys.argv[sys.argv.index('--procs') + 1]) if '--procs' in sys.argv else 1
    t0 = time.time()
    byt = defaultdict(list)
    with open(grid, newline='') as f:
        for x in csv.DictReader(f):
            byt[(x['p'], x['q'], x['e'])].append(int(x['n']))
    items = list(byt.items())
    if procs > 1:
        import multiprocessing as mp
        with mp.Pool(procs) as pool:
            chunks = pool.map(work, items, chunksize=8)
    else:
        chunks = [work(it) for it in items]
    rows = [r for c in chunks for r in c]
    with open(out_rows, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    conf = Counter((r['status'], r['pred'] or 'none', r['truth']) for r in rows)
    structure_viol = 0
    for r in rows:
        if r['regime'] != 'neither':
            continue
        n = int(r['n'])
        ks = set(map(int, r['kopt'].split('|'))) if r['kopt'] else set()
        allowed = {n - 1} | ({0} if n % 2 else set())
        if not ks <= allowed:
            structure_viol += 1
    wrong = [r for r in rows if r['pred'] and r['pred'] != r['truth']]
    strict = [r for r in rows if r['truth'] == 'strict']
    gaps = sorted(float(r['gap_pp']) for r in strict)
    summ = dict(
        grid=os.path.basename(grid), rows=len(rows), triples=len(items),
        grid_sha256=hashlib.sha256(open(grid, 'rb').read()).hexdigest(),
        statement_sha256=hashlib.sha256(open(os.path.join(HERE, 'statement_v1.py'), 'rb').read()).hexdigest(),
        confusion={'|'.join(k): v for k, v in sorted(conf.items())},
        wrong_predictions=len(wrong), wrong_examples=wrong[:10],
        theoremA_structure_violations=structure_viol,
        regimes=dict(Counter(r['regime'] for r in rows)),
        truth=dict(Counter(r['truth'] for r in rows)),
        strict_gap_pp=dict(count=len(gaps), median=gaps[len(gaps) // 2] if gaps else None,
                           max=gaps[-1] if gaps else None,
                           ge_0p1=sum(g >= 0.1 for g in gaps), ge_1=sum(g >= 1 for g in gaps)),
        seconds=round(time.time() - t0, 1), procs=procs)
    with open(out_sum, 'w') as f:
        json.dump(summ, f, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'wrong_examples'}, indent=1))


if __name__ == '__main__':
    main()
