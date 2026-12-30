"""Supplementary Corollary 19.13: where feedback helps, it already helps on the last two trials.
A last-k design fixes its first n-k trials in advance and lets only the last k depend on earlier outcomes.  A one-look design fixes its first
n-k trials, looks once and then fixes the remaining k.
exact   integer arithmetic, no use of the advantage recursion: for every held-out triple below q_c the best last-two design is compared with the best
        fixed schedule at n=4,...,12 (even) and at the odd n=5,...,13 at which all votes is not a best fixed schedule; also last-one and one-look designs
random  the same at random rational triples with q within 0.01-10% below q_c, n=4,...,8, and no gain at triples just above q_c
shares  share of the full gain recovered by last-k designs (k=1..4) and by one-look designs, float64, held-out triples, every n
usage: python check31_last_two_trials.py [exact [PART PARTS]|random [TRIPLES [SEED]]|shares|all]        (`all` writes check31_last_two_trials.json)"""
import csv, json, math, os, random, sys
from fractions import Fraction as Fr
from math import comb
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from check29_critical_availability import critical
ROWS = os.path.join(HERE, '..', 'results', 'heldout', 'heldout_rows.csv')

class Exact:
    """errors times 2*(D1*D2)^n as integers: a vote is right with P/D1, a confirmation gives a right, wrong or no flag with (C, E, S)/D2"""
    def __init__(self, p, q, e):
        self.P, self.R = p.numerator, p.denominator-p.numerator; self.D1 = p.denominator; self.D2 = (q*e).denominator*(q*(1-e)).denominator
        self.D2 = math.lcm((q*e).denominator, (q*(1-e)).denominator, q.denominator); self.E = int(q*e*self.D2); self.C = int(q*(1-e)*self.D2); self.S = self.D2-self.E-self.C
    def g1(self, a, b, m=min):
        """best last trial at masses a (positive sign) and b"""
        return min(self.vote(a, b, m), self.flag(a, b, m))
    def vote(self, a, b, f): return self.D2*(f(self.P*a, self.R*b)+f(self.R*a, self.P*b))
    def flag(self, a, b, f): return self.D1*(f(self.C*a, self.E*b)+f(self.E*a, self.C*b)+self.S*f(a, b))
    def two(self, a, b): return min(self.vote(a, b, self.g1), self.flag(a, b, self.g1))                                              # last two adaptive
    def pair(self, a, b):                                                                                                            # last two fixed after a look
        v = lambda x, y: self.vote(x, y, min); c = lambda x, y: self.flag(x, y, min); return min(self.vote(a, b, v), self.vote(a, b, c), self.flag(a, b, c))
    def batch(self, votes, flags, f):
        """value of a batch followed by the continuation f; outcomes grouped by net flags"""
        D = {}
        for up in range(flags+1):
            for down in range(flags-up+1): z = min(up, down); D[up-down] = D.get(up-down, 0)+comb(flags, up)*comb(flags-up, down)*(self.C*self.E)**z*self.S**(flags-up-down)
        D = {j: (w*(self.C**j if j > 0 else self.E**-j), w*(self.E**j if j > 0 else self.C**-j)) for j, w in D.items()}; t = 0
        for k in range(votes+1):
            a, b = self.P**k*self.R**(votes-k), self.R**k*self.P**(votes-k); m = comb(votes, k); t += m*sum(f(a*x, b*y) for x, y in D.values())
        return t*self.D2**votes*self.D1**flags
    def fixed(self, n): return [self.batch(a, n-a, min) for a in range(n+1)]
    def last(self, n, k): f = {1: self.g1, 2: self.two, 'look': self.pair}[k]; m = n-(k if k != 'look' else 2); return min(self.batch(a, m-a, f) for a in range(m+1))
    def error(self, x, n): return Fr(x, 2*(self.D1*self.D2)**n)

def triples():
    T = {}
    for x in csv.DictReader(open(ROWS)):
        if x['regime'] == 'neither': T.setdefault((x['p'], x['q'], x['e']), {})[int(x['n'])] = x
    return {k: v for k, v in sorted(T.items()) if float(Fr(k[1])) < critical(float(Fr(k[0])), float(Fr(k[2])), math)[0]}

def exact(part=0, parts=1):
    T = triples(); out = dict(triples=0, even=0, odd=0, votes_best_at_odd=0, last_one_enough_even=0, one_look_enough_even=0, last_two_fails_at_odd_all_votes=0)
    for key in list(T)[part::parts]:
        X = Exact(*map(Fr, key)); out['triples'] += 1
        for n in range(4, 14):
            f = X.fixed(n); best = min(f); two = X.last(n, 2); assert X.error(best, n) == Fr(T[key][n]['fixed_err']) and X.error(two, n) >= Fr(T[key][n]['adaptive_err'])
            if n % 2 == 0: assert two < best; out['even'] += 1; out['last_one_enough_even'] += X.last(n, 1) < best; out['one_look_enough_even'] += X.last(n, 'look') < best
            elif f[n] > best: assert two < best; out['odd'] += 1
            else: out['votes_best_at_odd'] += 1; out['last_two_fails_at_odd_all_votes'] += two == best and T[key][n]['truth'] == 'strict'
    print('exact, last two trials:', out); return out

def rand(N=200, seed=1):
    rng = random.Random(seed); out = dict(below=0, above=0, comparisons=0)
    while min(out['below'], out['above']) < N:
        h = 1+10**rng.uniform(-1.1, .5); lam = math.exp(10**rng.uniform(-1.2, .8)); p = Fr(lam/(1+lam)).limit_denominator(200); e = Fr(1/(1+lam**h)).limit_denominator(2000)
        if not Fr(1, 2) < p < 1 or not 0 < e < 1-p: continue
        qc = critical(float(p), float(e), math)[0]; side = rng.choice((-1, 1)); q = Fr(qc*(1+side*10**rng.uniform(-4, -1))).limit_denominator(10**6)
        if not 0 < q < 1 or q*(1-2*e) >= 2*p-1 or abs(float(q)/qc-1) < 1e-9: continue
        X = Exact(p, q, e); below = float(q) < qc; out['below' if below else 'above'] += 1
        for n in range(4, 9):
            f = X.fixed(n); two = X.last(n, 2); gain = two < min(f); out['comparisons'] += 1
            if below: assert gain or (n % 2 and f[n] == min(f)), (p, q, e, n)
            else: assert not gain, (p, q, e, n)
    print('random, last two trials:', out); return out

def shares(top=13):
    import numpy as np
    T = triples(); P = np.array([[float(Fr(z)) for z in k] for k in T]); L = top; res = {}
    def run(P):
        p, q, e = [P[:, k][:, None, None] for k in range(3)]; r = 1-p; i = np.arange(-L, L+1)[None, :, None]; j = np.arange(-L, L+1)[None, None, :]
        v0 = np.minimum((p/r)**i*((1-e)/e)**j, 1.)
        def V(v): o = np.full_like(v, np.nan); o[:, 1:-1] = r*v[:, 2:]+p*v[:, :-2]; return o
        def C(v): o = np.full_like(v, np.nan); o[:, :, 1:-1] = q*e*v[:, :, 2:]+q*(1-e)*v[:, :, :-2]+(1-q)*v[:, :, 1:-1]; return o
        fix, star, S = [v0], [v0], {(0, 0): v0}
        for m in range(1, L+1):
            for c in range(m+1): S[c, m-c] = V(S[c-1, m-c]) if c else C(S[0, m-1])
            fix.append(np.min([S[c, m-c] for c in range(m+1)], axis=0)); star.append(np.minimum(V(star[-1]), C(star[-1])))
        def after(end, k):
            w = {(0, 0): end}; o = {}
            for m in range(1, L-k+1):
                for a in range(m+1): w[a, m-a] = V(w[a-1, m-a]) if a else C(w[0, m-1])
                o[k+m] = np.min([w[a, m-a][:, L, L] for a in range(m+1)], axis=0)/2
            return o
        return [f[:, L, L]/2 for f in fix], [s[:, L, L]/2 for s in star], {k: after(star[k], k) for k in range(1, 5)}, {k: after(fix[k], k) for k in range(1, L)}
    R = [run(P[k:k+120]) for k in range(0, len(P), 120)]; cat = lambda f: np.concatenate([f(r) for r in R])
    for n in range(3, top+1):
        fix = cat(lambda r: r[0][n]); gain = fix-cat(lambda r: r[1][n]); s = gain > 1e-13; row = dict(strict=int(s.sum()), median_gain_pp=float(100*np.median(gain[s])))
        look = np.array([cat(lambda r: r[3][k][n]) for k in range(1, n)])
        for name, w in [('last %d' % k, cat(lambda r: r[2][k][n])) for k in range(1, 5) if k < n]+[('one look, 2 left', look[1] if n > 2 else None), ('one look, best time', look.min(0))]:
            h = (fix-w)[s]; x = h/gain[s]; row[name] = dict(none=int((x < 1e-9).sum()), min=float(x.min()), q05=float(np.quantile(x, .05)), median=float(np.median(x)), total=float(h.sum()/gain[s].sum()))
        res[n] = row; print(n, row['strict'], {k: '%.3f/%.3f/%.3f' % (v['min'], v['median'], v['total']) for k, v in row.items() if isinstance(v, dict)})
    return res

def example():
    """a triple at which the last trial alone, and one look, are not enough at n=4 although the last two trials are"""
    for key in triples():
        X = Exact(*map(Fr, key)); b = min(X.fixed(4))
        if X.last(4, 1) == b and X.last(4, 'look') == b: d = dict(p=key[0], q=key[1], e=key[2], fixed=str(X.error(b, 4)), last_two=str(X.error(X.last(4, 2), 4))); print('example, n=4:', d); return d

if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'; a = [int(x) for x in sys.argv[2:]]
    if what == 'exact': exact(*a)
    elif what == 'random': rand(*a)
    elif what == 'shares': shares()
    else: json.dump(dict(exact=exact(), random=rand(), shares=shares(), example=example()), open(os.path.join(HERE, 'check31_last_two_trials.json'), 'w'), indent=1)
    print('PASS')
