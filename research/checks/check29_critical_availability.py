"""check29: the threshold form of C1-C3 (Supplementary Lemma 19.11), the closed form of the critical availability q_c(p,e), and the odd
horizons n_0 of Theorem 2(c), against the recursion and against the exact truth table of the frozen held-out grid.

(a) exact rational arithmetic: with <x>=sinh(xu/2), H=h-1 and c<=H,
      h>=2:  S^2 f_2(1) = <1-c>{<1><1-c>+<H><H-c>} - <H>^2<2c-1>, and C1 implies C3
      h<=2:  S^2 f_2(1) = <H>{2<1-c><H-c> - <H><2c-1>},  S^2 f_2(H) = <H>{2<1-c>^2 - <H><2c-H>} if H>=1-c, and f_2(H)>=0 otherwise
(b) 60 digits: C1-C3 hold at q=q_c(1+1e-12) and at random q above, and fail at q_c(1-1e-12) and at random q below
(c) exact: all 14,064 held-out comparisons without a dominant instrument against Theorem 2
(d) exact: Theorem 2 against direct Bellman values (no D_t) at random p,e with q within 0.01-10% of q_c, horizons 2 to 9
(e) exact: for q<q_c and odd n, N^n is optimal exactly when n<=(h+1)/(h-1) and D_{n-1}(1,0)<=0.  This is an observation, not a theorem.
The note quotes `bellman 400 SEED` and `onestate 500 SEED`, each for seeds 1 to 4.
usage: python check29_critical_availability.py [forms|closed|grid|bellman [triples [seed]]|onestate [triples [seed]]|all]"""
import csv, json, math, os, random, sys
from fractions import Fraction as Fr
from check28_band_theorem import Point
HERE = os.path.dirname(os.path.abspath(__file__)); br = Point.br
def forms(N=4000):
    rng = random.Random(29); cnt = {'h>=2': 0, 'h<2, H>=1-c': 0, 'h<2, H<1-c': 0}
    while sum(cnt.values()) < N:
        P, Q, V = (1+Fr(rng.randint(1, 300), rng.randint(20, 400)) for _ in range(3)); s = Point(P, Q, V); f2 = s.F(s.f1); assert (V >= P) == (s.f1(V) >= 0)
        if V < P: continue
        S2 = br(Q*V)**2
        if V >= P*Q:
            L = br(Q)*(br(P*Q)*br(Q)+br(V)*br(V/P))-br(V)**2*br(P/Q); assert L == f2(P*Q)*S2 and (L < 0 or f2(V) >= 0); cnt['h>=2'] += 1
        else:
            assert br(V)*(2*br(Q)*br(V/P)-br(V)*br(P/Q)) == f2(P*Q)*S2
            L = 2*br(Q)**2-br(V)*br(P*P/V)
            if V >= Q: assert br(V)*L == f2(V)*S2; cnt['h<2, H>=1-c'] += 1
            else: assert f2(V) >= 0 and L >= 0; cnt['h<2, H<1-c'] += 1
    print('threshold forms: %s, all identities exact' % cnt); return cnt
def critical(p, e, m):
    """q_c(p,e) for e<1-p; m is a module with sqrt (math or mpmath).  Returns (q_c, (q_1, q_2, q_3))"""
    r = 1-p; lam = p/r; mu = (1-e)/e; al = 1-e-e*lam; de = max(p*lam/mu-r, 0*p)
    root = lambda A, B, C: 2*C/(B+m.sqrt(B*B+4*A*C)); q = [root(e*(1-e)*(lam-1)-al, al+p*(1-2*e)-(1-e)*de, p*(p-r)), de/(e*(lam-1))]
    if mu < lam*lam: k = lam*lam/mu; q.append(root(e*(al-lam+1), e*(lam-1)+de+r*(1-e-e*k), de+r*(p-r*k)))
    return max(q), tuple(q)
def closed(N=3000):
    import mpmath as mp; mp.mp.dps = 60; rng = random.Random(30); pos = lambda x: max(x, mp.mpf(0)); n = bad = 0; which = {}
    def conditions(p, q, e):
        r = 1-p; lam = p/r; mu = (1-e)/e
        def d(x): y = max(x, 1/x); return min(1, x)*(q*pos(1-e-e*y)-pos(p-r*y))
        def D2(x): return q*e*pos(d(mu*x))+q*(1-e)*pos(d(x/mu))+(1-q)*pos(d(x))-r*pos(-d(lam*x))-p*pos(-d(x/lam))
        return min(D2(lam), d(lam/mu), D2(lam/mu)) >= 0
    for _ in range(N):
        p = mp.mpf(rng.uniform(.5001, .9999)); r = 1-p; e = r*mp.mpf(10)**rng.uniform(-4, 0); 
        if not e < r: continue
        q, parts = critical(p, e, mp); top = (p-r)/(1-2*e); assert 0 < q < top
        for x, want in ((q*(1+mp.mpf(10)**-12), True), (q*(1-mp.mpf(10)**-12), False), (q*rng.random(), False), (q+(top-q)*rng.random(), True)):
            n += 1; bad += conditions(p, x, e) != want
        k = 'C%d' % (1+max(range(len(parts)), key=lambda i: parts[i])); which[k] = which.get(k, 0)+1
    p = mp.mpf('0.7'); r = 1-p; a = p*p+r*r; assert abs(critical(p, r*r/a, mp)[0]/(a/(1+mp.sqrt(3*p*r)))-1) < mp.mpf(10)**-50
    print('closed form of q_c: %d sign checks, %d wrong; binding condition %s' % (n, bad, which)); assert bad == 0; return dict(checks=n, wrong=bad, binding=which)
def layers(p, q, e, n):
    """D_t(i,0) for t+|i|<=n by the advantage recursion on the lattice"""
    r = 1-p; lam = p/r; mu = (1-e)/e; N = n+1; pl = [lam**i for i in range(-N, N+1)]; pm = [mu**j for j in range(-N, N+1)]
    def d(x): y = max(x, 1/x); return min(1, x)*(q*max(1-e-e*y, 0)-max(p-r*y, 0))
    D = {(i, j): d(pl[i+N]*pm[j+N]) for i in range(-n, n+1) for j in range(-n+abs(i), n-abs(i)+1)}; out = [None, D]
    for t in range(2, n+1):
        A = out[-1]; m = n+1-t; g = lambda i, j: A.get((i, j), 0)
        out.append({(i, j): q*e*max(g(i, j+1), 0)+q*(1-e)*max(g(i, j-1), 0)+(1-q)*max(g(i, j), 0)-r*max(-g(i+1, j), 0)-p*max(-g(i-1, j), 0)
                    for i in range(-m, m+1) for j in range(-m+abs(i), m-abs(i)+1)})
    return out
def last_vote_horizon(p, q, e, top):
    """n_0: the largest odd n<=top at which the all-vote schedule is optimal"""
    D = layers(p, q, e, top); n0 = 1
    for n in range(3, top+1, 2):
        if any(D[t][i, 0] > 0 for t in range(1, n+1) for i in range(0, n-t+1) if (t+i) % 2): break
        n0 = n
    return n0
def grid():
    rows = {}
    for x in csv.DictReader(open(os.path.join(HERE, '..', 'results', 'heldout', 'heldout_rows.csv'))):
        if x['regime'] == 'neither': rows.setdefault((x['p'], x['q'], x['e']), {})[int(x['n'])] = (x['truth'], x['status'])
    tot = dict(triples=0, never=0, gain=0, comparisons=0, undecided=0, undecided_strict=0); hist = {}
    for (P, Q, E), T in rows.items():
        p, q, e = Fr(P), Fr(Q), Fr(E); r = 1-p; lam = p/r; mu = (1-e)/e; tot['triples'] += 1
        def d(x): y = max(x, 1/x); return min(1, x)*(q*max(1-e-e*y, 0)-max(p-r*y, 0))
        def D2(x): return q*e*max(d(mu*x), 0)+q*(1-e)*max(d(x/mu), 0)+(1-q)*max(d(x), 0)-r*max(-d(lam*x), 0)-p*max(-d(x/lam), 0)
        ok = min(D2(lam), d(lam/mu), D2(lam/mu)) >= 0; qc = critical(float(p), float(e), math)[0]; assert (float(q) >= qc) == ok or abs(float(q)/qc-1) < 1e-12
        n0 = None if ok else last_vote_horizon(p, q, e, 13); tot['never' if ok else 'gain'] += 1
        if n0: assert (n0-1)*math.log(mu) <= (n0+1)*math.log(lam)*(1+1e-12); hist[n0] = hist.get(n0, 0)+1
        for n, (truth, status) in T.items():
            if n == 2 or ok: want = 'tie'
            elif n == 3: want = 'strict' if (D2(lam) < 0 or d(lam/mu) < 0) and n > n0 else 'tie'
            else: want = 'strict' if n % 2 == 0 or n > n0 else 'tie'
            assert want == truth, (P, Q, E, n, want, truth); tot['comparisons'] += 1
            if status == 'ABSTAIN': tot['undecided'] += 1; tot['undecided_strict'] += truth == 'strict'
    print('held-out grid: %s; no disagreement.  n_0 up to 13: %s' % (tot, dict(sorted(hist.items())))); return dict(tot, n0=hist)
def bellman(N_triples=400, seed=1):
    """best fixed error and adaptive optimum by backward induction on posterior masses, exactly"""
    from functools import lru_cache
    rng = random.Random(seed); cnt = dict(triples=0, below=0, comparisons=0, gains=0)
    while cnt['triples'] < N_triples:
        D = rng.choice([20, 60, 200]); p = Fr(rng.randint(D//2+1, D-1), D); r = 1-p; e = r*Fr(rng.randint(1, 99), 100)*rng.choice([1, 1, Fr(1, 10)])
        qc = critical(float(p), float(e), math)[0]; f = 1+rng.choice([-1, 1])*10**rng.uniform(-4, -1); q = Fr(round(qc*f*10**6), 10**6)
        top = (p-r)/(1-2*e)
        if not 0 < q < top or abs(float(q)/qc-1) < 1e-5: continue
        below = float(q) < qc; n0 = last_vote_horizon(p, q, e, 9) if below else None; N = 9; w = {}
        for i in range(-N, N+1):
            for j in range(-N, N+1):
                w[i, j] = (p**max(i, 0)*r**max(-i, 0)*(1-e)**max(j, 0)*e**max(-j, 0), r**max(i, 0)*p**max(-i, 0)*e**max(j, 0)*(1-e)**max(-j, 0))
        post = {k: a/(a+b) for k, (a, b) in w.items()}
        def vote(i, j, V): x = post[i, j]; u = x*p+(1-x)*r; return u*V(i+1, j)+(1-u)*V(i-1, j)
        def conf(i, j, V): x = post[i, j]; u = x*(1-e)+(1-x)*e; return (1-q)*V(i, j)+q*(u*V(i, j+1)+(1-u)*V(i, j-1))
        end = lambda i, j: min(post[i, j], 1-post[i, j])
        @lru_cache(None)
        def ad(t, i, j): return end(i, j) if t == 0 else min(vote(i, j, lambda a, b: ad(t-1, a, b)), conf(i, j, lambda a, b: ad(t-1, a, b)))
        @lru_cache(None)
        def fx(m, k, i, j):
            if m+k == 0: return end(i, j)
            return vote(i, j, lambda a, b: fx(m-1, k, a, b)) if m else conf(i, j, lambda a, b: fx(m, k-1, a, b))
        for n in range(2, N+1):
            gain = min(fx(m, n-m, 0, 0) for m in range(n+1))-ad(n, 0, 0); assert gain >= 0; cnt['comparisons'] += 1; cnt['gains'] += gain > 0
            if n == 3 and below: continue                                   # n=3 needs C1 or C2 to fail (note)
            want = below and n >= 4 and (n % 2 == 0 or n > n0); assert (gain > 0) == want, (p, q, e, n, float(gain), want)
        cnt['triples'] += 1; cnt['below'] += below
    print('direct Bellman values: %s, no disagreement with Theorem 2' % cnt); return cnt
def onestate(N_triples=500, seed=1):
    """N^n at odd n: the full set of conditions against one state, on the held-out triples below q_c (to n=13) and at random triples (to n=15)"""
    rng = random.Random(seed); cnt = dict(heldout=0, random=0, comparisons=0, differences=0)
    def compare(p, q, e, top):
        D = layers(p, q, e, top); lam = p/(1-p); mu = (1-e)/e
        for n in range(3, top+1, 2):
            full = all(D[t][i, 0] <= 0 for t in range(1, n+1) for i in range(0, n-t+1) if (t+i) % 2)
            one = mu**(n-1) <= lam**(n+1) and D[n-1][1, 0] <= 0; cnt['comparisons'] += 1; cnt['differences'] += full != one
    if seed == 1:
        S = {(x['p'], x['q'], x['e']) for x in csv.DictReader(open(os.path.join(HERE, '..', 'results', 'heldout', 'heldout_rows.csv'))) if x['regime'] == 'neither'}
        for x in sorted(S):
            p, q, e = map(Fr, x)
            if float(q) < critical(float(p), float(e), math)[0]: compare(p, q, e, 13); cnt['heldout'] += 1
    while cnt['random'] < N_triples:
        h = 1+10**rng.uniform(-1.1, .3); lam = math.exp(10**rng.uniform(-1.2, .9)); p = Fr(lam/(1+lam)).limit_denominator(500); e = Fr(1/(1+lam**h)).limit_denominator(5000)
        if not Fr(1, 2) < p < 1 or not 0 < e < 1-p: continue
        qc = critical(float(p), float(e), math)[0]; q = Fr(qc*(rng.random() if rng.random() < .4 else 1-10**rng.uniform(-3, -.3))).limit_denominator(5000)
        if q <= 0 or float(q) >= qc*(1-1e-9): continue
        compare(p, q, e, 15); cnt['random'] += 1
    print('odd horizons, one state against all: %s' % cnt); assert cnt['differences'] == 0; return cnt
if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'; out = {}
    if what in ('forms', 'all'): out['forms'] = forms()
    if what in ('closed', 'all'): out['closed'] = closed()
    if what in ('grid', 'all'): out['grid'] = grid()
    if what in ('bellman', 'all'): out['bellman'] = bellman(*[f(x) for f, x in zip((int, int), sys.argv[2:])] if what == 'bellman' else [])
    if what in ('onestate', 'all'): out['onestate'] = onestate(*[f(x) for f, x in zip((int, int), sys.argv[2:])] if what == 'onestate' else [150])
    if what == 'all': json.dump(out, open(os.path.join(HERE, 'check29_critical_availability.json'), 'w'), indent=1)
    print('PASS')
