"""Supplementary Corollary 19.14: votes that can be silent.  A vote arrives with probability s < 1 and is then right with probability p; a confirmation flags with probability q and then errs with probability e < 1-p.
random  exact rational arithmetic from the definition (Bellman recursion on likelihood ratios, no advantage recursion, no coupling): dominance, a strict gain at every n >= 2 even if only the last trial reacts,
        optimality of "votes until one arrives, then confirmations" for q >= s q_c, the binomial formula for its error, and its failure at n >= 3 for q < s q_c when h <= 3/2.  Half of the draws lie within 0.01-10% of s q_c
two     the closed form of the gain at two trials, min{s q (r-e), (1-s)[s(p-r) - q(1-2e)]/2}, and the bound 1/32 (exact rational arithmetic; the bound also symbolically)
table   held-out triples without a dominant instrument when every trial fails with probability 1-s (float64): share and size of the gains, and what simple designs keep of them
limit   the smallest q at which the waiting rule is optimal, relative to s q_c, at horizons 3 to 60 on a grid of (p, e, s) (float64); compared with Bellman values at horizons 3 and 4
largest the largest gain found by local searches over (s, p, q, e) at n = 2, 3, 4, 8, 12, 20 (float64; lower estimates, not bounds)
usage: python check32_silent_votes.py random [DRAWS [SEED]] | two [DRAWS] | table | limit [PART PARTS] | all        (`all` writes check32_silent_votes.json)
       python check32_silent_votes.py largest [SECONDS]        (writes check32_largest_gain.json)"""
import json, math, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Fr
from functools import lru_cache
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from check29_critical_availability import critical
from check31_last_two_trials import ROWS
import csv

def exact(s, p, q, e, n):
    """adaptive optimum, all fixed schedules, best design whose last trial alone reacts, waiting rule"""
    r = 1-p; lam, mu = p/r, (1-e)/e
    @lru_cache(None)
    def end(i, j): return min(lam**i*mu**j, Fr(1))
    N = lambda f, i, j, a=s: a*(r*f(i+1, j)+p*f(i-1, j))+(1-a)*f(i, j)
    E = lambda f, i, j: q*(e*f(i, j+1)+(1-e)*f(i, j-1))+(1-q)*f(i, j)
    @lru_cache(None)
    def g(t, i, j): return end(i, j) if t == 0 else min(N(lambda a, b: g(t-1, a, b), i, j), E(lambda a, b: g(t-1, a, b), i, j))
    @lru_cache(None)
    def f(m, k, last, i, j):                                             # m votes and k confirmations, then g_last
        if m: return N(lambda a, b: f(m-1, k, last, a, b), i, j)
        return E(lambda a, b: f(0, k-1, last, a, b), i, j) if k else g(last, i, j)
    wait = (1-s)**n+sum((1-s)**(n-1-k)*s*N(lambda a, b: f(0, k, 0, a, b), 0, 0, Fr(1)) for k in range(n))
    return g(n, 0, 0)/2, [f(m, n-m, 0, 0, 0)/2 for m in range(n+1)], min(f(m, n-1-m, 1, 0, 0) for m in range(n))/2, wait/2

def rand(draws=400, seed=1):
    rng = random.Random(seed); c = dict(vote_dominates=0, confirmation_dominates=0, neither=0, waiting_optimal=0, below=0, waiting_optimal_below=0, below_h_at_most_3_2=0); big = 0
    for _ in range(draws):
        p = Fr(rng.randint(52, 97), 100); r = 1-p; s = Fr(rng.randint(5, 99), 100); n = rng.randint(2, 7); near = rng.random() < .5
        if near:                                                         # close to s q_c
            e = Fr(rng.randint(1, 999), 1000)*r; qc = critical(float(p), float(e), math)[0]; q = Fr(round(10**6*float(s)*qc*(1+rng.choice([-1, 1])*10**rng.uniform(-4, -1))), 10**6)
            if not 0 < q or q*(1-2*e) >= s*(p-r): continue
        else: e = Fr(rng.randint(1, 499), 1000); q = Fr(rng.randint(1, 100), 100)
        ad, fx, one, wait = exact(s, p, q, e, n); best = min(fx)
        if e >= r and q <= s: assert ad == fx[n]; c['vote_dominates'] += 1; continue
        if e <= r and q*(1-2*e) >= s*(p-r): assert ad == fx[0]; c['confirmation_dominates'] += 1; continue
        if e >= r: continue                                              # the names of the instruments are exchanged: covered by symmetry
        assert q < s and ad <= one < best; c['neither'] += 1; big = max(big, best-ad); x = q/s; qc = critical(float(p), float(e), math)[0]
        if abs(float(x)/qc-1) < 1e-9: continue
        if float(x) > qc:
            assert wait == ad; c['waiting_optimal'] += 1; W = [Fr(1, 2)]+[exact(Fr(1), p, x, e, M)[1][1] for M in range(1, n+1)]; assert ad == sum(math.comb(n, M)*s**M*(1-s)**(n-M)*W[M] for M in range(n+1))
        else:
            c['below'] += 1; c['waiting_optimal_below'] += wait == ad
            if math.log((1-e)/e) <= 1.5*math.log(p/r)-1e-9 and n >= 3: assert wait > ad; c['below_h_at_most_3_2'] += 1
    out = dict(seed=seed, draws=draws, largest_gain_pp=round(100*float(big), 3), **c); print('exact, votes that can be silent:', out); return out

def many():
    with ProcessPoolExecutor(6) as pool: R = list(pool.map(rand, [1000]*6, range(1, 7)))
    return dict(seeds=R, total={k: sum(r[k] for r in R) for k in R[0] if k not in ('seed', 'largest_gain_pp')})

def two(draws=20000):
    rng = random.Random(7); hit = 0; big = Fr(0); F = lambda s, p, q, e: min(s*q*(1-p-e), (1-s)*(s*(2*p-1)-q*(1-2*e))/2)
    for _ in range(draws):
        p = Fr(rng.randint(501, 999), 1000); e = Fr(rng.randint(1, 999), 1000)*(1-p); s = Fr(rng.randint(1, 999), 1000); q = s*(2*p-1)/(1-2*e)*Fr(rng.randint(1, 999), 1000)
        ad, fx, one, wait = exact(s, p, q, e, 2); g = min(fx)-ad; hit += 1; assert g == F(s, p, q, e) == min(fx)-wait and 0 < g < Fr(1, 32); big = max(big, g)
    ad, fx, _, _ = exact(Fr(3, 4), Fr(5, 6), Fr(1, 4), Fr(1, 10**9), 2); near = min(fx)-ad; assert Fr(1, 32)-Fr(1, 10**8) < near < Fr(1, 32)
    import sympy as sp; S, R, a, b = sp.symbols('S R a b', positive=True); bound = S**2*R*(1-S)*(1-2*R)/(2*S*R+1-S)                                # the q-free upper bound; a = 2 s r, b = 1-s, c = 1-a-b
    assert sp.simplify(bound.subs({R: a/(2*S)}).subs(S, 1-b)-a*b*(1-a-b)/(2*(a+b))) == 0 and bound.subs({S: sp.Rational(3, 4), R: sp.Rational(1, 6)}) == sp.Rational(1, 32)
    out = dict(triples=hit, largest_gain_pp=float(100*big), near_extremal_pp=float(100*near)); print('two trials:', out); return out

# ---------------------------------------------------------------- double precision
def values(s, p, q, e, n, last=()):
    """errors in percent: adaptive, best fixed, best design with the last k trials adaptive, waiting rule"""
    r = 1-p; I = np.arange(-n-1, n+2); o = n+1; end = np.minimum(np.exp(I[:, None]*math.log(p/r)+I[None, :]*math.log((1-e)/e)), 1.)
    def N(f, a=s): h = f.copy(); h[1:-1] = a*(r*f[2:]+p*f[:-2])+(1-a)*f[1:-1]; return h
    def E(f): h = f.copy(); h[:, 1:-1] = q*(e*f[:, 2:]+(1-e)*f[:, :-2])+(1-q)*f[:, 1:-1]; return h
    G = [end]
    for _ in range(n): G.append(np.minimum(N(G[-1]), E(G[-1])))
    def fixed(f, k):
        best = np.inf
        for c in range(k+1):
            z = f
            for _ in range(k-c): z = N(z)
            best = min(best, z[o, o]); f = E(f)
        return best
    z = N(end, 1.); w = (1-s)**n
    for k in range(n): w += (1-s)**(n-1-k)*s*z[o, o]; z = E(z)
    return 50*G[n][o, o], 50*fixed(end, n), [50*fixed(G[k], n-k) for k in last], 50*w

def heldout():
    T = {(x['p'], x['q'], x['e']) for x in csv.DictReader(open(ROWS)) if x['regime'] == 'neither'}; return [tuple(float(Fr(z)) for z in k) for k in sorted(T)]

def table_row(arg):
    s, n = arg; T = heldout(); above = np.array([q >= critical(p, e, math)[0] for p, q, e in T]); V = [values(s, p, s*q, e, n, (1, 2) if n > 2 else (1, 1)) for p, q, e in T]; ad, fx, l1, l2, w = (np.array(z) for z in zip(*[(a, b, *c, d) for a, b, c, d in V])); g = fx-ad
    assert s == 1 or ((g > 1e-9).all() and np.abs(w-ad)[above].max() < 1e-9)
    return dict(s=s, n=n, triples=len(T), above=int(above.sum()), strict=float((g > 1e-9).mean()), median=float(np.median(g)), p90=float(np.quantile(g, .9)), maximum=float(g.max()), median_above=float(np.median(g[above])), median_below=float(np.median(g[~above])),
                last_one=float((fx-l1).sum()/g.sum()) if g.sum() > 1e-6 else None, last_two=float((fx-l2).sum()/g.sum()) if g.sum() > 1e-6 else None)

def table():
    with ProcessPoolExecutor(6) as pool: R = list(pool.map(table_row, [(s, n) for s in (1., .95, .9, .8, .65, .5) for n in (2, 4, 8, 12)]))
    for x in R: print({k: round(v, 4) if isinstance(v, float) else v for k, v in x.items()})
    return R

def first_bad(s, p, x, e, depth):
    """first number of trials left at which the waiting rule takes the worse instrument, that is a confirmation before any vote has arrived would be better or a vote after one has arrived
    (None: the rule is optimal at horizon depth); x = q/s.  h is the advantage of a confirmation, divided by s and by the square root of the likelihood ratio"""
    r = 1-p; u, v = math.log(p/r), math.log((1-e)/e); N = depth+2; I = np.arange(-N, N+1); z = np.abs(I[:, None]*u+I[None, :]*v); a, b = math.sqrt(p*r), x*math.sqrt(e*(1-e))
    h = np.maximum(x*((1-e)*np.exp(-z/2)-e*np.exp(np.minimum(z, 700)/2)), 0)-np.maximum(p*np.exp(-z/2)-r*np.exp(np.minimum(z, 700)/2), 0)
    for t in range(1, depth+1):
        tol = 1e-13*np.abs(h).max()
        if h[N, N] > tol or t < depth and (h[N+1, N-(depth-1-t):N+depth-t] < -tol).any(): return t
        P, M = np.maximum(h, 0), np.maximum(-h, 0); g = (1-x)*P; g[:, 1:-1] += b*(P[:, 2:]+P[:, :-2]); g[1:-1] -= a*(M[2:]+M[:-2]); h = s*g+(1-s)*h
    return None
def boundary(s, p, e, depth):
    lo, hi = 0., (2*p-1)/(1-2*e)
    for _ in range(30):
        m = (lo+hi)/2; lo, hi = (lo, m) if first_bad(s, p, m, e, depth) is None else (m, hi)
    return hi
def limit_job(z): s, p, e = z; qc = critical(p, e, math)[0]; return dict(s=s, p=p, e=e, h=math.log((1-e)/e)/math.log(p/(1-p)), ratio=[boundary(s, p, e, d)/qc for d in (3, 4, 8, 20, 60)])
def limit(part=0, parts=1):
    Z = [(s, p, e) for s in (.2, .5, .8, .95) for p in (.55, .6, .65, .7, .75, .8, .85, .9, .95) for e in (.001, .01, .03, .06, .1, .15, .2, .25, .3, .35, .4) if e < 1-p-1e-9][part::parts]
    with ProcessPoolExecutor(6 if parts == 1 else 1) as pool: R = list(pool.map(limit_job, Z))
    for r in R[::9]:                                                     # the recursion against the errors themselves, on either side of the boundary
        for d, k in ((3, 0), (4, 1)):
            for f, ok in ((1+1e-3, True), (1-1e-3, False)): v = values(r['s'], r['p'], min(f*r['ratio'][k]*r['s']*critical(r['p'], r['e'], math)[0], 1.), r['e'], d); assert (v[3]-v[0] < 1e-10) == ok, (r, d, f, v)
    x = np.array([r['ratio'] for r in R]); low = np.array([r['h'] <= 1.5 for r in R]); assert x.max() < 1+1e-6 and (np.abs(x[low]-1) < 1e-6).all()
    out = dict(settings=len(R), h_at_most_3_2=int(low.sum()), smallest_ratio_by_horizon=dict(zip(('3', '4', '8', '20', '60'), x.min(0).tolist())), median_ratio_at_60=float(np.median(x[:, 4]))); print('boundary of the waiting rule over s q_c:', out); return out

def climb(z):
    n, seconds = z; import time; from scipy.optimize import minimize; rng = np.random.default_rng(n); t0 = time.time(); top = (0, None); starts = 0; f = lambda x: 1/(1+math.exp(-max(min(x, 40), -40)))
    par = lambda z: (f(z[0]), .5+.499999*f(z[1]), f(z[2]), 1e-9+.499*f(z[3])); gain = lambda z: (lambda v: v[1]-v[0])(values(*par(z), n))
    while time.time()-t0 < seconds:
        o = minimize(lambda z: -gain(z), rng.normal([1, 0, -1.5, -3], 1.5), method='Nelder-Mead', options=dict(maxfev=400, xatol=1e-4, fatol=1e-7)); starts += 1
        if -o.fun > top[0]: top = (-o.fun, par(o.x))
    ad, fx, _, w = values(*top[1], n); return dict(n=n, starts=starts, largest_gain_pp=float(top[0]), **dict(zip('spqe', top[1])), fixed_error=float(fx), adaptive_error=float(ad), waiting_error=float(w))
def largest(seconds=60):
    with ProcessPoolExecutor(6) as pool: R = list(pool.map(climb, [(n, seconds) for n in (2, 3, 4, 8, 12, 20)]))
    for r in R: print({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()})
    json.dump(R, open(os.path.join(HERE, 'check32_largest_gain.json'), 'w'), indent=1)

if __name__ == '__main__':
    a = sys.argv[1:] or ['all']
    if a[0] == 'random': rand(*map(int, a[1:]))
    elif a[0] == 'two': two(*map(int, a[1:]))
    elif a[0] == 'table': table()
    elif a[0] == 'limit': limit(*map(int, a[1:]))
    elif a[0] == 'largest': largest(*map(float, a[1:]))
    else: json.dump(dict(random=many(), two=two(), table=table(), limit=limit()), open(os.path.join(HERE, 'check32_silent_votes.json'), 'w'), indent=1); print('PASS')
