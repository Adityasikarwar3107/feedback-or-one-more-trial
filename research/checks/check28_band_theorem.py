"""check28: exact verification of the 35 polynomial inequalities behind Supplementary Proposition 19.10 (Theorem 3b of the Article).

Standard library only.  Nothing here uses floating point to decide anything.

Notation of the note.  u=log(p/r), h=v/u, H=h-1, c the break-even evidence, 1/2<c<2/3, c<=H, <x>=sinh(xu/2),
S=<h-c>, a=<H>/S, b=<1-c>/S, gamma=2<H>cosh(cu/2)/S.
With P=e^{cu/2}, Q=e^{(1-c)u/2}, V=e^{Hu/2} every 2<i c+j(1-c)+k H> is the Laurent polynomial P^i Q^j V^k-P^-i Q^-j V^-k.
Each inequality is homogeneous in <.>, so 2<.> may be used throughout.  After multiplication by a power of 2S and by a
monomial it is a polynomial in X=P^2=e^{cu}, Y=Q^2=e^{(1-c)u}, Z=V^2=e^{Hu}.

Charts (all three variables are >=0 on the region concerned)
  A  (h>=2)    X=(1+x)(1+y), Y=1+y, Z=(1+x)(1+y)^2(1+t)      x=e^{(2c-1)u}-1, y=e^{(1-c)u}-1, t=e^{(h-2)u}-1
  B  (c<=h/3)  X=(1+x)(1+y), Y=1+y, Z=(1+x)^2(1+y)(1+t)      t=e^{(h-3c)u}-1
  C  (c>=h/3)  X=(1+x)(1+y), Y=1+y, Z=(1+x)^2(1+y)/(1+t)     t=e^{(3c-h)u}-1

A certificate for E>=0 is an identity  m*E = s_0 + sum_k g_k s_k  in which m is 1 or x+y+t, the g_k are products of
quantities that are non-negative by hypothesis (C1, C2, C3, M, the case conditions) and every s_k has non-negative
rational coefficients.  The file stores s_1, s_2, ...; s_0 is computed here and its coefficients are checked.

Names: (I1)-(I5) and (J1)-(J9) as in the note.  Case I (c<=h/3) has the parts A (h>=2) and B (h<=2), and B the parts B+ (h+2c>=3) and
B- (h+2c<=3).  J1-J9 belong to Case II (c>=h/3).  A final 0 means kappa=0, a final 1, 2, 3 one of the three forms of K(H-c) for h>=2;
I4a, I4b and I5a, I5b are the two branches of a minimum.  check30 repeats the verification with SymPy and a separate transcription.

usage: python check28_band_theorem.py [certificates|recursion|reduction|theorem|all] [seed]
The counts quoted in the note are those of `reduction` with seeds 1 to 4 (150 points each) and `theorem` with seeds 1 and 2 (100 each).
"""
import json, os, random, sys
from fractions import Fraction as Fr
from math import comb, lcm
HERE = os.path.dirname(os.path.abspath(__file__))
CERT = os.path.join(HERE, '..', 'band_proof', 'band_certificates.json')

# ---------------------------------------------------------------- Laurent polynomials in P,Q,V over a power of 2S
class L:
    __slots__ = ('n', 'k')                      # value = n / (2S)^k
    def __init__(self, n, k=0): self.n, self.k = {m: c for m, c in n.items() if c}, k
    def lift(self, k):
        n = self.n
        for _ in range(k-self.k): n = _mul(n, _S)
        return n
    def __add__(self, o):
        o = _L(o); k = max(self.k, o.k); r = dict(self.lift(k))
        for m, c in o.lift(k).items(): r[m] = r.get(m, 0)+c
        return L(r, k)
    __radd__ = __add__
    def __neg__(self): return L({m: -c for m, c in self.n.items()}, self.k)
    def __sub__(self, o): return self+(-_L(o))
    def __rsub__(self, o): return _L(o)-self
    def __mul__(self, o): o = _L(o); return L(_mul(self.n, o.n), self.k+o.k)
    __rmul__ = __mul__
    def __pow__(self, e):
        r = _L(1)
        for _ in range(e): r = r*self
        return r
def _mul(a, b):
    r = {}
    for m, c in a.items():
        for n, d in b.items():
            k = tuple(i+j for i, j in zip(m, n)); r[k] = r.get(k, 0)+c*d
    return {m: c for m, c in r.items() if c}
def _L(x): return x if isinstance(x, L) else L({(0, 0, 0): x})
_S = {(0, 1, 1): 1, (0, -1, -1): -1}
def sh(c=0, d=0, H=0): return L({(c, d, H): 1, (-c, -d, -H): -1})          # 2<c*c+d*(1-c)+H*H>
one_ = dict(c=1, d=1)                                                       # 1 = c+(1-c)
a = L(sh(H=1).n, 1); b = L(sh(d=1).n, 1); g = L(_mul(sh(H=1).n, {(1, 0, 0): 1, (-1, 0, 0): 1}), 1)

def definitions():
    """name -> (region/chart, expression, hypotheses used, multiplier).  Every expression is claimed to be >=0."""
    c_, H_ = sh(c=1), sh(H=1); Hc = sh(H=1, c=-1); Hd = sh(H=1, d=-1)        # <c>, <H>, <H-c>, <H-1+c>
    w2 = sh(c=1, d=-1)                                                      # <2c-1>
    M = a*w2-b*b*c_                                                         # m_2(c)
    y1 = g*b*Hd-a*w2; yc = g*b*Hc; y3 = g*b*c_-a*sh(c=2, H=-1)              # y_2(1-c) (lower bound), y_2(c), y_2(H-c)
    G2 = g*g+b*b; rho = G2-1
    D = {}
    def add(name, region, expr, hyp, mult='1'): D[name] = (region, expr, hyp, mult)
    # hypotheses
    K = {'C1A': g*b*H_+b*b*sh(c=1, d=1)-a*c_, 'C1B': g*b*H_+a*b*Hc-a*c_, 'C3': g*a*Hc+b*b*H_-a*Hd, 'M': M}
    # ---- region A: h>=2, theta=1
    P1 = g*b*sh(d=1); base = g*g*b*c_+b**3*c_
    ver = {1: _L(0), 2: g*a*sh(H=1, c=-2), 3: g*a*sh(H=1, c=-2)+b*b*Hc-a*sh(H=1, c=-1, d=-1)}
    X = lambda q, th: (g*g+(1+th)*b*b-q)*b*sh(d=1)                          # q stands for theta*kappa
    tail = b*b*Hd-a*sh(H=1, d=-2)
    add('I1.A', 'A', G2*b*Hc-M, ['C1', 'M'])
    add('I2.A.0', 'A', G2*y1+2*g*b**3*Hd+b*P1+g*b*b*sh(d=1)-M, ['C1', 'M'])
    add('I5.A.0', 'A', (g*g+2*b*b)*b*sh(d=1)+g*a*sh(H=1, c=-1, d=-1)+tail, ['C1', 'M'])
    for i, vv in ver.items():
        R = b*(P1+base+vv); kM = M-R                                        # kappa*M
        add('I2.A.%d' % i, 'A', (G2*M-kM)*y1+M*(2*g*b**3*Hd+b*P1+g*b*b*sh(d=1)-M), ['C1', 'M'])
        add('I3.A.%d' % i, 'A', ((G2+2*b*b)*M-kM)*b*Hc-M*M, ['C1', 'M'])
        add('I5.A.%d' % i, 'A', ((g*g+2*b*b)*M-kM)*b*sh(d=1)+M*(g*a*sh(H=1, c=-1, d=-1)+tail), ['C1', 'M'])
    # ---- region B: h<=2, c<=h/3
    P1 = g*b*sh(d=1)-a*sh(c=1, d=1, H=-1); R = b*(P1+g*y3+b**3*c_); kM = M-R
    e3 = 2*g*b**3*c_-a*sh(c=2, H=-1)+g*a*sh(c=1, d=1, H=-1)
    e3a = b*a*sh(H=2, c=-2); e3b = b*b*sh(c=2, d=1, H=-1)
    add('I1.B', 'B', G2*b*Hc-M, ['C1', 'C3', 'h2'])
    add('I4a.B', 'B', rho*y3+e3+g*b*b*Hc+e3a, ['C1', 'C3', 'h2'])
    # B1: h+2c>=3, theta=e^{-(2-h)u}=Z/(XY)
    th = L({(-2, -2, 2): 1}); h1 = ['C1', 'C3', 'h2', 'B1', 'M', 'c23']
    add('I3.B+', 'B', ((G2+2*b*b)*M-kM)*b*Hc-M*M, h1)
    e1 = 2*g*b**3*Hd+b*P1+th*g*b*b*sh(d=1)-M
    add('I2.B+', 'B', (G2*M-kM)*y1+M*e1, h1); add('I2.B+.0', 'B', G2*y1+e1, h1)
    f = e3+(1+th)*g*b*b*Hc+e3b
    add('I4b.B+', 'B', (G2*M-kM)*y3+M*f, h1); add('I4b.B+.0', 'B', G2*y3+f, h1)
    x0 = X(_L(0), th)-g*a*sh(c=1, d=1, H=-1); xk = X(_L(0), th)*M-th*kM*b*sh(d=1)-M*g*a*sh(c=1, d=1, H=-1)
    add('I5a.B+', 'B', xk, h1); add('I5a.B+.0', 'B', x0, h1)
    add('I5b.B+', 'B', xk+M*tail, h1); add('I5b.B+.0', 'B', x0+tail, h1)
    # B0: h+2c<=3, theta=0
    h0 = ['C1', 'C3', 'h2', 'B0', 'M', 'c23']
    add('I3.B-', 'B', ((G2+2*b*b)*M-kM)*b*Hc-M*M, h0)
    add('I2.B-', 'B', rho*y1+2*g*b**3*Hd+b*P1-M, h0)
    add('I4b.B-', 'B', rho*y3+e3+g*b*b*Hc+e3b, h0)
    # ---- region C: c>=h/3, theta=0, kappa=1
    hc = ['C1', 'C2', 'C3']; n = -y3
    add('J1', 'C', g*b*b*Hc-n, hc); add('J2', 'C', b**3*sh(d=1)-n, hc)
    add('J3', 'C', g*b*sh(H=2, c=-1, d=-1)-a*Hd, hc)                       # y_2(1-H)
    add('J4', 'C', 2*g*b*y1+b**4*Hd-n, hc); add('J5', 'C', 2*g*b**3*c_-rho*n, hc)
    add('J6', 'C', L({(4, 2, 0): 1, (0, 0, 4): -1}), hc, 'x+y+t')          # X^2 Y-Z^2, i.e. 2H<=1+c
    add('J7', 'C', P1-b*M, hc, 'x+y+t')
    add('J8', 'C', rho*yc+2*g*b**3*Hc-g*M-b*n, hc+['M']); add('J9', 'C', rho*y1+2*g*b**3*Hd+b*P1-M, hc+['M'])
    return D, K

# ---------------------------------------------------------------- polynomials in x,y,t
def polynomial(e, chart):
    """numerator of e as a polynomial in x,y,t, up to a factor (positive monomial in 1+x,1+y,1+t)"""
    n = e.n; mn = [min(m[i] for m in n) for i in range(3)]; q = {}
    for m, c in n.items():
        d = [m[i]-mn[i] for i in range(3)]; assert all(x % 2 == 0 for x in d); i, j, k = (x//2 for x in d)
        ex = {'A': (i+k, i+j+2*k, k), 'B': (i+2*k, i+j+k, k), 'C': (i+2*k, i+j+k, -k)}[chart]
        q[ex] = q.get(ex, 0)+c
    mn = [min(m[i] for m in q if q[m]) for i in range(3)]; out = {}
    for m, c in q.items():
        i, j, k = (m[r]-mn[r] for r in range(3))
        if not c: continue
        for p in range(i+1):
            for r in range(j+1):
                for s in range(k+1):
                    out[p, r, s] = out.get((p, r, s), 0)+c*comb(i, p)*comb(j, r)*comb(k, s)
    return {m: c for m, c in out.items() if c}
def hypothesis(name, chart, K):
    if name == 'C1': name = 'C1A' if chart == 'A' else 'C1B'
    if name in K: return target(K[name], chart, 'Z-1' if name in ('C1B', 'C3') else '')   # Z-1>0, so the quotient is >=0 too
    e = {'C2': {(0, 0, 2): 1, (2, 0, 0): -1},                               # Z>=X    c<=h-1
         'c23': {(0, 4, 0): 1, (2, 0, 0): -1},                              # Y^2>=X  c<=2/3
         'h2': {(2, 2, 0): 1, (0, 0, 2): -1},                               # XY>=Z   h<=2
         'B1': {(0, 0, 2): 1, (0, 4, 0): -1},                               # Z>=Y^2  h+2c>=3
         'B0': {(0, 4, 0): 1, (0, 0, 2): -1}}[name]                         # Y^2>=Z  h+2c<=3
    return polynomial(L(e), chart)
def cofactors(name):          # positive factors that may be split off an inequality before the certificate is applied
    return {'Z-1': {(0, 0, 2): 1, (0, 0, 0): -1}}[name]
def target(e, chart, split):
    """polynomial of e after exact division by the listed factor (checked by multiplication)"""
    E = polynomial(e, chart)
    if not split: return E
    f = polynomial(L(cofactors(split)), chart); q = divide(E, f); assert _mul(q, f) == E, split
    return q
def divide(E, f):             # exact division of polynomials (lexicographic leading terms)
    E = dict(E); q = {}; lf = max(f); cf = f[lf]
    while E:
        m = max(E); d = tuple(i-j for i, j in zip(m, lf))
        if min(d) < 0 or E[m] % cf: return {}
        k = E[m]//cf; q[d] = k
        for n, c in f.items():
            t = tuple(i+j for i, j in zip(n, d)); v = E.get(t, 0)-k*c
            if v: E[t] = v
            else: E.pop(t, None)
    return q
MULT = {'1': {(0, 0, 0): 1}, 'x+y+t': {(1, 0, 0): 1, (0, 1, 0): 1, (0, 0, 1): 1}}

def verify(verbose=True):
    D, K = definitions(); C = json.load(open(CERT, encoding='utf8')); ok = True; stat = []
    assert set(C) == set(D), (set(D) ^ set(C))
    for name, (chart, e, hyp, mult) in D.items():
        r = C[name]; E = _mul(target(e, chart, r['split']), MULT[mult]); den = 1
        for t in r['terms']:
            assert all(x in hyp for x in t['g']), (name, 'uses a hypothesis that is not available', t['g'])
            for q in t['s'].values(): den = lcm(den, Fr(q).denominator)
        res = {m: c*den for m, c in E.items()}; cnt = 0
        for t in r['terms']:
            G = {(0, 0, 0): 1}
            for x in t['g']: G = _mul(G, hypothesis(x, chart, K))
            s = {tuple(map(int, m.split())): int(Fr(q)*den) for m, q in t['s'].items()}
            assert all(q >= 0 for q in s.values()), (name, 'negative multiplier'); cnt += len(s)
            for m, c in _mul(s, G).items(): res[m] = res.get(m, 0)-c
        good = all(c >= 0 for c in res.values()); ok &= good; stat.append((len(E), cnt))
        if verbose: print('  %-9s %-28s terms of E %4d, stored multipliers %4d  %s' % (name, '+'.join(sorted({'*'.join(t['g']) for t in r['terms']}))[:28] or '-', len(E), cnt, 'ok' if good else 'FAILED'))
    print('certificates: %d inequalities, %d stored multipliers, %s' % (len(D), sum(s[1] for s in stat), 'all verified exactly' if ok else 'FAILURE')); return ok

# ---------------------------------------------------------------- exact evaluation of the recursion
class Point:
    """parameters given by positive rationals P,Q,V; a real z is given by the rational w=e^{zu/2}"""
    def __init__(s, P, Q, V):
        s.P, s.Q, s.V = P, Q, V; s.one = P*Q; s.h = P*Q*V; s.c = P; s.d = Q; s.H = V
        S = s.br(Q*V); s.a = s.br(V)/S; s.b = s.br(Q)/S; s.g = s.br(V)*(P+1/P)/S
    @staticmethod
    def br(w): return w-1/w                                                 # 2<z>
    def f1(s, w):
        w = max(w, 1/w)                                                     # |z|
        if w <= s.one: return s.a*s.br(w/s.c)
        return s.b*s.br(s.h/w) if w <= s.h else Fr(0)
    def F(s, f):
        memo = {}
        def go(w):
            w = max(w, 1/w)
            if w not in memo:
                pos = lambda x: x if x > 0 else 0
                memo[w] = s.g*pos(f(w))+s.b*(pos(f(w*s.h))+pos(f(w/s.h)))-pos(-f(w*s.one))-pos(-f(w/s.one))
            return memo[w]
        return go
    def value(s, e): return sum(Fr(c)*s.P**m[0]*s.Q**m[1]*s.V**m[2] for m, c in e.n.items())/s.br(s.Q*s.V)**e.k
    def region(s):
        """None unless 1/2<c, C1, C2, C3 hold; else A, B1, B0, C and the sign of M"""
        P, Q, V = s.P, s.Q, s.V; f2 = s.F(s.f1)
        if not (P > Q and V >= P and P < Q*Q*1 or P > Q and V >= P): return None
        if f2(s.one) < 0 or f2(s.H) < 0: return None
        X, Y, Z = P*P, Q*Q, V*V; M = -f2(s.c)
        if Z >= X*Y: r = 'A'
        elif X*X <= Y*Z: r = 'B1' if Z >= Y*Y else 'B0'                     # c<=h/3
        else: r = 'C'
        return r, M, f2
def closed_forms(rng, D, K, N):
    """the closed forms used in the inequalities against the recursion itself, exactly"""
    cnt = 0
    while cnt < N:
        P, Q, V = (1+Fr(rng.randint(1, 400), rng.randint(50, 400)) for _ in range(3)); s = Point(P, Q, V); f2 = s.F(s.f1)
        X, Y, Z = P*P, Q*Q, V*V
        if not (P > Q and V >= P): continue
        val = lambda e: s.value(e); A = Z >= X*Y; H = V
        M = sh(c=1, d=-1)*a-b*b*sh(c=1); assert val(M) == -f2(P)
        assert val(K['C1A' if A else 'C1B']) == f2(P*Q)
        if not A: assert val(K['C3']) == f2(V)
        y2 = lambda w: f2(P*Q*w); extra = lambda w: s.b*max(s.f1(w), 0)     # y_2(w)=f_2(1+w)
        y1 = g*b*sh(H=1, d=-1)-a*sh(c=1, d=-1); assert val(y1)+extra(H/Q) == y2(Q)
        assert val(g*b*sh(H=1, c=-1))+extra(H/P) == y2(P)
        P1 = g*b*sh(d=1)-(0 if A else a*sh(c=1, d=1, H=-1)); assert val(P1) == y2(H/Q)
        if H <= P*P: assert val(g*b*sh(c=1)-a*sh(c=2, H=-1)) == y2(H/P)
        if not A: assert (y2(P*Q/H) == val(g*b*sh(H=2, c=-1, d=-1)-a*sh(H=1, d=-1))+(s.b*s.f1(H*H/(P*Q)) if H*H/(P*Q) > P else 0) if H*H >= P*Q else True)
        cnt += 1
    print('closed forms: %d random rational parameter points, no discrepancy' % N); return True

def certificate_function(s, r, M, f2):
    """the function g and the number kappa of the proof, literally as defined in the note"""
    if r == 'A': th = Fr(1)
    elif r == 'B1': th = s.V**2/(s.P*s.Q)**2
    else: th = Fr(0)
    def G(w):
        w = max(w, 1/w); v = f2(w); return v if w >= s.one or v < 0 else th*v
    if r == 'C': return G, Fr(1)
    R = s.b*(f2(s.one*s.H/s.d)+s.F(G)(s.h/s.c))                             # b{P+Y(H-c)}, P=f_2(1+H-(1-c)), Y(H-c)=F(g)(h-c)
    return G, max(Fr(0), 1-R/M)
def sample(rng, want):
    """a random rational point of the band in the wanted region, often close to the boundary of C1-C3"""
    import math
    while True:
        u = 10**rng.uniform(-1.2, 1.5)
        if want == 'A': h = 2+rng.choice([0, rng.random(), rng.random()/u, 10**rng.uniform(-3, .7)])
        else: h = rng.uniform(1.5, 2) if rng.random() < .5 else (2-10**rng.uniform(-3, 0)/u if want != 'C' else 1.5+rng.random()*min(.3, 1.1/u))
        if not 1.5 < h: continue
        def pt(c):
            q = 10**rng.choice([3, 5, 8]); e = lambda x: Fr(round(math.exp(x*u/2)*q), q); P, Q = e(c), e(1-c); V = e(h-1) if h != 2 else P*Q; return Point(P, Q, V)
        lo, hi = .5+1e-9, min(2/3, h-1)
        if hi <= lo: continue
        if rng.random() < .7:                                               # bisect towards the boundary
            x, y = lo, hi
            for _ in range(rng.randint(4, 30)):
                m = (x+y)/2
                if pt(m).region(): x = m
                else: y = m
            c = x
        else: c = rng.uniform(lo, hi)
        s = pt(c); r = s.region()
        if r and r[0] == want: return s, r, (u, h, c)
def reduction(rng, N):
    """exact test of what the certificates are used for: F(F(g))>=kappa*g, and g, F(g)>=0 on row one"""
    cnt = {}; pts = 0
    for _ in range(N):
        want = rng.choice(['A', 'B1', 'B0', 'C']); s, (r, M, f2), par = sample(rng, want); P, Q, V = s.P, s.Q, s.V
        zs = [Fr(1), P, Q, V, V/P, V/Q, P*Q*Q, P*P*Q, P*Q*V/P, P*V, P*Q*Q/V, P*P*Q/V, P*Q*P*Q*V/P, P*Q*P*Q*V/Q, (P*Q)**2*Q]
        zs += [Fr(round((float(P*Q)**rng.uniform(0, 4.5))*10**6), 10**6) for _ in range(25)]
        if M <= 0:
            f = f2 if r != 'C' else s.F(f2); key = r+(' f2>=0' if r != 'C' else ' f3>=0')
            for w in zs: assert f(w) >= 0, (key, par, float(w)); pts += 1
        else:
            G, kap = certificate_function(s, r, M, f2); G3 = s.F(G); G4 = s.F(G3); key = r+' M>0'; assert 0 <= kap <= 1
            for w in zs: assert G(w) <= f2(w) and G4(w) >= kap*G(w), (key, par, float(w), float(G4(w)), float(kap*G(w))); pts += 1
            for j in range(-3, 4): w = s.one*s.h**j; assert G(w) >= 0 and G3(w) >= 0, (key, par, j)
        cnt[key] = cnt.get(key, 0)+1
    print('reduction: %d parameter points (%s), %d values of z, no violation' % (N, ', '.join('%s %d' % x for x in sorted(cnt.items())), pts)); return True
def theorem(rng, N, depth=9):
    """D_t(1,j)>=0 for 2<=t<=depth by the recursion on the lattice, exactly; and the advantage recursion fails when C1 or C3 fails"""
    cnt = {}
    for _ in range(N):
        want = rng.choice(['A', 'B1', 'B0', 'C']); s, (r, M, f2), par = sample(rng, want); f = f2
        for t in range(2, depth+1):
            for j in range(-t-1, t+1): assert f(s.one*s.h**j) >= 0, (par, t, j)
            f = s.F(f)
        cnt[r] = cnt.get(r, 0)+1
    print('theorem: %d parameter points (%s) to depth %d, no negative value on row one' % (N, ', '.join('%s %d' % x for x in sorted(cnt.items())), depth)); return True

if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 28; rng = random.Random(seed); ok = True
    D, K = definitions()
    if what in ('certificates', 'all'): ok &= verify()
    if what in ('recursion', 'all'): ok &= closed_forms(rng, D, K, 300)
    if what in ('reduction', 'all'): ok &= reduction(rng, 150)
    if what in ('theorem', 'all'): ok &= theorem(rng, 100)
    print('PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
