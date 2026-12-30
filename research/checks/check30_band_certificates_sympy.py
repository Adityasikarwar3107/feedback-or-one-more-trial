"""check30: second, separate verification of the 35 certificates of Supplementary Proposition 19.10, with SymPy.

check28 has its own polynomial arithmetic and its own transcription of the inequalities.  Here the inequalities (I1)-(I5), (J1)-(J9)
are typed again from the formulas of the note as rational functions of P=e^{cu/2}, Q=e^{(1-c)u/2}, V=e^{(h-1)u/2} (sympy.polys.fields),
turned into polynomials in the chart variables x,y,t, compared with the polynomials of check28 (they must agree up to a positive
constant), and every certificate identity is expanded with sympy.polys.rings.  Exact rational arithmetic throughout.
usage: python check30_band_certificates_sympy.py"""
import json, os, sys, time
from sympy import QQ
from sympy.polys.fields import field
from sympy.polys.rings import ring
import check28_band_theorem as T
K0, P, Q, V = field('P,Q,V', QQ); R, x, y, t = ring('x,y,t', QQ); X3, X, Y, Z = ring('X,Y,Z', QQ)
def s(c=0, d=0, H=0): m = P**c*Q**d*V**H; return (m-1/m)/2                    # <c*c+d*(1-c)+H*H> with <z>=sinh(zu/2)
S = s(d=1, H=1); a = s(H=1)/S; b = s(d=1)/S; g = s(H=1)*(P+1/P)/S              # gamma=2<H>cosh(cu/2)/S
W = g*g+b*b                                                                   # gamma^2+b^2
M = a*s(c=1, d=-1)-b*b*s(c=1)                                                 # M=-f_2(c)
yd = g*b*s(H=1, d=-1)-a*s(c=1, d=-1); yc = g*b*s(H=1, c=-1)                    # lower bounds of y at 1-c and at c
yHc = g*b*s(c=1)-a*s(c=2, H=-1)                                               # y(H-c) if 2c>=H
def inequalities():
    """name -> expression claimed to be >=0 (multiplied by M where kappa=1-R/M)"""
    E = {}
    def rows(tag, th, Pv, YHc, case):                                          # (I2),(I3),(I5) for given theta, P=y(H-(1-c)), Y(H-c)
        Rv = b*(Pv+YHc); out = {}
        for kM, mu, suf in ((M-Rv, M, tag), (0*M, 0*M+1, None)):               # kappa=1-R/M (times M) and kappa=0
            out[suf] = ((W*mu-kM)*yd+mu*(2*g*b**3*s(H=1, d=-1)+th*g*b*b*s(d=1)+b*Pv-M),
                        ((g*g+3*b*b)*mu-kM)*b*s(H=1, c=-1)-mu*M,
                        ((g*g+(1+th)*b*b)*mu-th*kM)*b*s(d=1))
        return out
    # h>=2, theta=1; K(H-c) is 0, gamma a<H-2c> or gamma a<H-2c>+b^2<H-c>-a<H-1>; K(H-(1-c)) is 0 (clear) or the bracket below
    Pv = g*b*s(d=1); K5 = g*a*s(H=1, c=-1, d=-1)+b*b*s(H=1, d=-1)-a*s(H=1, d=-2); one = K0(1)
    E['I1.A'] = W*b*s(H=1, c=-1)-M
    for i, Kc in ((1, 0*M), (2, g*a*s(H=1, c=-2)), (3, g*a*s(H=1, c=-2)+b*b*s(H=1, c=-1)-a*s(H=1, c=-1, d=-1))):
        o = rows(i, one, Pv, W*b*s(c=1)+Kc, 'A')
        E['I2.A.%d' % i], E['I3.A.%d' % i] = o[i][0], o[i][1]; E['I5.A.%d' % i] = o[i][2]+M*K5
    E['I2.A.0'] = o[None][0]; E['I5.A.0'] = o[None][2]+K5
    # 3/2<h<=2, c<=h/3
    Pv = g*b*s(d=1)-a*s(c=1, d=1, H=-1); YHc = W*b*s(c=1)-g*a*s(c=2, H=-1); K5a = -g*a*s(c=1, d=1, H=-1); K5b = K5a+b*b*s(H=1, d=-1)-a*s(H=1, d=-2)
    f2a = g*a*s(c=1, d=1, H=-1)-a*s(c=2, H=-1)+a*b*s(H=2, c=-2); f2b = g*a*s(c=1, d=1, H=-1)-a*s(c=2, H=-1)+b*b*s(c=2, d=1, H=-1)  # f_2(1-H+c)
    def I4(mu, kM, th, f): return (W*mu-kM)*yHc+mu*(2*g*b**3*s(c=1)+(1+th)*g*b*b*s(H=1, c=-1)+f)
    E['I1.B'] = W*b*s(H=1, c=-1)-M; E['I4a.B'] = I4(one, one, 0*M, f2a)
    th = V**2/(P*P*Q*Q); o = rows('+', th, Pv, YHc, 'B'); kM = M-b*(Pv+YHc)
    E['I2.B+'], E['I3.B+'], v = o['+']; E['I5a.B+'] = v+M*K5a; E['I5b.B+'] = v+M*K5b
    E['I2.B+.0'] = o[None][0]; E['I5a.B+.0'] = o[None][2]+K5a; E['I5b.B+.0'] = o[None][2]+K5b
    E['I4b.B+'] = I4(M, kM, th, f2b); E['I4b.B+.0'] = I4(one, 0*M, th, f2b)
    E['I3.B-'] = o['+'][1]; E['I2.B-'] = (W-1)*yd+2*g*b**3*s(H=1, d=-1)+b*Pv-M; E['I4b.B-'] = I4(one, one, 0*M, f2b)
    # c>=h/3
    nu = -yHc
    E['J1'] = g*b*b*s(H=1, c=-1)-nu; E['J2'] = b**3*s(d=1)-nu; E['J3'] = g*b*s(H=2, c=-1, d=-1)-a*s(H=1, d=-1)
    E['J4'] = 2*g*b*yd+b**4*s(H=1, d=-1)-nu; E['J5'] = 2*g*b**3*s(c=1)-(W-1)*nu; E['J6'] = s(c=2, d=1, H=-2)
    E['J7'] = Pv-b*M; E['J8'] = (g*g+3*b*b-1)*g*b*s(H=1, c=-1)-g*M-b*nu; E['J9'] = (W-1)*yd+2*g*b**3*s(H=1, d=-1)+b*Pv-M
    return E
def to_xyz(e):
    """e times a positive factor as a polynomial in X=P^2, Y=Q^2, Z=V^2"""
    n, d = e.numer, e.denom; S2 = (K0(Q*Q*V*V)-1).numer; k = 0
    while len(d) > 1: q, r = divmod(d, S2); assert not r, 'denominator'; d = q; k += 1
    assert len(d) == 1 and d.LC > 0; mn = [min(m[i] for m in n) for i in range(3)]; out = X3(0)
    for m, c in n.terms():
        i, j, l = (m[r]-mn[r] for r in range(3)); assert i % 2 == j % 2 == l % 2 == 0; out += c*X**(i//2)*Y**(j//2)*Z**(l//2)
    return out
def chart(p, name):
    """substitute the chart and remove common factors 1+x, 1+y, 1+t"""
    u, v, w = 1+x, 1+y, 1+t; top = max(m[2] for m in p); out = R(0); pw = lambda f, n, c={}: c.setdefault((f, n), f**n)
    for (i, j, k), c in p.terms():
        out += c*{'A': lambda: pw(u, i+k)*pw(v, i+j+2*k)*pw(w, k), 'B': lambda: pw(u, i+2*k)*pw(v, i+j+k)*pw(w, k), 'C': lambda: pw(u, i+2*k)*pw(v, i+j+k)*pw(w, top-k)}[name]()
    for f in (u, v, w):
        while True:
            q, r = divmod(out, f)
            if r: break
            out = q
    return out
def same(mine, dic, name):
    """the polynomial of check28; mine must be a positive multiple of it"""
    other = R.from_dict({m: QQ(c) for m, c in dic.items()}); c = mine.LC/other.LC; assert c > 0 and mine == other*c, name; return other
if __name__ == '__main__':
    t0 = time.time(); E = inequalities(); D, K = T.definitions(); C = json.load(open(T.CERT, encoding='utf8')); assert set(E) == set(D) == set(C)
    hyp = {('C1', 'A'): Z*(Y-1)**2*(X*Y-1)+Y*(Y-1)*(Z-1)*(Z-X)-Y*(Z-1)**2*(X-Y), ('C1', 'B'): 2*(Y-1)*(Z-X)-(Z-1)*(X-Y), 'C2': Z-X,
           'C3': 2*X*Z*(Y-1)**2-Y*(Z-1)*(X**2-Z), 'M': to_xyz(M), 'c23': Y**2-X, 'h2': X*Y-Z, 'B1': Z-Y**2, 'B0': Y**2-Z}
    hyp[('C1', 'C')] = hyp[('C1', 'B')]; mult = {'1': R(1), 'x+y+t': x+y+t}; tot = 0; memo = {}
    def H(n, ch):
        if (n, ch) not in memo: memo[n, ch] = same(chart(hyp.get((n, ch), hyp.get(n)), ch), T.hypothesis(n, ch, K), n)
        return memo[n, ch]
    for name, (ch, _, allowed, m) in D.items():
        p = chart(to_xyz(E[name]), ch); split = C[name]['split']
        if split: q, r = divmod(p, chart(Z-1, ch)); assert not r; p = q
        p = same(p, T.target(D[name][1], ch, split), name); rest = p*mult[m]
        for term in C[name]['terms']:
            G = R(1)
            for n in term['g']: assert n in allowed; G *= H(n, ch)
            sig = R.from_dict({tuple(map(int, k.split())): QQ(*map(int, v.split('/'))) if '/' in v else QQ(int(v)) for k, v in term['s'].items()})
            assert all(c >= 0 for c in sig.itercoeffs()), name; tot += len(sig); rest -= G*sig
        assert all(c >= 0 for c in rest.itercoeffs()), name
    print('second implementation: %d inequalities retyped from the note, same polynomials as check28; %d multipliers, all identities confirmed (%.0f s)\nPASS' % (len(E), tot, time.time()-t0))
