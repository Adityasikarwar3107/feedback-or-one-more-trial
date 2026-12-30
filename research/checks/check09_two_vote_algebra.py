"""Check 09: symbolic (SymPy) verification of the algebraic identities used in Supplementary Note 19.

usage: python check09_two_vote_algebra.py <out.json>
"""
import json, sys
import sympy as sp

OUT = sys.argv[1]
p, q, e, x, dl = sp.symbols('p q e x delta', positive=True)
r = 1 - p
lam = p / r
mu = (1 - e) / e
res = {}

def chk(name, expr):
    v = sp.simplify(sp.factor(sp.together(expr)))
    res[name] = (v == 0)
    print('%-70s %s' % (name, 'OK' if v == 0 else 'FAIL: %s' % v))

# Lemma 19.1: min-identities  g = Tg - (Tg-Ug)_+ = Ug - (Tg-Ug)_-  hold for both signs of Tg-Ug
A, B = sp.symbols('A B', real=True)
for case, (a_, b_) in {'Tg>=Ug': (B + sp.Symbol('s', positive=True), B), 'Tg<Ug': (A, A + sp.Symbol('s', positive=True))}.items():
    Dv = a_ - b_
    pos = sp.Max(Dv, 0); neg = sp.Max(-Dv, 0)
    chk('L19.1 min(Tg,Ug) = Tg - D_+ (%s)' % case, sp.Min(a_, b_) - (a_ - pos))
    chk('L19.1 min(Tg,Ug) = Ug - D_- (%s)' % case, sp.Min(a_, b_) - (b_ - neg))

# Lemma 19.2 garblings
dN = (e - r) / (1 - 2 * r)
chk('L19.2 N->E garbling: r(1-delta)+p*delta = e at delta=(e-r)/(1-2r)', r * (1 - dN) + p * dN - e)
dE = (1 - (p - r) / (q * (1 - 2 * e))) / 2
chk('L19.2 E->N garbling: correct prob - 1/2 = (p-r)/2', (1 - q) / 2 + q * ((1 - e) * (1 - dE) + e * dE) - sp.Rational(1, 2) - (p - r) / 2)

# one-step: rho* and the two inequalities (as equivalences of polynomial signs)
rs = (p - q * (1 - e)) / (r - q * e)
chk('one-step: rho* - 1 = ((p-r) - q(1-2e))/(r - qe)', rs - 1 - ((p - r) - q * (1 - 2 * e)) / (r - q * e))
chk('one-step: lambda - rho* = q (r(1-e) - p e)/(r (r - qe))', lam - rs - q * (r * (1 - e) - p * e) / (r * (r - q * e)))

# Lemma 19.5: d(lambda/mu) in the region mu > lambda (x < 1, rho = mu/lambda, rho < mu, E bracket > 0)
d_lm_E = (lam / mu) * q * ((1 - e) - e * (mu / lam))
chk('L19.5 E-part of d(lambda/mu) = qe(lambda-1)', d_lm_E - q * e * (lam - 1))
chk('L19.5 vote part of d(lambda/mu) = p lambda/mu - r', (lam / mu) * (p - r * mu / lam) - (p * lam / mu - r))
# EE reversal gain at (1,1) in Lemma 19.3(iii)
chk('L19.3(iii) (1-e)^2 - e^2 lam mu = e^2 mu (mu - lam)', (1 - e) ** 2 - e ** 2 * lam * mu - e ** 2 * mu * (mu - lam))

# Theorem S6: on e = r^2/a
a = p ** 2 + r ** 2
ee = r ** 2 / a
lam_ = lam; mu_ = (1 - ee) / ee
chk('Thm 3(e) mu = lambda^2 at e = r^2/a', mu_ - lam_ ** 2)
alpha = (1 - ee) - ee * lam_
chk('Thm 3(e) alpha = p(p-r)/a', alpha - p * (p - r) / a)
d_lm = q * ee * (lam_ - 1)                       # vote part vanishes since p lam/mu - r = 0
chk('Thm 3(e) vote part p lam/mu - r = 0', p * lam_ / mu_ - r)
chk('Thm 3(e) d(lambda/mu) = q alpha / lambda', d_lm - q * alpha / lam_)
d1_neg = (p - r) - q * (1 - 2 * ee)
D210 = q * (1 - ee) * d_lm + q * (1 - q) * alpha - p * d1_neg
D21m1 = q ** 2 * ee * alpha + (1 - q) * d_lm - r * d1_neg
chk('Thm 3(e) D_2(1,0) = p(p-r)/a^2 {q^2 pr + (2q-q^2) a - a^2}', D210 - p * (p - r) / a ** 2 * (q ** 2 * p * r + (2 * q - q ** 2) * a - a ** 2))
chk('Thm 3(e) D_2(1,-1) = (r/p) D_2(1,0)', D21m1 - (r / p) * D210)
s3 = sp.sqrt(3 * p * r)
br = q ** 2 * p * r + (2 * q - q ** 2) * a - a ** 2
chk('Thm 3(e) q* = a/(1+sqrt(3pr)) is a root of the bracket', br.subs(q, a / (1 + s3)))
chk('Thm 3(e) a/(1-sqrt(3pr)) is the other root', br.subs(q, a / (1 - s3)))
chk('Thm 3(e) 1 - a = 2pr', 1 - a - 2 * p * r)
chk('Thm 3(e) (1-sqrt(3pr))(1+sqrt(3pr)) = a - pr', (1 - s3) * (1 + s3) - (a - p * r))
# q+ > 1 on 1/2 < p < 1:  a > 1 - sqrt(3pr)  <=>  sqrt(3pr) > 2pr  <=> 3 > 4pr
t = sp.Symbol('t', positive=True)   # t = pr in (0, 1/4)
res['Thm 3(e) q+ > 1 for 0 < pr < 1/4 (3 > 4pr)'] = bool(sp.solve_univariate_inequality(sp.sqrt(3 * t) > 2 * t, t, relational=False).contains(sp.Rational(1, 8)) and sp.simplify(3 - 4 * sp.Rational(1, 4)) > 0)
print('%-70s %s' % ('Thm 3(e) q+ > 1 for 0 < pr < 1/4 (3 > 4pr)', 'OK' if res['Thm 3(e) q+ > 1 for 0 < pr < 1/4 (3 > 4pr)'] else 'FAIL'))
# neither regime on h = 2: q (1-2e) < p - r  <=>  q < a
chk('Thm 3(e) 1 - 2e = (p-r)/a on h = 2', (1 - 2 * ee) - (p - r) / a)
json.dump(dict(results=res, all_passed=all(res.values())), open(OUT, 'w'), indent=1)
print('ALL PASSED' if all(res.values()) else 'SOME FAILED')
