"""V9 classification statement, version 1 (to be FROZEN and hashed before the
held-out grid is evaluated).  Exact rational arithmetic only.

Model: vote N correct w.p. p in (1/2,1), r=1-p; confirmation E flags w.p. q in
(0,1], a flag errs w.p. e in (0,1/2) (the ceiling; by V8 Theorem 8 the minimax
error equals the equal-prior Bayes error at the ceiling).
lam=p/r, mu=(1-e)/e, u=log lam, v=log mu, h=v/u.

Every prediction carries a status:
  PROVED       - follows from a theorem with a complete proof in the V9 Supplement
  CONJECTURE   - conjecture C2 (the n<=4 conditions suffice at every horizon)
  ABSTAIN      - no closed-form prediction (odd horizon, small evidence ratio);
                 decided only by the finite algorithm
predict() returns (label, status) with label in {'tie','strict',None}.
"""
from fractions import Fraction as F


def _basic(p, q, e):
    p, q, e = F(p), F(q), F(e)
    r = 1 - p
    lam = p / r
    mu = (1 - e) / e
    return p, q, e, r, lam, mu


def regime(p, q, e):
    p, q, e, r, lam, mu = _basic(p, q, e)
    if e >= r:
        return 'N_dominates'
    if q * (1 - 2 * e) >= p - r:
        return 'E_dominates'
    return 'neither'


def pow_cmp(lam, a, mu, b):
    """sign of a*log(lam) - b*log(mu) for integers a,b >= 0 (exact)."""
    x, y = lam ** a, mu ** b
    return (x > y) - (x < y)


def D1(p, q, e, i, j):
    """one-slot signed advantage of E over N at lattice state (i,j), per unit minus mass."""
    p, q, e, r, lam, mu = _basic(p, q, e)
    x = lam ** i * mu ** j
    rho, sc = (x, F(1)) if x >= 1 else (1 / x, x)
    dN = max(p - r * rho, 0) * sc
    dE = q * max((1 - e) - e * rho, 0) * sc
    return dE - dN


def D2(p, q, e, i, j):
    """two-slot signed advantage via the recursion D_2 = U (D_1)_+ - T (D_1)_-."""
    p, q, e, r, lam, mu = _basic(p, q, e)
    pos = lambda a, b: max(D1(p, q, e, a, b), 0)
    neg = lambda a, b: max(-D1(p, q, e, a, b), 0)
    return (q * e * pos(i, j + 1) + q * (1 - e) * pos(i, j - 1) + (1 - q) * pos(i, j)
            - r * neg(i + 1, j) - p * neg(i - 1, j))


# ---- the three named inequalities (non-dominated regime) -------------------
def cond_ii(p, q, e):
    """one slot at log-odds v-u: E at least as good as N  (binding only if h<2)."""
    return D1(p, q, e, 1, -1) >= 0


def cond_i(p, q, e):
    """two slots at log-odds u: 'E first' at least as good as 'N first'."""
    return D2(p, q, e, 1, 0) >= 0


def cond_iv(p, q, e):
    """two slots at log-odds v-u (binding only if 3/2<h<2)."""
    return D2(p, q, e, 1, -1) >= 0


def closed_forms(p, q, e):
    """explicit polynomial forms of (i),(ii),(iv) used in the paper; returned for
    cross-checking against the recursion-based versions above."""
    p, q, e, r, lam, mu = _basic(p, q, e)
    alpha = (1 - e) - e * lam
    gamma = (1 - e) - e * lam * lam
    q1 = (e * p * p - (1 - e) * r * r) / (e * (1 - e) * (p - r))
    ii = q >= q1
    phi = (q * (2 - q) * alpha + q * q * e * (1 - e) * (lam - 1)
           - (q * r * gamma if gamma > 0 else 0) - p * (p - r))
    # (iv): (1-q)[q e (lam-1) - (p lam/mu - r)_+] + q^2 e alpha >= r * (D_1)_-(2,-1)
    lhs = (1 - q) * (q * e * (lam - 1) - max(p * lam / mu - r, 0)) + q * q * e * alpha
    if lam * lam >= mu:      # h<=2 : state (2,-1) has log-odds 2u-v>=0
        rhs = r * max((p - q * (1 - e)) - (r - q * e) * lam * lam / mu, 0)
    else:                    # h>2
        rhs = r * max((p * lam * lam / mu - r) - q * e * (lam * lam - 1), 0)
    return dict(ii=ii, phi=phi, i=(phi >= 0), iv=(lhs >= rhs), q1=q1)


def confirmation_last_optimal(p, q, e, n):
    """Is E^{n-1}N optimal among adaptive designs?  returns (bool, status)."""
    if n <= 2:
        return True, 'PROVED'
    a, b = cond_i(p, q, e), cond_ii(p, q, e)
    if n == 3:
        return (a and b), 'PROVED'
    c = cond_iv(p, q, e)
    if not (a and b and c):
        return False, 'PROVED'          # necessity for every n>=4
    if n == 4:
        return True, 'PROVED'
    return True, 'CONJECTURE'           # C2


def vote_only_optimal(p, q, e, n):
    """Is N^n optimal among adaptive designs (non-dominated regime)?  (bool|None, status)."""
    p, q, e, r, lam, mu = _basic(p, q, e)
    if n == 1:
        return True, 'PROVED'
    if n % 2 == 0:
        return False, 'PROVED'
    k = (n - 1) // 2
    if pow_cmp(mu, k, lam, k + 1) > 0:        # h > (k+1)/k = (n+1)/(n-1)
        return False, 'PROVED'
    if n == 3:
        return (D2(p, q, e, 1, 0) <= 0), 'PROVED'    # and h<=2 holds here
    return None, 'ABSTAIN'


def predict(p, q, e, n):
    reg = regime(p, q, e)
    if reg != 'neither':
        return 'tie', 'PROVED'
    cl, s1 = confirmation_last_optimal(p, q, e, n)
    if cl:
        return 'tie', s1
    vo, s2 = vote_only_optimal(p, q, e, n)
    if vo is None:
        return None, 'ABSTAIN'
    return ('tie' if vo else 'strict'), ('PROVED' if s1 == 'PROVED' and s2 == 'PROVED' else 'CONJECTURE')
