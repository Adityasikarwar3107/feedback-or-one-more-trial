"""Candidate closed-form availability threshold q*(p,e) (working conjecture).

Notation: r=1-p, lam=p/r, mu=(1-e)/e, u=log lam, v=log mu, h=v/u.
Regime 'neither': mu > lam and q < q_dom = (p-r)/(1-2e).

At log-odds u (one net vote) with two slots left, compare (masses (lam,1)):
  G_EE  = 2q(1-q)*alpha + q^2*beta,    alpha=(1-e)-e*lam, beta=(1-e)^2-e^2*lam
  G_Nad = p(p-r) + q*r*gamma_+,        gamma=(1-e)-e*lam^2   (>0 iff h>2)
  (i)  Phi(q) = G_EE - G_Nad >= 0
  (ii) if h<2:  q >= q1 = (e p^2-(1-e) r^2)/(e(1-e)(p-r))   [after a contrary
       flag the state is v-u<u; E must still beat N there]
Conjecture: E^{n-1}N is optimal among ALL adaptive designs (n>=3) iff (i),(ii).
"""
from fractions import Fraction as F


def parts(p, e):
    p, e = F(p), F(e)
    r = 1 - p
    lam = p / r
    alpha = (1 - e) - e * lam
    beta = (1 - e) ** 2 - e * e * lam
    gamma = (1 - e) - e * lam * lam
    return r, lam, alpha, beta, gamma


def phi(p, q, e):
    p, q, e = F(p), F(q), F(e)
    r, lam, alpha, beta, gamma = parts(p, e)
    g_ee = 2 * q * (1 - q) * alpha + q * q * beta
    g_nad = p * (p - r) + (q * r * gamma if gamma > 0 else 0)
    return g_ee - g_nad


def q1(p, e):
    p, e = F(p), F(e)
    r = 1 - p
    return (e * p * p - (1 - e) * r * r) / (e * (1 - e) * (p - r))


def qdom(p, e):
    p, e = F(p), F(e)
    return (2 * p - 1) / (1 - 2 * e)


def e_last_n_optimal(p, q, e):
    """exact rational test of conditions (i),(ii)."""
    p, q, e = F(p), F(q), F(e)
    return phi(p, q, e) >= 0 and q >= q1(p, e)   # q1<=0 when h>=2, so (ii) is vacuous there


def qstar_float(p, e):
    """numerical value of q* = max(q1, root of Phi) for plotting/inspection only."""
    import math
    p, e = F(p), F(e)
    r, lam, alpha, beta, gamma = parts(p, e)
    g = gamma if gamma > 0 else 0
    # Phi(q) = -(2alpha-beta) q^2 + (2alpha - r g) q - p(p-r)
    A, B, C = float(-(2 * alpha - beta)), float(2 * alpha - r * g), float(-p * (p - r))
    if abs(A) < 1e-300:
        root = -C / B
    else:
        disc = B * B - 4 * A * C
        s = math.sqrt(disc)
        roots = sorted([(-B - s) / (2 * A), (-B + s) / (2 * A)])
        cand = [x for x in roots if x > 0]
        root = min(cand)
    return max(root, float(q1(p, e)))
