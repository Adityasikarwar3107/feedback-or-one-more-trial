"""Signed E-advantage field and its exact recursion.

For lattice state (i,j) (log-odds i*u + j*v) and t slots left define
    D_t = T V_{t-1} - U V_{t-1}     (>=0  <=>  'E first' is optimal)
in g-units (value per unit mass of the minus hypothesis).  Because the two
one-step operators commute (TU = UT) one gets the closed recursion

    D_1 = T g0 - U g0,        D_t = U (D_{t-1})_+  -  T (D_{t-1})_-   (t>=2)

with (x)_+ = max(x,0), (x)_- = max(-x,0),
    (T f)(i,j) = r f(i+1,j) + p f(i-1,j)
    (U f)(i,j) = q e f(i,j+1) + q(1-e) f(i,j-1) + (1-q) f(i,j).

float_fields(): numpy version on a window, for exploration only.
exact_fields(): fractions version on a dict lattice (exact), light-cone aware.
"""
from fractions import Fraction as F
import numpy as np


def float_fields(p, q, e, tmax, R=12, S=18):
    """D[t][i+R, j+S] for t=1..tmax (floats).  Entries are valid inside the
    light cone only: |i|<=R-(t-1), |j|<=S-(t-1)."""
    r = 1 - p
    lam = p / r
    mu = (1 - e) / e
    I = np.arange(-R, R + 1)[:, None].astype(float)
    J = np.arange(-S, S + 1)[None, :].astype(float)
    s = I * np.log(lam) + J * np.log(mu)
    rho = np.exp(np.abs(s))          # odds of the favoured sign
    scale = np.where(s >= 0, 1.0, np.exp(s))   # g-units: minus mass = 1 ; if s<0 the minority is plus with mass e^s
    dN = np.maximum(p - r * rho, 0.0) * scale
    dE = q * np.maximum((1 - e) - e * rho, 0.0) * scale
    D = dE - dN                        # D_1 = Tg0-Ug0 = gain(E)-gain(N)
    out = {1: D}
    for t in range(2, tmax + 1):
        pos = np.maximum(D, 0.0)
        neg = np.maximum(-D, 0.0)
        Upos = (1 - q) * pos
        Upos[:, :-1] += q * e * pos[:, 1:]
        Upos[:, 1:] += q * (1 - e) * pos[:, :-1]
        Tneg = np.zeros_like(D)
        Tneg[:-1, :] += r * neg[1:, :]
        Tneg[1:, :] += p * neg[:-1, :]
        D = Upos - Tneg
        out[t] = D
    return out, s


class ExactField:
    """Exact D_t(i,j) by memoised recursion (fractions)."""

    def __init__(self, p, q, e):
        self.p, self.q, self.e = F(p), F(q), F(e)
        self.r = 1 - self.p
        self.lam = self.p / self.r
        self.mu = (1 - self.e) / self.e
        self.memo = {}

    def D(self, t, i, j):
        key = (t, i, j)
        if key in self.memo:
            return self.memo[key]
        p, q, e, r = self.p, self.q, self.e, self.r
        if t == 1:
            x = self.lam ** i * self.mu ** j      # mass ratio plus/minus
            if x >= 1:
                rho, sc = x, F(1)
            else:
                rho, sc = 1 / x, x
            dN = max(p - r * rho, 0) * sc
            dE = q * max((1 - e) - e * rho, 0) * sc
            v = dE - dN
        else:
            pos = lambda a, b: max(self.D(t - 1, a, b), 0)
            neg = lambda a, b: max(-self.D(t - 1, a, b), 0)
            v = (q * e * pos(i, j + 1) + q * (1 - e) * pos(i, j - 1) + (1 - q) * pos(i, j)
                 - r * neg(i + 1, j) - p * neg(i - 1, j))
        self.memo[key] = v
        return v
