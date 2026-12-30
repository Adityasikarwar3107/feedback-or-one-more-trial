"""Independent exact solver for the two-instrument sign problem.

Model (constant-ceiling experiment; by a theorem of the earlier report its Bayes value equals the
minimax W of the conditional-reliability game):
  N: vote, correct w.p. p in (1/2,1); r = 1-p.
  E: flag w.p. q in (0,1]; a flag is wrong w.p. e in (0,1/2); otherwise silent.
Likelihood ratios  lam = p/r  (one vote),  mu = (1-e)/e  (one flag).

State: unnormalised sign masses (z+, z-).  f_t(z) = min over adaptive
continuations of  z+ * err(+) + z- * err(-).  f is positively homogeneous, so
with g_t(i,j) = f_t(lam^i mu^j, 1):

  g_0(i,j) = min(lam^i mu^j, 1)
  N: r*g(i+1,j) + p*g(i-1,j)
  E: q*e*g(i,j+1) + q*(1-e)*g(i,j-1) + (1-q)*g(i,j)

and 2*BayesError(n) = g_n(0,0).  Everything is exact (fractions.Fraction).
This is a different recursion from the earlier program offgrid.py (which stores directional
integer costs and reflects); agreement of the two is a real cross-check.
"""
from fractions import Fraction as F
from functools import lru_cache


class Model:
    def __init__(self, p, q, e):
        self.p, self.q, self.e = F(p), F(q), F(e)
        self.r = 1 - self.p
        assert F(1, 2) < self.p < 1 and 0 < self.q <= 1 and 0 < self.e < F(1, 2)
        self.lam = self.p / self.r
        self.mu = (1 - self.e) / self.e
        self._g = {}
        self._act = {}

    # ---- terminal ----
    def g0(self, i, j):
        x = self.lam ** i * self.mu ** j
        return x if x < 1 else F(1)

    # ---- one-step operators applied to a table function ----
    def TN(self, g, i, j):
        return self.r * g(i + 1, j) + self.p * g(i - 1, j)

    def TE(self, g, i, j):
        q, e = self.q, self.e
        return q * e * g(i, j + 1) + q * (1 - e) * g(i, j - 1) + (1 - q) * g(i, j)

    # ---- adaptive value ----
    def g(self, t, i, j):
        key = (t, i, j)
        v = self._g.get(key)
        if v is not None:
            return v
        if t == 0:
            v = self.g0(i, j)
        else:
            prev = lambda a, b: self.g(t - 1, a, b)
            vn = self.TN(prev, i, j)
            ve = self.TE(prev, i, j)
            v = vn if vn <= ve else ve
            self._act[key] = (vn, ve)
        self._g[key] = v
        return v

    def adaptive(self, n):
        """2 * Bayes error of the optimal adaptive design (exact)."""
        return self.g(n, 0, 0)

    def action_values(self, t, i, j):
        self.g(t, i, j)
        return self._act[(t, i, j)]

    # ---- fixed schedules: value of taking k E's and m N's from state (i,j) ----
    def fixed_from(self, m, k, i=0, j=0):
        """2*Bayes-mass of fixed multiset N^m E^k started at lattice state (i,j)."""
        return self._fx(m, k, i, j)

    @lru_cache(maxsize=None)
    def _fx(self, m, k, i, j):
        if m == 0 and k == 0:
            return self.g0(i, j)
        if m > 0:
            return self.r * self._fx(m - 1, k, i + 1, j) + self.p * self._fx(m - 1, k, i - 1, j)
        q, e = self.q, self.e
        return (q * e * self._fx(0, k - 1, i, j + 1) + q * (1 - e) * self._fx(0, k - 1, i, j - 1)
                + (1 - q) * self._fx(0, k - 1, i, j))

    def fixed_all(self, n):
        """list over k=0..n of 2*Bayes error of N^{n-k} E^k."""
        return [self.fixed_from(n - k, k) for k in range(n + 1)]

    def fixed(self, n):
        return min(self.fixed_all(n))

    # ---- regime labels ----
    def regime(self):
        p, r, q, e = self.p, self.r, self.q, self.e
        if e >= r:
            return 'N_dominates'          # flag no stronger than a vote: N Blackwell-dominates E
        if q * (1 - 2 * e) >= p - r:
            return 'E_dominates'          # E Blackwell-dominates N
        return 'neither'


def cmp_pow(lam, i, mu, j):
    """sign of lam^i * mu^j - 1 for positive rationals (exact)."""
    x = lam ** i * mu ** j
    return (x > 1) - (x < 1)
