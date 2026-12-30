"""Fig. 1 of the Article: four trials as a flow of probability.  Heights are evidence, widths are probabilities, both computed exactly.   usage: python figure1.py [PREVIEW.png]"""
import math, sys
from collections import defaultdict
from fractions import Fraction as F
from figure_style import *
p, q, e = F(7, 10), F(15, 100), F(1, 20); u = math.log(p / (1 - p)); h = math.log((1 - e) / e) / u
OUT = {"V": [((1, 0), p), ((-1, 0), 1 - p)], "C": [((0, 0), 1 - q), ((0, 1), q * (1 - e)), ((0, -1), q * e)]}
z = lambda s: s[0] + h * s[1]

def flow(rule, n):
    """layers: probability of every state (net votes, net flags) after t trials if the first policy is better; links: (state, next state, instrument, probability)"""
    layer = [{(0, 0): F(1)}]; links = []
    for t in range(n):
        new = defaultdict(F); L = []
        for s, w in sorted(layer[-1].items(), key=lambda a: z(a[0])):
            a = rule(t, s)
            for (i, j), x in OUT[a]: d = (s[0] + i, s[1] + j); new[d] += w * x; L.append((s, d, a, w * x))
        layer.append(dict(new)); links.append(L)
    return layer, links
def wrong(layer): return sum(w if z(s) < -1e-9 else w / 2 if abs(z(s)) < 1e-9 else 0 for s, w in layer.items())

def best_adaptive(n):
    from functools import lru_cache
    @lru_cache(None)
    def value(t, s):                                                                 # t trials left, sum over both signs of the policy contrast
        if t == 0: a, b = joint(s); return min(a, b)
        return min(act(t, s, a) for a in "VC")
    def joint(s): return F(p, 1 - p)**s[0] * F(1 - e, e)**s[1], F(1)
    def act(t, s, a):                                                                # per unit mass of the worse option
        return sum(x * value(t - 1, (s[0] - i, s[1] - j)) for (i, j), x in OUT[a])
    return value(n, (0, 0)) / 2, lambda t, s: "V" if act(n - t, s, "V") < act(n - t, s, "C") else "C"

fixed = flow(lambda t, s: "VCVV"[t], 4); optimum, best = best_adaptive(4)
adaptive = flow(lambda t, s: "VC"[t] if t < 2 else best(t, s), 4); five = flow(lambda t, s: "V", 5); E = [wrong(x[0][-1]) for x in (fixed, adaptive, five)]
assert E[1] == optimum and [round(float(100 * x), 1) for x in E] == [19.1, 18.2, 16.3], E

SCALE = 2.0                                                                          # height of the whole probability, in votes
TOP, LOW = 8.3, -8.3
def draw(ax, layers, links, x0=0., gap=.055, sign=True, seen=lambda w: True):
    n = len(links)
    for t, L in enumerate(links):
        out = defaultdict(float); size = lambda s, k: float(layers[k][s]) * SCALE
        for s, d, a, w in sorted(L, key=lambda l: (z(l[0]), z(l[1]))):
            b = float(w) * SCALE; lo = z(s) - size(s, t) / 2 + out[s]; out[s] += b; before = sum(float(x[3]) * SCALE for x in L if x[1] == d and z(x[0]) < z(s) - 1e-9); lo1 = z(d) - size(d, t + 1) / 2 + before
            if abs(z(d)) > TOP or abs(z(s)) > TOP: continue                          # three flags; their probability is printed below and given in the legend
            faint = b < .02; thin = max(b, .022); ribbon(ax, x0 + t + gap, x0 + t + 1 - gap, lo, lo + thin, lo1, lo1 + thin, VOTE if a == "V" else CONF, .45 if faint else .86, 1 if faint else 3 if a == "C" else 2)
    for t, layer in enumerate(layers):
        for s, w in layer.items():
            if abs(z(s)) > TOP: continue
            b = max(float(w) * SCALE, .05); ax.add_patch(plt.Rectangle((x0 + t - gap, z(s) - b / 2), 2 * gap, b, facecolor=WRONG if sign and t == n and z(s) < -1e-9 else INK, edgecolor="none", zorder=5))

fig = plt.figure(figsize=(FULL, 3.42)); Y0, HT = .035, .83
def panel(x, w, right):
    ax = fig.add_axes([x, Y0, w, HT]); ax.set_ylim(LOW, TOP); ax.set_xlim(-.12, right); ax.axis("off"); return ax
def head(ax, x, mark, name, line): ax.text(x, TOP + 1.65, r"$\bf{%s}$" % mark, fontsize=9, va="bottom", ha="left"); ax.annotate(name, (x, TOP + 1.65), xytext=(10, 0), textcoords="offset points", annotation_clip=False, fontsize=8, va="bottom", ha="left"); ax.annotate(line, (x, TOP + .6), xytext=(10, 0), textcoords="offset points", annotation_clip=False, fontsize=6.8, va="bottom", ha="left", color=SOFT)
# ---------------------------------------------------------------- what one trial does
a = panel(.012, .150, 2.05); head(a, -.055, "a", "One trial", "moves the evidence")
for name, rule, y, L, ink in (("A vote", "V", 4.2, ((1, "right 0.70"), (-1, "wrong 0.30")), "#8f5a06"), ("A confirmation", "C", -3.3, ((h, "right 0.1425"), (0, "silent 0.85"), (-h, "wrong 0.0075")), CONF)):
    lay, lin = flow(lambda t, s, r=rule: r, 1); sub = panel(.012, .150, 2.05); sub.set_ylim(LOW - y, TOP - y); draw(sub, lay, lin, sign=False)
    for v, t in L: sub.text(1.12, v, t, fontsize=6.8, va="center")
    sub.text(-.055, 1.95 if rule == "V" else h + .55, name, color=ink, fontsize=7.5, va="bottom", fontweight="bold")
# ---------------------------------------------------------------- three designs
width = .2165; left = [.252, .252 + width + .031, .252 + 2 * (width + .031)]
for x, mark, (lay, lin), name, line, err in zip(left, "bcd", (fixed, adaptive, five), ("Fixed in advance", "Free to react", "Fixed, one more trial"), ("vote, confirmation, vote, vote", "the last two trials react", "five votes"), E):
    n = len(lin); ax = panel(x, width, n + .16); head(ax, -.055, mark, name, line); ax.plot([-.055, n + .055], [0, 0], color=HAIR, lw=.6, zorder=0); draw(ax, lay, lin)
    ax.text(n + .055, LOW - .55, "%.1f%% wrong" % float(100 * err), color=WRONG, fontsize=8.5, fontweight="bold", ha="right", va="bottom")
    if x == left[0]:
        for k in (-6, -4, -2, 0, 2, 4, 6): ax.text(-.16, k, ("+" if k > 0 else "\u2212" if k < 0 else "") + str(abs(k)), ha="right", va="center", fontsize=6.8, color=SOFT)
        ax.text(-.80, 0, "Evidence for the better policy, in votes", rotation=90, ha="center", va="center", fontsize=7.5)
        ax.annotate("another vote cannot\nchange the decision ...", xy=(3.30, 2.62), xytext=(.98, 6.9), fontsize=6.8, ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=.5, color=INK, shrinkA=1, shrinkB=0, connectionstyle="arc3,rad=-.18"))
    if x == left[1]:
        ax.annotate("... but a confirmation\nstill can", xy=(3.45, 2.36), xytext=(.98, 6.9), bbox=dict(boxstyle="square,pad=.06", fc="white", ec="none"), fontsize=6.8, ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=.5, color=INK, shrinkA=1, shrinkB=0, connectionstyle="arc3,rad=-.18"))
        ax.annotate("votes differ:\na vote decides", xy=(3.32, -.30), xytext=(.98, -5.75), bbox=dict(boxstyle="square,pad=.06", fc="white", ec="none"), fontsize=6.8, ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=.5, color=INK, shrinkA=1, shrinkB=0, connectionstyle="arc3,rad=.18"))
if __name__ == "__main__":
    if len(sys.argv) > 1: fig.savefig(sys.argv[1], dpi=170)
    else: print(save(fig, "figure1"))
    print("probability beyond the frame", [float(sum(w for s, w in f[0][-1].items() if abs(z(s)) > TOP)) for f in (fixed, adaptive, five)])
    print({k: float(100 * x) for k, x in zip(("fixed", "adaptive", "five"), E)})
