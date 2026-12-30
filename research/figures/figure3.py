"""Fig. 3 of the Article: how many trials feedback can save, and why.  Needs growth.json (python growth.py).   usage: python figure3.py [PREVIEW.png]"""
import json, math, os, sys
import numpy as np
from figure_style import *
HERE = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(os.path.join(HERE, "growth.json"), encoding="utf-8")); NS, M, C = D["n"], D["menus"], D["corridor"]; p = .6; r = 1 - p; A = 2 * math.sqrt(p * r); DARK = "#9a6207"
fig = plt.figure(figsize=(FULL, 3.55))
# ---------------------------------------------------------------- growth
a = fig.add_axes([.062, .115, .325, .785]); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(6.6, 9300); a.set_ylim(.72, 420); a.set_xticks([8, 64, 512, 4096]); a.set_xticklabels(["8", "64", "512", "4,096"]); a.set_yticks([1, 3, 10, 30, 100, 300]); a.set_yticklabels(["1", "3", "10", "30", "100", "300"]); a.minorticks_off(); a.set_xlabel("Trials of the adaptive design", labelpad=2); a.set_ylabel("Trials saved", labelpad=2)
ROWS = (("never", 261, "Flags never err", "order $n^{1/3}$"), ("one in a million", 178, "One in a million errs", "in the end order log $n$"), ("8 in 100", 11, "Eight in 100 err", "order log $n$"), ("8 in 100, 15% rarer", 3, "The same, 15% rarer", "bounded"))
for name, last, *_ in ROWS: s = M[name]["saved"]; assert s[-1] == last; a.plot(NS, s, color=INK, lw=1.3 if name != "one in a million" else 1., ls="-" if name != "one in a million" else (0, (4, 2)), zorder=3); a.plot(NS[-1:], s[-1:], "o", color=INK, ms=3, zorder=4)
# ---------------------------------------------------------------- where the instruments touch the floor
t = np.linspace(0, 1, 401); vote = p**t * r**(1 - t) + r**t * p**(1 - t); y0 = (.735, .525, .315, .105)
for (name, last, one, two), y in zip(ROWS, y0):
    q, e = M[name]["q"], M[name]["e"]; flag = np.full_like(t, 1 - q) if e == 0 else 1 - q + q * (e**t * (1 - e)**(1 - t) + (1 - e)**t * e**(1 - t)); b = fig.add_axes([.452, y, .098, .150]); b.set_xlim(-.06, 1.06); b.set_ylim(A - .0045, 1.0015); b.axis("off")
    b.fill_between([-.06, 1.06], A - .0045, A, color="#e4dfd4", lw=0); b.plot(t, vote, color=VOTE, lw=1.6, zorder=3); x, f = (np.r_[0, t, 1], np.r_[1, flag, 1]) if e == 0 else (t, flag); b.plot(x, f, color=CONF, lw=1.6, zorder=4)
    if e == 0: b.plot([0, 1], [A, A], color=CONF, lw=2.6, zorder=5, solid_capstyle="butt")
    b.plot([.5], [A], "o", ms=4.2, color=INK, zorder=6); fig.text(.560, y + .118, one, fontsize=7.4, va="center"); fig.text(.560, y + .066, two, fontsize=7.4, va="center", fontweight="bold")
    if y == y0[-1]:
        for x, s in ((0, "0"), (.5, "$t$"), (1, "1")): b.text(x, A - .0062, s, fontsize=6.8, ha="center", va="top")
    if y == y0[0]: b.text(-.10, A - .0004, "$A$", fontsize=7.2, ha="right", va="center")
    from matplotlib.patches import ConnectionPatch
    fig.add_artist(ConnectionPatch(xyA=(NS[-1] * 1.06, last), coordsA=a.transData, xyB=(-.04, .45), coordsB=b.transAxes, lw=.5, color=HAIR))
# ---------------------------------------------------------------- the corridor
c = fig.add_axes([.778, .115, .207, .785]); n = C["n"]; edge = C["edge"][::-1]; j = np.arange(n); top = np.array(edge, float); c.set_xlim(0, n + .5); c.set_ylim(-22, 22); c.set_facecolor("#ded5e2")
c.fill_between(np.r_[j, n], -np.r_[top, top[-1]], np.r_[top, top[-1]], step="post", color=VOTE, alpha=.55, lw=0, zorder=1)
for q in C["paths"][:7]: c.plot(range(0, n + 1, 2), q[::2], color=INK, lw=.55, zorder=3)                       # every second trial, so that single steps do not blur the picture
for y, s in ((18.6, "ask for confirmations"), (0.2, "")): c.text(128, y, s, fontsize=7.2, ha="center", va="center", color=CONF)
c.text(10, 11.6, "ask for votes", fontsize=7.2, ha="left", va="center", color="#6b4204"); c.text(128, -18.6, "wrong side, and no flag comes", fontsize=7.2, ha="center", va="center", color=WRONG)
c.set_xticks([0, 64, 128, 192, 256]); c.set_yticks([-20, -10, 0, 10, 20]); c.set_yticklabels(["\u221220", "\u221210", "0", "+10", "+20"]); c.set_xlabel("Trials used", labelpad=2); c.set_ylabel("Evidence, in votes", labelpad=1)
if __name__ == "__main__":
    letter(fig, .004, .985, "a"); letter(fig, .440, .985, "b"); letter(fig, .725, .985, "c"); print(max(C["edge"]), [min(q) for q in C["paths"]])
    if len(sys.argv) > 1: fig.savefig(sys.argv[1], dpi=170)
    else: print(save(fig, "figure3"))
