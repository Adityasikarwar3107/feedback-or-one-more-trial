"""Fig. 4 of the Article: every case of the studies with raters and judges as one mark, and what stopping and choosing save.
All numbers are read from the tables of the Supplement or asserted to stand in its text (read_tables.py).   usage: python figure4.py [PREVIEW.png]"""
import math, os, re, sys
import numpy as np
from figure_style import *
from read_tables import read, sources, table, triple
own, new = sources(); D = read(own, new)
add = lambda *k: [int(sum(D[n]["shares"][i] for n in k)) for i in range(3)]
GROUPS = [("Human raters", "translations and summaries", add("Translations", "Summaries"), 2), ("Judges, once", "language models", add("Judges, asked once"), 0), ("Judges, twice", "language models", add("Judges, asked twice"), 0), ("Later translations", "human raters", add("Later translations"), 1), ("Chat models", "human votes", add("Chat models"), 0), ("Twenty new models", "judges asked twice", add("New models"), 1)]
assert [g[2][2] for g in GROUPS] == [278, 254, 142, 373, 69, 667] and sum(map(sum, (g[2] for g in GROUPS))) == 10215 + 996
HELP, SAME, DOM, MORE, PAIR = "#1f6350", "#a39b8b", "#ddd7ca", "#e8603c", "#3a78b0"                    # MORE differs from HELP in lightness, too, and its marks carry their number
H = 5.02; fig = plt.figure(figsize=(FULL, H))
# ---------------------------------------------------------------- the field of cases
R, pitch = 54, .0283; cols = [math.ceil(sum(g[2]) / R) for g in GROUPS]; wide = [max(c * pitch, t) for c, t in zip(cols, (1.17, .76, .76, 0, .72, 0))]; gap = (FULL - .06 - sum(wide)) / (len(GROUPS) - 1); X = .03; base = H - 2.53
f = fig.add_axes([0, 0, 1, 1]); f.set_xlim(0, FULL); f.set_ylim(0, H); f.axis("off"); size = (pitch * .74 * 72)**2
for (name, sub, (dom, same, help_), exc), c, w in zip(GROUPS, cols, wide):
    n = dom + same + help_; k = np.arange(n); x = X + (k % c + .5) * pitch; y = base + (k // c + .5) * pitch
    for lo, hi, col in ((0, dom, DOM), (dom, dom + same, SAME), (dom + same, n - exc, HELP)): f.scatter(x[lo:hi], y[lo:hi], s=size, marker="s", c=col, lw=0)
    if exc: f.scatter(x[n - exc:], y[n - exc:], s=size * 3.4, marker="s", c=MORE, lw=.5, ec="white", zorder=5); f.text(x[n - exc:].mean(), y[n - 1] + .035, str(exc), fontsize=7, fontweight="bold", ha="center", va="bottom")
    f.text(X, base + R * pitch + .30, name, fontsize=8, fontweight="bold", va="bottom"); f.text(X, base + R * pitch + .17, sub, fontsize=6.8, va="bottom", color=SOFT)
    f.text(X, base - .06, "%s cases" % format(n, ","), fontsize=7, va="top"); f.text(X, base - .19, "%d with a gain" % help_, fontsize=7, va="top", color=HELP, fontweight="bold"); X += w + gap
left = X - sum(w + gap for w in wide[3:]); f.plot([left, X - gap], [base + R * pitch + .50] * 2, color=SOFT, lw=.7); f.text((left + X - gap) / 2, base + R * pitch + .50, "  later data, predictions fixed in advance  ", fontsize=7, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0))
X = .22
for col, s, step in ((DOM, "One instrument dominates", 1.50), (SAME, "A fixed schedule is optimal", 1.52), (HELP, "Feedback helps, one more trial replaces it", 2.23), (MORE, "Two more are needed", 0)): f.add_patch(plt.Rectangle((X, H - .125), .075, .075, color=col, lw=0)); f.text(X + .12, H - .09, s, fontsize=7.2, va="center"); X += step
# ---------------------------------------------------------------- stopping and choosing
b = fig.add_axes([.068, .085, .405, .314]); num = lambda s: [float(v) for v in re.findall(r"-?\d+\.\d+", s.replace("\\(", "").replace("\\)", ""))]
rows = {}
for block in re.findall(r"\\toprule(.*?)\\bottomrule", new, re.S):
    if "Worth of feedback" in block:
        part = block.split("Best common designs")[0]
        for l in part.splitlines():
            if l.startswith(("Later transl.", "New, both")) or "Chat models" in part and l.startswith("Learned &"): v = [num(z) for z in l.split("&")[1:6]]; rows[l.split("&")[0].strip()] = v
stop9 = {k: num(next(l for l in new.splitlines() if l.startswith(k) and "31.1" in l or l.startswith(k) and "37.5" in l).split("&")[1]) for k in ("Later transl.", "New, both")}
stop9["Learned"] = [float(v) for v in re.search(r"a learned fixed order that may stop saved ([\d.]+)\\% of them \(([\d.]+) to ([\d.]+)\)", new).groups()]        # chat models
T = {k: [] for k in ("Later transl.", "New, both")}
for block in re.findall(r"\\toprule(.*?)\\bottomrule", new, re.S):
    if "For the error of 17 slots" in block:
        part = block.split("Best common designs")[0]
        for l in part.splitlines():
            if l.startswith(("Later transl.", "New, both")): z = l.split("&"); T[z[0].strip()] = [num(z[2]), num(z[5])]
three = {r[1]: triple(r[7]) for r in table(new, "Learned designs", "Worth of")}                                                # three policies, eight trials
b.axhline(0, color=HAIR, lw=.6, zorder=0)
for key, mk, shift in (("Later transl.", "o", .94), ("New, both", "D", 1), ("Learned", "v", 1.08)):
    s = [stop9[key]] + [[100 * (1 - v / n) for v in (t[0], t[2], t[1])] for n, t in zip((17, 33), T.get(key, []))]; x = np.array([9, 17, 33])[:len(s)] * (shift + .05)
    b.plot(x, [v[0] for v in s], color=INK, lw=1); b.vlines(x, [v[1] for v in s], [v[2] for v in s], color=INK, lw=1); b.plot(x, [v[0] for v in s], mk, color=INK, ms=dict(o=4.6, v=5.4).get(mk, 4), mec="white", mew=.4)
    w = [[100 * v / n for v in t] for n, t in zip((4, 8, 16, 32, 64), rows[key])]; x = np.array([4, 8, 16, 32, 64]) * shift
    b.plot(x, [v[0] for v in w], color=HELP, lw=1); b.vlines(x[2:], [v[1] for v in w[2:]], [v[2] for v in w[2:]], color=HELP, lw=1); b.plot(x, [v[0] for v in w], mk, color="white", mec=HELP, mew=1, ms=dict(o=4.4, v=4.4).get(mk, 3.8))
    v = [100 * t / (8 + t) for t in three[{"Later transl.": "Later translations", "New, both": "20 new models", "Learned": "Chat models"}[key]]]; x = 8 * (shift - .06); b.vlines([x], [v[1]], [v[2]], color=PAIR, lw=1); b.plot([x], v[:1], mk, color=PAIR, ms=dict(o=4.6, v=5.4).get(mk, 4), mec="white", mew=.4)
    print(key, "three policies", [round(t, 1) for t in v], "stop", [[round(v, 1) for v in t] for t in s], "choose", [[round(v, 1) for v in t] for t in w])
b.set_xscale("log", base=2); b.set_xlim(2.3, 80); b.set_xticks([4, 8, 16, 32, 64]); b.set_xticklabels(["4", "8", "16", "32", "64"]); b.minorticks_off(); b.set_ylim(-31, 72); b.set_yticks([-20, 0, 20, 40, 60]); b.set_yticklabels(["\u221220", "0", "20", "40", "60"]); b.set_xlabel("Trials", labelpad=2); b.set_ylabel("Trials saved (%)", labelpad=1)
for u, v, s in ((38, 60.4, "new models"), (36.5, 49.5, "later translations"), (10.9, 66, "chat models")): b.text(u, v, s, fontsize=7, va="center")
for y, s, col in ((60, "Free to stop", INK), (29, "Free to choose\nthe pair (three\npolicies)", PAIR), (-22, "Free to choose the instrument", HELP)): b.text(2.44, y, s, fontsize=7.6, fontweight="bold", color=col, va="center", linespacing=1.08)
# ---------------------------------------------------------------- eight adaptive against nine fixed
c = fig.add_axes([.560, .085, .435, .261]); L = ["3", "4", "6", "12", "all", "known"]; SETS = [("Translations", "o", 0), ("Later translations", "o", 1), ("Summaries", "s", 0), ("Judges, asked once", "^", 0), ("Judges, asked twice", "D", 0), ("New models", "D", 1), ("Chat models", "v", 1)]; c.axhline(0, color=INK, lw=.6)
for k, (n, mk, full) in enumerate(SETS):
    for i, g in enumerate(L):
        if g in D[n]["more"]: m, lo, hi = D[n]["more"][g]; x = i + .118 * (k - (3 if g == "all" else 2.5)); c.vlines([x], [lo], [hi], color=INK, lw=.9); c.plot([x], [m], mk, ms=dict(o=4.2, v=4.6).get(mk, 3.7), color=INK if full else "white", mec=INK, mew=.8)
c.set_xlim(-.5, 5.5); c.set_ylim(0, 1.32); c.set_xticks(range(6)); c.set_xticklabels(["3", "4", "6", "12", "all learning\npairs", "laws of the\ntest pairs"]); c.set_ylabel("Error, eight adaptive minus\nnine fixed trials (points)", labelpad=2); c.set_xlabel("Systems in the pilot", x=.33, labelpad=-6); c.tick_params(axis="x", length=0); c.set_yticks([0, .4, .8, 1.2])
if __name__ == "__main__":
    f.text(.03, H - .02, "a", fontsize=9, fontweight="bold", va="top"); f.text(.03, 2.08, "b", fontsize=9, fontweight="bold", va="top"); f.text(3.50, 2.08, "c", fontsize=9, fontweight="bold", va="top")
    for (n, mk, full), (x, y) in zip(SETS, ((3.86, 2.02), (3.86, 1.88), (4.72, 2.02), (5.47, 2.02), (6.30, 2.02), (6.30, 1.88), (5.47, 1.88))): f.plot([x], [y], mk, ms=dict(o=4.2, v=4.6).get(mk, 3.7), color=INK if full else "white", mec=INK, mew=.8); f.text(x + .08, y - .003, n.replace("asked ", ""), fontsize=7, va="center")
    if len(sys.argv) > 1: fig.savefig(sys.argv[1], dpi=170)
    else: print(save(fig, "figure4"))
