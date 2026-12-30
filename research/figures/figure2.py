"""Fig. 2 of the Article: the map of the gain and what draws its coast.  Needs relief_0.05.npz (python maps.py relief 0.05 4,8,16 160).   usage: python figure2.py [PREVIEW.png]"""
import math, os, sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from matplotlib.colors import LightSource, Normalize, ListedColormap
from figure_style import *
from maps import HERE, qc, region, rounded
e, p0, QS = .05, .7, (.10, .15, qc(.7, .05), .30); Z = np.load(os.path.join(HERE, "relief_0.05.npz")); x = np.linspace(.5005, .9495, 500); coast = np.array([qc(a, e) for a in x]); lead = (2 * x - 1) / (1 - 2 * e); NORM = Normalize(0, 2.0); LAND = tuple(int(PAPER[i:i + 2], 16) / 255 for i in (1, 3, 5))
fig = plt.figure(figsize=(FULL, 5.6)); PIX = 1000; X = np.linspace(.5, .95, PIX); Y = np.linspace(0, 1, PIX); SHORE = np.interp(X, np.concatenate([[.5], Z["P"], [.95]]), np.concatenate([[0], Z["C"], [1]]))

def chart(ax, n, big=False):
    V = np.minimum(Y[:, None] / np.maximum(SHORE[None, :], 1e-9), 1); f = RegularGridInterpolator((Z["P"], Z["v"]), 100 * Z[f"g{n}"])(np.stack([np.clip(np.broadcast_to(X, V.shape), Z["P"][0], Z["P"][-1]), V], -1)); above = Y[:, None] >= SHORE[None, :]
    sun = LightSource(azdeg=315, altdeg=45); relief = sun.hillshade(f, vert_exag=.5, dx=.45 / PIX * 8, dy=1 / PIX * 8); flat = sun.hillshade(np.zeros((4, 4)))[1, 1]; shade = np.clip(1 + .5 * (relief - flat), .6, 1.16); rgb = np.clip(RELIEF(NORM(f))[..., :3] * shade[..., None], 0, 1); rgb[above] = LAND
    ax.imshow(rgb, origin="lower", extent=[.5, .95, 0, 1], aspect="auto", interpolation="bilinear", zorder=0); ax.contour(X, Y, np.where(above, np.nan, f), levels=[.05] + [.2 * k for k in range(1, 10)], colors="#14382e", linewidths=.4, alpha=.8, zorder=1)
    ax.plot(x, coast, color=INK, lw=1.6 if big else 1.2, zorder=3); ax.plot(x, lead, color=INK, lw=.6, ls=(0, (5, 3)), zorder=3); ax.set_xlim(.5, .95); ax.set_ylim(0, 1)
# ---------------------------------------------------------------- the map
a = fig.add_axes([.066, .412, .545, .540]); chart(a, 8, True); a.set_xlabel("Probability $p$ that a vote is right", labelpad=2); a.set_ylabel("Probability $q$ that a confirmation arrives", labelpad=3); a.set_xticks([.5, .6, .7, .8, .9]); a.set_yticks([0, .2, .4, .6, .8, 1])
a.text(.6, .515, "Confirmations only", fontsize=8, ha="center", va="center"); a.text(.775, .478, "One vote, then confirmations", fontsize=7.6, rotation=37, rotation_mode="anchor", ha="center", va="center"); a.text(.826, .13, "The free choice of\nthe next trial helps", fontsize=8, ha="left", va="center", color="#14382e")
a.text(.512, .945, "Eight trials", fontsize=8, va="center", fontweight="bold")
for q, s in zip(QS, "1234"): a.plot(p0, q, "o", ms=8.4, mfc="white", mec=INK, mew=.7, zorder=6); a.text(p0, q - .002, s, ha="center", va="center", fontsize=6.8, zorder=7)
a.annotate("critical\navailability $q_{\\mathrm{c}}$", xy=(.847, qc(.847, e)), xytext=(.862, .335), fontsize=7.6, ha="left", va="center", arrowprops=dict(arrowstyle="-", lw=.5, shrinkA=0, shrinkB=1, relpos=(.2, 1)))
k = fig.add_axes([.0815, .853, .150, .011]); k.imshow(np.linspace(0, 2, 200)[None, :], origin="lower", aspect="auto", cmap=RELIEF, extent=[0, 2, 0, 1]); k.set_yticks([]); k.set_xticks([0, 1, 2]); k.tick_params(length=1.5, labelsize=6.8, pad=1.5); [v.set_visible(False) for v in k.spines.values()]; k.text(0, 1.35, "Errors avoided by feedback, points", fontsize=6.8, va="bottom", ha="left")
for n, y, s in ((4, .708, "Four trials"), (16, .412, "Sixteen trials")):
    b = fig.add_axes([.700, y, .285, .244]); chart(b, n); b.set_xticks([.5, .6, .7, .8, .9]); b.set_yticks([0, .5, 1]); b.text(.514, .915, s, fontsize=8, va="center", fontweight="bold")
    if y > .5: b.set_xticklabels([])
# ---------------------------------------------------------------- the region in which another vote is the better next trial
T = 14; look = ListedColormap(["#ded5e2", "#ffffff", VOTE])
for i, (q, s) in enumerate(zip(QS, "1234")):
    f = fig.add_axes([.066 + i * .2365, .075, .2095, .232]); e1 = rounded(p0, e, 40); assert abs(e1 - e) < 1e-5; z, D = region(p0, qc(p0, e1) if i == 2 else q, e, T, M=40, show=4.6); w = np.where(D > 1e-11, 2, np.where(D < -1e-11, 0, 1)); f.imshow(w.T, origin="lower", aspect="auto", extent=[.5, T + .5, z[0], z[-1]], cmap=look, vmin=0, vmax=2, interpolation="nearest"); f.set_ylim(-4.4, 4.4); f.set_xlim(T + .5, .5)
    for v in (-1, 1): f.axhline(v, color=INK, lw=.8)
    f.set_xticks([12, 8, 4, 1]); f.set_yticks([-4, -1, 1, 4]); f.set_yticklabels(["\u22124", "\u22121", "+1", "+4"] if i == 0 else []); one = np.argmin(abs(z - 1)); print(s, "vote better at one vote ahead with t left:", [t + 1 for t in range(T) if D[t, one] > 1e-11], "equal:", [t + 1 for t in range(T) if abs(D[t, one]) <= 1e-11])
    f.text(.045, 1.075, s, transform=f.transAxes, fontsize=6.8, ha="center", va="center", bbox=dict(boxstyle="circle,pad=.22", fc="white", ec=INK, lw=.7)); f.text(.12, 1.075, ("$q$ = %.2f" % q) if i != 2 else "$q$ = $q_{\\mathrm{c}}$ = %.3f" % q, transform=f.transAxes, fontsize=7.8, va="center")
    if i == 0: f.set_ylabel("Evidence, in votes", labelpad=2)
    if i == 3: f.text(13.9, 1.2, "evidence after one vote", fontsize=6.8, va="bottom", ha="left")
fig.text(.066, .010, "Trials left", fontsize=7.5, va="bottom")
for X0, c, s in ((.302, VOTE, "a vote is the better next trial"), (.560, "#ded5e2", "a confirmation is better"), (.785, "#ffffff", "both are equally good")): fig.patches.append(plt.Rectangle((X0, .0125), .014, .0145, transform=fig.transFigure, facecolor=c, edgecolor=SOFT if c == "#ffffff" else "none", lw=.4)); fig.text(X0 + .020, .010, s, fontsize=7.2, va="bottom")
if __name__ == "__main__":
    letter(fig, .004, .985, "a"); letter(fig, .642, .985, "b"); letter(fig, .004, .340, "c")
    if len(sys.argv) > 1: fig.savefig(sys.argv[1], dpi=170)
    else: print(save(fig, "figure2"))
