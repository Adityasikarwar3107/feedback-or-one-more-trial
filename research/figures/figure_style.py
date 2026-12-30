"""Common look of the Article's figures: two inks for the two instruments, one for wrong decisions, greens for the relief of the gain.  7.09 in is the full width of the journal page."""
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.path import Path
from matplotlib.patches import PathPatch
INK, SOFT, HAIR = "#1c1a17", "#6d675e", "#b9b2a6"
VOTE, CONF, WRONG = "#d9962b", "#46285a", "#b8321f"                                  # a vote, a confirmation, a wrong decision
PAPER = "#f6f2e8"                                                                    # the plain on the maps: no gain
RELIEF = LinearSegmentedColormap.from_list("relief", ["#eef0dc", "#cfdcb4", "#9fbf8c", "#629a6c", "#2f7155", "#12473f", "#08292b"])
FULL = 7.09
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": .5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.width": .4, "ytick.minor.width": .4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white", "savefig.dpi": 600, "lines.solid_capstyle": "butt"})

def letter(fig, x, y, s): fig.text(x, y, s, fontsize=9, fontweight="bold", ha="left", va="top")

def ribbon(ax, x0, x1, lo0, hi0, lo1, hi1, color, alpha=.8, z=2):
    """a band whose thickness is the probability that flows from one state to the next"""
    c = (x1 - x0) * .5; P = [(x0, lo0), (x0 + c, lo0), (x1 - c, lo1), (x1, lo1), (x1, hi1), (x1 - c, hi1), (x0 + c, hi0), (x0, hi0), (x0, lo0)]
    ax.add_patch(PathPatch(Path(P, [1, 4, 4, 4, 2, 4, 4, 4, 79]), facecolor=color, edgecolor="none", alpha=alpha, zorder=z))

def save(fig, name):
    import os; out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper", "latex", name); fig.savefig(out + ".pdf", metadata={"CreationDate": None}); return out + ".pdf"
