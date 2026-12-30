"""Analyses with votes that can be silent (AMENDMENT_2.md here, AMENDMENT_1.md of protocol_human).
A row describes one pair, seen from its better member: dict(group, a, b, w, l, q, e) with w and l the probabilities that one judged item counts for and
against the better member (otherwise it is a tie), q the availability and e the error of a confirmation."""
import collections, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import lm_core as L, designs as D, silent as S
SLOTS = (4, 8, 16)

def law(r, m): return S.clip(*S.majority(r["w"], r["l"], m), r["q"], r["e"])

def broken(r): t = (1 - r["w"] - r["l"]) / 2; return dict(r, w=r["w"] + t, l=r["l"] + t)              # every tied item is decided by a fair coin

def own(arg):
    """one pair at its own law: verdict, availability over s q_c, and exact errors in percent when ties are reported and when a coin breaks them"""
    r, m = arg; z = law(r, m); name, ratio = S.verdict(*z); y = law(broken(r), m); f = lambda z: {} if name == "outside" else {str(n): {k: 100 * float(x) for k, x in S.errors(*z, n).items()} for n in SLOTS}
    return dict(group=r["group"], a=r["a"], b=r["b"], m=m, s=z[0], p=z[1], q=z[2], e=z[3], verdict=name, ratio=ratio, errors=f(z), errors_ties_broken=f(y))

def learned(arg):
    """designs learned on some pairs and applied unchanged to others; parts = [(learning rows, test rows), ...]"""
    name, m, n, parts = arg; X, who, dev = [], [], []
    for a, b in parts:
        d = S.learn([law(r, m) for r in a], n); X.append(100 * S.evaluate(d, [law(r, m) for r in b])); who += [(r["a"], r["b"]) for r in b]; dev.append([100 * d[k]["error"] for k in S.NAMES])
    x = np.concatenate(X); dev = np.mean(dev, 0); diff = np.stack([x[:, 1] - x[:, 0], x[:, 1] - x[:, 2], x[:, 1] - x[:, 3], x[:, 2] - x[:, 0]], 1); ci = np.array(D.dyadic(diff, who, sorted({z for q in who for z in q}))).T
    return dict(name=name, m=m, n=n, rows=len(x), learning=dict(zip(S.NAMES, dev.tolist())), learning_gain=float(dev[1] - dev[0]), error=dict(zip(S.NAMES, x.mean(0).tolist())), designs=dict(confirmations=d["fixed"]["confirmations"], wait_for=d["waiting"]["wait_for"]),
                difference={k: dict(mean=float(diff[:, i].mean()), ci=ci[i].tolist()) for i, k in enumerate(("fixed_minus_adaptive", "fixed_minus_waiting", "fixed_minus_last_two", "waiting_minus_adaptive"))})

def main_row(B, names):
    """main comparison: 8 slots, the name and m with the largest learning gain (ties: first name, smallest m)"""
    c = [x for k in names for x in B if x["n"] == 8 and x["name"] == k]; i = max(range(len(c)), key=lambda i: (round(c[i]["learning_gain"], 9), -i)); lo, hi = c[i]["difference"]["fixed_minus_adaptive"]["ci"]
    return dict(c[i], feedback_lowers_misranking=lo > 0, negligible=-.5 < lo and hi < .5)

def run(rows, jobs):
    with ProcessPoolExecutor() as pool: return list(pool.map(own, [(r, m) for r in rows for m in L.M_LIST], chunksize=16)), list(pool.map(learned, jobs))

def show(A, B, groups):
    for name, keys in groups:
        for m in L.M_LIST:
            Z = [z for z in A if z["group"] in keys and z["m"] == m]; H = [z for z in Z if z["ratio"] is not None and z["verdict"] != "fixed schedule is optimal"]; print(name, "m", m, dict(collections.Counter(z["verdict"] for z in Z)), "| s, median %.3f" % np.median([z["s"] for z in Z]), end=" ")
            for n in SLOTS:
                g = np.array([[z["errors"][str(n)][k] for k in S.NAMES] for z in H]).reshape(-1, 4); gain = g[:, 1] - g[:, 0]
                if len(g): print("| %d slots: gain median %.3f max %.3f, at least 0.1: %d, 0.5: %d, 1: %d; summed share kept by waiting %.3f, last two %.3f" % (n, np.median(gain), gain.max(), *[(gain >= x).sum() for x in (.1, .5, 1)], (g[:, 1] - g[:, 2]).clip(0).sum() / max(gain.sum(), 1e-12), (g[:, 1] - g[:, 3]).sum() / max(gain.sum(), 1e-12)), end=" ")
            c = np.array([z["errors_ties_broken"]["8"]["adaptive"] - z["errors"]["8"]["adaptive"] for z in Z if z["errors"]]); print("| best error at 8 slots, ties broken minus reported: median %.3f max %.3f" % (np.median(c), c.max()) if len(c) else "", flush=True)
    for x in B: print("learned", x["name"], "m", x["m"], "n", x["n"], "rows", x["rows"], {k: round(v, 3) for k, v in x["error"].items()}, x["designs"], {k: [round(z, 3) for z in (v["mean"], *v["ci"])] for k, v in x["difference"].items()}, "learning gain %.4f" % x["learning_gain"], flush=True)
