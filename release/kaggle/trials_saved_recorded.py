"""How many trials would feedback save with real raters and judges?  For every pair of systems at its own law, the smallest number of additional trials with which the best fixed schedule has at most
the error of the best adaptive design with 4, 8 or 16 trials (Corollary 2 in units of trials).  A descriptive addition to the analyses of the protocols, made after their results were known.
usage: python trials_saved_recorded.py FOLDER      (reads human_ties.json, lm_heldout.json and lm_ties_heldout.json, as far as they exist; needs check35_trials_saved.py in the same folder as this file or in research/checks)"""
import collections, json, os, sys
from concurrent.futures import ProcessPoolExecutor
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, "..", "..", "research", "checks")]
import check35_trials_saved as C
SLOTS = (4, 8, 16)

def one(z):
    ad, fx = C.errors(*z, 16, 12); return {n: C.extra(ad, fx, n) if fx[n] - ad[n] > 1e-11 * fx[n] else 0 for n in SLOTS}, {n: 50 * (fx[n] - ad[n]) for n in SLOTS}

def laws(folder):
    J = lambda f: json.load(open(os.path.join(folder, f))); has = lambda f: os.path.exists(os.path.join(folder, f)); clip = lambda s, p, q, e: (s, min(p, 1 - 1e-9), q, max(e, 1e-6)); out = {}; inside = lambda z: z["verdict"] != "outside"
    if has("human_ties.json"):
        for z in J("human_ties.json")["own"]:
            if inside(z): out.setdefault("translations, votes with ties" if z["group"] in ("ende", "zhen") else "summaries, votes with ties", []).append((z["s"], z["p"], z["q"], z["e"]))
    if has("lm_heldout.json"):
        for t, x in J("lm_heldout.json")["tasks"].items():
            R = {(r["judge"], r["a"], r["b"]): r for r in x["rows"]}
            for z in x["own"]:
                if inside(z): r = R[z["judge"], z["a"], z["b"]]; out.setdefault("language-model judges, votes always report", []).append(clip(1., z["p"], r["q"], r["e"]))
    if has("lm_ties_heldout.json"):
        for z in J("lm_ties_heldout.json")["own"]:
            if inside(z): out.setdefault("language-model judges, votes with ties", []).append((z["s"], z["p"], z["q"], z["e"]))
    return out

if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        for name, Z in laws(sys.argv[1]).items():
            R = list(pool.map(one, Z, chunksize=8)); print("%s: %d cases inside the model" % (name, len(Z)))
            for n in SLOTS:
                c = collections.Counter(m[n] for m, _ in R); top = max(c); g = max(x[n] for m, x in R if m[n] == top) if top else 0.
                print("   %2d trials: feedback helps in %d; additional trials needed by the fixed schedule: %s; largest gain where %d are needed: %.3f points" % (n, len(Z) - c[0], {k: c[k] for k in sorted(c) if k}, top, g), flush=True)
