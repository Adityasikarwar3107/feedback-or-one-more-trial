"""Stopping at any time with real raters and judges (Supplementary Proposition 19.19).  For every pair of systems at its own law for which feedback helps with eight slots: how many slots does a comparison with free stopping
need on average for the error of the best adaptive design with eight slots, if it may choose instruments adaptively, and if one instrument is fixed in advance?  Descriptive, made after all other analyses.
usage: python free_stopping_recorded.py FOLDER OUT.json     (FOLDER: human_ties.json, lm_heldout.json, lm_ties_heldout.json, confirm.json and ratings_final.json as far as they exist; needs check35 and check44)"""
import json, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, "..", "..", "research", "checks")]
import check35_trials_saved as C
from check44_free_stopping import alone, d, least, one
from trials_saved_recorded import laws
SLOTS = 8

def case(x):
    """(error of the best adaptive design with eight slots, least mean number of slots with adaptive choice, with one instrument, with the simple rule), or None if feedback does not help with eight slots"""
    s, p, q, e = x; ad, fx = C.errors(s, p, q, e, SLOTS, 4)
    if fx[SLOTS] - ad[SLOTS] <= 1e-11 * fx[SLOTS]: return None
    z = float(ad[SLOTS]) / 2; J = [(s, 1 - p), (q, e)]; a, y = max(J, key=lambda j: j[0] * d(j[1])); return z, least(s, p, q, e, z), one(s, p, q, e, z), next(t for v, t in alone(a, y) if v <= z * (1 + 1e-12))

def groups(folder):
    out = laws(folder); clip = lambda x: (min(x[0], 1.), min(x[1], 1 - 1e-9), x[2], max(x[3], 1e-6))
    for f, k, get in (("ratings_final.json", "later translations, votes with ties", lambda o: o["all"]["own"]), ("confirm.json", "new models and benchmarks, votes with ties", lambda o: o["both"]["own"])):
        f = os.path.join(folder, f)
        if os.path.exists(f): out[k] = [o["law"] for o in get(json.load(open(f))) if o["verdict"] != "outside"]
    return {k: [clip(x) for x in Z] for k, Z in out.items()}

def summary(R):
    q = lambda v: [round(float(x), 4) for x in np.quantile(v, (.5, .9, 1))]; T, S, B = (np.array([r[i] for r in R]) for i in (1, 2, 3)); x = S - T
    return dict(cases=len(R), adaptive=q(T), one_instrument=q(S), difference=q(x), percent=q(100 * x / T), no_difference=int((x < 1e-5).sum()), below_a_tenth=int((x < .1).sum()), simple_rule_minus_adaptive=q(B - T), mean=dict(adaptive=round(float(T.mean()), 4), one_instrument=round(float(S.mean()), 4), simple_rule=round(float(B.mean()), 4)))

if __name__ == "__main__":
    t = time.time(); G = groups(sys.argv[1]); X = list(dict.fromkeys(x for Z in G.values() for x in Z)); out = {}; every = []
    with ProcessPoolExecutor(os.cpu_count()) as pool: D = dict(zip(X, pool.map(case, X, chunksize=4)))
    for k, Z in G.items():
        R = [D[x] for x in Z if D[x]]; every += R; out[k] = dict(laws=len(Z), rows=[[*x, *D[x]] for x in Z if D[x]], **summary(R)); print(k, json.dumps({a: b for a, b in out[k].items() if a != "rows"}), "%.0f s" % (time.time() - t), flush=True)
    assert all(r[1] <= r[2] + 1e-6 and r[2] <= r[3] + 1e-6 for r in every); out["together"] = summary(every); print("together", json.dumps(out["together"])); json.dump(out, open(sys.argv[2], "w")); print("PASS free stopping, %.0f s" % (time.time() - t))
