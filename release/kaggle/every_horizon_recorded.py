"""One additional trial at every horizon: the certificates of Supplementary Proposition 8.3 for the 840 held-out triples and for the laws of the recorded raters and judges.  Descriptive, made after the results were known.
usage: python every_horizon_recorded.py FOLDER OUT.json [TRIPLES.json]     (FOLDER: human_ties.json, lm_heldout.json, lm_ties_heldout.json, confirm.json and ratings_final.json as far as they exist; TRIPLES: a list of [p, q, e, s])
A case is a pair of systems with a judge and a number of items per vote.  It counts if both instruments beat guessing."""
import json, os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, "..", "..", "research", "checks"), os.path.join(here, "..", "..", "tools")]
import every_horizon as E
from trials_saved_recorded import laws

LATER = {}                                                                                  # verdicts stored by the frozen programs, in double precision
def groups(folder):
    out = laws(folder); LATER.clear()
    for f, k, get in (("confirm.json", "new models and benchmarks, votes with ties", lambda o: o["both"]["own"]), ("ratings_final.json", "later translations, votes with ties", lambda o: o["all"]["own"])):
        f = os.path.join(folder, f)
        if os.path.exists(f): O = [o for o in get(json.load(open(f))) if o["verdict"] != "outside"]; out[k] = [tuple(o["law"]) for o in O]; LATER[k] = [o["verdict"] for o in O]
    return {k: [(min(p, 1 - 1e-9), q, max(e, 1e-6), min(s, 1.)) for s, p, q, e in Z] for k, Z in out.items()}                           # (p, q, e, s); a flag that was never wrong counts as wrong once in a million; s, a sum of probabilities, can exceed 1 by a rounding error

if __name__ == "__main__":
    t = time.time(); out = {}; G = groups(sys.argv[1])
    if len(sys.argv) > 3: G = {"held-out triples": [tuple(z) for z in json.load(open(sys.argv[3]))], **G}
    for k, Z in G.items():
        R = [dict(r) for r in E.many(Z)]
        for r, v in zip(R, LATER.get(k, [])):                                                # two instruments with exactly the same edge: rounding errors of the law can put it on the wrong side of the boundary; the stored verdict has a tolerance of 1e-12
            p, q, e, s = r["law"]; d = q * (1 - 2 * e) - s * (2 * p - 1); helps = v.startswith(("feedback helps", "waiting"))
            if (r["m"] != 0) != helps: assert r["m"] == 1 and abs(d) < 1e-12, (r, v); print("    equal edges, counted as dominated:", [round(x, 6) for x in r["law"]], "difference of the edges %.1e" % d); r["m"] = 0
        out[k] = dict(E.summary(R), rows=[dict(law=r["law"], m=r["m"], J=r["J"] if r["m"] else None, seen=r["largest_seen"], attained=r["attained"], ordered=r["ordered"], seconds=r["seconds"]) for r in R]); print(k, json.dumps({a: b for a, b in out[k].items() if a != "rows"}), "%.0f s" % (time.time() - t), flush=True)
        for r in R:
            if r["m"] is None and r["ordered"] or (r["m"] or 0) > 2 or r["largest_seen"] > 1 and r["m"] is None: print("   ", [round(x, 5) for x in r["law"]], "m", r["m"], "largest up to 63 trials", r["largest_seen"], "ordered", r["ordered"])
    real = [r for k in G if k != "held-out triples" for r in out[k]["rows"]]
    if real: H = [r for r in real if r["m"] != 0]; print("raters and judges together: %d cases, feedback helps at some horizon in %d, one additional trial is enough at every horizon in %d, a certificate for more in %d, none in %d" % (len(real), len(H), sum(r["m"] == 1 for r in H), sum((r["m"] or 0) > 1 for r in H), sum(r["m"] is None for r in H)))
    json.dump(out, open(sys.argv[2], "w")); print("PASS every horizon, %.0f s" % (time.time() - t))
