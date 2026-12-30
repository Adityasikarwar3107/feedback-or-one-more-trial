"""From a table of pilot verdicts to a measurement plan for new pairs of systems.

  python plan_from_pilot.py PILOT.csv                     plan for 8 slots, one item per vote
  python plan_from_pilot.py PILOT.csv -n 6 -m 5           6 slots; one vote is the balance of a quick verdict on 5 items
  python plan_from_pilot.py PILOT.csv --out plan.json     also save the plan
  python plan_from_pilot.py --decide plan.json 3 1 2 0    which system is better after 3 votes for the first, 1 against, 2 checks for it and 0 against

example_pilot.csv is a made-up table to try it on.  PILOT.csv has one row per item and pair of systems, with the columns
  first, second   names of the two systems (or one column pair with any name of the pair; then the program cannot tell which pairs share a system)
  vote            quick verdict on this item: 1 if it favours the first system, -1 if the second, 0 for a tie, empty if missing
  check           careful verdict on this item (reference answer, expert, unit test), coded in the same way
  better          optional: 1 or -1, the better system of the pair if it is known.  Otherwise it is the one that more checks favour, and pairs with a balance of 0 are left out
A slot buys one vote (on m items) or one check (on one item).  The program learns one number from the pilot: how many of the slots should be checks.  All votes and checks can then run at once, every report counts once, and the
system that is ahead is chosen.  For comparison it learns the best adaptive design with n slots, which must wait for every result.  Schedules with n to n+3 slots and the adaptive design are tested on pairs of systems that were not used
to find them.  The plan is the shortest schedule that does at least as well as the adaptive design in this test.
If the results can be awaited one by one, the program also gives a rule that stops early: votes and checks in a fixed order, every report counts once, stop as soon as one system leads by k reports, at the latest after 24 slots.  Its three
numbers (the proportion of checks, the kind that comes first and k) are chosen on the pilot so that its error is not above that of the plan.  --look B sends B slots at a time and looks at the balance only then.
--table also learns the decision for every outcome.  This needs a pilot with many systems.  With three or four systems it raised the error in our data, for language-model judges by several points and however many items the pilot had (Supplementary Note 7, Note 24 of the technical report).
--care X keeps the most even split whose mean error on the pilot pairs is at most X standard errors above the smallest one.  With X = 2 this helped where votes are nearly as good as checks (language-model judges, 1.7 points) and harmed where they
are poor (crowd ratings of summaries, 2 to 4 points with at most six systems), so the default is 0.
Half an item is added to the counts of the three outcomes of votes and checks.  All errors are exact for the estimated laws.  Needs numpy and the folders protocol_lm and protocol_confirm of this package."""
import argparse, collections, csv, itertools, json, os, sys
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm", "protocol_stopping")]
import silent as S, silent_analysis as A, confirm as C, stopping as T
MORE, ENOUGH, CARE = 4, 6, 0.                                                                  # schedules with n, n+1, n+2 and n+3 slots; number of systems below which the program warns; see above

def read(path):
    """one row per pair, seen from its better system: shares of items on which a vote is right (w) or wrong (l), share of items on which a check decides (q) and its error (e)"""
    T = collections.defaultdict(lambda: ([], [], [])); out = []; num = lambda x: None if x is None or not x.strip() else int(float(x))
    with open(path, newline="", encoding="utf-8-sig") as f:
        for z in csv.DictReader(f):
            named = z.get("first") is not None and z.get("second") is not None; key = (z["first"].strip(), z["second"].strip()) if named else (z["pair"],); turn = 1
            if named and key[0] == key[1]: raise ValueError(f"{key[0]} is compared with itself")
            if named and key > key[::-1]: key, turn = key[::-1], -1                           # the same pair may be listed in both orders
            for L, k in zip(T[key], ("vote", "check", "better")):
                if (x := num(z.get(k))) is not None:
                    if x not in (-1, 0, 1): raise ValueError(f"column {k}: {x} is not -1, 0 or 1")
                    L.append(turn * x)
    known = 0
    for key, (v, c, b) in T.items():
        name = " / ".join(key)
        if not v or not c: raise ValueError(f"pair {name} needs at least one vote and one check")
        if len(set(b)) > 1 or 0 in b: raise ValueError(f"pair {name}: the better system must be the same in every row")
        t = b[0] if b else (sum(c) > 0) - (sum(c) < 0); known += bool(b)
        if t: w, l = ((sum(x == s for x in v) + .5) / (len(v) + 1.5) for s in (t, -t)); u, d = ((sum(x == s for x in c) + .5) / (len(c) + 1.5) for s in (t, -t)); out.append(dict(pair=name, systems=key if len(key) == 2 else None, w=w, l=l, q=u + d, e=d / (u + d), votes=len(v), checks=len(c)))
    return out, len(T) - len(out), known == len(T)

def count(n):
    """one column for every number of checks: loss in every state if each report counts once and a coin decides at zero"""
    z = S.states(n)[0]; x = z[:, 0] - z[:, 1] + z[:, 3] - z[:, 4]; f = S.multiplicity(z) * np.where(x > 0, 0., np.where(x < 0, 1., .5)); return f[:, None] * (z[:, 3:].sum(1)[:, None] == np.arange(n + 1))
def exact(Z, n): return S.weight(S.states(n)[0], Z) @ count(n)                                # pairs x numbers of checks
def checks(Z, n, care=CARE):
    """the most even split whose mean error is at most `care` standard errors (of the mean difference over the pairs) above the smallest one; of two equally even ones that with more checks"""
    E = exact(Z, n); d = E - E[:, [int(np.argmin(E.mean(0)))]]; se = d.std(0, ddof=1) / len(E) ** .5 if len(E) > 1 else 0.; return int(min(np.flatnonzero(d.mean(0) <= care * se + 1e-12), key=lambda j: (abs(2 * j - n), -j)))
def learn(Z, n, care=CARE): return S.learn(Z, n), [checks(Z, n + k, care) for k in range(MORE)], [C.learn_fixed(Z, n + k) for k in range(MORE)]
def errors(D, Z, n): return np.column_stack([S.evaluate(D[0], Z)[:, 0]] + [exact(Z, n + k)[:, j] for k, j in enumerate(D[1])] + [C.fixed_error(f, f["best"], Z) for f in D[2]])

def folds(R, k=10, groups=6):
    """(pairs to learn from, pairs to test).  No system of a test pair occurs in the pairs to learn from; if the systems are not named, ten parts of the pairs.  Empty if the pilot is too small"""
    rng = np.random.default_rng(1)
    if any(r["systems"] is None for r in R): part = rng.permutation(len(R)) % min(k, len(R)); out = [(np.flatnonzero(part != i), np.flatnonzero(part == i)) for i in range(part.max() + 1)]
    else:
        g = {x: i % groups for i, x in enumerate(rng.permutation(sorted({x for r in R for x in r["systems"]})).tolist())}; where = [{g[x] for x in r["systems"]} for r in R]; tests = collections.defaultdict(list)
        for i, w in enumerate(where): tests[tuple(sorted(w))].append(i)
        out = [([i for i, w in enumerate(where) if not w & set(t)], v) for t, v in sorted(tests.items())]
    return out if all(len(a) for a, _ in out) else []

def early(Z, n, F, care=CARE, look=1):
    """a rule that can stop, for the error of the plan with n slots at once: of the rules that are best for some price of a slot, from high to low prices, the first one whose mean error on the pilot pairs is not above that of the plan"""
    E, X = exact(Z, n), T.leads(Z, look=look); every = list(range(len(Z)))
    def learn_(a):
        e = E[a].mean(0)[checks([Z[i] for i in a], n, care)]; M = X[a].mean(0); path = [np.unravel_index(int(np.argmin(M[..., 0] + c * M[..., 1])), M.shape[:2]) for c in T.COSTS]; return next((z for z in path if M[z][0] <= e + 1e-12), path[-1])
    i, k = learn_(every); new = np.full((len(Z), 2), np.nan)
    for a, b in F: new[b] = X[b][(slice(None), *learn_(a))]
    j, x = T.RULES[i]; seen = X[:, i, k].mean(0); new = new.mean(0) if F else seen; return dict(order="".join("VC"[w] for w in T.even(j, x, 8)), lead=int(k) + 1, look=look, most=T.MOST, slots=float(new[1]), error=100 * float(new[0]), slots_on_the_pilot=float(seen[1]), error_on_the_pilot=100 * float(seen[0]))

def plan(R, n=8, m=1, table=False, care=CARE, look=1):
    Z = [A.law(r, m) for r in R]; F = folds(R); X = np.full((len(Z), 1 + 2 * MORE), np.nan)
    for a, b in F: X[b] = errors(learn([Z[i] for i in a], n, care), [Z[i] for i in b], n)
    D = learn(Z, n, care); seen = errors(D, Z, n).mean(0); new = X.mean(0) if F else seen; first = 1 + MORE * table; good = [i for i in range(MORE) if new[first + i] <= new[0] + 1e-12]; i = good[0] if good else MORE - 1; f = D[2][i]; k = f["best"] if table else D[1][i]; decision = {}
    for z, x, w in zip(S.states(n + i)[0].tolist(), f["loss"], S.multiplicity(S.states(n + i)[0])):
        if sum(z[3:]) == k: decision["%d %d %d %d" % (z[0], z[1], z[3], z[4])] = {0.: 1, 1.: -1}.get(float(x / w), 0) if table else int(np.sign(z[0] - z[1] + z[3] - z[4]))
    own = [C.saved(z, (n,))[n] for z in Z if S.verdict(*z)[0] != "outside"]; row = lambda j, k, t: dict(slots=n + j, votes=n + j - k, checks=k, error_on_the_pilot=100 * seen[1 + MORE * t + j], error=100 * new[1 + MORE * t + j]); names = {x for r in R for x in r["systems"] or ()}
    return dict(stopping=early(Z, n + i, F, care, look), items_per_vote=m, care=care, slots=n + i, votes=n + i - k, checks=k, decision=decision, rule=simple(decision) if table else (1, 1), as_good_as_feedback=bool(good), tested_on_other_pairs=bool(F), systems=len(names) or None, adaptive=dict(slots=n, error_on_the_pilot=100 * seen[0], error=100 * new[0]),
                schedules=[row(j, c, 0) for j, c in enumerate(D[1])], schedules_with_a_table=[row(j, x["best"], 1) for j, x in enumerate(D[2])], pairs=len(Z), pairs_with_misleading_votes=sum(r["w"] <= r["l"] for r in R), pairs_with_useful_votes=len(own),
                pairs_in_which_feedback_helps=sum(x > 0 for _, x in own), largest_gain_of_feedback=max((g for g, _ in own), default=0.))

def simple(table):
    """a weight c such that the sign of (net votes + c net checks) gives every decision of the table, as (numerator, denominator); None if there is none with small numbers"""
    X = np.array([[int(x) for x in k.split()] for k in table]); y = np.array(list(table.values())); a, b = X[:, 0] - X[:, 1], X[:, 2] - X[:, 3]
    for i, j in sorted(((i, j) for i in range(41) for j in range(1, 11) if np.gcd(i, j) == 1), key=lambda z: (z[0] + z[1], z[1])):
        if (np.sign(j * a + i * b) == y).all(): return i, j

def decide(p, votes_for, votes_against, checks_for, checks_against):
    if votes_for + votes_against > p["votes"] or checks_for + checks_against > p["checks"]: raise ValueError(f"the plan has only {p['votes']} votes and {p['checks']} checks")
    return p["decision"][f"{votes_for} {votes_against} {checks_for} {checks_against}"]

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("pilot", nargs="?"); a.add_argument("-n", type=int, default=8, help="number of slots, 2 to 12"); a.add_argument("-m", type=int, default=1, help="items per vote")
    a.add_argument("--care", type=float, default=CARE, help="standard errors by which a more even split may be worse on the pilot"); a.add_argument("--look", type=int, default=1, help="slots that are sent together if the comparison may stop early"); a.add_argument("--table", action="store_true", help="also learn the decision for every outcome (needs a pilot with many systems)"); a.add_argument("--out", help="save the plan"); a.add_argument("--decide", nargs=5, metavar=("PLAN", "VOTES_FOR", "VOTES_AGAINST", "CHECKS_FOR", "CHECKS_AGAINST")); z = a.parse_args()
    if z.decide: return print({1: "the first system is better", -1: "the second system is better", 0: "undecided"}[decide(json.load(open(z.decide[0])), *map(int, z.decide[1:]))])
    if not z.pilot or not 2 <= z.n <= 12 or z.m < 1 or not z.care >= 0 or not 1 <= z.look <= 12: a.error("give a pilot table, 2 to 12 slots, at least one item per vote, a non-negative care and 1 to 12 slots that are sent together")
    R, left, known = read(z.pilot)
    if not R: raise ValueError("no pair has a better system")
    p = plan(R, z.n, z.m, z.table, z.care, z.look); med = np.median([A.law(r, z.m) for r in R], 0)
    print(f"{len(R)} pairs" + (f" of {p['systems']} systems" if p["systems"] else "") + (f" ({left} left out, balance of checks 0)" if left else "") + f". Medians over pairs: a vote answers in {100 * med[0]:.0f}% of cases and is then right in {100 * med[1]:.0f}%; a check decides in {100 * med[2]:.0f}% and is then wrong in {100 * med[3]:.0f}%")
    if p["pairs_with_misleading_votes"]: print(f"In {p['pairs_with_misleading_votes']} of {p['pairs']} pairs the votes favour the worse system at least as often as the better one")
    print(f"If the law of each pair were known, feedback would help in {p['pairs_in_which_feedback_helps']} of {p['pairs_with_useful_votes']} pairs with useful votes and checks, at {z.n} slots by at most {p['largest_gain_of_feedback']:.2f} percentage points")
    print("Mean error on pairs " + (("of systems that" if p["systems"] else "that") + " were not used for the design" if p["tested_on_other_pairs"] else "that were also used for the design (the pilot is too small for a test)")); print(f"  adaptive design, {z.n} slots one after the other: {p['adaptive']['error']:.2f}%")
    for x, y in zip(p["schedules"], p["schedules_with_a_table"]): print(f"  {x['votes']} votes and {x['checks']} checks at once, {x['slots']} slots, every report counts once: {x['error']:.2f}%   ({y['votes']} and {y['checks']} with a learned table: {y['error']:.2f}%)")
    print(f"Plan: send {p['votes']} votes and {p['checks']} checks at once." + ("" if p["as_good_as_feedback"] else " The adaptive design did better in the test: use still more slots, or feedback if waiting costs little."))
    if p["rule"]: i, j = p["rule"]; print("Decision: " + ("the balance of the votes" if i == 0 else f"the sign of (votes for - votes against) + {'' if (i, j) == (1, 1) else str(i) + ('' if j == 1 else '/%d' % j) + ' x '}(checks for - checks against)") + "; undecided at 0")
    elif z.out: print("Decision: use --decide with the saved plan")
    s = p["stopping"]; print(f"If the results can be awaited: take the slots in the order {' '.join(s['order'])} (V vote, C check), then again from the start. Every report counts once. Stop as soon as one system leads by {s['lead']}" + (f", looking only after every {s['look']} slots" if s["look"] > 1 else "") + f", at the latest after {s['most']} slots.")
    print(f"  This takes {s['slots']:.1f} slots on average instead of {p['slots']}, with an error of {s['error']:.2f}%")
    if not p["systems"]: print("Note: pairs that share a system are not independent. Name the systems in the columns first and second to test the plan on other systems")
    elif p["systems"] < ENOUGH: print(f"Note: {p['systems']} systems are few, and other pairs can differ much from these" + (". A learned table is not reliable here" if z.table else ""))
    if not known: print("Note: the better system of a pair is the one that more checks favour, so the checks look better than they are. Give the column better if it is known")
    if z.out: json.dump(p, open(z.out, "w"), indent=1)
if __name__ == "__main__":
    try: main()
    except (ValueError, OSError, KeyError) as x: sys.exit(f"plan_from_pilot.py: {x}")
