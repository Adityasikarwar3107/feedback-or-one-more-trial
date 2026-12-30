"""Tests of feedback_rule.py against the exact rows of the frozen held-out evaluation, every horizon.  usage: python test_feedback_rule.py [PART PARTS]"""
import csv, math, os, sys, time
from fractions import Fraction as F
from feedback_rule import additional_trials, at_once, critical, designs, fixed_error, gains_at, last_vote_horizon, best_schedule, majority, one_round, pilot, settled, until_lead, verdict
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, f"{root}/research/checks"); from check31_last_two_trials import Exact
part, parts = (int(x) for x in sys.argv[1:3]) if len(sys.argv) > 2 else (0, 1); t0 = time.time()
T = {}
for z in csv.DictReader(open(f"{root}/research/results/heldout/heldout_rows.csv")): T.setdefault((z["p"], z["q"], z["e"]), {})[int(z["n"])] = z
keys = sorted(T)[part::parts]; count = {}; wrong = checked = rows = 0
for a, key in enumerate(keys):
    v = verdict(*key); count[v["answer"], v["regime"]] = count.get((v["answer"], v["regime"]), 0) + 1
    if v["critical"] is not None: wrong += (float(F(key[1])) >= v["critical"]) != (v["answer"] == "never")
    n0 = last_vote_horizon(*key, 13) if v["answer"] == "helps" else None
    for n in T[key]:                                                                # gains_at, with the recursion run once per triple
        g = n0 is not None and n >= 4 and (n % 2 == 0 or n > n0) if n != 3 else gains_at(*key, 3); rows += 1; wrong += g != (T[key][n]["truth"] == "strict")
    if a % 40 == 0:
        for n in (3, 4, 6):
            d, z = designs(*key, n), T[key][n]; wrong += d["fixed_error"] != F(z["fixed_err"]) or d["adaptive_error"] != F(z["adaptive_err"]); checked += 1
            f = designs(*key, n, exact=False); wrong += abs(f["fixed_error"] - float(d["fixed_error"])) > 1e-13 or abs(f["adaptive_error"] - float(d["adaptive_error"])) > 1e-13
        for n in (4, 6):                                                            # the design with two adaptive trials, against check 31 and the corollary
            d = designs(*key, n); X = Exact(*map(F, key)); wrong += d["last_two"]["error"] != X.error(X.last(n, 2), n) or (d["gain"] > 0) != (d["last_two"]["error"] < d["fixed_error"])
        for n in (5, 9): wrong += gains_at(*key, n) != (T[key][n]["truth"] == "strict")
assert majority(F(3, 5), 3) == F(81, 125) and abs(critical(.75, .1) - 5 / 14) < 1e-15
p, q, e = pilot(88, 120, 60, 14, 1); tail = lambda k, n, x: sum(math.comb(n, i) * x ** i * (1 - x) ** (n - i) for i in range(k, n + 1))
assert q == F(14, 60) and tail(88, 120, float(p)) <= .025 < tail(88, 120, float(p) + 1e-4) and tail(13, 14, float(1 - e)) <= .025 < tail(13, 14, float(1 - e) + 1e-4)
# votes that can tie: verdicts, closed-form statements and errors against the exact recursion of check 32, which shares no code with the tool
import random; from check32_silent_votes import exact; rng = random.Random(part); ties = 0
for _ in range(240 // parts):
    P, S, Q, n = F(rng.randint(52, 97), 100), F(rng.randint(5, 99), 100), F(rng.randint(1, 100), 100), rng.randint(2, 6); E = F(rng.randint(1, 49), 100); v = verdict(P, Q, E, S); d = designs(P, Q, E, n, s=S); ties += 1
    if v["exchanged"]: P, S, Q, E = 1 - E, Q, S, 1 - P                              # same problem with the names exchanged; same errors
    if E == F(1, 2): continue
    ad, fx, one, wait = exact(S, P, Q, E, n); wrong += (d["adaptive_error"], d["fixed_error"]) != (ad, min(fx)); wrong += (d["gain"] > 0) != (gains_at(P, Q, E, n, S))
    if not v["exchanged"]: wrong += d["waiting_error"] != wait or not ad <= d["last_two"]["error"] <= min(fx)
    if v.get("waiting"): wrong += wait != ad
    f = designs(P, Q, E, n, exact=False, s=S); wrong += abs(f["adaptive_error"] - float(ad)) > 1e-13 or abs(f["waiting_error"] - float(wait)) > 1e-13
# additional trials that make feedback unnecessary, against the recursion of check 35, which shares no code with the tool
from check35_trials_saved import errors, extra; more = 0
for _ in range(160 // parts):
    P, S, n = F(rng.randint(52, 95), 100), F(1) if rng.random() < .5 else F(rng.randint(10, 99), 100), rng.randint(2, 8); E = (1 - P) * F(rng.randint(1, 99), 100); Q = min(F(1), S * (2 * P - 1) / (1 - 2 * E)) * F(rng.randint(3, 99), 100)
    ad, fx = errors(*(float(x) for x in (S, P, Q, E)), n, 8); d = designs(P, Q, E, n, s=S); k = additional_trials(P, Q, E, n, S); more += 1
    wrong += fixed_error(P, Q, E, n, S) != d["fixed_error"] or abs(2 * float(fixed_error(P, Q, E, n + 2, S)) - fx[n + 2]) > 1e-13 or abs(2 * fixed_error(P, Q, E, n + 2, S, exact=False) - fx[n + 2]) > 1e-13 \
        or abs(2 * float(d["adaptive_error"]) - ad[n]) > 1e-13 or k != (extra(ad, fx, n) if d["gain"] > 0 else 0)          # check 35 returns twice the errors
# one round instead of waiting, against the definitions in check 37, and the claim itself at n = k+1 and k+2
from check37_parallel_replacement import condition, exact_errors; rounds = {}
while sum(rounds.values()) < 60 // parts:
    P = F(rng.randint(52, 95), 100); E = (1 - P) * F(rng.randint(1, 99), 100); S = F(rng.randint(20, 98), 100); Q = S * F(rng.randint(1, 1000), 1000)
    if not verdict(P, Q, E, S).get("waiting"): continue
    k = one_round(P, Q, E, S); m = min(k, 3) + 2; ad, f, a = exact_errors(S, P, Q, E, m); wrong += any(condition(i, S, 1 - P, a, f) != (i >= k) for i in range(1, min(k, 5) + 1)); rounds[k] = rounds.get(k, 0) + 1
    for n in range(k + 1, m + 1): wrong += f(k, n) > ad[n]
# stopping when settled, against check 39 for one instrument and for confirmations with a final vote, and against the enumeration of all histories for mixed schedules
from check39_when_to_stop import mean; import itertools; stops = 0
def slow(P, Q, E, S, order):
    """mean number of trials until all completions of the history lead to the same decision"""
    u, v = math.log(P / (1 - P)), math.log((1 - E) / E); law = {"V": ((1, S * P), (-1, S * (1 - P)), (0, 1 - S)), "C": ((1, Q * (1 - E)), (-1, Q * E), (0, 1 - Q))}; n = len(order); worth = [u if k == "V" else v for k in order]; out = 0.
    decision = lambda y: (lambda x: 0 if abs(x) < 1e-12 else 1 if x > 0 else -1)(sum(a * b for a, b in zip(y, worth))); ends = {}
    for y in itertools.product(*([a for a, w in law[k] if w > 0] for k in order)):
        for t in range(n + 1): ends.setdefault(y[:t], set()).add(decision(y))
    for y, z in ends.items():
        if len(y) < n and not any(len(ends[y[:t]]) == 1 and ends[y[:t]] != {0} for t in range(len(y) + 1)): out += math.prod(dict(law[k])[a] for k, a in zip(order, y))
    return out
for _ in range(80 // parts):
    P, E, Q, S = rng.randint(55, 95) / 100, rng.randint(1, 45) / 100, rng.randint(5, 100) / 100, rng.choice((1., rng.randint(20, 99) / 100)); n = rng.randint(1, 9); stops += 1; wrong += abs(settled(P, Q, E, n, 0, S)[1] - mean(n, Q, E)) > 1e-12 or abs(settled(P, Q, E, 0, n, S)[1] - mean(n, S, 1 - P)) > 1e-12
    if E < 1 - P - .005 and n > 1: wrong += settled(P, Q, E, n - 1, 1)[1] > mean(n, Q, E, last=1) + 1e-12
    a, b = rng.randint(0, 3), rng.randint(0, 3); first, x = settled(P, Q, E, a, b, S); wrong += abs(x - min(slow(P, Q, E, S, "C" * a + "V" * b), slow(P, Q, E, S, "V" * b + "C" * a))) > 1e-9
    c = best_schedule(P, Q, E, 6, S); d = designs(F(P), F(Q), F(E), 6, exact=False, s=F(S)); wrong += sum(c) != 6 or abs(fixed_error(P, Q, E, 6, S, exact=False) - d["fixed_error"]) > 1e-13
# stopping at any time: the walk solved exactly by check 44, the smallest sufficient lead, the bound for every design and the smallest schedule sent at once
from check44_free_stopping import solve; free = 0
for _ in range(120 // parts):
    P, E, Q, S = F(rng.randint(55, 95), 100), F(rng.randint(1, 45), 100), F(rng.randint(5, 100), 100), rng.choice((F(1), F(rng.randint(20, 99), 100))); z = F(rng.randint(2, 40), 100); f = until_lead(P, Q, E, z, S); free += 1
    for name, a, x in (("votes", S, 1 - P), ("confirmations", Q, E)):
        g = f[name]; k = g["lead"]; err, m = solve(k, a, x); wrong += abs(g["error"] - float(err)) > 1e-12 or abs(g["mean"] - float(m)) > 1e-9 * float(m) or err > z or k > 1 and solve(k - 1, a, x)[0] <= z or not f["least"] <= g["mean"] + 1e-9 or g["mean"] > g["most"]
    wrong += f[f["use"]]["mean"] != min(f[i]["mean"] for i in ("votes", "confirmations"))
    if z >= F(1, 10): n = at_once(P, Q, E, z, S, most=12); g = [fixed_error(P, Q, E, i, S) for i in range(1, 13)]; wrong += n != next((i for i, x in enumerate(g, 1) if x <= z), None)
a, b = majority(F(3, 5), 2, F(1, 2)); assert (a, b) == (F(3, 10) ** 2 + 2 * F(3, 10) * F(1, 2) + F(1, 5) ** 2 + 2 * F(1, 5) * F(1, 2), (F(9, 100) + F(3, 10)) / (F(9, 100) + F(3, 10) + F(4, 100) + F(1, 5)))
print("laws with ties", ties, "| schedules stopped when settled", stops, "| comparisons that may stop at any time", free, "| laws with additional trials", more, "| votes needed in one round", rounds); print("triples", len(keys), count, "| horizons compared", rows, "| exact error rows compared", checked, "| wrong", wrong, "| %.0f s" % (time.time() - t0)); assert wrong == 0
