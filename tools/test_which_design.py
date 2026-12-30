"""Compares the calculations inside which_design.html with feedback_rule.py (exact arithmetic) at random laws.  Needs Node.js.   usage: python test_which_design.py [NUMBER] [SEED]      (about 20 s)"""
import json, math, os, random, shutil, subprocess, sys
from functools import lru_cache
from fractions import Fraction as F
import feedback_menu
from feedback_rule import additional_trials, at_once, best_schedule, critical, designs, fixed_error, majority, pilot, settled, until_lead, verdict
here = os.path.dirname(os.path.abspath(__file__)); N, seed = (int(x) for x in (sys.argv[1:] + ["240", "1"][len(sys.argv) - 1:])[:2]); rng = random.Random(seed)
if not shutil.which("node"): sys.exit("SKIPPED: Node.js was not found")
page = open(os.path.join(here, "which_design.html"), encoding="utf-8").read(); engine = page.split('<script id="engine">')[1].split("</script>")[0]
JOB = """
const L = JSON.parse(require('fs').readFileSync(0, 'utf8')), E = Engine;
console.log(JSON.stringify({laws: L.laws.map(([p, q, e, s, n]) => { const v = E.verdict(p, q, e, s), a = E.adaptive(p, q, e, s, n), f = E.bestFixed(p, q, e, s, n), m = E.additional(p, q, e, s, n, a.error);
  return {kind: v.kind, swapped: v.swapped, critical: v.critical ?? null, adaptive: a.error, two: a.lastTwo.error, next: a.next, fixed: f.error, votes: f.votes, more: m.more, settled: E.settled(p, q, e, s, f.votes, f.checks)}; }),
  free: L.free.map(([p, q, e, s, z]) => [E.untilLead(p, q, e, s, z), E.atOnce(p, q, e, s, z, 200)]), menus: L.menus.map(([list, n]) => { const v = E.menu(list), a = E.menuAdaptive(list, n), some = v.useful.map(i => list[i]); return Object.assign(v, {fixed: E.menuFixed(list, n), adaptive: a, fewer: E.menuAdaptive(some, n), replace: E.menuReplace(some, n, a)}); }), majority: L.majority.map(([p, s, m]) => E.majority(p, s, m)), lower: L.lower.map(([k, n]) => E.lower(k, n, .025))}));"""
laws, exact = [], []
while len(laws) < N:
    p, s, q, e, n = F(rng.randint(52, 98), 100), F(1) if rng.random() < .4 else F(rng.randint(5, 99), 100), F(rng.randint(1, 100), 100), F(rng.randint(1, 48), 100), rng.randint(1, 9)
    if rng.random() < .6: e = (1 - p) * F(rng.randint(5, 95), 100); q = min(F(1), max(F(1, 100), F(round(100 * s * (2 * p - 1) / (1 - 2 * e) * F(rng.randint(5, 100), 100)), 100)))
    laws.append((p, q, e, s, n))
laws += [(F(7, 10), F(1, 2), F(1, 10), F(1), 5), (F(7, 10), F(2, 5), F(1, 10), F(4, 5), 6), (F(4, 5), F(3, 5), F(1, 5), F(3, 5), 6), (F(4, 5), F(3, 4), F(1, 5), F(3, 5), 6)]      # equal edges and equal errors
maj = [(F(rng.randint(52, 98), 100), F(1) if i % 3 == 0 else F(rng.randint(5, 99), 100), 2 * rng.randint(1, 12) + 1) for i in range(40)]; low = [(k, n) for n in (5, 14, 80, 400) for k in (1, n // 2, n - 1, n)]
free = [(p, q, e, s, F(rng.randint(5, 400), 1000)) for p, q, e, s, _ in laws[::4]] + [(F(4, 5), F(3, 5), F(1, 5), F(3, 5), F(1, 5)), (F(2, 3), F(1, 2), F(1, 5), F(1), F(1, 9))]                         # the last two: errors that a lead reaches exactly
def draw():
    k = rng.choice([2, 3, 3, 4, 5]); m = [(F(1) if i == 0 and rng.random() < .6 else F(rng.randint(5, 99), 100), F(rng.randint(1, 48), 100)) for i in range(k)]
    if rng.random() < .5: r = m[0][1]; m = m[:1] + [(min(F(99, 100), max(F(1, 100), F(round(100 * m[0][0] * (1 - 2 * r) / (1 - 2 * e) * F(rng.randint(20, 100), 100)), 100))), e) for e in (r * F(rng.randint(5, 95), 100) for _ in range(k - 1))]      # no measurement dominates by its errors alone
    rng.shuffle(m); return m, rng.randint(2, 5 if k < 5 else 4)
menus = [draw() for _ in range(max(N // 2, 40))] + [([(F(1), F(3, 10)), (F(1, 2), F(1, 5)), (F(3, 7), F(1, 10))], 4), ([(F(1), F(3, 10)), (F(1, 2), F(1, 5)), (F(1, 3), F(1, 10))], 4), ([(F(4, 5), F(3, 10)), (F(4, 5), F(3, 10)), (F(1, 5), F(1, 20))], 3)]      # equal indices twice, equal measurements
out = subprocess.run(["node", "-e", engine + JOB], input=json.dumps(dict(free=[[float(x) for x in z] for z in free], laws=[[float(x) for x in z[:4]] + [z[4]] for z in laws], menus=[[[[float(x) for x in z] for z in m], n] for m, n in menus], majority=[[float(p), float(s), m] for p, s, m in maj], lower=low)), capture_output=True, text=True)
if out.returncode: sys.exit(out.stderr[-2000:])
J = json.loads(out.stdout); wrong = 0; seen = {}; close = []
def gap(p, q, e, s, t, i, j):
    """exact relative difference between the errors after a vote and after a check with t slots left and leads i and j"""
    x, y = p / (1 - p), (1 - e) / e
    @lru_cache(None)
    def both(t, i, j): f = lambda a, b: min(x**a * y**b, F(1)) if t == 1 else min(both(t - 1, a, b)); return ((1 - s) * f(i, j) + s * ((1 - p) * f(i + 1, j) + p * f(i - 1, j)), (1 - q) * f(i, j) + q * (e * f(i, j + 1) + (1 - e) * f(i, j - 1)))
    a, b = both(t, i, j); return abs(a - b) / min(a, b)
def bad(c, *what):
    global wrong
    if c: wrong += 1; print("DIFFERENT", *what)
for (p, q, e, s, n), j in zip(laws, J["laws"]):
    v = verdict(p, q, e, s); d = designs(p, q, e, n, s=s); r = v["regime"]
    if v.get("exchanged") and r == "confirmations dominate": want = ("votes", False)
    else: want = ("votes" if r == "votes dominate" else "checks" if r == "confirmations dominate" else ("fixed" if v["answer"] == "never" else "wait" if v.get("waiting") else "react"), bool(v.get("exchanged")) and r == "neither dominates")
    seen[want] = seen.get(want, 0) + 1; at = [float(x) for x in (p, q, e, s)] + [n]; bad((j["kind"], j["swapped"]) != want, at, j["kind"], j["swapped"], want)
    if v["critical"] and j["critical"] is not None: bad(abs(v["critical"] - j["critical"]) > 1e-9, at, "critical", v["critical"], j["critical"])
    for k, x in (("adaptive", d["adaptive_error"]), ("fixed", d["fixed_error"]), ("two", d["last_two"]["error"])): bad(abs(j[k] - float(x)) > 1e-12, at, k, j[k], float(x))
    bad(abs(j["fixed"] - float(fixed_error(p, q, e, n, s))) > 1e-12, at, "fixed schedule"); bad(j["more"] != additional_trials(p, q, e, n, s, d["adaptive_error"]), at, "additional", j["more"])
    first, mean = settled(p, q, e, n - j["votes"], j["votes"], s); bad(abs(mean - j["settled"]["mean"]) > 1e-9, at, "settled", mean, j["settled"])
    for (t, a, b), x in d["rule"].items():
        y = j["next"][t][f"{a} {b}"]; x = {"confirmation": "check"}.get(x, x)
        if x != y and y == "either": d = gap(p, q, e, s, t, a, b); close.append(float(d)); bad(d > F(11, 10**12), at, (t, a, b), x, y, float(d))          # the page calls two choices equally good if they agree to eleven digits
        else: bad(x != y, at, (t, a, b), x, y)
if close: print("equally good to eleven digits, but not equal:", len(close), "states, largest relative difference %.1e" % max(close))
kinds = {}
for (m, n), j in zip(menus, J["menus"]):
    v = feedback_menu.answer(m); d = feedback_menu.designs(m, n); x = feedback_menu.replacement([m[i] for i in v["useful"]], n, d["adaptive_error"]); k = "never" if v["answer"] == "never" else "any" if m[v["leader"]][0] < 1 else "even2" if len(v["useful"]) > 2 else "even4"; kinds[k, len(v["useful"])] = kinds.get((k, len(v["useful"])), 0) + 1; at = [[str(z) for z in i] for i in m] + [n]
    bad((j["leader"], j["useful"], j["helps"]) != (v["leader"], v["useful"], k), at, "menu", j["leader"], j["useful"], j["helps"], v, k); bad(any(abs(a - b) > 1e-12 for a, b in ((j["fixed"]["error"], d["fixed_error"]), (j["adaptive"], d["adaptive_error"]), (j["fewer"], d["adaptive_error"]), (j["replace"]["error"], x["error"]))), at, "errors of a menu"); bad(j["replace"]["more"] != x["more"], at, "additional slots of a menu", j["replace"], x)
for (p, s, m), j in zip(maj, J["majority"]):
    x = majority(p, m, s); a, b = (F(1), x) if s == 1 else x; bad(abs(float(a) - j["s"]) > 1e-12 or abs(float(b) - j["p"]) > 1e-12, "majority", p, s, m)
for (p, q, e, s, z), (j, n) in zip(free, J["free"]):
    f = until_lead(p, q, e, z, s); bad(n != at_once(p, q, e, z, s, 200), (p, q, e, s, z), "at once", n); bad(j["use"]["name"] != f["use"].replace("confirmations", "checks") and abs(f["votes"]["mean"] - f["confirmations"]["mean"]) > 1e-9, (p, q, e, s, z), "instrument"); bad(abs(j["least"] - f["least"]) > 1e-9 * f["least"], (p, q, e, s, z), "least")
    for a, b in (("votes", "votes"), ("checks", "confirmations")): bad(j[a]["lead"] != f[b]["lead"] or any(abs(j[a][k] - f[b][k]) > 1e-9 * f[b][k] for k in ("error", "mean", "most")), (p, q, e, s, z), a, j[a], f[b])
for (k, n), j in zip(low, J["lower"]): bad(abs(j - float(pilot(k, n, 1, 1, 0)[0])) > 1e-12, "pilot bound", k, n, j)
print({" ".join((k, "with exchanged roles" * w)).strip(): c for (k, w), c in sorted(seen.items())}); print({"%s, %d useful" % k: c for k, c in sorted(kinds.items())}); print("PASS" if not wrong else "FAILED", len(laws), "laws,", len(menus), "menus,", wrong, "differences")
