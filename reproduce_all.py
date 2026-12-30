"""Re-runs the computations of this archive and compares each result with the saved or published one.
usage: python -B reproduce_all.py [--full] [--jobs N] [NAME ...]      (names as printed; default: all quick jobs)
Quick jobs need Python, NumPy, SciPy, SymPy and Matplotlib; the whole takes 5 to 10 minutes with three jobs at a time.
--full adds the complete held-out evaluation (all 50,784 comparisons), the development grid and the equal-slot tests.
Random tests draw as many cases as the time allows, so their counts differ between machines; what must agree is zero failures.
Every job runs in its own temporary folder; nothing in the archive is changed.  A report is written to reproduction_report.json."""
import argparse, ast, json, math, os, platform, re, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.abspath(__file__)); C = "research/checks/"; HO = "research/results/heldout/heldout_rows.csv"; DEV = "research/results/development_grid.csv"
def J(f): return json.load(open(f, encoding="utf-8"))
def near(a, b, tol=1e-9):
    """same structure, same exact entries, floating-point entries equal to a relative tolerance; run times are ignored"""
    if isinstance(a, dict) and isinstance(b, dict): return all(k in b and (re.search("second|time|elapsed", k) or near(a[k], b[k], tol)) for k in a) and len(a) == len(b)
    if isinstance(a, list) and isinstance(b, list): return len(a) == len(b) and all(near(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float): return math.isclose(a, b, rel_tol=tol, abs_tol=1e-12)
    return a == b
def says(text): return lambda out, d: text in out
def same(saved): return lambda out, d: near(J(os.path.join(d, "OUT.json")), J(os.path.join(ROOT, saved)))
def text(saved):
    """printed table equal to the saved one, numbers to the printed precision"""
    def eq(x, y):
        try: return math.isclose(float(x.strip("(),:%")), float(y.strip("(),:%")), rel_tol=2e-6, abs_tol=2e-5)
        except ValueError: return x == y
    def f(out, d): a, b = out.split(), open(os.path.join(ROOT, saved), encoding="utf-8").read().split(); return len(a) == len(b) and all(x == y or eq(x, y) for x, y in zip(a, b))
    return f
def clean(out, d):
    f = J(os.path.join(d, "OUT.json")); bad = f.get("failures", 0); return not (any(bad.values()) if isinstance(bad, dict) else bad) and not f.get("equivalence_failures") and not f.get("closed_form_failures") and not f.get("not_certified")
def passed(out, d): return "PASS" in out and "FAIL" not in out
def drawn(out, d): return os.path.getsize(os.path.join(d, "OUT.png")) > 50000
def printed(saved, key, digits=9):
    """every printed dictionary agrees with an entry of the saved list or dictionary under this key, to so many decimals"""
    def eq(x, r): return x.keys() == r.keys() and all(abs(x[k] - r[k]) <= .6 * 10**-digits if isinstance(r[k], float) else x[k] == r[k] for k in r)
    def f(out, d): X = J(os.path.join(ROOT, saved))[key]; P = [ast.literal_eval(z[z.index("{"):]) for z in out.splitlines() if "{" in z]; return bool(P) and all(any(eq(x, r) for x in (X if isinstance(X, list) else [X])) for r in P)
    return f
S = "30"                                       # seconds for each random test
QUICK = {**{f"tool, part {i + 1} of 4": (["tools/test_feedback_rule.py", str(i), "4"], says("wrong 0")) for i in range(4)},
  "trial savings": ([C + "check04_trial_savings.py"], text(C + "check04_trial_savings.txt")),
  "arrival only": ([C + "check07_arrival_only.py", HO, "OUT.json"], same(C + "check07_arrival_only.json")),
  "Note 19, every claim": ([C + "check08_recursion_exact.py", "OUT.json", "600", "0x1352964"], says("failed kinds: 0")),
  "two-vote algebra": ([C + "check09_two_vote_algebra.py", "OUT.json"], says("ALL PASSED")),
  "Theorem 1, full adversary": ([C + "check10_theorem1_lp.py", "OUT.json", "16", "6", "10"], lambda o, d: "'all_ok': True" in o and near(J(os.path.join(d, "OUT.json")), J(os.path.join(ROOT, C + "check10_theorem1_lp.json")), 1e-7)),
  "relaxed condition": ([C + "check14_relaxed_condition.py", DEV, HO, "OUT.json", "3000", "1414"], same(C + "check14_relaxed_condition.json")),
  "summed returns A": ([C + "check21_return_baseline.py", "protocol", "A", "OUT.json"], same(C + "check21_return_baseline_A.json")),
  "summed returns B": ([C + "check21_return_baseline.py", "protocol", "B", "OUT.json"], same(C + "check21_return_baseline_B.json")),
  "certificates, held-out": ([C + "check22_all_horizon_certificate.py", "grid", "heldout"], lambda o, d: '"tested": 332' in o and '"not_certified": 0' in o),
  "certificates, development": ([C + "check22_all_horizon_certificate.py", "grid", "development"], lambda o, d: '"tested": 198' in o and '"not_certified": 0' in o),
  "Lemma 19.8": ([C + "check23_explicit_region.py", "11", S, "OUT.json"], clean),
  "Lemma 19.9, identities 1": ([C + "check24_half_vote_theorem.py", "symbolic", "OUT.json"], lambda o, d: "false" not in o.lower()),
  "Lemma 19.9, no gain": ([C + "check24_half_vote_theorem.py", "random", "11", S, "OUT.json"], clean),
  "Lemma 19.9, Bellman values": ([C + "check24_half_vote_theorem.py", "bellman", "11", S, "OUT.json"], clean),
  "Lemma 19.9, identities 2": ([C + "check25_two_thirds_rule.py", "symbolic", "OUT.json"], lambda o, d: "false" not in o.lower()),
  "Lemma 19.9, sharpness": ([C + "check25_two_thirds_rule.py", "sharp", "OUT.json"], same(C + "check25_sharp.json")),
  "Lemma 19.9, gain": ([C + "check25_two_thirds_rule.py", "random", "11", S, "OUT.json"], clean),
  "Lemma 19.9, grids": ([C + "check25_two_thirds_rule.py", "grids", "OUT.json"], same(C + "check25_grids.json")),
  "Corollary 19.12": ([C + "check27_binding_condition.py", "11", S, "OUT.json"], clean),
  "Proposition 19.10, 35 certificates": ([C + "check28_band_theorem.py"], says("PASS")),
  "Proposition 19.10, second implementation": ([C + "check30_band_certificates_sympy.py"], says("PASS")),
  "Theorem 2, closed form of q_c": ([C + "check29_critical_availability.py", "closed"], passed),
  "Theorem 2, algebra of q_c": ([C + "check29_critical_availability.py", "forms"], passed),
  "Theorem 2, all held-out comparisons": ([C + "check29_critical_availability.py", "grid"], passed),
  "Theorem 2, Bellman values near q_c": ([C + "check29_critical_availability.py", "bellman", "150", "11"], passed),
  "odd horizons, one-state observation": ([C + "check29_critical_availability.py", "onestate", "150", "11"], passed),
  **{f"Corollary 19.13, held-out triples, part {i + 1} of 4": ([C + "check31_last_two_trials.py", "exact", str(i), "4"], passed) for i in range(4)},
  "Corollary 19.13, random triples": ([C + "check31_last_two_trials.py", "random", "60", "11"], passed),
  "non-convex example": ([C + "check03_nonconvex.py"], text(C + "check03_nonconvex.txt")),
  "relaxed budgets": ([C + "check02_relaxed_budget_lp.py"], text(C + "check02_relaxed_budget_lp.txt")),
  "trials saved, rational arithmetic": ([C + "check35_trials_saved.py", "exact"], passed), "trials saved, random laws": ([C + "check35_trials_saved.py", "random", "60", "11"], passed),
  "Proposition 19.16, both errors and small horizons": ([C + "check36_limit_of_feedback.py", "test"], passed), "Proposition 19.16, two and three trials": ([C + "check36_limit_of_feedback.py", "all", "OUT.json", "3", "2"], says("ALL BOXES ACCEPTED")),
  **{f"Proposition 19.17, {n}": ([C + "check37_parallel_replacement.py", *a], passed) for n, a in (("rational arithmetic", ["exact", "150", "11"]), ("long horizons", ["long", "300", "11"]), ("held-out triples", ["grid"]))},
  **{f"Theorem S14, {n}": ([C + "check38_bounded_savings.py", a], passed) for n, a in (("exponent", "exponent"), ("coupling", "coupling"), ("comparison functions", "barrier"), ("long horizons", "long"), ("two recursions", "direct"), ("held-out triples", "grid"))},
  **{f"Proposition 8.3, {n}": ([C + "check41_every_horizon.py", a], passed) for n, a in (("rational arithmetic", "exact"), ("certificates against the recursion", "sample"), ("rounding errors", "rounding"))},
  **{f"Proposition 20.1, {n}": ([C + "check43_unknown_instrument.py", *a], passed) for n, a in (("exact counts", ["count"]), ("backward induction", ["design"]), ("random sets of laws", ["bound", "12", "11"]), ("random answers instead of silence", ["random"]))},
  **{f"Proposition 8.4, {n}": ([C + "check42_rare_confirmations.py", *a], passed) for n, a in (("steps of the proof", ["steps", "12", "11"]), ("limits on the rate", ["table"]), ("random flag errors", ["errors", "60", "11"]))},
  "Proposition 19.18, when to stop": ([C + "check39_when_to_stop.py", "one", "11"], passed), "Proposition 19.18, confirmations and a vote": ([C + "check39_when_to_stop.py", "mixed", "11"], passed), "stopping in recorded data, engine": (["release/kaggle/test_when_to_stop_recorded.py"], passed),
  **{f"Proposition 19.19, {n}": ([C + "check44_free_stopping.py", *a], passed) for n, a in (("one instrument and a lead", ["walk"]), ("worst law", ["law"]), ("random adaptive designs", ["lower", "11"]), ("dominated instruments", ["dominated"]), ("best adaptive designs", ["best"]), ("schedules fixed in advance", ["fixed"]))},
  "stopping at any time in recorded data, engine": (["release/kaggle/test_free_stopping_recorded.py"], passed), **{f"stopping with learned designs, {n}": (["protocol_stopping/test_stopping.py", *a], passed) for n, a in (("engine", ["units", "designs", "known"]), ("made-up files", ["complete"]), ("frozen analysis and its decisions", ["frozen"]), ("invariance", ["same"]))}, **{f"stopping rules learned from small pilots, {n}": (["protocol_stopping/test_small_pilots.py", a], passed) for n, a in (("engine", "job"), ("averages", "study"), ("made-up files", "complete"), ("frozen analysis and its decisions", "frozen"))},
  **{f"Proposition 8.5, {n}": ([C + "check45_unequal_costs.py", *a], good) for n, a, good in (("random menus", ["chain", "11"], passed), ("equal rates", ["growth"], says("additional votes [1, 3, 5, 10, 17]")), ("held-out triples", ["sample"], passed))}, "Proposition 19.19, unequal prices": ([C + "check45_unequal_costs.py", "stopping"], passed),
  "Theorem S14, every convex class": ([C + "check46_convex_classes.py", "40"], passed), "Theorem 4 and Proposition 8.8, two known hypotheses": ([C + "check47_two_hypotheses.py", "quick"], passed),
  "longer experiments, engine and made-up files": (["protocol_long/test_long_runs.py"], passed), "dearer confirmations, engine and made-up files": (["protocol_long/test_unequal_costs.py"], passed), "pairs whose votes mislead, engine": (["release/kaggle/describe_long.py", "test"], passed), "order of two answers, engine and made-up files": (["release/kaggle/order_of_answers.py", "test"], passed),
  **{f"comparisons of large chat models, {n}": (["protocol_arena/test_arena.py", a], passed) for n, a in (("choice of battles", "choice"), ("made-up votes", "complete"), ("frozen analysis and its decisions", "frozen"))},
  "three policies, engine, learned designs and decisions": (["protocol_three/test_three.py"], passed), **{f"Proposition 8.10, {n}": ([C + "check51_several_policies.py", a], passed) for n, a in (("random menus", "bounds"), ("the winner stays", "stays"), ("wrong answers", "wrong"))},
  **{f"Fig. {n}": ([f"research/figures/figure{n}.py", "OUT.png"], drawn) for n in (1, 2, 3, 4)}, "Fig. 2, the maps on a coarser grid": (["research/figures/maps.py", "relief", "0.05", "4,8,16", "40", "OUT.npz"], passed),
  "Theorem 2, evenly spaced laws": (["research/figures/maps.py", "uniform", "0.05", "4,8,16", "60"], passed), "Fig. 3, data": (["research/figures/growth.py", "OUT.json"], same("research/figures/growth.json")),
  "from pilot verdicts to a schedule": (["tools/test_plan_from_pilot.py"], passed), "three candidates, tool against a plain recursion": (["tools/test_three_candidates.py"], passed), "page in the browser (needs Node.js)": (["tools/test_which_design.py", "120", "11"], lambda o, d: passed(o, d) and "0 differences" in o),
  "chat verdicts, made-up data": (["protocol_chat/test_chat.py"], passed), "chat verdicts, from the printed table": ([C + "check40_chat_table.py", "research/figures/tables_first_studies.tex", "OUT.json"], same(C + "check40_chat_table.json")),
  **{f"live run, {n}": (["protocol_live/test_live.py", a], says("PASS")) for n, a in (("rules, part 1", "rules0"), ("rules, part 2", "rules1"), ("questions", "questions"), ("made-up models", "complete"))},
  "language-model engine": (["protocol_lm/test_population.py"], says("same as a plain loop")),
  "language models, last two slots": (["protocol_lm/test_last_two.py"], lambda o, d: True),
  "human ratings, made-up files": (["protocol_human/test_human_verdicts.py", "."], says("counts agree with direct enumeration")),
  "Corollary 19.14, random laws": ([C + "check32_silent_votes.py", "random", "400", "11"], says("'draws': 400")), "Corollary 19.14, two trials": ([C + "check32_silent_votes.py", "two"], printed(C + "check32_silent_votes.json", "two")),
  "Corollary 19.14, held-out triples": ([C + "check32_silent_votes.py", "table"], printed(C + "check32_silent_votes.json", "table", 4)),
  "Proposition 19.15, random menus": ([C + "check33_menus.py", "random", "400", "11"], passed), "Proposition 19.15, two trials": ([C + "check33_menus.py", "two", "4000", "11"], passed),
  "Proposition 19.15, typical gains": ([C + "check33_menus.py", "sizes", "3", "4"], printed(C + "check33_menus.json", "sizes")),
  "Table 1": ([C + "check34_table1.py"], passed), "recorded data of the language models": ([C + "check52_raw_data.py"], passed), "tool for several instruments": (["tools/test_feedback_menu.py", "200", "11"], passed), "Proposition 19.15(iv), the index rule": ([C + "check48_index_rule.py", "all", "quick"], passed), "Proposition 8.9, instruments without a lattice": ([C + "check49_generic_menus.py", "all", "quick"], passed), "Proposition 8.9, strongest outcomes": ([C + "check50_strongest_outcomes.py", "all", "quick"], passed),
  "votes with ties, engine": (["protocol_lm/test_silent.py"], passed), "three instruments, engine": (["protocol_lm/test_menus.py"], passed),
  "language models with ties, made-up files": (["protocol_lm/test_menu_lm.py", "."], passed),
  "human ratings with ties, made-up files": (["protocol_human/test_human_ties.py", "."], says("PASS")),
  "later translations, reading and counting": (["protocol_ratings/test_ratings.py", "units"], passed), "later translations, made-up files": (["protocol_ratings/test_ratings.py", "complete"], passed),
  "confirmatory test, engine": (["protocol_confirm/test_confirm.py", "units"], passed), "confirmatory test, made-up files": (["protocol_confirm/test_confirm.py", "complete", "."], passed),
  "pilot sizes, made-up files": (["protocol_pilot/test_pilot.py", "."], passed)}
SLOTS = """import os, shutil, subprocess, sys
shutil.copytree(os.path.join(sys.argv[1], 'protocol'), 'p')
for f in os.listdir('p'):
    if f.startswith(('heldout_summary', 'heldout_tasks', 'dev_calibration')): os.remove(os.path.join('p', f))
for core in ('equal_cost_core.py', 'equal_cost_core_B.py'):
    for stage in ('dev', 'heldout'): subprocess.run([sys.executable, '-B', core, stage], cwd='p', check=True)
"""
def slots(out, d): return all(near(J(os.path.join(d, "p", f)), J(os.path.join(ROOT, "protocol", f))) for f in ("heldout_summary.json", "heldout_summary_B.json", "dev_calibration.json", "dev_calibration_B.json"))
FULL = {"equal-slot tests": (["-c", SLOTS, ROOT], slots), "held-out evaluation": (["protocol/evaluate_statement.py", "protocol/heldout_threshold_grid.csv", "OUT.csv", "OUT.json"], same("research/results/heldout/heldout_summary.json")),
  "development horizons": (["research/scripts/development_horizons.py", "OUT.csv", "13"], lambda o, d: open(os.path.join(d, "OUT.csv")).read() == open(os.path.join(ROOT, "research/results/development_horizons_rows.csv")).read())}
def run(item):
    name, (cmd, good) = item; d = tempfile.mkdtemp(); t = time.time(); env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg", CHECK07_NS="3,4,5,6,7,8,9,10,11,12,13")
    args = cmd if cmd[0] == "-c" else [os.path.join(ROOT, a) if "/" in a or a == "protocol" else a for a in cmd]
    r = subprocess.run([sys.executable, *args], cwd=ROOT if "check04" in cmd[0] else d, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    try: ok = r.returncode == 0 and bool(good(r.stdout, d))
    except Exception as x: ok = False; r.stderr += repr(x)
    s = time.time() - t; print(f"{'PASS' if ok else 'FAIL'}  {name}  ({s:.0f} s)" + ("" if ok else "\n" + (r.stdout[-300:] + r.stderr[-500:])), flush=True); shutil.rmtree(d, ignore_errors=True)
    return dict(name=name, ok=ok, seconds=round(s, 1), command=" ".join(cmd) if cmd[0] != "-c" else "both equal-slot programs in a copy of protocol/", last_line=(r.stdout.strip().splitlines() or [""])[-1][:300])
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--full", action="store_true"); a.add_argument("--jobs", type=int, default=3); a.add_argument("names", nargs="*"); a = a.parse_args(); every = {**QUICK, **FULL}
    todo = [(n, every[n]) for n in a.names] or list((every if a.full else QUICK).items())
    with ThreadPoolExecutor(a.jobs) as pool: R = list(pool.map(run, todo))
    json.dump(dict(python=platform.python_version(), system=platform.platform(), jobs=R), open("reproduction_report.json", "w"), indent=1); n = sum(r["ok"] for r in R); print(f"{n} of {len(R)} jobs passed"); sys.exit(n != len(R))
