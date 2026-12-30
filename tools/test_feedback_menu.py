"""Tests of feedback_menu.py against exact backward induction (research/checks/check33_menus.py) on random menus.  usage: python test_feedback_menu.py [DRAWS [SEED]]"""
import os, random, sys
from collections import Counter
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here, os.path.join(here, "..", "research", "checks")]
import check33_menus as C, check48_index_rule as I, feedback_menu as T
draws, seed = (int(x) for x in (sys.argv[1:] + ["300", "5"][len(sys.argv) - 1:])[:2]); rnd = random.Random(seed); c = Counter(); worst = 0.
for _ in range(draws):
    menu = C.draw(rnd, rnd.choice([2, 3, 3, 4])) if rnd.random() < .5 else I.draw(rnd, rnd.choice([2, 3, 3, 4])); n = rnd.randint(2, 5 if len(menu) < 4 else 4); a, f, l = C.solve(menu, n); v = T.answer(menu); d = T.designs(menu, n); c[v["answer"]] += 1
    worst = max(worst, abs(d["adaptive_error"] - float(a)), abs(d["fixed_error"] - float(f)), abs(d["last_trial_error"] - float(l))); kept = tuple(menu[i] for i in v["useful"]); assert C.solve(kept, n)[:2] == (a, f)
    if v["answer"] == "never": assert a == f
    elif v["answer"] == "helps": assert (l < f if menu[v["leader"]][0] < 1 else a < f or n % 2 or n < 4 and len(v["useful"]) == 2); c["helps, %d useful" % len(v["useful"])] += 1
    else: raise AssertionError(v)
print("menus", draws, dict(c), "largest difference of errors %.1e" % worst); assert worst < 1e-12; print("PASS")
