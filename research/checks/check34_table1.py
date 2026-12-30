"""Check 34: the numbers of Table 1 of the Article (p = 0.7, e = 0.05, eight slots) and the statements on q_c next to it, in exact arithmetic with tools/feedback_rule.py.   usage: python check34_table1.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import feedback_rule as T
ok = True
for row, q, s, fixed, best in ((1, "0.5", "1", 1.29, 1.29), (2, "0.3", "1", 4.90, 4.90), (3, "0.2", "0.8", 10.02, 9.49), (4, "0.15", "0.8", 13.66, 12.11)):
    v, d = T.verdict("0.7", q, "0.05", s), T.designs("0.7", q, "0.05", 8, s=s); f, a, w = (100 * float(d[k]) for k in ("fixed_error", "adaptive_error", "waiting_error"))
    first = 1 if v["regime"] == "confirmations dominate" else 2 if s == "1" and v["answer"] == "never" else 3 if v.get("waiting") else 4
    good = first == row and round(f, 2) == fixed and round(a, 2) == best and (row != 1 or d["votes"] == 0) and (row != 2 or d["votes"] == 1) and (row != 3 or d["waiting_error"] == d["adaptive_error"]) and (row > 2 or d["gain"] == 0); ok &= good
    print("row", first, "q", q, "s", s, "| best fixed %.4f, best adaptive %.4f, waiting rule %.4f" % (f, a, w), "| %d votes, %d confirmations" % (d["votes"], d["confirmations"]), "ok" if good else "DIFFERS")
print("q_c(0.7, 0.05) = %.4f" % T.critical(T.F("0.7"), T.F("0.05"))); print("PASS" if ok else "FAIL")
