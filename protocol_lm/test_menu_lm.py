"""menu_lm.py on the made-up files of test_silent_lm.py: laws of both judges against silent_lm.py, then development, freeze and held-out stage.
usage: python test_menu_lm.py EMPTY_FOLDER"""
import hashlib, json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); top = sys.argv[1]; subprocess.run([sys.executable, "-B", os.path.join(here, "test_silent_lm.py"), top], check=True, stdout=subprocess.DEVNULL); code = os.path.join(top, "code"); sys.path.insert(0, here)
import menu_lm as Y, menus as M, silent as S, silent_lm as X
go = lambda *a: subprocess.run([sys.executable, "-B", os.path.join(code, "menu_lm.py"), *a], capture_output=True, text=True); a, b = f"{top}/first/", f"{top}/second/"
R = Y.rows(a + "dev", b + "dev", "gsm8k"); one = {(r["group"], r["a"], r["b"]): r for r in X.load(a + "dev", b + "dev", "gsm8k")}; assert 2 * len(R) == len(one)
for r in R:
    z = Y.law(r, 5); assert len(z) == 3
    for (j, (w, l)), (s, x) in zip(r["judges"].items(), z): t = one[j, r["a"], r["b"]]; assert (w, l) == (t["w"], t["l"]) and s == S.majority(w, l, 5)[0] and abs(1 - x - min(S.majority(w, l, 5)[1], 1 - 1e-9)) < 1e-15
r = go("dev", a + "dev", b + "dev", f"{code}/config_menu.json"); assert r.returncode == 0, r.stderr; print(r.stdout[-900:]); r = go("heldout", a + "heldout", b + "heldout", f"{top}/menu.json"); assert r.returncode and "does not cover" in r.stderr and not os.path.exists(f"{top}/menu.json")
f = [f for f in os.listdir(code) if f.endswith(".py")] + ["config_ties.json", "config_menu.json"]; json.dump(dict(sha256={x: hashlib.sha256(open(os.path.join(code, x), "rb").read()).hexdigest() for x in f}), open(f"{code}/FREEZE_TIES.json", "w"))
r = go("heldout", a + "heldout", b + "heldout", f"{top}/menu.json"); assert r.returncode == 0, r.stderr; print(r.stdout[-1500:]); O = json.load(open(f"{top}/menu.json"))
for z in O["own"]:
    e = z["errors"]["8"]; assert e["adaptive"] <= e["last"] + 1e-10 and e["last"] <= e["fixed"] + 1e-10 and e["adaptive"] <= e["best_pair"] + 1e-10
    if z["verdict"] == "one instrument dominates": assert e["fixed"] - e["adaptive"] < 1e-9
    if z["verdict"] == "feedback helps": assert e["last"] < e["fixed"]
r = go("heldout", a + "heldout", b + "heldout", f"{top}/menu.json"); assert r.returncode and "already been run" in r.stderr; print("PASS")
