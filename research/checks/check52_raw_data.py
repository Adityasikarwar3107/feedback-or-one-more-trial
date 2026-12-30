"""The recorded marks and preferences in data/ against the saved results: every law on which the studies of language models rest is computed again with the frozen programs.
usage: python -B research/checks/check52_raw_data.py [OUT.json]        (folder data/; compares with results/ if that folder exists, and always with check52_raw_data.json)"""
import glob, gzip, hashlib, json, math, os, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); sys.path[:0] = [os.path.join(root, d) for d in ("protocol_lm", "protocol_confirm", "protocol_human", "protocol_live", "protocol_stopping", "release/kaggle", "release/kaggle/lm_verdicts")]
import numpy as np, lm_core as L, silent_lm as M
DATA, RESULTS = (os.path.join(root, d) for d in ("data", "results")); new, first = (os.path.join(DATA, d) for d in ("new_models", "first_models"))

def same(x, y, at=""):
    """equal up to rounding errors of 1e-9, whatever the nesting"""
    if isinstance(x, dict): assert set(x) == set(y), (at, set(x) ^ set(y)); return all(same(x[k], y[k], f"{at}/{k}") for k in x)
    if isinstance(x, (list, tuple)): assert len(x) == len(y), (at, len(x), len(y)); return all(same(a, b, f"{at}/{i}") for i, (a, b) in enumerate(zip(x, y)))
    assert x == y or isinstance(x, (int, float)) and isinstance(y, (int, float)) and math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9), (at, x, y); return True

def laws():
    """laws of the instruments for every judge and every pair of models whose accuracies differ by at least the margin"""
    out = {}; dev, held = os.path.join(first, "dev"), os.path.join(first, "heldout"); G, V = L.load(dev, "gsm8k"); out["first models, one order, development"] = L.pair_rows(G, V)
    for t in ("arc", "csqa"): G, V = L.load(held, t); out["first models, one order, " + t] = L.pair_rows(G, V); out["accuracy, " + t] = {k: float(v.mean()) for k, v in G.items()}
    out["first models, both orders, development"] = M.load(dev, dev, "gsm8k"); out["first models, both orders, held out"] = [r for t in ("arc", "csqa") for r in M.load(held, held, t)]
    out["new models, both orders"] = [r for t in ("svamp", "mmlu") for r in M.load(os.path.join(new, "heldout"), os.path.join(new, "heldout"), t)]; return out

def chat():
    """share of the battles on which a judge prefers the same answer in both orders, for every pair of chat models"""
    out = {}
    for f in sorted(glob.glob(os.path.join(DATA, "chat_models", "judge_*.json.gz"))):
        d = json.load(gzip.open(f, "rt")); z = np.array(d["logp_AB"]); s = np.sign(z[..., 0] - z[..., 1]); share = ((s[..., 0] == -s[..., 1]) & (s[..., 0] != 0)).mean(1)
        for (key, a, b), x in zip(d["pairs"], share): out["|".join((d["judge"].split("/")[-1], key, *sorted((a, b))))] = float(x)
    return out

def live(out):
    """the live run against the errors that the laws of the new models predict"""
    import live as R, tempfile
    with tempfile.TemporaryDirectory() as t:
        config = os.path.join(t, "config.json"); json.dump(dict(main=dict(judge=R.slug(R.JUDGE), m=R.ITEMS), dev_rows=out["first models, both orders, development"]), open(config, "w"))
        return R.compare([json.loads(x) for x in open(os.path.join(DATA, "live_run", "live.jsonl"))], [r for r in out["new models, both orders"] if r["task"] == "mmlu" and r["group"] == R.slug(R.JUDGE)], config)

if __name__ == "__main__":
    out = laws(); out["chat models, share of clear preferences"] = chat(); out["live run"] = live(out); J = lambda f: json.load(open(os.path.join(RESULTS, f)))
    if os.path.isdir(os.path.join(RESULTS, "new_models")):
        h, c = J("language_model_judges/lm_heldout.json")["tasks"], J("chatbot_arena/arena.json")["rows"]; pairs = {"|".join((r["group"], r["task"], *sorted((r["a"], r["b"])))): r["w"] + r["l"] for r in c}
        saved = {"first models, one order, development": J("language_model_judges/config.json")["dev_rows"], "first models, both orders, development": J("language_model_judges/config_ties.json")["dev_rows"], "first models, both orders, held out": J("language_model_judges/lm_ties_heldout.json")["rows"], "new models, both orders": J("new_models/confirm.json")["rows"], "live run": J("live_run/live.json"), "chat models, share of clear preferences": pairs}
        for t in ("arc", "csqa"): saved["first models, one order, " + t], saved["accuracy, " + t] = h[t]["rows"], h[t]["accuracy"]
        for k, v in saved.items(): x = out[k] if k[:4] != "chat" else {p: out[k][p] for p in v}; assert same(x, v, k); print("equal to the saved result:", k, len(v))
    short = {k: v if k == "live run" else dict(number=len(v), mean={z: float(np.mean([r[z] for r in v])) for z in v[0] if isinstance(v[0][z], float)} if isinstance(v, list) else float(np.mean(list(v.values())))) for k, v in out.items()}; saved = os.path.splitext(os.path.abspath(__file__))[0] + ".json"
    if len(sys.argv) > 1: json.dump(short, open(sys.argv[1], "w"), indent=1)
    if os.path.exists(saved): assert same(short, json.load(open(saved))), "differs from check52_raw_data.json"
    print("PASS" if os.path.exists(saved) else "no saved summary yet", {k: v["number"] for k, v in short.items() if "number" in v}, "live pairs", out["live run"]["pairs_run"])
