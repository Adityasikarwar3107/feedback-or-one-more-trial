"""Test of free_stopping_recorded.py on made-up laws: the search over all adaptive designs against a second program that works with dictionaries of states and with a limited number of trials, and the reading of the files.
usage: python test_free_stopping_recorded.py"""
import json, math, os, random, subprocess, sys, tempfile
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import free_stopping_recorded as R
from check44_free_stopping import free

def second(s, p, q, e, c, N):
    """least error + c * (mean number of trials) of the designs that stop after at most N trials (backward induction, silent trials counted one by one)"""
    u, w = math.log(p / (1 - p)), math.log((1 - e) / e); V = {}
    def post(i, k): return 1 / (1 + math.exp(-(i * u + k * w)))
    for t in range(N, -1, -1):
        new = {}
        for i in range(-t, t + 1):
            for k in range(-(t - abs(i)), t - abs(i) + 1):
                x = post(i, k); v = min(x, 1 - x)
                if t < N: a, b = x * p + (1 - x) * (1 - p), x * (1 - e) + (1 - x) * e; v = min(v, c + (1 - s) * V[i, k] + s * (a * V[i + 1, k] + (1 - a) * V[i - 1, k]), c + (1 - q) * V[i, k] + q * (b * V[i, k + 1] + (1 - b) * V[i, k - 1]))
                new[i, k] = v
        V = new
    return V[0, 0]

if __name__ == "__main__":
    rng = random.Random(11); X = []
    while len(X) < 12:
        x = (rng.choice((1., rng.uniform(.5, 1))), rng.uniform(.55, .9), rng.uniform(.05, .6), rng.uniform(.01, .3))
        if R.case(x): X.append(x)
    for x in X[:5]:
        c = rng.uniform(.012, .03); E, T = free(*x, c); v = [second(*x, c, N) for N in (20, 36)]; assert -1e-9 <= v[1] - (E + c * T) < 1e-4 and v[1] <= v[0] + 1e-12, (x, c, E + c * T, v)
    print("PASS five laws, two programs")
    with tempfile.TemporaryDirectory() as f:
        own = [dict(law=list(x), verdict="helps") for x in X] + [dict(law=[.9, .45, .3, .1], verdict="outside"), dict(law=[1.0000000000000002, .8, .2, .05], verdict="helps"), dict(law=[1., 1., .5, 0.], verdict="x")]
        json.dump(dict(both=dict(own=own)), open(os.path.join(f, "confirm.json"), "w")); json.dump(dict(all=dict(own=own[:5])), open(os.path.join(f, "ratings_final.json"), "w")); o = os.path.join(f, "out.json")
        r = subprocess.run([sys.executable, "-B", os.path.join(here, "free_stopping_recorded.py"), f, o], capture_output=True, text=True); assert r.returncode == 0 and "PASS" in r.stdout, r.stdout + r.stderr; out = json.load(open(o)); a, b = out["new models and benchmarks, votes with ties"], out["later translations, votes with ties"]
        assert a["laws"] == 14 and b["laws"] == 5 == b["cases"] and a["cases"] in (12, 13) and out["together"]["cases"] == a["cases"] + 5
    print("PASS files"); print("PASS")
