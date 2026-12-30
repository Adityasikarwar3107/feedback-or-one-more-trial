"""Test of three_candidates.py against a second program that knows nothing of its engine: plain recursion over the outcomes, with one weight for each of the six orders.   usage: python test_three_candidates.py [SEED]"""
import contextlib, io, itertools, os, random, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import three_candidates as C
R = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 11); ORDERS = list(itertools.permutations("ABC"))                         # from the best to the worst
def chances(o, act, r):
    """probabilities of a win of the first, of the second and of no report; act = (instrument, first, second)"""
    k, x, y = act; right, wrong = ((1 - r["ties"]) * r["p"], (1 - r["ties"]) * (1 - r["p"])) if k == "v" else (r["q"] * (1 - r["e"]), r["q"] * r["e"]); a, b = (right, wrong) if o.index(x) < o.index(y) else (wrong, right); return a, b, 1 - right - wrong
def next_weights(w, act, r): c = [chances(o, act, r) for o in ORDERS]; return [[x * z[j] for x, z in zip(w, c)] for j in range(3)]
def named(w): return max(sum(x for x, o in zip(w, ORDERS) if o[0] == d) for d in "ABC")                                             # probability of naming the best candidate
def go(w, t, acts, r): return named(w) if t == 0 else max(sum(go(v, t - 1, acts, r) for v in next_weights(w, a, r)) for a in acts)
def send(w, plan, r): return named(w) if not plan else sum(send(v, plan[1:], r) for v in next_weights(w, plan[0], r))
def text(a, j): return a[0] + a[1] + (">" if j == 0 else "=") + a[2] if j != 1 else a[0] + a[2] + ">" + a[1]
near = lambda x, y: abs(x - y) < 1e-12
n_checked = 0
for case in range(24):
    both = case % 3 > 0; r = dict(p=R.uniform(.52, .95), q=R.uniform(.1, .9), e=R.choice([0., R.uniform(0, .4)]), ties=R.choice([0., R.uniform(0, .5)])); n = R.choice([2, 3] if both else [2, 3, 4])
    acts = [(k, x, y) for k in ("v", "c")[:1 + both] for x, y in ("AB", "AC", "BC")]; P = C.Plan(C.law(r["p"], *(r["q"], r["e"]) if both else (None, None), r["ties"]), n); start = [1 / 6] * 6
    assert near(1 - P.error, go(start, n, acts, r)); e, z, k = P.at_once(4); best = max(send(start, m, r) for m in itertools.combinations_with_replacement(acts, n)); assert near(1 - e, best) and sum(map(sum, z)) == n
    if k: assert 1 - max(send(start, m, r) for m in itertools.combinations_with_replacement(acts, n + k - 1)) > P.error + 1e-13 if n + k - 1 <= 4 else True
    if k and n + k <= 4: assert 1 - max(send(start, m, r) for m in itertools.combinations_with_replacement(acts, n + k)) < P.error + 1e-10
    l, d = P.one_look(); half = n // 2; two = 0.                                                                                      # one decision after half of the trials
    for first in itertools.combinations_with_replacement(acts, half):
        def rest(w, left): return max(send(w, m, r) for m in itertools.combinations_with_replacement(acts, n - half)) if not left else sum(rest(v, left[1:]) for v in next_weights(w, left[0], r))
        two = max(two, rest(start, first))
    assert near(1 - l, two)
    for _ in range(4):                                                                                                               # a random history and the advice after it
        t = R.randrange(n + 1); w, seen = start, []
        for _ in range(t):
            a = R.choice(acts); o = [v for v in next_weights(w, a, r)]; j = R.choice([i for i in range(3) if sum(o[i]) > 0]); w = o[j]; seen.append(text(a, j))
        R.shuffle(seen); s = sum(w); b, act, one, m, together = P.after(C.read(seen, P.kinds))
        assert all(near(b[i], sum(x for x, o in zip(w, ORDERS) if o[0] == d) / s) for i, d in enumerate("ABC"))
        assert near((1 - one) * s, go(w, n - t, acts, r)) and near((1 - together) * s, max(send(w, m, r) for m in itertools.combinations_with_replacement(acts, n - t)))
        if t < n: assert near(sum(go(v, n - t - 1, acts, r) for v in next_weights(w, acts[act], r)), go(w, n - t, acts, r)) and near(send(w, tuple(acts[i] for i in m), r), (1 - together) * s)
        n_checked += 1
def printed(*a):
    f = io.StringIO()
    with contextlib.redirect_stdout(f): C.main(list(a))
    return f.getvalue()
assert "Best next trial" in printed("0.7", "0.3", "0.05", "-n", "3", "--seen", "vA>B", "cB=C") and "Name A" in printed("0.8", "-n", "2", "--seen", "vA>B", "vA>C") and "one look" in printed("0.7", "0.3", "0.05", "-n", "4", "--ties", "0.1")
for bad in (["0.4"], ["0.7", "0.3"], ["0.7", "0.3", "0.6"], ["0.7", "-n", "17"], ["0.7", "0.3", "0.1", "-n", "9"], ["0.7", "-n", "2", "--seen", "cA>B"], ["0.7", "-n", "2", "--seen", "vA>A"], ["0.7", "-n", "2", "--seen", "A>B"], ["0.7", "-n", "2", "--seen", "vA>B", "vA>B", "vA>B"]):
    try: printed(*bad)
    except SystemExit: continue
    raise AssertionError(bad)
print("PASS, 24 settings and", n_checked, "histories")
