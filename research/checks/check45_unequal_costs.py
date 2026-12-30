"""Proposition 8.5 and the remark on costs after Proposition 19.19: instruments with different prices.
A plan is given by its price, by the law of its score under Q (+h, -h with probability x/2 each, otherwise 0) and by the probability 1 - w that the sign is revealed; its affinity is a = w / E cosh(score), as for every symmetric instrument.
chain SEED   random menus with prices: the lower bound of the proof for several r at budgets up to 800; the additional budget with which repeating plan 1 matches the best adaptive design stops growing
growth       a vote of price 1 and a confirmation of price c: additional budget of the best fixed split at budgets of 4 to 64 confirmations, also at two exact ties of the rates, where it keeps growing
stopping     free stopping with prices: least mean cost of all adaptive designs with a given error (value iteration), against the bound of (i), one instrument, and the rule of (iii)
sample [N]   every Nth case of the grid in check45_grid.json again (default 97; 1 recomputes all 20,700)
store IN     check45_grid.json from the output of `protocol_long/unequal_costs.py grid`
usage: python check45_unequal_costs.py chain SEED | growth | stopping | sample [N] | store IN | all      (`all` writes check45_unequal_costs.json, about a minute)"""
import csv, json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "protocol_long")]
import check44_free_stopping as K
GRID = os.path.join(HERE, "check45_grid.json")


def step(V, h, x):
    """mean of V after one score of h lattice units with probability x; V is kept constant beyond the lattice"""
    if h == 0: return V
    U = np.pad(V, h, mode="edge"); return (1 - x) * V + x / 2 * (U[2 * h:] + U[:-2 * h])


def menu(rng):
    """unit b, plans [(price, h, x, affinity)] with the largest rate first, and log(1 + delta); rates that are nearly equal are drawn again"""
    while True:
        b = rng.uniform(.05, .5); k = int(rng.integers(2, 5)); E = []
        for _ in range(k):
            h, x, w = int(rng.integers(0, 6)), rng.uniform(.05, 1), 1 - rng.uniform(0, .3) * (rng.random() < .5); a = w / (1 - x + x * math.cosh(h * b)); E.append((int(rng.integers(1, 7)), h, x, a))
        E.sort(key=lambda e: math.log(e[3]) / e[0]); rate = [-math.log(e[3]) / e[0] for e in E]
        if .002 < rate[0] < .85 and (gap := min((rate[0] - y) * e[0] for y, e in zip(rate[1:], E[1:]))) > .02: return b, E, rate[0], gap


def chain(seed, menus=10, budgets=(50, 100, 200, 400, 800)):
    rng = np.random.default_rng(seed); Z = 1500; margin = 1e9; extra = []; low = 1e9
    for _ in range(menus):
        b, E, rate, gap = menu(rng); s = b * np.arange(-Z, Z + 1); price, h1, x1, a1 = E[0]; H = b * max(e[1] for e in E); kappa = gap / 2; th = min(1, 2 * kappa / H ** 2) if H > 0 else 1; top = max(e[0] for e in E); k1 = kappa * price / top
        V = {0: np.exp(-abs(s))}; ad = {}                                                    # V[z] = exp(rate * z) * (twice the least risk with the budget z), as a function of the score
        for z in range(1, max(budgets) + 1):
            V[z] = np.min([math.exp(rate * z) * V[0]] + [math.exp(rate * e[0]) * e[3] * step(V[z - e[0]], e[1], e[2]) for e in E if e[0] <= z], axis=0)
            if z > 7: V.pop(z - 7, None)
            if z in budgets: ad[z] = float(V[z][Z])
        for r in (0., H, 2 * H, 4 * H):                                                       # the event B_r for the walk of plan 1, read backwards
            P = np.zeros(2 * Z + 1); P[Z] = 1; at = {z // price: z for z in budgets}
            for j in range(1, max(at) + 1):
                P = np.where(abs(s) <= r + k1 * j + 1e-12, step(P, h1, x1), 0)
                if j in at:
                    B = float(P[abs(s) <= r + 1e-12].sum()); bound = math.exp(-2 * r - kappa) * 2 ** (-1 / th) * B
                    if B > 0: margin = min(margin, ad[at[j]] / bound)
                    if r == 4 * H: low = min(low, B * (math.sqrt(j + 1) if h1 else 1))
        most = (max(budgets) + 4000) // price; W = np.exp(-abs(s)); need = {}                 # plan 1 alone: W is E exp(-|sum of n scores|)
        for n in range(most + 1):
            for z in budgets:
                if z not in need and rate * z - rate * price * n + math.log(W[Z]) <= math.log(ad[z]) + 1e-12: need[z] = max(0, n * price - z)
            if len(need) == len(budgets): break
            W = step(W, h1, x1)
        assert len(need) == len(budgets); extra.append(([need[z] for z in budgets], price, gap))
    assert margin >= 1 and low > 0; late = [x[-1] - x[-2] for x, price, gap in extra]; assert max(l / p for l, (_, p, _) in zip(late, extra)) <= 1
    return dict(menus=menus, smallest_ratio_to_the_bound=margin, smallest_probability_times_root=low, additional=[x for x, _, _ in extra])


def growth(sizes=(4, 8, 16, 32, 64)):
    """name, law (s, p, q, e), c -> additional budget of the fixed split in votes, exact up to 8 confirmations"""
    import unequal_costs as U
    tie = lambda p, c, e: (1 - (2 * math.sqrt(p * (1 - p))) ** c) / (1 - 2 * math.sqrt(e * (1 - e))); out = []
    for name, z, c in (("largest of the grid", (.8, 13 / 23, 2 / 46, 2 / 47), 3), ("", (1., .7, .4, .02), 5), ("", (.8, .7, .5, .05), 5), ("", (1., .65, .3, .01), 9), ("tie, perfect flags", (1., .65, tie(.65, 3, 0.), 0.), 3), ("tie", (1., .65, tie(.65, 3, .002), .002), 3)):
        x = U.own(z, c, sizes, 8); s, p, q, e = z; rates = [-math.log(1 - s + 2 * s * math.sqrt(p * (1 - p))), -math.log(1 - q + 2 * q * math.sqrt(e * (1 - e))) / c]; out.append(dict(name=name, law=z, c=c, rates=rates, additional=[x[g][1] for g in sizes], gain=[x[g][0] for g in sizes], error=[x[g][2] for g in sizes])); assert all(v is not None for v in out[-1]["additional"]); print("growth:", name or "-", [round(v, 4) for v in z], "c", c, "rates %.5f %.5f" % tuple(rates), "additional votes", out[-1]["additional"], flush=True)
    return dict(sizes=sizes, rows=out)


def free(s, p, q, e, price, c, I=70, L=30):
    """(error, mean cost) of the design with the least error + c * (mean cost) among all adaptive designs with free stopping; a vote costs 1, a confirmation costs `price`; states as in check 44"""
    r = 1 - p; G = np.arange(-I, I + 1)[:, None] * math.log(p / r) + np.arange(-L, L + 1)[None, :] * math.log((1 - e) / e); m = np.exp(-abs(G)); V = m / (1 + m); T = np.zeros_like(V); inner = V[1:-1, 1:-1].copy(); pi = 1 / (1 + np.exp(np.clip(-G, -700, 700))); u = (pi * p + (1 - pi) * r)[1:-1, 1:-1]; w = (pi * (1 - e) + (1 - pi) * e)[1:-1, 1:-1]
    for n in range(60000):
        a = c / s + u * V[2:, 1:-1] + (1 - u) * V[:-2, 1:-1]; b = c * price / q + w * V[1:-1, 2:] + (1 - w) * V[1:-1, :-2]; W = np.minimum(inner, np.minimum(a, b))
        t = np.where(inner <= W, 0., np.where(a <= b, 1 / s + u * T[2:, 1:-1] + (1 - u) * T[:-2, 1:-1], price / q + w * T[1:-1, 2:] + (1 - w) * T[1:-1, :-2])); g = abs(t - T[1:-1, 1:-1]).max(); h = abs(W - V[1:-1, 1:-1]).max(); V[1:-1, 1:-1], T[1:-1, 1:-1] = W, t
        if n > 2 and g < 1e-8 and h < 1e-9 * c: return V[I, L] - c * T[I, L], T[I, L]
    raise RuntimeError((s, p, q, e, price, c, g, h))


def least(z, price, x):
    """least mean cost at error x among all adaptive designs with free stopping, and with one instrument and a lead fixed in advance (by a draw if necessary)"""
    s, p, q, e = z; O = K.alone(s, 1 - p) + [(v, price * t) for v, t in K.alone(q, e)]; one = min([t for v, t in O if v <= x] + [(t * (x - w) + y * (v - x)) / (v - w) for v, t in O if v > x for w, y in O if w < x]); A = (.5, 0.); B = min((y for y in O if y[0] <= x), key=lambda y: y[1])
    for _ in range(60):
        c = (A[0] - B[0]) / (B[1] - A[1]); C = free(*z, price, c)
        if C[0] + c * C[1] >= A[0] + c * A[1] - 1e-7 * c: return (A[1] * (x - B[0]) + B[1] * (A[0] - x)) / (A[0] - B[0]), one
        if C[0] > x: A = C
        else: B = C
    raise RuntimeError((z, price, x))


def stop_one(arg):
    z, price, x = arg; s, p, q, e = z; T, S = least(z, price, x); J = [(s, 1 - p, 1.), (q, e, price)]; D = [a * K.d(y) / w for a, y, w in J]; a, y, w = J[int(D[1] > D[0])]; R = w * next(t for v, t in K.alone(a, y) if v <= x * (1 + 1e-12)); bound = K.d(x) / max(D); eta = a * (1 - 2 * y)
    assert bound <= T + 1e-6 and T <= S + 1e-6 and R - bound <= K.U * w / eta + 1e-9; return dict(law=z, price=price, error=x, bound=bound, adaptive=T, one=S, rule=R, limit=K.U * w / eta)


def stopping():
    L = [((1., .7, .3, .05), 3), ((.8, .7, .5, .05), 5), ((1., .65, .4, .02), 5), ((.8, .6, .3, .02), 9), ((1., .6, .5, .05), 9), ((.8, .75, .8, .1), 3)]
    with ProcessPoolExecutor(6) as ex: out = list(ex.map(stop_one, [(z, c, x) for z, c in L for x in (.1, .02)]))
    print("stopping: PASS", len(out), "combinations; best adaptive design saves at most %.3f of the cost of one instrument; rule above the bound by at most %.2f of the constant" % (max(1 - r["adaptive"] / r["one"] for r in out), max((r["rule"] - r["bound"]) / r["limit"] for r in out)), flush=True); return out


def store(path):
    """cases in which feedback helps, with the additional budget (in votes) at 4, 8 and 16 confirmations, and the summary"""
    G = json.load(open(path)); out = {k: dict(cases=len(v["rows"]), summary=v["summary"], helps=[[r["c"], *r["law"][1:], *(r["out"][g][1] for g in ("4", "8", "16"))] for r in v["rows"] if any(r["out"][g][1] != 0 for g in ("4", "8", "16"))]) for k, v in G.items()}; json.dump(out, open(GRID, "w")); print({k: (v["cases"], len(v["helps"])) for k, v in out.items()})


def triples(): return sorted({tuple(float(Fraction(r[k])) for k in "pqe") for r in csv.DictReader(open(os.path.join(HERE, "..", "..", "protocol", "heldout_threshold_grid.csv"), newline=""))})


def sample_one(arg): import unequal_costs as U; z, c = arg; return [v[1] for v in U.own(z, c).values()]


def sample(every=97):
    G = json.load(open(GRID)); n = 0
    with ProcessPoolExecutor(6) as ex:
        for s in (1., .8):
            g = G["s = %g" % s]; have = {(r[0], *(round(v, 12) for v in r[1:4])): r[4:] for r in g["helps"]}; J = [((s, p, q, e), c) for p, q, e in triples() if e < 1 - p for c in (3, 5, 9, 15, 25)]; assert len(J) == g["cases"]; J = J[::every]
            for (z, c), x in zip(J, ex.map(sample_one, J, chunksize=4)): assert x == have.get((c, *(round(v, 12) for v in z[1:])), [0, 0, 0]), (z, c, x); n += 1
    print("sample: PASS", n, "cases of the grid give the stored numbers", flush=True); return n


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    if a[0] == "chain": x = chain(int(a[1])); print("chain: PASS", json.dumps(x))
    elif a[0] in ("growth", "stopping"): globals()[a[0]]()
    elif a[0] == "sample": sample(*map(int, a[1:2]))
    elif a[0] == "store": store(a[1])
    else:
        with ProcessPoolExecutor(6) as ex: parts = list(ex.map(chain, range(11, 17)))
        out = dict(chain=dict(menus=sum(x["menus"] for x in parts), smallest_ratio_to_the_bound=min(x["smallest_ratio_to_the_bound"] for x in parts), additional=[v for x in parts for v in x["additional"]]), growth=growth(), stopping=stopping(), sample=sample()); print("chain: PASS", out["chain"]["menus"], "menus; smallest ratio to the bound %.3f; largest additional budget at 50, 100, ..., 800:" % out["chain"]["smallest_ratio_to_the_bound"], np.max(out["chain"]["additional"], 0).tolist())
        json.dump(out, open(a[1] if len(a) > 1 else os.path.join(HERE, "check45_unequal_costs.json"), "w"), indent=1); print("PASS")
