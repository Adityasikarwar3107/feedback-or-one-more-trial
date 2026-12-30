"""Check 27: Corollary 19.12.  Exact: h<=3/2 (mu^2<=lam^3) and C2 => C1, C3 and D_2>=0 ; h>=3/2 and C1 => C2.  usage: SEED SECONDS OUT"""
import json, random, sys, time
from check22_all_horizon_certificate import first, step, neither, c123
from check24_half_vote_theorem import draw
rnd = random.Random(int(sys.argv[1])); t0 = time.time(); k = dict(low_h_with_C2=0, high_h_with_C1=0, failures=0)
while time.time() - t0 < float(sys.argv[2]):
    z = draw(rnd)
    if z is None or z[1] <= 0 or not neither(*z): continue
    p, q, e = z; lam, mu = p / (1 - p), (1 - e) / e; c1, c2, c3 = c123(p, q, e)
    if mu * mu <= lam ** 3 and c2: k["low_h_with_C2"] += 1; k["failures"] += not (c1 and c3 and min(step(first(p, q, e), p, q, e).Y) >= 0)
    if mu * mu >= lam ** 3 and c1: k["high_h_with_C1"] += 1; k["failures"] += not c2
json.dump(k, open(sys.argv[3], "w"), indent=1); print(k)
