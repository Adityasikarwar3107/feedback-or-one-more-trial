"""Finds the certificates of check28 one at a time:  python -B search_band_certificates.py NAME [seconds]
Writes parts/NAME.json;  `python -B search_band_certificates.py merge` joins the parts into band_certificates.json."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'checks'))
import check28_band_theorem as T
from lpcert import certify
PARTS = os.path.join(HERE, 'parts'); os.makedirs(PARTS, exist_ok=True)
D, K = T.definitions()
SETS = {  # products of hypotheses offered to the linear programme, tried in this order
 'A': ['C1', 'C1,M'],
 'B': ['C1', 'C1,h2', 'C1,C3', 'C1,C3,h2'],
 'B+': ['C1,B1', 'h2,C1,B1', 'C1,C3,B1,h2,M,C1*M,C3*M', 'h2,C1,B1,M,h2*M,C1*M,B1*M', 'C1,C3,B1,h2,M,C1*M,C3*M,h2*M,B1*M'],
 'B-': ['C1,C3,B0,h2', 'C1,C3,B0,h2,M', 'C1,C3,B0,h2,M,C1*M,C3*M', 'C1,C3,B0,h2,M,C1*M,C3*M,C1*C3', 'C1,C3,B0,h2,M,C1*M,C3*M,h2*M,B0*M', 'C1,C3,B0,h2,M,C1*M,C3*M,C1*C3,h2*M,B0*M'],
 'C': ['C1,C3,C2', 'C1,C3,C2,M', 'C1,C3,C2,C1*C1,C3*C3,C1*C3,C2*C2', 'C1,C3,C2,M,C1*M,C3*M,C2*M']}
EXTRA = {'I2.B-': [(1, 1, 1)], 'J6': [(1, 1, 1)], 'J7': [(3, 2, 2)]}      # degrees beyond those of E
def region(name): return 'C' if name[0] == 'J' else name.split('.')[1]
def run(name, tl):
    chart, e, hyp, mult = D[name]
    try: E = T.target(e, chart, 'Z-1'); split = 'Z-1'
    except AssertionError: E = T.target(e, chart, ''); split = ''
    E = T._mul(E, T.MULT[mult])
    if min(E.values()) >= 0: return {'split': split, 'terms': []}
    for ex in EXTRA.get(name, [(0, 0, 0)]):
        for cs in SETS[region(name)]:
            gs = [t.split('*') for t in cs.split(',')]
            if any(x not in hyp for t in gs for x in t): continue
            cons = []
            for t in gs:
                G = {(0, 0, 0): 1}
                for x in t: G = T._mul(G, T.hypothesis(x, chart, K))
                cons.append(G)
            print(name, cs, ex, flush=True); r = certify(E, cons, extra=ex, name=name, tl=tl)
            if r: return {'split': split, 'terms': [{'g': t, 's': {'%d %d %d' % m: str(q) for m, q in sorted(s.items())}} for t, s in zip(gs, r[0]) if s]}
if __name__ == '__main__':
    if sys.argv[1] == 'names': print(' '.join(D)); sys.exit()
    if sys.argv[1] == 'merge':
        C = {n: json.load(open(os.path.join(PARTS, n+'.json'))) for n in D if os.path.exists(os.path.join(PARTS, n+'.json'))}
        print('found %d of %d; missing: %s' % (len(C), len(D), [n for n in D if n not in C]))
        json.dump(C, open(os.path.join(HERE, 'band_certificates.json'), 'w'), indent=0, separators=(',', ':')); sys.exit()
    name = sys.argv[1]
    if len(sys.argv) > 3: SETS[region(name)] = [sys.argv[3]]           # try one given set, with extra degrees
    if len(sys.argv) > 4: EXTRA[name] = [tuple(map(int, sys.argv[4].split(',')))]
    r = run(name, float(sys.argv[2]) if len(sys.argv) > 2 else 50)
    print('->', name, 'FOUND %s' % ['*'.join(t['g']) for t in r['terms']] if r else 'none')
    if r: json.dump(r, open(os.path.join(PARTS, name+'.json'), 'w'))
