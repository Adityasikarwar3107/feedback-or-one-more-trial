"""Development stage, step 2: applies the selection rule of PROTOCOL.md to the GSM8K files and writes config.json.
For each judge and m, the best adaptive and the best fixed design for the development pairs are computed for 4, 8 and 16 slots.  The primary judge
and m are those with the largest development gain of feedback at 8 slots (ties: first judge in alphabetical order, then smallest m).
usage: python choose.py FOLDER/dev config.json"""
import json, os, sys
import lm_core as L, population as P
if __name__ == "__main__":
    folder = sys.argv[1]; assert os.path.basename(os.path.normpath(folder)) == "dev"
    G, V = L.load(folder, "gsm8k"); rows = L.pair_rows(G, V); table = []
    for j in sorted(V):
        for m in L.M_LIST:
            line = dict(judge=j, m=m)
            for n in (4, 8, 16):
                d = P.learn([r for r in rows if r["judge"] == j], m, n); f = 100 * d["fixed_errors"]
                line[str(n)] = dict(adaptive=100 * d["adaptive_error"], fixed=float(f.min()), k=d["k"], tests=float(f[n]), votes=float(f[0]), gain=float(f.min() - 100 * d["adaptive_error"]))
            table.append(line); print(j, "m", m, {n: {k: round(x, 3) for k, x in line[n].items()} for n in ("4", "8", "16")}, flush=True)
    best = max(range(len(table)), key=lambda i: (round(table[i]["8"]["gain"], 9), -i)); json.dump(dict(primary=dict(judge=table[best]["judge"], m=table[best]["m"]), primary_n=8, dev_rows=rows, dev_table=table), open(sys.argv[2], "w"), indent=1)
    print("primary", table[best])
