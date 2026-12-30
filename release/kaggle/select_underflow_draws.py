"""Rebuild the draws of the float64 GPU stress test (gpu_search.py, seed 0x1352964, two shards, Kaggle) by
replaying its random-number stream, keep those whose float64 screen left certificate cells unjudged, and check each
kept row against a CRC32 of the original CSV row "repr(p),repr(q),repr(e),T".

The replay reproduces gpu_search.main(): two self-checks (16 + 4 draws), 32 positive controls, then batches of 128 draws at
T = 400 and, every 8th batch, 8 draws at T = 1500 (no batch was skipped or lost in that run).  On the platform of the
original run the replay is bit-exact; elsewhere a few values of e and q can differ in the last digit (C pow()).

usage: python select_underflow_draws.py <selection.json> <out.csv>
selection.json: {"shards": [{"shard": s, "nbatches": n, "rows": N, "mask": base64 bitmask over the N screen rows,
                 "crc": base64 of little-endian uint32 CRC32 values, one per kept row}]}
(The per-row underflow counts of the earlier run are not embedded, to stay under Kaggle's 1 MB notebook limit; they
are joined back from the earlier CSV after the run.)
"""
import base64, binascii, csv, json, random, struct, sys
import gpu_search as G

SEED, B_MAIN, B_DEEP, DEEP_EVERY, N_CONTROLS = 0x1352964, 128, 8, 8, 32
SELF_CHECK_KINDS = ['random'] * 4 + ['boundary'] * 2 + ['c3band'] * 2 + ['control'] * 8 + ['boundary', 'c3band', 'random', 'control']


def replay(shard, nbatches):
    rng = random.Random(SEED * 1000003 + shard)
    for k in SELF_CHECK_KINDS:
        G.draw_kind(rng, k)
    for _ in range(N_CONTROLS):
        G.draw_kind(rng, 'control')
    for b in range(nbatches):
        T, B = (1500, B_DEEP) if b % DEEP_EVERY == DEEP_EVERY - 1 else (400, B_MAIN)
        for _ in range(B):
            kind = rng.choices(G.KINDS, G.WEIGHTS)[0]
            yield b, T, G.draw_kind(rng, kind)


def key(p, q, e, T):
    return binascii.crc32(('%r,%r,%r,%d' % (p, q, e, T)).encode()) & 0xffffffff


def main(sel_path, out_path):
    sel = json.load(open(sel_path))
    report = []
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['shard', 'batch', 'kind', 'T', 'p', 'q', 'e', 'h', 'underflow_cells', 'checked_cells', 'crc_match'])
        for sh in sel['shards']:
            mask = base64.b64decode(sh['mask'])
            cu = base64.b64decode(sh['crc'])
            crcs = [struct.unpack_from('<I', cu, 4 * k)[0] for k in range(len(cu) // 4)]
            n = kept = match = 0
            for b, T, (kind, p, q, e, h) in replay(sh['shard'], sh['nbatches']):
                if (mask[n >> 3] >> (n & 7)) & 1:
                    ok = key(p, q, e, T) == crcs[kept]
                    match += ok
                    w.writerow([sh['shard'], b, kind, T, repr(p), repr(q), repr(e), repr(h), '', T * T, int(ok)])
                    kept += 1
                n += 1
            report.append(dict(shard=sh['shard'], rows=n, rows_expected=sh['rows'], kept=kept, kept_expected=len(crcs),
                               crc_match=match))
            assert kept == len(crcs), (kept, len(crcs))
    print(json.dumps(report))
    return report


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
