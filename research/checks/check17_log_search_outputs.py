"""Check 17: verify the outputs of the log-domain re-screen (Kaggle notebook kaggle_gpu_underflow) row by row
against the float64 GPU run and the rerun list of check 15.

usage: python -I check17_log_search_outputs.py <log_dir>[,<log_dir2>...] <float_extracted_dir> <rerun_list.csv> <out.json>
  log_dir: an extracted gpu_log_outputs.zip (gpu_search_log_part*.csv, gpu_search_log_part*_summary.json, replay_report.json,
           rerun_underflow_draws.csv); several dirs if a later session continued the run (rows are then merged, and a
           row screened twice must give the same result).
Checks, for every screened row:
  - it is one of the 116,530 rerun draws (same shard, batch, T and p; q and e equal or within 4 ulp);
  - zero + judged cells = checked cells = T^2;
  - the exactly zero cells are the structural zeros of the float64 run (cells outside the support), so every cell that
    the float64 run left unjudged is now judged;
  - no flag, or every flag resolved by the exact follow-up.
It also checks each part's self-check, positive controls and replay, and reports coverage and what remains.
"""
import csv, glob, json, math, os, statistics, sys

log_dirs = sys.argv[1].split(',')
FLOAT_DIR, RERUN, OUT = sys.argv[2], sys.argv[3], sys.argv[4]
REL_TOL = 1e-10
fail = []


def ulps(a, b):
    a, b = float(a), float(b)
    return abs(a - b) / max(abs(a), abs(b)) / 2.0 ** -52 if a != b else 0.0


rerun = {}
for r in csv.DictReader(open(RERUN, newline='')):
    rerun[(r['shard'], r['batch'], r['T'], r['p'])] = r
flt = {}
for s in (0, 1):
    for r in csv.DictReader(open(os.path.join(FLOAT_DIR, 'gpu_search_shard%d.csv' % s), newline='')):
        if r['kind'] != 'control':
            flt[(r['shard'], r['batch'], r['T'], r['p'])] = r
out = dict(log_dirs=log_dirs, rerun_rows=len(rerun), parts=[], replay=[], failures=fail)

done = {}
for d in log_dirs:
    rep = json.load(open(os.path.join(d, 'replay_report.json')))
    out['replay'].append(dict(dir=d, kept=rep['kept'], crc_match=rep['crc_match'], ok=rep['ok']))
    # the replayed list itself, against the list of check 15
    same = diff_qe = missing = 0
    worst_ulp = 0.0
    for r in csv.DictReader(open(os.path.join(d, 'rerun_underflow_draws.csv'), newline='')):
        o = rerun.get((r['shard'], r['batch'], r['T'], r['p']))
        if o is None:
            missing += 1
            continue
        if (r['q'], r['e']) == (o['q'], o['e']):
            same += 1
        else:
            diff_qe += 1
            worst_ulp = max(worst_ulp, ulps(r['q'], o['q']), ulps(r['e'], o['e']))
    out['replay'][-1].update(rows_identical=same, rows_q_or_e_last_digits=diff_qe, rows_not_in_list=missing,
                             worst_ulp=worst_ulp)
    if missing or worst_ulp > 4:
        fail.append('%s: replayed list does not match the rerun list (missing %d, worst %.1f ulp)' % (d, missing, worst_ulp))
    for sp in sorted(glob.glob(os.path.join(d, 'gpu_search_log_part*_summary.json'))):
        s = json.load(open(sp))
        sc = s.get('self_check') or {}
        part = dict(dir=d, part=s['part'], nparts=s['nparts'], tset=s['tset'], skip=s.get('skip', 0), device=s['device'],
                    gpu=s.get('gpu'), torch=s.get('torch'), python=s.get('python'),
                    rows_selected=s['rows_selected'], rows_done=s['draws'], completed=s['completed'],
                    self_check_ok=sc.get('ok'), mp=[dict((k, m[k]) for k in ('e', 'T', 'device', 'cells', 'zero',
                                                    'float_underflow_cells', 'max_abs_diff', 'ok')) for m in sc.get('mp_agree', [])],
                    float_agree=sum(x['ok'] for x in sc.get('float_agree', [])), float_n=len(sc.get('float_agree', [])),
                    controls=s.get('controls'), flags=s['flags'], errors=s.get('errors', []),
                    seconds=s.get('seconds'), seconds_by_T=s.get('seconds_by_T'), gpu_peak_mem_gb=s.get('gpu_peak_mem_gb'))
        out['parts'].append(part)
        if not sc.get('ok'):
            fail.append('%s part %s: self-check not ok' % (d, s['part']))
        c = s.get('controls') or {}
        if not c or c.get('n') != c.get('flagged') or c.get('n') != c.get('exact_confirmed') or not c.get('n'):
            fail.append('%s part %s: positive controls %s' % (d, s['part'], c))
        other = [e for e in s.get('errors', []) if not e.startswith('time budget reached')
                 and not e.startswith('T=')]                 # OOM retries ("T=... B=...") are recovered by halving
        if other:
            fail.append('%s part %s: errors %s' % (d, s['part'], other))
        rows = [r for r in csv.DictReader(open(sp.replace('_summary.json', '.csv'), newline=''))]
        ctrl = [r for r in rows if r['orig_shard'] == '-1']
        if len(ctrl) != (c.get('n') or 0) or not all(r['flag'] == '1' and r['exact'].startswith('control confirmed') for r in ctrl):
            fail.append('%s part %s: control rows do not match the summary' % (d, s['part']))
        scr = [r for r in rows if r['orig_shard'] != '-1']
        if len(scr) != s['draws']:
            fail.append('%s part %s: %d screen rows but summary says %d' % (d, s['part'], len(scr), s['draws']))
        part['rows_done_by_T'] = {}
        for r in scr:
            key = (r['orig_shard'], r['orig_batch'], r['T'], r['p'])
            part['rows_done_by_T'][r['T']] = part['rows_done_by_T'].get(r['T'], 0) + 1
            if key in done:
                a = done[key]
                if (a['worst_rel'], a['zero_cells'], a['judged_cells'], a['flag']) != (r['worst_rel'], r['zero_cells'], r['judged_cells'], r['flag']):
                    fail.append('row screened twice with different results: %s' % (key,))
                continue
            done[key] = r

stats = dict(rows=0, by_T={}, flags=0, flag_rows=[], not_in_list=0, qe_mismatch=0, cells_ne_T2=0, zero_ne_structural=0,
             newly_judged=0, float_underflow_total=0, worst_rel=None, min_log_scale=[])
for key, r in done.items():
    T = int(r['T'])
    o, f = rerun.get(key), flt.get(key)
    if o is None or f is None:
        stats['not_in_list'] += 1
        fail.append('screened row not in the rerun list / float run: %s' % (key,))
        continue
    if (r['q'], r['e']) != (o['q'], o['e']) and max(ulps(r['q'], o['q']), ulps(r['e'], o['e'])) > 4:
        stats['qe_mismatch'] += 1
        fail.append('q/e differ by more than 4 ulp: %s' % (key,))
    zc, jc, cc = int(r['zero_cells']), int(r['judged_cells']), int(r['checked_cells'])
    if not (cc == T * T == zc + jc):
        stats['cells_ne_T2'] += 1
        fail.append('cells do not add up: %s' % (key,))
    if zc != int(f['structural_zero_cells']):
        stats['zero_ne_structural'] += 1
    stats['rows'] += 1
    b = stats['by_T'].setdefault(str(T), dict(rows=0, newly_judged=0, flags=0))
    b['rows'] += 1
    u = int(f['underflow_cells'])
    stats['newly_judged'] += u
    b['newly_judged'] += u
    w = float(r['worst_rel'])
    stats['worst_rel'] = w if stats['worst_rel'] is None else min(stats['worst_rel'], w)
    stats['min_log_scale'].append(float(r['min_log_scale']))
    if r['flag'] == '1':
        stats['flags'] += 1
        b['flags'] += 1
        stats['flag_rows'].append(dict(key=key, worst_rel=w, t=r['t'], j=r['j'], exact=r['exact']))
        if not r['exact'].startswith('cleared exactly'):
            fail.append('flag not cleared exactly: %s %s' % (key, r['exact']))
    elif w < -REL_TOL:
        fail.append('row below tolerance but not flagged: %s' % (key,))
if stats['zero_ne_structural']:
    fail.append('%d rows whose exact zeros differ from the structural zeros of the float run' % stats['zero_ne_structural'])
total_under = sum(int(r['underflow_cells']) for r in rerun.values())
by_T_total = {}
for r in rerun.values():
    by_T_total[r['T']] = by_T_total.get(r['T'], 0) + 1
ml = sorted(stats.pop('min_log_scale'))
stats['min_log_scale'] = dict(min=ml[0], median=statistics.median(ml), max=ml[-1]) if ml else None
stats['rerun_rows_by_T'] = by_T_total
stats['float_underflow_total'] = total_under
stats['share_of_unjudged_now_judged'] = stats['newly_judged'] / total_under if total_under else None
stats['rows_remaining'] = len(rerun) - stats['rows']
stats['remaining_by_T'] = {T: by_T_total[T] - stats['by_T'].get(T, {}).get('rows', 0) for T in by_T_total}
# rows done per (tset, nparts, part) ordering, for a continuation session: the next SKIP for each part
skips = {}
for p in out['parts']:
    kk = (tuple(p['tset']), p['nparts'], p['part'])
    skips[str(kk)] = skips.get(str(kk), 0) + p['rows_done']
stats['next_skip_by_part'] = skips
out['stats'] = stats
out['ok'] = not fail
json.dump(out, open(OUT, 'w'), indent=1)
print(json.dumps(dict(ok=out['ok'], failures=fail[:10], n_failures=len(fail), replay=out['replay'],
                      stats={k: v for k, v in stats.items() if k != 'flag_rows'}), indent=1))
