"""Builds the notebook of the second judge run (two T4 GPUs, internet on).  Input: the output of v9_lm_verdicts.   usage: python -B build_lm_swap.py"""
import json, os
here = os.path.dirname(os.path.abspath(__file__)); src = {f: open(os.path.join(here, 'lm_verdicts', f), encoding='utf-8').read() for f in ('worker.py', 'worker_swap.py')}
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.splitlines(True))
run = """import subprocess, os, time, sys, shutil, hashlib, glob
D = [os.path.dirname(os.path.normpath(d)) for d in glob.glob('/kaggle/input/**/heldout/', recursive=True)]; print(D); assert len(D) == 1
os.environ['RUN_T0'] = str(time.time()); os.environ['FIRST_RUN'] = D[0]; SMOKE = '0'; BUDGET = '34000'
subprocess.run(['nvidia-smi', '-L']); import transformers, datasets, torch
print('transformers', transformers.__version__, 'datasets', datasets.__version__, 'torch', torch.__version__, 'gpus', torch.cuda.device_count())
P = []
for g in range(torch.cuda.device_count()): P.append(subprocess.Popen([sys.executable, '-u', '/kaggle/working/worker_swap.py', str(g), SMOKE, BUDGET])); time.sleep(20)
print('exit codes', [p.wait() for p in P]); shutil.rmtree('/kaggle/working/lock', ignore_errors=True)
for f in sorted(glob.glob('/kaggle/working/out/*/*')): print(hashlib.sha256(open(f, 'rb').read()).hexdigest(), os.path.getsize(f), f[len('/kaggle/working/out/'):])"""
nb = dict(cells=[dict(cell_type='markdown', metadata={}, source=['Private run. The judges of v9_lm_verdicts see the same pairs and items with the two answers in the opposite order. Preferences are written to file and not printed.']),
                 code("for f, s in %s.items(): open('/kaggle/working/' + f, 'w', encoding='utf-8', newline='\\n').write(s)" % json.dumps(src)), code(run)],
          metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=4)
out = os.path.join(here, 'lm_verdicts', 'v9_lm_swap.ipynb'); json.dump(nb, open(out, 'w')); print(out, os.path.getsize(out))
