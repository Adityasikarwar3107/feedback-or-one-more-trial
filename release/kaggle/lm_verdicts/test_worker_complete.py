"""worker_complete.py with a made-up judge on the CPU: a run that is cut off and completed gives the same file as a run in one piece.   usage: python test_worker_complete.py FOLDER"""
import glob, gzip, hashlib, json, os, random, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); T = os.path.abspath(sys.argv[1])
STUB = '''import sys, types, json, hashlib, torch
d = types.ModuleType("datasets"); d.load_dataset = lambda *a, **k: [dict(question=f"question {i}?" * (1 + i % 3), answer=f"#### {i}") for i in range(60)]; sys.modules["datasets"] = d
class Batch(dict):
    def to(self, where): return self
class Tok:
    pad_token_id = 0
    def encode(self, c, add_special_tokens=False): return [ord(c)]
    def __call__(self, P, return_tensors=None, padding=False, add_special_tokens=False):
        L = [[ord(c) % 200 + 1 for c in p] for p in P]
        if return_tensors is None: return {"input_ids": L}
        n = max(map(len, L)); return Batch(input_ids=torch.tensor([[0] * (n - len(x)) + x for x in L]))
class Mod:
    config = types.SimpleNamespace(_commit_hash="abc")
    def __call__(self, input_ids, use_cache, logits_to_keep):
        z = torch.zeros(len(input_ids), 1, 128)
        for i, x in enumerate(input_ids): h = hashlib.sha256(bytes(int(v) for v in x if v)).digest(); z[i, 0, 65], z[i, 0, 66] = h[0] / 50, h[1] / 50
        return types.SimpleNamespace(logits=z)
import runpy, os
torch.cuda.mem_get_info = lambda: (1, 1)
import worker_confirm as C
C.W.load = C.load = lambda name: (Tok(), Mod()); C.W.chat = lambda tok, text: text
C.W.batches = C.first_batches = (lambda f: lambda n, tokens, extra, most: f(n, 6000, extra, 8))(C.first_batches)
'''
def run(*a, call):
    env = dict(os.environ, RUN_T0="0", PYTHONPATH=here); code = f"import sys; sys.argv = {['x', *a]!r}\nsys.path.insert(0, {here!r})\n" + STUB + call; r = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True); print(r.stdout[-700:], r.stderr[-1500:] if r.returncode else ""); return r.returncode
os.makedirs(T + "/one/dev", exist_ok=True); rng = random.Random(1); models = json.load(open(os.path.join(here, "models.json")))[-3:] if os.path.exists(os.path.join(here, "models.json")) else None
if models is None: raise SystemExit("models.json must stand next to the workers")
for m in models: json.dump(dict(rows=[dict(text="answer " * rng.randint(1, 60) + str(i)) for i in range(60)]), gzip.open(f"{T}/one/dev/gen_gsm8k_{m.split('/')[-1]}.json.gz", "wt"))
mini = "C.W.CONTESTANTS = C.W.CONTESTANTS[-3:]; C.W.TASKS = {'gsm8k': 'dev'}; C.W.JUDGED_ITEMS = 10; C.W.OUT = %r; C.W.T0 = __import__('time').time(); [C.judge(j, 'gsm8k') for j in C.W.JUDGES]" % (T + "/one"); assert run("0", "mini", "3000", call=mini) == 0
main = "import time; C.W.T0 = time.time(); runpy.run_path(%r, run_name='__main__')" % os.path.join(here, "worker_complete.py")
assert run("0", "mini", "3000", "cut", T + "/one", T + "/cut", call=main) == 0
for p in "01": assert run("0", "mini", "3000", "judge", T + "/cut", p, "2", T + "/part" + p, call=main) == 0
assert run("0", "mini", "3000", "merge", T + "/cut", T + "/part", T + "/done", call=main) == 0
read = lambda f: json.load(gzip.open(f, "rt")); F = sorted(glob.glob(T + "/one/dev/*")); assert len(F) == 7
for f in F:
    a, b, c = (read(f.replace("one", x)) if os.path.exists(f.replace("one", x)) else None for x in ("one", "done", "cut"))
    if "gen_" in f: assert a == b
    else: assert not c["complete"] and a["complete"] and b["complete"] and a["pairs"] == b["pairs"] and a["logp_AB"] == b["logp_AB"] and 0 < sum(x == [0, 0] for x in c["logp_AB"]) + b["added_later"]
print("PASS")
