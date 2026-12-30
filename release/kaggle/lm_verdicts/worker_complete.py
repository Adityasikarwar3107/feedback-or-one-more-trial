"""Completes judge files that the time budget of worker_confirm.py cut off (complete: false).  The missing prompts are judged in the same batches, by the same revision of the same judge and with the same code (the function judge of worker_confirm.py).
Recorded values are kept.  The last two recorded batches are judged again as a check.  No accuracy and no preference is printed.
usage: python worker_complete.py GPU MODE BUDGET judge SOURCE PART PARTS TARGET    every PARTS-th missing batch, beginning with number PART; writes to TARGET
       python worker_complete.py GPU MODE BUDGET cut SOURCE TARGET                 (self-test) judges the first half of the batches only, as if the budget had ended there
       python worker_complete.py GPU MODE BUDGET merge SOURCE TARGET OUT           recorded and new values together; other files are copied unchanged
MODE = full, or mini for the development task with three models as in worker_confirm.py"""
import glob, gzip, json, os, shutil, sys
import numpy as np
import worker_confirm as C                                      # first: it selects the GPU and reads MODE and BUDGET
W = C.W; WHAT, SOURCE = sys.argv[4], sys.argv[5]; whole = C.first_batches; KINDS = ("judge", "swap")
if C.MODE == "mini": W.CONTESTANTS = W.CONTESTANTS[-3:]; W.TASKS = {"gsm8k": "dev"}; W.JUDGED_ITEMS = 10
JOBS = [(j, t) for t in W.TASKS for j in W.JUDGES]
read = lambda f: json.load(gzip.open(f, "rt"))
def files(folder, name, task): return [f"{folder}/{W.TASKS[task]}/{k}_{task}_{W.slug(name)}.json.gz" for k in KINDS]
def values(D): return np.array([x for d in D for x in d["logp_AB"]], float)
def missing(D): return (values(D) == 0).all(1)                   # two probabilities of one are impossible: these prompts have not been judged

def recorded(name, task):
    """the two recorded files of a judge if some prompts are missing, otherwise None"""
    F = files(SOURCE, name, task)
    if not all(map(os.path.exists, F)): raise SystemExit(f"{W.slug(name)} {task}: no recorded file; run worker_confirm.py for it")
    D = [read(f) for f in F]; assert D[0]["complete"] == D[1]["complete"] == (not missing(D).any()); return None if D[0]["complete"] else D

def judge(part, parts, target):
    for name, task in JOBS:
        D = recorded(name, task)
        if D is None: continue
        empty = missing(D)
        def pick(n, tokens, extra, most):
            B = list(whole(n, tokens, extra, most)); assert len(n) == len(empty); share = [empty[b].mean() for b in B]; assert set(share) <= {0., 1.} and share == sorted(share), "the recorded prompts are not the first batches"; new = [b for b, s in zip(B, share) if s]; old = [b for b, s in zip(B, share) if not s]
            W.log("completing", W.slug(name), task, "batches", len(B), "missing", len(new), "prompts missing", int(empty.sum())); return old[-2:] + new[part::parts]
        C.first_batches = pick; start(target); C.judge(name, task)
def start(target):
    W.OUT = target
    for s in set(W.TASKS.values()):
        os.makedirs(f"{target}/{s}", exist_ok=True)
        for f in glob.glob(f"{SOURCE}/{s}/gen_*"): shutil.copy(f, f"{target}/{s}/")

def cut(target):
    C.first_batches = lambda *a: (B := list(whole(*a)))[:(len(B) + 1) // 2]; start(target); [C.judge(j, t) for j, t in JOBS]

def merge(target, out):
    """target is the common beginning of the folders written by judge"""
    done = set()
    for name, task in JOBS:
        D = recorded(name, task); F = files(out, name, task); os.makedirs(os.path.dirname(F[0]), exist_ok=True); done |= {os.path.basename(f) for f in F}
        if D is None: [shutil.copy(a, b) for a, b in zip(files(SOURCE, name, task), F)]; print(W.slug(name), task, "was complete, copied"); continue
        empty, V, gap, again = missing(D), values(D), 0., 0
        for folder in sorted(glob.glob(target + "*")):
            E = [read(f) for f in files(folder, name, task)]; assert all(a["pairs"] == b["pairs"] and a["revision"] == b["revision"] and a["judge"] == b["judge"] for a, b in zip(D, E)), "other prompts or another revision"; X = values(E); new = ~missing(E)
            both = new & (values(D) != 0).any(1); gap = max(gap, float(np.abs(np.exp(X[both]) - np.exp(V[both])).max())); again += int(both.sum()); assert not (new & empty & (V != 0).any(1)).any(); V[new & empty] = X[new & empty]
        left = int((V == 0).all(1).sum()); print(W.slug(name), task, "prompts added", int(empty.sum()), "still missing", left, "| judged again", again, "largest difference of a probability %.4f" % gap); assert left == 0 and gap < .05, "not completed"
        k = len(D[0]["logp_AB"])
        for f, d, x in zip(F, D, (V[:k], V[k:])): json.dump(dict(d, complete=True, logp_AB=x.tolist(), added_later=int(empty.sum())), gzip.open(f, "wt"))
    for f in glob.glob(f"{SOURCE}/*/*.json.gz"):
        g = f"{out}/{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)}"; os.makedirs(os.path.dirname(g), exist_ok=True)
        if os.path.basename(f) not in done: shutil.copy(f, g)

if __name__ == "__main__": {"judge": lambda p, k, t: judge(int(p), int(k), t), "cut": cut, "merge": merge}[WHAT](*sys.argv[6:])
