"""Judges for protocol_arena/PROTOCOL.md: a judge of worker.py compares the two answers of recorded battles in both orders.  Prompt, loading and batching are those of worker.py; no text is cut.
Usage: python worker_arena.py GPU JUDGE BUDGET_SECONDS TEXTS.json.gz OUT_FOLDER      (one process for every judge, each on its own GPU; environment variable RUN_T0: start of the run)
Blocks are judged one after the other.  A block is written when it is complete, and blocks that exist are left alone, so that a judge can be started again; the run ends when the time is over.  The file with the texts holds no human vote, and no preference is printed."""
import gc, gzip, json, os, sys, time
GPU, JUDGE, BUDGET, TEXTS, OUT = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5]; sys.argv = [sys.argv[0], GPU, "0", sys.argv[3]]
import worker as W                                              # first: it selects the GPU
import numpy as np, torch

def run(fn, idx):
    """as in worker.py, but the memory of the failed attempt is released before the batch is halved"""
    try: return fn(idx)
    except torch.cuda.OutOfMemoryError: pass
    gc.collect(); torch.cuda.empty_cache()
    if len(idx) == 1: raise RuntimeError("out of memory with a single prompt")
    h = len(idx) // 2; return run(fn, idx[:h]) + run(fn, idx[h:])

@torch.inference_mode()
def judge(tok, mod, pairs, late=lambda: False):
    """log-probabilities of A and B, pairs x battles x 2 orders x 2, and the mean length of a prompt; None if the time is over before the last batch"""
    ids = [tok.encode(c, add_special_tokens=False)[0] for c in "AB"]; P = [W.chat(tok, W.JP.format(q=q, a=y if first ^ k else x, b=x if first ^ k else y)) for p in pairs for _, q, x, y, first in p["items"] for k in (0, 1)]                     # first = 1: the answer of b is shown first in order 0
    n = [len(z) for z in tok(P, add_special_tokens=False)["input_ids"]]; M = np.full((len(P), 2), np.nan)
    def fn(idx): b = tok([P[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); return mod(**b, use_cache=False, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)[:, ids].cpu().tolist()
    for idx in W.batches(n, 26000, 0, 64):
        if late(): return None, float(np.mean(n))
        for i, z in zip(idx, run(fn, idx)): M[i] = z
    assert np.isfinite(M).all(); return M.reshape(len(pairs), -1, 2, 2), float(np.mean(n))

def main():
    os.makedirs(OUT, exist_ok=True); texts = json.load(gzip.open(TEXTS, "rt")); W.log(torch.__version__, torch.cuda.get_device_name(0), len(texts), "blocks"); tok, mod = W.load(JUDGE); rev = getattr(mod.config, "_commit_hash", None); late = lambda: time.time() - W.T0 > BUDGET
    small, n = judge(tok, mod, [dict(p, items=p["items"][:4]) for p in texts[0][:3]]); mass = float(np.exp(small).sum(-1).mean()); W.log("loaded", W.slug(JUDGE), rev, "| a first batch works, mean length %.0f, mean mass on A or B %.3f" % (n, mass)); assert mass > .5
    for k, pairs in enumerate(texts):
        t = time.time(); f = f"{OUT}/judge_{W.slug(JUDGE)}_{k:02d}.json.gz"
        if os.path.exists(f): continue
        M, n = judge(tok, mod, pairs, late)
        if M is None: W.log("time is over in block", k); break
        with gzip.open(f + ".part", "wt") as h: json.dump(dict(judge=JUDGE, revision=rev, block=k, pairs=[[p["set"], p["a"], p["b"]] for p in pairs], logp_AB=np.round(M, 4).tolist()), h)
        os.replace(f + ".part", f); W.log("block", k, "done,", M.size // 2, "prompts, mean length %.0f, %.0fs, mean mass on A or B %.3f" % (n, time.time() - t, np.exp(M).sum(-1).mean()))
    W.log("finished", W.slug(JUDGE))
if __name__ == "__main__": main()
