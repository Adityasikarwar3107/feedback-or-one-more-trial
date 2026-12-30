"""Second judge run (protocol_lm/AMENDMENT_2.md): the judges of v9_lm_verdicts see the same pairs and items again with the two responses in the opposite order.
Model names, prompt, loading and batching are imported from worker.py.  Usage: python worker_swap.py GPU SMOKE(0/1) BUDGET_SECONDS, with FIRST_RUN pointing
to the folder that holds dev/ and heldout/ of the first run.  Preferences are written to file and never printed."""
import glob, gzip, json, os, time
import worker as W                                              # first: it selects the GPU
import numpy as np, torch
FIRST = os.environ["FIRST_RUN"]; J = lambda f: json.load(gzip.open(f, "rt"))

@torch.inference_mode()
def swap(name, task):
    split = W.TASKS[task]; first = J(f"{FIRST}/{split}/judge_{task}_{W.slug(name)}.json.gz"); L = W.items(task); G = {}
    for f in glob.glob(f"{FIRST}/{split}/gen_{task}_*.json.gz"): d = J(f); G[W.slug(d["model"])] = [r["text"] for r in d["rows"]]
    assert first["complete"] and first["judge"] == name and all(len(g) == len(L) for g in G.values()); pairs = [(a, b, i, 1 - s) for a, b, i, s in first["pairs"]]; old = np.array(first["logp_AB"])
    if W.SMOKE: pairs = pairs[:512]
    t = time.time(); tok, mod = W.load(name); rev = getattr(mod.config, "_commit_hash", None); assert rev == first["revision"], (rev, first["revision"]); cut = lambda s: s.strip()[:1500] or "(empty)"; ida, idb = [tok.encode(c, add_special_tokens=False)[0] for c in "AB"]
    def text(a, b, i, s): x, y = (b, a) if s else (a, b); return W.chat(tok, W.JP.format(q=L[i]["q"], a=cut(G[x][i]), b=cut(G[y][i])))
    def score(P):
        n = [len(z) for z in tok(P, add_special_tokens=False)["input_ids"]]; M = np.zeros((len(P), 2), np.float32); done = 0
        def fn(idx):
            b = tok([P[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); z = mod(**b, use_cache=False, logits_to_keep=1).logits[:, -1].float().log_softmax(-1); return z[:, [ida, idb]].cpu().tolist()
        for idx in W.batches(n, 26000, 0, 64):
            if time.time() - W.T0 > W.BUDGET: W.log("time budget reached", W.slug(name), task, done); break
            for i, z in zip(idx, W.run(fn, idx)): M[i] = z
            done += len(idx)
            if done % 6400 < len(idx): W.log("judging", W.slug(name), task, f"{done}/{len(P)}")
        return M, done
    some = list(range(0, len(first["pairs"]), max(1, len(first["pairs"]) // 128)))[:128]; M, _ = score([text(*first["pairs"][k]) for k in some]); gap = np.abs(np.exp(M) - np.exp(old[some])).max(1)
    W.log("same prompts as in the first run", W.slug(name), task, "largest difference in probability %.4f, median %.5f" % (gap.max(), np.median(gap)), "same preference in", int((np.sign(M[:, 0] - M[:, 1]) == np.sign(old[some, 0] - old[some, 1])).sum()), "of", len(some))
    M, done = score([text(*z) for z in pairs]); os.makedirs(f"{W.OUT}/{split}", exist_ok=True)
    with gzip.open(f"{W.OUT}/{split}/swap_{task}_{W.slug(name)}.json.gz", "wt") as f: json.dump(dict(judge=name, revision=rev, task=task, complete=done == len(first["pairs"]), pairs=pairs, logp_AB=np.round(M, 4).tolist()), f)
    W.log("judged in the opposite order", W.slug(name), task, done, "prompts, %.0fs" % (time.time() - t), "nan", int(np.isnan(M).sum()), "mean mass on A or B %.3f" % np.exp(M[:done]).sum(1).mean())

if __name__ == "__main__":
    for s in W.TASKS.values(): os.makedirs(f"{W.OUT}/{s}", exist_ok=True)
    os.makedirs(W.LOCK, exist_ok=True); W.log(torch.__version__, torch.cuda.get_device_name(0)); W.main([(f"swap_{t}_{W.slug(j)}", swap, (j, t)) for t in W.TASKS for j in W.JUDGES])
