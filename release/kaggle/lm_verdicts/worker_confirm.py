"""Data collection for protocol_confirm/PROTOCOL.md: models that did not take part in v9_lm_verdicts answer two further benchmarks, and the same two judges see every pair of answers in both orders.
Prompts, scoring, loading and batching are those of worker.py; new are the lists, the two benchmarks, a batch size that depends on the memory of a model and the second order within the same run.
Usage: python worker_confirm.py GPU MODE BUDGET_SECONDS, MODE = smoke (tries the candidates on questions of the development task),
mini (the complete chain with three models on 40 questions of the development task, in folders of its own) or full.  No accuracy and no preference on the new benchmarks is printed."""
import gc, glob, gzip, itertools, json, os, random, shutil, sys, time
MODE = sys.argv[2]; sys.argv[2] = "0"
import worker as W                                              # first: it selects the GPU
import numpy as np, torch
from datasets import load_dataset
SEED = 0x135296d
W.CONTESTANTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.json"))); W.TASKS = {"svamp": "heldout", "mmlu": "heldout"}; W.JUDGED_ITEMS = 150; first_items, first_load, LIMIT = W.items, W.load, [38000]

def items(task):
    if task == "svamp":
        d = [x for s in ("train", "test") for x in load_dataset("ChilleD/SVAMP", split=s)]; q = lambda x: x["Body"].strip().rstrip(".") + ". " + x["Question"].strip()
        return [dict(id=i, q=q(x), ref=str(x["Answer"]).replace(",", ""), prompt=q(x) + "\n\nReason briefly step by step. End with one line of the form '#### <number>'.") for i, x in enumerate(d)]
    if task == "mmlu":
        d = load_dataset("cais/mmlu", "all", split="test"); L = []
        for i in sorted(random.Random(f"{SEED}-mmlu").sample(range(len(d)), 1200)):
            x = d[i]; q = x["question"].strip() + "\n" + "\n".join(f"{l}. {t}" for l, t in zip("ABCD", x["choices"])); L.append(dict(id=i, q=q, ref="ABCD"[x["answer"]], prompt=q + "\n\nReason briefly. End with one line of the form 'Answer: <label>'."))
        return L
    return first_items(task)[:40] if MODE == "mini" else first_items(task)
first_score = W.score
def score(task, s, ref): return first_score("gsm8k" if task == "svamp" else task, s, ref)
def load(name):
    """as in worker.py; then the largest batch (prompt and answer tokens) whose key-value cache fits into 60% of the free memory"""
    tok, mod = first_load(name); c = getattr(mod.config, "text_config", None) or mod.config; h = c.num_attention_heads; per = 4 * c.num_hidden_layers * (getattr(c, "num_key_value_heads", None) or h) * (getattr(c, "head_dim", None) or c.hidden_size // h)
    LIMIT[0] = min(38000, int(.6 * torch.cuda.mem_get_info()[0] / per)); W.log("loaded", W.slug(name), "%.2f billion parameters" % (sum(p.numel() for p in mod.parameters()) / 1e9), "tokens in a batch", LIMIT[0]); return tok, mod
first_batches = W.batches
def batches(lengths, tokens, extra, most): return first_batches(lengths, min(tokens, LIMIT[0]), extra, most)
def run(fn, idx):
    """as in worker.py, but the memory of the failed attempt is released before the batch is halved"""
    try: return fn(idx)
    except torch.cuda.OutOfMemoryError: pass
    gc.collect(); torch.cuda.empty_cache()
    if len(idx) == 1: raise RuntimeError("out of memory with a single prompt")
    h = len(idx) // 2; return run(fn, idx[:h]) + run(fn, idx[h:])
W.items, W.score, W.load, W.batches, W.run = items, score, load, batches, run
def forget(name):
    if MODE != "mini": shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub/models--" + name.replace("/", "--")), ignore_errors=True)
def generate(name): W.generate(name); forget(name)

@torch.inference_mode()
def judge(name, task):
    """preferences of one judge for every pair of models on W.JUDGED_ITEMS random items, first in a random order of the two answers and then in the opposite order"""
    split = W.TASKS[task]; L = items(task); G = {}
    for m in W.CONTESTANTS:
        f = f"{W.OUT}/{split}/gen_{task}_{W.slug(m)}.json.gz"
        if os.path.exists(f): G[W.slug(m)] = [r["text"] for r in json.load(gzip.open(f, "rt"))["rows"]]
    rng = random.Random(f"{SEED}-{task}"); pick = sorted(rng.sample(range(len(L)), W.JUDGED_ITEMS)); names = [W.slug(m) for m in W.CONTESTANTS if W.slug(m) in G]; one = [(a, b, i, int(rng.random() < .5)) for a, b in itertools.combinations(names, 2) for i in pick]; J = one + [(a, b, i, 1 - s) for a, b, i, s in one]
    t = time.time(); tok, mod = load(name); rev = getattr(mod.config, "_commit_hash", None); cut = lambda s: s.strip()[:1500] or "(empty)"; ida, idb = [tok.encode(c, add_special_tokens=False)[0] for c in "AB"]
    P = [W.chat(tok, W.JP.format(q=L[i]["q"], a=cut(G[b if s else a][i]), b=cut(G[a if s else b][i]))) for a, b, i, s in J]; n = [len(z) for z in tok(P, add_special_tokens=False)["input_ids"]]; M = np.zeros((len(J), 2), np.float32); done = 0
    def fn(idx):
        b = tok([P[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); z = mod(**b, use_cache=False, logits_to_keep=1).logits[:, -1].float().log_softmax(-1); return z[:, [ida, idb]].cpu().tolist()
    for idx in first_batches(n, 26000, 0, 64):
        if time.time() - W.T0 > W.BUDGET: W.log("time budget reached", W.slug(name), task, done); break
        for i, z in zip(idx, run(fn, idx)): M[i] = z
        done += len(idx)
        if done % 12800 < len(idx): W.log("judging", W.slug(name), task, f"{done}/{len(J)}")
    for k, f in enumerate(("judge", "swap")):
        with gzip.open(f"{W.OUT}/{split}/{f}_{task}_{W.slug(name)}.json.gz", "wt") as h: json.dump(dict(judge=name, revision=rev, task=task, complete=done == len(J), pairs=J[k * len(one):(k + 1) * len(one)], logp_AB=np.round(M[k * len(one):(k + 1) * len(one)], 4).tolist()), h)
    W.log("judged", W.slug(name), task, done, "prompts, mean length %.0f" % np.mean(n), "%.0fs" % (time.time() - t), "nan", int(np.isnan(M).sum()), "mean mass on A or B %.3f" % np.exp(M[:done]).sum(1).mean())

@torch.inference_mode()
def smoke(name):
    """loads a candidate and lets it answer 48 questions of the development task and one made-up multiple-choice question"""
    t = time.time(); tok, mod = load(name); P = [W.chat(tok, x["prompt"]) for x in first_items("gsm8k")[:48]] + [W.chat(tok, "Which of these is a colour?\nA. seven\nB. blue\nC. walking\nD. table\n\nReason briefly. End with one line of the form 'Answer: <label>'.")]
    def fn(idx):
        b = tok([P[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); o = mod.generate(**b, max_new_tokens=160, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id); return tok.batch_decode(o[:, b["input_ids"].shape[1]:], skip_special_tokens=True)
    R = [None] * len(P)
    for idx in batches([len(z) for z in tok(P, add_special_tokens=False)["input_ids"]], 38000, 160, 96):
        for i, s in zip(idx, run(fn, idx)): R[i] = s
    W.log("SMOKE", W.slug(name), "ok, %.0fs" % (time.time() - t), "answers", sum(bool(s.strip()) for s in R), "of", len(R), "with a final number", sum("####" in s for s in R[:48]), "|", repr(R[0][:110]), "|", repr(R[48][-60:])); del mod; forget(name)

if __name__ == "__main__":
    if MODE == "mini": W.CONTESTANTS = W.CONTESTANTS[-3:]; W.TASKS = {"gsm8k": "dev"}; W.JUDGED_ITEMS = 10; W.OUT += "_mini"; W.LOCK += "_mini"; os.makedirs(f"{W.OUT}/dev", exist_ok=True)
    os.makedirs(f"{W.OUT}/heldout", exist_ok=True); os.makedirs(W.LOCK, exist_ok=True); W.log(torch.__version__, torch.cuda.get_device_name(0))
    if MODE == "smoke":
        if W.GPU == 0:
            for t in W.TASKS: L = items(t); W.log("benchmark", t, len(L), "items, answers of the form", sorted({type(x["ref"]).__name__ for x in L}), "longest question", max(len(x["q"]) for x in L), "characters, all answers readable", all(score(t, ("#### " if t == "svamp" else "Answer: ") + x["ref"], x["ref"]) for x in L))
        W.main([("smoke_" + W.slug(m), smoke, (m,)) for m in W.CONTESTANTS])
    else:
        G = [("gen_" + W.slug(m), generate, (m,)) for m in W.CONTESTANTS]; W.main(G)
        while not all(os.path.exists(f"{W.LOCK}/{k}.done") for k, _, _ in G) and time.time() - W.T0 < W.BUDGET: time.sleep(10)
        W.main([(f"judge_{t}_{W.slug(j)}", judge, (j, t)) for t in W.TASKS for j in W.JUDGES])
