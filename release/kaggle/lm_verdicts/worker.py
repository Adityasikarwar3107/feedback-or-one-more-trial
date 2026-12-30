"""Collects verdict-only evidence about pairs of small open language models.
Stage 1: every contestant answers every item (greedy decoding); a response is scored pass/fail against the reference.
Stage 2: judges that are not contestants see two responses, without the reference, and must pick one.
Usage: python worker.py GPU SMOKE(0/1) BUDGET_SECONDS. Two copies run in parallel and claim tasks through lock files.
Held-out accuracy is written to file and never printed."""
import sys, os, re, json, gzip, time, random, itertools, traceback, gc
GPU, SMOKE, BUDGET = int(sys.argv[1]), sys.argv[2] == "1", float(sys.argv[3])
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU); os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch, numpy as np
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
T0 = float(os.environ["RUN_T0"]); OUT = "/kaggle/working/out"; LOCK = "/kaggle/working/lock"
SEED = 0x135296c
CONTESTANTS = ["microsoft/Phi-3.5-mini-instruct", "HuggingFaceTB/SmolLM3-3B", "Qwen/Qwen2.5-3B-Instruct", "tiiuae/Falcon3-3B-Instruct",
  "ibm-granite/granite-3.3-2b-instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-1.5B-Instruct",
  "allenai/OLMo-2-0425-1B-Instruct", "tiiuae/Falcon3-1B-Instruct", "Qwen/Qwen3-0.6B", "Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"]
JUDGES = ["microsoft/Phi-4-mini-instruct", "Qwen/Qwen3-4B"]
TASKS = {"gsm8k": "dev", "arc": "heldout", "csqa": "heldout"}
JUDGED_ITEMS = 300
if SMOKE: CONTESTANTS = CONTESTANTS[-3:]; JUDGES = JUDGES[:1]; JUDGED_ITEMS = 8
def log(*a): print(f"[gpu{GPU} {time.time()-T0:7.0f}s]", *a, flush=True)
def claim(name):
    try: os.close(os.open(f"{LOCK}/{name}", os.O_CREAT | os.O_EXCL)); return True
    except FileExistsError: return False
def slug(m): return m.split("/")[-1]
def items(task):
    if task == "gsm8k":
        d = load_dataset("openai/gsm8k", "main", split="test")
        L = [dict(id=i, q=x["question"], ref=x["answer"].split("####")[-1].strip().replace(",", ""),
             prompt=x["question"] + "\n\nReason briefly step by step. End with one line of the form '#### <number>'.") for i, x in enumerate(d)]
    else:
        d = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test") if task == "arc" else load_dataset("tau/commonsense_qa", split="validation"); L = []
        for i, x in enumerate(d):
            opts = "\n".join(f"{l}. {t}" for l, t in zip(x["choices"]["label"], x["choices"]["text"]))
            q = x["question"] + "\n" + opts
            L.append(dict(id=i, q=q, ref=x["answerKey"].strip(), prompt=q + "\n\nReason briefly. End with one line of the form 'Answer: <label>'."))
    return L[:24] if SMOKE else L
def number(s):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", s) or re.findall(r"-?\d[\d,]*\.?\d*", s)
    if not m: return None
    try: return float(m[-1].replace(",", "").rstrip("."))
    except ValueError: return None
def score(task, s, ref):
    if task == "gsm8k":
        a = number(s); return int(a is not None and abs(a - float(ref)) < 1e-6)
    m = re.findall(r"(?i:answer)(?:\s+is)?\W{0,6}([A-E1-5])\b", s); return int(bool(m) and m[-1] == ref)
def load(name):
    tok = AutoTokenizer.from_pretrained(name); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    try: mod = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16)
    except TypeError: mod = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16)
    return tok, mod.to("cuda").eval()
def chat(tok, text):
    msg = [{"role": "user", "content": text}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
def batches(lengths, tokens, extra, most):
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i]); i = 0
    while i < len(order):
        n = max(1, min(most, int(tokens // (lengths[order[i]] + extra)))); yield order[i:i + n]; i += n
def run(fn, idx):
    """retries a batch in halves when memory runs out"""
    try: return fn(idx)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(idx) == 1: raise
        h = len(idx) // 2; return run(fn, idx[:h]) + run(fn, idx[h:])
@torch.inference_mode()
def generate(name):
    tok, mod = load(name); rev = getattr(mod.config, "_commit_hash", None)
    for task, split in TASKS.items():
        t = time.time(); L = items(task); P = [chat(tok, x["prompt"]) for x in L]; new = 320 if task == "gsm8k" else 256
        n = [len(z) for z in tok(P, add_special_tokens=False)["input_ids"]]; R = [None] * len(L)
        def fn(idx):
            b = tok([P[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            o = mod.generate(**b, max_new_tokens=new, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            g = o[:, b["input_ids"].shape[1]:]; return list(zip(tok.batch_decode(g, skip_special_tokens=True), (g != tok.pad_token_id).sum(1).tolist()))
        for idx in batches(n, 38000, new, 96):
            for i, (s, k) in zip(idx, run(fn, idx)): R[i] = dict(id=L[i]["id"], text=s, tokens=k, ok=score(task, s, L[i]["ref"]))
        with gzip.open(f"{OUT}/{split}/gen_{task}_{slug(name)}.json.gz", "wt") as f: json.dump(dict(model=name, revision=rev, task=task, rows=R), f)
        note = f"accuracy {np.mean([r['ok'] for r in R]):.4f}" if split == "dev" else "accuracy withheld"
        log("generated", slug(name), task, len(R), "items", note, "mean tokens %.0f" % np.mean([r["tokens"] for r in R]), "%.0fs" % (time.time() - t))
JP = ("You compare two responses to the same question. Decide which response is better, considering correctness first and clarity second.\n\n"
      "Question:\n{q}\n\nResponse A:\n{a}\n\nResponse B:\n{b}\n\nReply with a single letter, A or B.")
@torch.inference_mode()
def judge(name, task):
    split = TASKS[task]; L = items(task); G = {}
    for m in CONTESTANTS:
        f = f"{OUT}/{split}/gen_{task}_{slug(m)}.json.gz"
        if os.path.exists(f): G[slug(m)] = [r["text"] for r in json.load(gzip.open(f, "rt"))["rows"]]
    rng = random.Random(f"{SEED}-{task}"); pick = sorted(rng.sample(range(len(L)), min(JUDGED_ITEMS, len(L)))); names = [slug(m) for m in CONTESTANTS if slug(m) in G]
    J = [(a, b, i, rng.random() < .5) for a, b in itertools.combinations(names, 2) for i in pick]
    t = time.time(); tok, mod = load(name); rev = getattr(mod.config, "_commit_hash", None); cut = lambda s: s.strip()[:1500] or "(empty)"
    ida, idb = [tok.encode(c, add_special_tokens=False)[0] for c in "AB"]
    P = []
    for a, b, i, swap in J:
        x, y = (b, a) if swap else (a, b); P.append(chat(tok, JP.format(q=L[i]["q"], a=cut(G[x][i]), b=cut(G[y][i]))))
    n = [len(z) for z in tok(P, add_special_tokens=False)["input_ids"]]; M = np.zeros((len(J), 2), np.float32)
    def fn(idx):
        b = tok([P[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        z = mod(**b, use_cache=False, logits_to_keep=1).logits[:, -1].float().log_softmax(-1); return z[:, [ida, idb]].cpu().tolist()
    done = 0
    for idx in batches(n, 26000, 0, 64):
        if time.time() - T0 > BUDGET: log("time budget reached", slug(name), task, done); break
        for i, z in zip(idx, run(fn, idx)): M[i] = z
        done += len(idx)
        if done % 6400 < len(idx): log("judging", slug(name), task, f"{done}/{len(J)}")
    with gzip.open(f"{OUT}/{split}/judge_{task}_{slug(name)}.json.gz", "wt") as f:
        json.dump(dict(judge=name, revision=rev, task=task, complete=done == len(J), pairs=[(a, b, i, int(s)) for a, b, i, s in J], logp_AB=np.round(M, 4).tolist()), f)
    log("judged", slug(name), task, done, "prompts, mean length %.0f" % np.mean(n), "%.0fs" % (time.time() - t), "nan", int(np.isnan(M).sum()), "mean mass on A or B %.3f" % np.exp(M[:done]).sum(1).mean())
def main(jobs):
    for key, fn, arg in jobs:
        if time.time() - T0 > BUDGET or not claim(key): continue
        try: fn(*arg)
        except Exception: log("FAILED", key, traceback.format_exc()[-900:]); open(f"{LOCK}/{key}.failed", "w").close()
        open(f"{LOCK}/{key}.done", "w").close(); gc.collect(); torch.cuda.empty_cache()
if __name__ == "__main__":
    for s in TASKS.values(): os.makedirs(f"{OUT}/{s}", exist_ok=True)
    os.makedirs(LOCK, exist_ok=True); log(torch.__version__, torch.cuda.get_device_name(0))
    G = [("gen_" + slug(m), generate, (m,)) for m in CONTESTANTS]; main(G)
    while not all(os.path.exists(f"{LOCK}/{k}.done") for k, _, _ in G) and time.time() - T0 < BUDGET: time.sleep(10)
    main([(f"judge_{t}_{slug(j)}", judge, (j, t)) for t in TASKS for j in JUDGES])
