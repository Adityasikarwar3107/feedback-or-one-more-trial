"""Live allocation of measurements (PROTOCOL.md).  Two rules learned on the development task of protocol_lm choose the next measurement while language models answer questions that no earlier run has used.
usage: python live.py run mini|full BUDGET_SECONDS config_ties.json OUT.jsonl        (two GPUs; worker.py, worker_confirm.py and models.json in the same folder)
       python live.py analyse LIVE.jsonl RECORDED_FOLDER config_ties.json OUT.json   (once; needs FREEZE.json)
A slot is one vote (ITEMS questions, judged in both orders of the two answers) or one test (one question, both answers scored against the reference)."""
import gc, hashlib, itertools, json, os, random, sys, time, traceback
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [here] + [os.path.join(here, "..", d) for d in ("protocol_lm", "protocol_confirm")]
JUDGE, ITEMS, SEED, COPIES = "Qwen/Qwen3-4B", 3, 0x135296e, 16                                 # COPIES comparisons for every pair of models: the first is run alone and timed, the others side by side
SLOTS = dict(adaptive=8, fixed=9); ARMS, NEED = tuple(SLOTS), 9 * ITEMS + 9                     # NEED questions are reserved for one comparison: at most nine votes and nine tests
MODELS = ["LiquidAI/LFM2-2.6B", "BSC-LT/salamandra-2b-instruct", "tencent/Hunyuan-1.8B-Instruct", "HuggingFaceTB/SmolLM-1.7B-Instruct", "amd/AMD-OLMo-1B-SFT-DPO", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "tencent/Hunyuan-0.5B-Instruct",
  "tiiuae/Falcon-H1-0.5B-Instruct", "h2oai/h2o-danube3-500m-chat", "Qwen/Qwen2-0.5B-Instruct", "baidu/ERNIE-4.5-0.3B-PT", "LiquidAI/LFM2-350M", "ibm-granite/granite-4.0-350m", "HuggingFaceTB/SmolLM2-135M-Instruct"]          # those of protocol_confirm/models.json that share a T4 with the judge
sign = lambda x: (x > 0) - (x < 0); slug = lambda m: m.split("/")[-1]

# ---------------------------------------------------------------- the two rules
def rules(config):
    """learned on the pairs of the development task.  A rule holds the number of slots n, the size of its first round and the number of tests in it, the next instrument (True: test) for every vector of counts,
    and the final decision (0: the first model is better, 1: the second, 0.5: undecided).  Also returned: the learned designs themselves, for the exact predictions"""
    import silent as S, silent_analysis as A, confirm as C
    c = json.load(open(config)); assert (c["main"]["judge"], c["main"]["m"]) == (slug(JUDGE), ITEMS); Z = [A.law(r, ITEMS) for r in c["dev_rows"] if r["group"] == slug(JUDGE)]
    n, k = SLOTS["adaptive"], SLOTS["fixed"]; d, f, g = S.learn(Z, n), C.learn_fixed(Z, k), C.learn_fixed(Z, n); final = lambda x: x["loss"] / S.multiplicity(S.states(x["n"])[0])
    assert k - 1 == n and f["best"] - g["best"] in (0, 1), "the fixed schedule with fewer slots is not a part of the longer one"
    return dict(adaptive=dict(n=n, first=0, tests=0, policy=d["adaptive"]["policy"], decide=d["decide"]), fixed=dict(n=k, first=k, tests=f["best"], policy={}, decide=final(f)), shorter=dict(n=n, first=n, tests=g["best"], policy={}, decide=final(g))), (d, f, g)

def play(rule, copies, measure):
    """runs one rule for independent comparisons side by side.  measure(slots) gets (comparison, instrument, k) for the k-th use of an instrument in a comparison and returns +1 (for the first model), -1 (for the second) or 0 (silent) for each.
    The next slot of a comparison is chosen only after all its earlier outcomes are known.  Returns the outcomes in order, the final decisions and the number of rounds"""
    import silent as S
    C = [[0] * 6 for _ in range(copies)]; H = [[] for _ in C]; rounds = 0
    while (t := sum(C[0])) < rule["n"]:
        slots = []
        for r, z in enumerate(C):
            kinds = ["vote"] * (rule["first"] - rule["tests"]) + ["test"] * rule["tests"] if t < rule["first"] else ["test" if rule["policy"][t][S.states(t)[1][tuple(z)]] else "vote"]; used = dict(vote=sum(z[:3]), test=sum(z[3:]))
            for k in kinds: slots.append((r, k, used[k])); used[k] += 1
        for (r, k, _), x in zip(slots, measure(slots), strict=True): o = 0 if x > 0 else 1 if x < 0 else 2; C[r][3 * (k == "test") + o] += 1; H[r].append(("T" if k == "test" else "V") + "+-0"[o])
        rounds += 1
    return [" ".join(h) for h in H], [decide(rule, z) for z in C], rounds

def decide(rule, counts): import silent as S; return float(rule["decide"][S.states(rule["n"])[1][tuple(counts)]])

def reserved(pool, r, kind, k):
    """the questions of the k-th use of an instrument in comparison r: the same for both rules, never used twice within a pair of models"""
    p = pool[r * NEED:(r + 1) * NEED]; return p[ITEMS * k:ITEMS * (k + 1)] if kind == "vote" else [p[9 * ITEMS + k]]

def outcomes(slots, ask, answer, judge):
    """one round: ask(slot) gives the questions of a slot, answer(questions) for each model a list of (text, right, ...), judge(first order, second order) two lists with +1 if the text shown first is preferred, -1 if the second is, else 0"""
    I = [ask(*x) for x in slots]; flat = [i for x in I for i in x]; A, B = answer(flat); at = iter(range(len(flat))); where = [[next(at) for _ in x] for x in I]; votes = [j for (r, k, _), w in zip(slots, where) if k == "vote" for j in w]
    one, two = judge([(flat[j], A[j][0], B[j][0]) for j in votes], [(flat[j], B[j][0], A[j][0]) for j in votes]) if votes else ([], []); item = {j: (x > 0 and y < 0) - (x < 0 and y > 0) for j, x, y in zip(votes, one, two, strict=True)}
    return [sign(sum(item[j] for j in w)) if k == "vote" else sign(A[w[0]][1] - B[w[0]][1]) for (r, k, _), w in zip(slots, where)]

# ---------------------------------------------------------------- the live run
def questions(mode):
    """full: the questions of the MMLU test split that worker_confirm.py did not draw; mini: the development task.  Prompts as in worker.py and worker_confirm.py"""
    from datasets import load_dataset
    if mode == "mini": return "gsm8k", [dict(q=x["question"], ref=x["answer"].split("####")[-1].strip().replace(",", ""), prompt=x["question"] + "\n\nReason briefly step by step. End with one line of the form '#### <number>'.") for x in load_dataset("openai/gsm8k", "main", split="test")]
    return "mmlu", unused(load_dataset("cais/mmlu", "all", split="test"))
def unused(d):
    text = lambda x: x["question"].strip() + "\n" + "\n".join(f"{l}. {t}" for l, t in zip("ABCD", x["choices"])); seen = {text(d[i]) for i in random.Random(f"{0x135296d}-mmlu").sample(range(len(d)), 1200)}; L = []
    for i, x in enumerate(d):
        if (q := text(x)) not in seen: seen.add(q); L.append(dict(id=i, q=q, ref="ABCD"[x["answer"]], prompt=q + "\n\nReason briefly. End with one line of the form 'Answer: <label>'."))
    return L

def serve(gpu, pipe):
    """one GPU: keeps the judge and one contestant in memory and answers requests"""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu); sys.argv = ["live", str(gpu), "full", "1e9"]
    import worker_confirm as K, torch
    W = K.W; tok, mod = W.load(JUDGE); ids = [tok.encode(c, add_special_tokens=False)[0] for c in "AB"]; cut = lambda s: s.strip()[:1500] or "(empty)"; T = M = None
    @torch.inference_mode()
    def answer(task, P, refs):
        P = [W.chat(T, p) for p in P]; new = 320 if task == "gsm8k" else 256; R = [None] * len(P)
        def fn(idx):
            b = T([P[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); o = M.generate(**b, max_new_tokens=new, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=T.pad_token_id)
            g = o[:, b["input_ids"].shape[1]:]; return list(zip(T.batch_decode(g, skip_special_tokens=True), (g != T.pad_token_id).sum(1).tolist()))
        for idx in W.batches([len(z) for z in T(P, add_special_tokens=False)["input_ids"]], 38000, new, 96):
            for i, (s, k) in zip(idx, W.run(fn, idx)): R[i] = (s, W.score(task, s, refs[i]), k)
        return R
    @torch.inference_mode()
    def judge(J):
        P = [W.chat(tok, W.JP.format(q=q, a=cut(a), b=cut(b))) for q, a, b in J]; R = [None] * len(P)
        def fn(idx):
            b = tok([P[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda"); z = mod(**b, use_cache=False, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)[:, ids].cpu().tolist(); return [sign(round(x, 4) - round(y, 4)) for x, y in z]
        for idx in K.first_batches([len(z) for z in tok(P, add_special_tokens=False)["input_ids"]], 13000, 0, 64):
            for i, x in zip(idx, W.run(fn, idx)): R[i] = x
        return R
    pipe.send(("ok", None))
    while True:
        op, x = pipe.recv()
        if op == "stop": return
        try:
            if op == "load": T = M = None; gc.collect(); torch.cuda.empty_cache(); T, M = W.load(x); answer("mmlu", ["Name three colours."] * 4, ["A"] * 4); out = judge([("Which is a colour?", "Blue.", "Seven.")] * 4)
            else: out = answer(*x) if op == "answer" else judge(x)
            pipe.send(("ok", out))
        except Exception: pipe.send(("failed", traceback.format_exc()[-1500:]))

def run(mode, budget, config, target, server=serve, ask_for=questions, names=None):
    import multiprocessing as mp
    T0 = float(os.environ["RUN_T0"]); log = lambda *a: print("[%7.0f s]" % (time.time() - T0), *a, flush=True); ctx = mp.get_context("spawn"); G = []
    for g in (0, 1): mine, other = ctx.Pipe(); p = ctx.Process(target=server, args=(g, other), daemon=True); p.start(); G.append((mine, p)); time.sleep(5 if server is serve else 0)
    def both(op, x, y):
        for (c, _), z in zip(G, (x, y)): c.send((op, z))
        R = [c.recv() for c, _ in G]; bad = [r[1] for r in R if r[0] != "ok"]
        if bad: raise RuntimeError(bad[0])
        return [r[1] for r in R]
    [c.recv() for c, _ in G]; task, Q = ask_for(mode); rule = rules(config)[0]; pairs = list(itertools.combinations(names or (MODELS[-3:] if mode == "mini" else MODELS), 2)); random.Random(SEED).shuffle(pairs)
    log(mode, len(Q), "questions of", task, len(pairs), "pairs; slots, votes and tests in the first round", {k: (rule[k]["n"], rule[k]["first"] - rule[k]["tests"], rule[k]["tests"]) for k in rule})
    with open(target, "w") as out:
        for i, (a, b) in enumerate(pairs):
            if time.time() - T0 > float(budget): log("time budget reached after", i, "pairs"); break
            try:
                both("load", a, b); rng = random.Random(f"{SEED}-{a}-{b}"); pool = rng.sample(range(len(Q)), COPIES * NEED); order = rng.sample(ARMS, 2); work = [0, 0]
                def answer(I): x = (task, [Q[i]["prompt"] for i in I], [Q[i]["ref"] for i in I]); A, B = both("answer", x, x); work[0] += sum(z[2] for z in A + B); return A, B
                def judge(x, y): f = lambda J: [(Q[i]["q"], s, t) for i, s, t in J]; work[1] += len(x) + len(y); return both("judge", f(x), f(y))
                def part(first, copies):
                    R = {}
                    for arm in order:
                        work[:] = [0, 0]; t = time.perf_counter(); H, D, rounds = play(rule[arm], copies, lambda slots: outcomes(slots, lambda r, k, n: reserved(pool, first + r, k, n), answer, judge))
                        R[arm] = dict(seconds=time.perf_counter() - t, history=H, decision=D, rounds=rounds, tokens=work[0], judge_prompts=work[1])
                    return R
                row = dict(a=slug(a), b=slug(b), order=order, alone=part(0, 1), together=part(1, COPIES - 1)); out.write(json.dumps(row) + "\n"); out.flush()
                log("pair", i + 1, slug(a), slug(b), "| seconds for one comparison", {k: round(row["alone"][k]["seconds"], 1) for k in ARMS}, "| for", COPIES - 1, "side by side", {k: round(row["together"][k]["seconds"]) for k in ARMS})
                if mode == "mini": print({k: (row["alone"][k]["history"], row["alone"][k]["decision"], row["together"][k]["history"][:2]) for k in ARMS}, flush=True)
            except Exception: log("FAILED", slug(a), slug(b), traceback.format_exc()[-1500:])
    for c, p in G: c.send(("stop", None)); p.join(30)
    log("finished")

# ---------------------------------------------------------------- analysis
COLUMNS = ("adaptive", "fixed", "shorter")                                                     # adaptive with eight slots, fixed with nine, fixed with eight (the first slots of the fixed schedule with nine)
def predicted(designs, laws):
    """exact misranking probabilities in per cent for pairs whose laws are known"""
    import silent as S, confirm as C
    d, f, g = designs; return 100 * np.stack([S.evaluate(d, laws)[:, 0], C.fixed_error(f, f["best"], laws), C.fixed_error(g, g["best"], laws)], 1)

def shorter(rule, history):
    """decision of the fixed schedule with eight slots from the first outcomes of the one with nine"""
    r = rule["shorter"]; h = history.split(); z = [0] * 6
    for kind, most in (("V", r["n"] - r["tests"]), ("T", r["tests"])):
        x = [o[1] for o in h if o[0] == kind][:most]; assert len(x) == most
        for o in x: z[3 * (kind == "T") + "+-0".index(o)] += 1
    return decide(r, z)

def compare(live, rows, config):
    """live results against the errors that the recorded laws predict; rows: recorded pairs, seen from the better model"""
    import silent_analysis as A, designs as D
    rule, designs = rules(config); known = {(r["a"], r["b"]): r for r in rows}; use = [(x, first, known[key]) for x in live for first, key in ((1, (x["a"], x["b"])), (0, (x["b"], x["a"]))) if key in known]; who = [(x["a"], x["b"]) for x, _, _ in use]; names = sorted({z for q in who for z in q}); E = []
    for x, first, _ in use:
        one = {}
        for k in ARMS:
            u, v = x["alone"][k], x["together"][k]; one[k] = u["decision"] + v["decision"]; assert len(one[k]) == COPIES and u["rounds"] == v["rounds"] == dict(adaptive=8, fixed=1)[k] and all(len(h.split()) == SLOTS[k] for h in u["history"] + v["history"])
        one["shorter"] = [shorter(rule, h) for h in x["alone"]["fixed"]["history"] + x["together"]["fixed"]["history"]]; E.append([100 * np.mean([z if first else 1 - z for z in one[k]]) for k in COLUMNS])
    E, P = np.array(E), predicted(designs, [A.law(r, ITEMS) for _, _, r in use]); get = lambda key: np.array([[x["alone"][k][key] for k in ARMS] for x, _, _ in use], float); sec, ci = get("seconds"), lambda v: D.dyadic(v, who, names); est = lambda v, p=None: dict(mean=float(np.mean(v)), ci=ci(v), **({} if p is None else dict(predicted=float(np.mean(p)))))
    ratio = np.log(sec[:, 1] / sec[:, 0]); diff = {f"{COLUMNS[i]}_minus_{COLUMNS[j]}": est(E[:, i] - E[:, j], P[:, i] - P[:, j]) for i, j in ((0, 1), (2, 0), (2, 1))}
    out = dict(pairs_run=len(live), pairs_used=len(use), models=len(names), comparisons=len(use) * COPIES, error={k: est(E[:, j], P[:, j]) for j, k in enumerate(COLUMNS)}, observed_minus_predicted={k: est(E[:, j] - P[:, j]) for j, k in enumerate(COLUMNS)}, difference=diff,
               seconds={k: dict(mean=float(sec[:, j].mean()), median=float(np.median(sec[:, j])), largest=float(sec[:, j].max())) for j, k in enumerate(ARMS)}, time_fixed_over_adaptive=dict(mean=float(np.exp(ratio.mean())), ci=np.exp(ci(ratio)).tolist(), largest=float(np.exp(ratio.max()))),
               tokens=dict(zip(ARMS, get("tokens").mean(0).tolist())), judge_prompts=dict(zip(ARMS, get("judge_prompts").mean(0).tolist())), undecided={k: float(np.mean([z == .5 for x, _, _ in use for z in x["alone"][k]["decision"] + x["together"][k]["decision"]])) for k in ARMS})
    out["decisions"] = dict(T1_nine_fixed_slots_take_less_than_a_third_of_the_time=out["time_fixed_over_adaptive"]["ci"][1] < 1 / 3, T2_errors_within_three_points_of_the_prediction=all(abs(out["observed_minus_predicted"][k]["mean"]) <= 3 for k in ARMS)); return out

def analyse(live, folder, config, target):
    import silent_lm as M
    fr = json.load(open(os.path.join(here, "FREEZE.json"))); assert not os.path.exists(target), "this analysis has already been run"
    for g, h in fr["sha256"].items(): assert hashlib.sha256(open(os.path.join(here, "..", g), "rb").read()).hexdigest() == h, f"{g} differs from the frozen file"
    out = compare([json.loads(x) for x in open(live)], [r for r in M.load(folder, folder, "mmlu") if r["group"] == slug(JUDGE)], config); json.dump(out, open(target, "w")); print(json.dumps(out, indent=1))
if __name__ == "__main__": {"run": run, "analyse": analyse}[sys.argv[1]](*sys.argv[2:])
