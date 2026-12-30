# Preregistration: equal-cost test of feedback with independently known rankings

Status at freezing: **not run**. Code: `protocol/equal_cost_core.py`. Hashes: `protocol/equal_cost.FREEZE.sha256`.
This is a **synthetic, mechanistic** test. The tasks are generated policy-ranking problems with exact ground truth.
It is not a field study and cannot establish an effect in any human or deployed system.

| Field | Frozen decision |
|---|---|
| Unit | One task = one randomly generated tabular MDP (20 states, 3 actions, 3 successors per action with Dirichlet(1,1,1) weights, Bernoulli rewards with Beta(2,2) means, horizon 10, start state 0) and two random stationary stochastic policies (softmax of N(0,1) logits). Tasks with exact value gap below 0.5 are redrawn. |
| Ground truth | Sign of the exact value difference, computed by dynamic programming. It is independent of the measurement process. |
| Instruments | N: one episode per policy, vote for the larger return, fair coin on ties. E: a batch of 9 paired episodes that finishes within the slot with probability 0.2 and then reports the sign of the summed difference. Vote accuracy and confirmation error are computed exactly per task. Every action costs one slot. |
| Split | Development: seed 101, 60 calibration tasks then 60 power-planning tasks. Held-out: seed 202, size fixed by the rule below. Bootstrap seed 303. Development and held-out tasks are separate draws, with no reuse. |
| Calibration | On the 60 calibration tasks only: p_hat = 10th percentile of vote accuracy, e_bar = 90th percentile of confirmation error, q = 0.2 known. |
| Designs | ADAPT (Bellman-optimal for p_hat, q, e_bar; action ties go to N), FIXED (best fixed count for the same parameters; count ties go to fewer E), GREEDY (one-step), ALL_N, ALL_E. All decide by the sign of nominal log odds with fair ties. ORACLE (adaptive with each task's true parameters) is reported separately and is not deployable. |
| Primary metric | Mean over held-out tasks of [error(FIXED) − error(ADAPT)] at n = 8 slots, in percentage points. Each task's error is computed exactly, with no simulation noise. |
| Interval | 95% percentile bootstrap over tasks, 10,000 resamples. |
| Decision rule | Minimal meaningful effect 0.5 pp. "Meaningful benefit" if the lower bound ≥ 0.5. "Positive, below MME" if 0 < lower bound < 0.5. "No meaningful difference" if the interval lies inside (−0.5, 0.5). "Fixed better" if the upper bound < 0. "Inconclusive" otherwise. |
| Justification of 0.5 pp | Chosen before any run. At misranking rates of 5–20%, 0.5 pp is a 2.5–10% relative reduction, roughly the smallest change a practitioner would trade design complexity for. The theory predicts much smaller typical gains, so a "no meaningful difference" outcome is expected and would be reported as such. |
| Sample size | Default 600 held-out tasks. If the development projection 1.96·SD/√600 exceeds 0.25 pp, use 1,200. Computed from the 60 power-planning tasks only. |
| Secondary | The same metric at n = 4, 6 and 12, and in-class versus out-of-class tasks (in class: vote accuracy ≥ p_hat and confirmation error ≤ e_bar). Also wins, ties and losses; greedy minus adaptive; adaptive minus oracle; regime counts; ceiling violations. All secondary results are descriptive, with no multiplicity correction. |
| Stress | Tasks outside the calibrated class are kept, not removed, and are reported separately. |
| Integrity | The held-out stage refuses to run if the code hash differs from the frozen hash or if it has already run once. Failed or repeated runs are logged in RESEARCH_LOG.md. |
