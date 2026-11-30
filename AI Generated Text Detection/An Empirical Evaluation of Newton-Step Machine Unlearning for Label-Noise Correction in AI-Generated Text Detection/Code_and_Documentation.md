# Code and Documentation

**Paper:** Md. Siam Ansary, "An Empirical Evaluation of Newton-Step Machine Unlearning for Label-Noise Correction in AI-Generated Text Detection", *Applied AI Letters* 8 (2027): e70061. https://doi.org/10.1002/ail2.70061

**Corpus:** DAIGT V2 Train Dataset (`dataset.csv`, 44,868 essays).

This file documents the study and contains the complete Python code that reproduces every table and figure in the paper. The code is listed in full in Part B. Part C has a small script that writes those listings to `.py` files. The experiments have not been run at full scale. Section A.10 describes the checks that were run.

---

## Contents

- **Part A: Documentation**
  - A.1 What the study asks
  - A.2 Dataset
  - A.3 Representation and detector
  - A.4 Unlearning targets and Newton-step updates
  - A.5 Baselines
  - A.6 Estimating the forget set (confident learning)
  - A.7 Evaluation measures and statistics
  - A.8 Experimental protocol, seeds and the experiment-to-table map
  - A.9 Installation, running, outputs
  - A.10 Verification already done
  - A.11 Implementation choices where the paper leaves room
  - A.12 Reference values from the paper
- **Part B: Code** (`config.py`, `data.py`, `features.py`, `detector.py`, `unlearning.py`, `baselines.py`, `noise.py`, `metrics.py`, `stats.py`, `mia.py`, `certification.py`, `experiments.py`, `run.py`, `requirements.txt`)
- **Part C: Extracting the code from this file**

---

# Part A: Documentation

## A.1 What the study asks

Supervised detectors of AI-generated text take their labels from provenance metadata: an essay counts as "AI" because a generation script produced it. Errors in such labels arrive in batches (a misconfigured generation job, a scrape that mixes edited and unedited outputs), and they are usually found only after the detector has been deployed. The paper does **not** propose a new unlearning algorithm. It asks an applied question: when label errors are found in the training corpus of a deployed detector, how well do Newton-step updates work as a maintenance-time correction, and when are they preferable to retraining?

The setting is deliberately simple and convex: an L2-regularised logistic regression with an intercept on a frozen TF-IDF → truncated-SVD representation (d = 301). Because the exact retrain is cheap, **every approximate update is compared with its exact target**, not with a proxy.

The study's contributions:
- It separates **deletion** (exact retrain on D∖S) from **label correction** (exact retrain on D̃, where the labels in S are replaced by verified labels). Each is compared with its own exact retrain.
- It states the **unlearning boundary** explicitly. Updates act on the classifier over a frozen, label-independent representation, and Section 6.9 measures what deleted essays leave in that representation.
- It evaluates five noise types: uniform, class-conditional (AI→human, human→AI), source-concentrated, prompt-concentrated and instance-dependent. It also tests generalisation by holding out generators and prompts, and it uses forget sets estimated by confident learning.
- It compares against strong baselines: warm-started retrain, multi-step Newton, a diagonal-Hessian update, tuned gradient ascent, NegGrad+, retain-set and forget-set fine-tuning. Comparisons use paired equivalence tests with Holm control.
- It includes an illustrative certified-removal calculation and a LiRA membership attack.

## A.2 Dataset

| Item | Value (re-counted from the attached `dataset.csv`) |
|---|---|
| Rows | 44,868 |
| Columns | `text`, `label`, `prompt_name`, `source`, `RDizzl3_seven` |
| Human (label 0) | 27,371 (25,996 `persuade_corpus` + 1,375 `train_essays`) |
| AI (label 1) | 17,497 (includes 3 `train_essays` rows labelled AI) |
| Prompts / source identifiers | 15 / 17 |
| Missing values / exact duplicate texts | 0 / 0 |

Generator families (Table 1; used for leave-one-generator-out):

| Family | Source identifiers (essays) | Total |
|---|---|---|
| Human | persuade_corpus 25,996; train_essays 1,375 | 27,371 |
| GPT | chat_gpt_moth 2,421; radekgpt4 200 | 2,621 |
| Llama-2 | llama2_chat 2,421; llama_70b_v1 1,172; NousResearch/Llama-2-7b-chat-hf 400 | 3,993 |
| Mistral-7B | mistral7binstruct_v1 2,421; mistral7binstruct_v2 2,421; mistralai/Mistral-7B-Instruct-v0.1 400 | 5,242 |
| Falcon-180B | falcon_180b_v1 1,055 | 1,055 |
| PaLM | kingki19_palm 1,384; palm-text-bison1 349 | 1,733 |
| Claude | darragh_claude_v6 1,000; darragh_claude_v7 1,000 | 2,000 |
| Cohere | cohere-command 350 | 350 |
| Undocumented | radek_500 500; train_essays (label 1) 3 | 503 |

**Checksum.** The paper's Data Availability Statement lists the SHA-256 `f0c81260…c65e565c`. The attached file hashes to `737a355e…bc667bc7`, but every count above matches the paper exactly. The file is probably the same corpus saved with different bytes (for example, different quoting or line endings). `data.py` therefore only warns on a mismatch; use `--no-checksum` to skip the hash.

**Partitions.** Five repetitions s = 1…5 use seed s−1. Each draws a label-stratified 80/20 train/test split, then a label-stratified 90/10 train/validation split of the training part with the same seed. This gives **32,304 train / 3,590 validation / 8,974 test** essays. All 15 prompts and 17 sources occur in every training and test partition. The validation set has clean labels and is used only to tune the heuristic baselines.

**Near-duplicates (Section 3).** For the first split, the paper computes each test essay's maximum TF-IDF cosine similarity to any training essay. 359 test essays (4.0%) have a neighbour at ≥ 0.9 and 31 at ≥ 0.99. All of them are human essays, and none has a neighbour with a different label. Removing them changes every model's accuracy by ≤ 0.04 pp.

**Licensing.** The PERSUADE essays are licensed CC BY-NC-SA 4.0. Use the corpus for non-commercial research only, and do not redistribute the essays.

## A.3 Representation and detector

**Representation (frozen, label-independent; Section 4.2).** The pipeline is fitted once, on the training texts only:
1. `TfidfVectorizer(max_features=30000, ngram_range=(1,2), sublinear_tf=True, min_df=3, stop_words="english")`
2. `TruncatedSVD(n_components=300, random_state=s-1)`
3. L2 normalisation to unit Euclidean norm
4. `StandardScaler`
5. Append a constant 1 for the intercept, so **d = 301**.

**Detector (Equation 1).** With $y_i\in\{-1,+1\}$ and $R=\mathrm{diag}(1,\dots,1,0)$ (intercept unpenalised):

$$J_D(\theta)=\frac1n\sum_{i=1}^n\log\left(1+e^{-y_i x_i^\top\theta}\right)+\frac{\lambda}{2}\lVert R\theta\rVert_2^2,\qquad \lambda=10^{-3}.$$

Gradient: $\nabla J_D=-\frac1n\sum_i y_i\,\sigma(-y_i x_i^\top\theta)\,x_i+\lambda R\theta$. Hessian: $H_D(\theta)=\frac1n\sum_i\sigma(x_i^\top\theta)\{1-\sigma(x_i^\top\theta)\}x_i x_i^\top+\lambda R$. The Hessian **does not depend on the labels**. Training uses L-BFGS-B to a projected-gradient tolerance of $10^{-10}$, cold-started from zero.

## A.4 Unlearning targets and Newton-step updates

Let $S\subset D$, $|S|=k$, be the training examples whose labels are later found to be wrong, and let $\theta^*$ be the deployed (noisy) parameters.

- **Deletion target** $\theta^*_{\text{del}}$: exact retrain on $D\setminus S$ (the *retained set*).
- **Correction target** $\theta^*_{\text{cor}}$: exact retrain on $\tilde D$, where $D$'s labels in $S$ are replaced by the verified ones. $n$ is unchanged.

**Newton deletion (Equation 2; Guo et al. 2020):**

$$\theta^- = \theta^* + H_{D\setminus S}(\theta^*)^{-1}\,\frac{k\lambda R\theta^*+\sum_{i\in S}\nabla\ell_i(\theta^*)}{n-k}.$$

The sum $\sum_{i\in D}\sigma'_i x_i x_i^\top$ is cached at training time. $H_{D\setminus S}$ is then obtained by subtracting the $k$ forget-set terms, so the update needs only the forget set and costs $O(kd^2+d^3)$, independent of $n$.

**Newton correction (Equation 3; remove-then-add, Warnecke et al. 2023):**

$$\tilde\theta=\theta^*-H_D(\theta^*)^{-1}\frac1n\sum_{i\in S}\left[\nabla\ell(x_i,\tilde y_i;\theta^*)-\nabla\ell(x_i,y_i;\theta^*)\right],$$

which for flipped labels reduces to $\tilde\theta=\theta^*+H_D(\theta^*)^{-1}\frac1n\sum_{i\in S}\tilde y_i x_i$. The cached Hessian is used as is.

**Multi-step variants.** Further full Newton iterations on the target objective, each needing a pass over the target data. The paper reports 1, 2, 3 and 5 steps.

**Diagonal-Hessian update.** Equations (2)/(3) with $H$ replaced by its diagonal, an influence-function-style approximation.

**Unlearning boundary.** Every update changes classifier parameters over a frozen representation.
- **Correction:** the representation contains nothing about the labels, so the exact correction retrain is also the full-pipeline retrain.
- **Deletion:** the texts in S still shape the vocabulary, IDF weights, SVD basis and scaler. Section 6.9 quantifies this trace.

**Formal certification (Section 4.5, Appendix A).** Certification uses the perturbed objective $L_b(\theta;D)=\sum_i\ell_i+\frac{\lambda n}{2}\lVert R\theta\rVert^2+b^\top\theta$ with $b\sim\mathcal N(0,\sigma^2I)$. The data-dependent residual bound is $\beta=\gamma\lVert X\rVert_2\lVert Xv\rVert_4^2$ with $\gamma=1/4$, where $v$ is the Newton step and $\lVert X\rVert_2$ is computed exactly from $\lambda_{\max}(X^\top X)$. The certificate is $\varepsilon=c\beta/\sigma$ with $c=\sqrt{2\ln(1.5/\delta)}\approx4.88$ for $\delta=10^{-5}$. A tighter constant, $\gamma/2$ with $\gamma=1/(6\sqrt3)$, divides ε by about 5.2. This applies to **deletion only**, and the paper treats it as an *illustrative* calculation. All other experiments use $b=0$.

## A.5 Baselines

All are tuned by grid search on the **clean validation log-loss**, which a practitioner can compute without the exact retrain. Appendix B shows the full grids.

| Baseline | Update | Grid |
|---|---|---|
| Exact retrain, cold | L-BFGS-B from zero on each target | n/a |
| Exact retrain, warm | L-BFGS-B from θ* (reaches the exact solution) | n/a |
| Diagonal-Hessian | Eq. 2/3 with diag(H) | n/a |
| GA, first version | ascent on mean forget-set loss, training labels | lr 0.05 × 15 steps |
| GA, tuned | same | lr {0.01,0.03,0.1,0.3,1,3,10} × steps {1,3,10,30,100} |
| NegGrad+ | descent on J_{D∖S} − α·(mean forget loss) | lr {0.3,1,3} × steps {30,100,300} × α {0.01,0.05,0.2} |
| Retain-set FT | full-batch GD on J_{D∖S} from θ* | lr {1,3,10} × steps {10,30,100,300} |
| Forget-set FT (correction) | descent on mean forget loss, corrected labels | lr as GA × steps {1,3,10,30,100,300} |

The paper reports these selections: GA lr 3 with 1 step in all splits; retain FT lr 10 with 300 steps; NegGrad+ lr 3, α = 0.01, 100 or 300 steps; forget FT 100 or 300 steps at lr 1 or 3. SCRUB and the projective residual update are not re-implemented, because in d = 301 the exact Newton step they approximate is itself affordable.

## A.6 Estimating the forget set (confident learning)

In practice S is not given. Five-fold out-of-fold probabilities from the same detector, trained on the noisy labels, are passed to `cleanlab.filter.find_label_issues` with default settings. The flagged set Ŝ is then deleted, or relabelled by flipping. This is applied to uniform and instance-dependent 5% noise in every split, and once to the **original** labels of split 1 without injected noise.

## A.7 Evaluation measures and statistics

**Detection (test set):** accuracy, and precision, recall and F1 for the AI class, plus ROC AUC.

**Fidelity to the exact target $\theta^*_t$:**
- parameter distance $\lVert\theta-\theta^*_t\rVert_2$
- residual $\lVert\nabla J_t(\theta)\rVert_2$ (mean form; zero at the target)
- test disagreement rate
- forget-set agreement (fraction of S where the method's and target's predictions agree)
- gap closed $=100(1-\lVert\theta-\theta^*_t\rVert/\lVert\theta^*-\theta^*_t\rVert)$

**Residual memorisation:** corrupted-label confidence (CC), the mean predicted probability of the wrong training label over S.

**Paired statistics against the exact target.** Let *b* be the number of test essays the method classifies correctly and the target does not, *c* the reverse, and N = 8,974.
- McNemar's test: exact binomial when b + c < 25, otherwise χ² with continuity correction.
- Paired difference $\hat\Delta=(b-c)/N$ with a 90% **Tango score interval**. The statistic is
  $Z(\Delta_0)=\dfrac{b-c-N\Delta_0}{\sqrt{N\{2\tilde q(\Delta_0)+\Delta_0(1-\Delta_0)\}}}$, where $\tilde q=\{-B+(B^2-8NC)^{1/2}\}/(4N)$, $B=-(b+c)+(2N-b+c)\Delta_0$ and $C=-c\Delta_0(1-\Delta_0)$.
- **TOST** equivalence: $p=\max\{1-\Phi(Z(-\Delta_m)),\ \Phi(Z(\Delta_m))\}$, at margin Δm = 0.25 pp (and 0.1 pp).
- **Holm** adjustment within each family (the five splits of one method in one experiment). Equivalence is declared when the Holm-adjusted TOST p < 0.05.
- With b = c = 0 the interval is ±z²/(N+z²) = ±0.030 pp.

**Membership inference (LiRA).**
- 64 shadow detectors are trained on the retained set plus an independent random half of S, using the corrupted labels.
- The statistic is the corrupted-label logit $y_i x_i^\top\theta$.
- Gaussians are fitted per example to IN and OUT shadow values, with pooled variances, giving a likelihood ratio.
- Five target models are trained on the retained set plus a fresh half S_in. Each is attacked before unlearning and again after every method removes S_in.
- AUC 0.5 means the removed essays look like essays never trained on. An AUC well **below** 0.5 is also a departure from exact unlearning.

## A.8 Experimental protocol, seeds and the experiment-to-table map

**Seeds (Appendix H).**

| Random choice | Seed |
|---|---|
| Split s (train/test, then train/val) | s−1 |
| Truncated SVD | random_state s−1 |
| Uniform noise at rate r in split s | NumPy `RandomState(10000(s−1) + round(1000r))`, flipping round(r·n) labels without replacement |
| Structured condition j | 20000 + 100(s−1) + j |
| Held-out fold f | 30000 + f |
| Shadow halves (membership) | 123 |
| Target halves (membership) | 1000–1004 |
| Certification perturbation b | 7 |

**Noise conditions** (k = 1,615 = 5% unless stated):

| Condition | What is wrong |
|---|---|
| Uniform | k random training labels flipped |
| Noise sweep | rates 0.5, 1, 2, 5, 10, 15, 20% → k = 162, 323, 646, 1615, 3230, 4846, 6461 |
| AI → human | k AI essays relabelled human |
| Human → AI | k human essays relabelled AI |
| Source-concentrated | every training essay of `mistral7binstruct_v2` relabelled human (k = size of that source) |
| Prompt-concentrated | k flips drawn only from prompt "Car-free cities" |
| Instance-dependent | the k essays closest to the clean model's decision boundary |

**Distribution shift (Section 6.6).** The representation is refitted on each fold's training texts, and 5% uniform noise is injected.
- **LOGO:** all AI essays of one generator family (the 7 in Table 1) are removed from training. They form the AI part of the test set, together with a held-out 20% of the human essays. The undocumented group always stays in training.
- **LOPO:** all essays of one prompt (15 folds) form the test set.

**Experiment → paper → command → output**

| Command | Paper | Output files (under `results/`) |
|---|---|---|
| `dataset` | Section 3, Table 1, Tables D1–D2 | `dataset/facts.json`, `table1_*.csv`, `tableD1_*`, `tableD2_*` |
| `uniform` | Sections 6.1–6.3, Tables 2, 3, B1–B4, C1–C2 | `uniform/summary.csv`, `per_split.csv` (b, c, p-values, CIs, Holm), `appB_grid_*`, `preds_split*.npz` |
| `neardup` | Section 3 near-duplicates (run after `uniform`) | `neardup/summary.csv`, `accuracy_without_neardups.csv` |
| `sweep` | Section 6.4, Table 4, Figure 1 | `noise_sweep/table4.csv`, `summary.csv` |
| `structured` | Section 6.5, Table 5 | `structured/table5.csv`, `summary.csv` |
| `logo` | Section 6.6, Table 6 | `logo/table6.csv` |
| `lopo` | Section 6.6, Table E1 | `lopo/tableE1.csv` |
| `confident` | Section 6.7, Table 7 | `confident/per_split.csv`, `original_labels_flagged.csv`, `original_labels_summary.json` |
| `mia` | Section 6.8 | `mia/summary.csv`, `per_target.csv` |
| `representation` | Section 6.9 | `representation/summary.csv`, `per_split.csv` |
| `certification` | Section 6.10, Table 8, Table F1 | `certification/table8_sigma.csv`, `table8_batch.csv`, `tableF1_sequential.csv` |
| `timing` | Section 6.11, Table G1 | `timing/tableG1.csv`, `representation_fit.csv` |

In `uniform/summary.csv`, the column names map to Table 3 as follows:

| Column | Table 3 meaning |
|---|---|
| `delta_pp_mean` | ΔAcc |
| `disagreement_mean` × 100 | Disagr. % |
| `param_dist_mean` | ‖Δθ‖ |
| `residual_mean` | Resid. |
| `forget_agreement_mean` | FA |
| `corrupted_conf_mean` | CC |
| `mcnemar_sig` | McN. |
| `equiv_0.25pp` | Eq. |
| `seconds_mean` | Time |

Figure 1 plots `gap_closed_newton1_pct` ± `gap_closed_newton1_sd` from `table4.csv` against the noise rate.

## A.9 Installation, running, outputs

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # versions as reported in Section 5
# put dataset.csv next to run.py (or pass --data PATH)
python run.py --data dataset.csv all                   # every experiment, in dependency order
python run.py --data dataset.csv uniform neardup       # or any subset
python run.py --data dataset.csv --quick all           # smoke test: 6000-essay subsample, small settings
```

Notes:
- `run.py` fixes BLAS to **one thread**, as in the paper. Remove those lines if you only care about the numbers and not the timings.
- Feature matrices are cached in `cache/` (`cache_quick/` for `--quick`). Delete the cache if you change the dataset or the representation settings.
- `--quick` writes to `results_quick/`. Its numbers are **not** comparable with the paper.
- The paper's machine was a 2-core Xeon at 2.10 GHz with 7 GB RAM, Python 3.13, NumPy 2.5.3/OpenBLAS 0.3.34, SciPy 1.18.1, scikit-learn 1.9.1, statsmodels 0.15.0 and cleanlab 2.9.0. A full `all` run has not been timed for this document. The dominant costs are about 20 representation fits of roughly 22 s each (splits, held-out folds, Section 6.9), the NegGrad+ grid (~26 s per tuning), 64 shadow fits and the d = 1001 timing configuration. Expect on the order of an hour or two on a similar machine.
- `stats.py` also works as a standalone script, which the paper promises in Appendix C. Example: `python stats.py --b 4 --c 17 --N 8974` prints McNemar, the 90% score interval and the TOST p-values from discordant counts.

## A.10 Verification already done

- **Statistics match Appendix C exactly.** For split 1, Newton 1-step, deletion, the paper reports (b, c) = (4, 17). `stats.py` gives exact McNemar p = 0.007 and a 90% CI of [−0.241, −0.065] pp. The Holm-adjusted TOST p-values for the five splits are 0.057, 0.057, 0.015, 5.8×10⁻⁴ and 0.015, and the Holm-adjusted McNemar p-values are 0.036, 0.190, 0.193, 0.804 and 0.141. All of these are as printed in Table C1. b = c = 0 gives ±0.030 pp and a Holm TOST p of 5.3×10⁻⁶.
- **Dataset counts** were re-checked against the attached file (A.2).
- **Smoke test.** Every experiment was run end to end with `--quick` (6,000 essays, d = 51, three splits) to catch errors. The qualitative pattern already appeared on the subsample. One Newton step closed about 37% of the parameter gap at 5% noise (paper: 36%). Two, three and five steps converged to the exact retrain. Concentrated noise was far more damaging than uniform noise. The β bound grew faster than linearly with batch size. These are **not** results and should not be reported.

## A.11 Implementation choices where the paper leaves room

These are the places where the code had to pick one reading of the paper. Each is a one-line change in `config.py` or the named function.

1. **Structured-noise seed index j** (`config.STRUCTURED_J_OFFSET`). The paper says "j the index of the condition in the order of Section 5". The code uses 0-based j: AI→human 0, human→AI 1, source 2, prompt 3, instance-dependent 4. Set the offset to 1 for 1-based. Only the class-conditional and prompt conditions are random; source-concentrated and instance-dependent are deterministic.
2. **Prompt-concentrated flips** are drawn from all essays of the prompt and flip whichever label they carry (both directions).
3. **LiRA variance pooling** (`mia.LiRA`). The code uses per-example IN/OUT means with IN and OUT variances pooled across examples, which is the fixed-variance LiRA.
4. **NegGrad+** is implemented as descent on $J_{D\setminus S}(\theta)-\alpha\cdot\overline{\ell}_S(\theta)$. GA and forget-set fine-tuning use the *unregularised* mean forget-set loss.
5. **Lower half of Table 8** (`certification.batch_table`). β for the first m essays of S is computed on the unperturbed deployed model, and ε is reported at σ = 10. The paper's two ε values at σ = 10 for m = 1615 differ slightly (8,554 vs 8,955), which suggests exactly this.
6. **Sequential removal (Table F1)** follows Algorithm 1 of Guo et al. Each step uses Δ from the removed batch at the current θ and recomputes the Hessian on the current retained set. Batch sizes are round(k/q) for q ∈ {1, 4, 16, 62}, which gives batches of 1615, 404, 101 and 26 essays (1, 4, 16 and 63 steps) for k = 1615.
7. **Held-out folds** draw a 10% validation split from each fold's training part, stratified by label with the fold seed, for tuning gradient ascent. The fold seed also drives the human 80/20 split (LOGO), the SVD and the noise draw.
8. **Confident-learning folds** use `StratifiedKFold(5, shuffle=True, random_state=s-1)`.
9. **Timing subsets (Table G1)** take the first n rows of a fixed permutation (seed 0) of split 1's training set, then flip 5% of them uniformly.
10. **Multi-step timings** add the wall-clock of each extra Newton iteration to the median time of the cached first step.

## A.12 Reference values from the paper (for checking a full run)

| Quantity | Paper |
|---|---|
| 5% uniform: noisy / exact deletion accuracy | 0.9916 / 0.9934 (−0.19 pp) |
| Newton 1 step: accuracy, gap closed, residual, CC | 0.9925, 36%, 0.019, 0.044 (noisy CC 0.085, exact 0.020) |
| Newton 2 / 3 / 5 steps | 70% / 92% of gap closed; 5 steps within 10⁻⁶ |
| Equivalence ±0.25 pp (Holm): N1 / N2 / N3 | 3/5, 5/5, 5/5 (N3 also 5/5 at ±0.1 pp) |
| Diagonal Hessian | −0.16 pp, 26% of gap closed |
| GA tuned / NegGrad+ tuned | −0.36 pp, ‖Δθ‖ 1.16 / −0.04 pp, ‖Δθ‖ 2.50 |
| Times (Table 3) | Newton-1 8.5 ms; cold retrain 0.31 s; warm 0.23 s; N2 0.17 s; N3 0.32 s |
| Noise sweep, N1 gap closed | 70% (0.5%), 49% (2%), 36% (5%), 26% (20%) |
| Source-concentrated (Mistral-7B v2) | noisy recall on source 0.354; exact deletion 0.936; exact correction 0.966; N1 correction 0.987 (overshoots), ρ = 0.99 |
| LOGO mean held-out recall | noisy 0.863, exact 0.911, N1 0.887, N2 0.902 |
| LOPO mean held-out accuracy | exact 0.940 (min 0.822, "A Cowboy Who Rode the Waves") |
| Confident learning, uniform | Ŝ ≈ 1,547, precision 0.961, recall 0.921 |
| Confident learning, instance-dependent | Ŝ ≈ 64, recall 0.037 |
| Confident learning, original labels (split 1) | 8 essays flagged, all labelled AI |
| LiRA AUC | before 0.721; exact 0.491; N1 0.571; N2 0.512; diag 0.510; GA 0.439; NegGrad+ 0.433 |
| Representation trace | 523 vocabulary terms differ; median IDF change 0.25% (max 2.9%); CKA 0.898; full-pipeline acc 0.9937 vs frozen 0.9934 |
| Certification | ‖X‖₂ = 248.95 (split 1); β = 1.8×10⁴ for k = 1615; single essay at σ = 10: ε ≈ 1.9 (tight ≈ 0.4) |
| Timing at n = 32,304, d = 301 | cold 209 ms, warm 203 ms, cached N1 7.1 ms, uncached 132 ms, cache 123 ms |

---

# Part B: Code

Put all files in one folder together with `dataset.csv`, or extract them with the script in Part C.


## B.1 `config.py`

All settings: paths, partitions, representation, detector, noise, grids, statistics, seeds.

```python
"""Experiment configuration (Sections 3-5 and Appendix H of the paper)."""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
DATA_PATH = Path("dataset.csv")          # DAIGT V2 Train Dataset, 44,868 rows
OUT_DIR = Path("results")
CACHE_DIR = Path("cache")                # cached feature matrices per split / fold

# SHA-256 printed in the Data Availability Statement. A copy with identical
# content but different bytes (e.g. re-saved) gives another hash; data.py only warns.
EXPECTED_SHA256 = "f0c812600ff4f22a11e497816ff3bf88776e570117d355d2c5646cacc65e565c"

# ----------------------------------------------------------------------------- partitions
N_SPLITS = 5                 # split s = 1..5 uses seed s-1  (Appendix H)
SPLIT_SEEDS = [0, 1, 2, 3, 4]
TEST_SIZE = 0.20             # 8974 test essays
VAL_SIZE = 0.10              # 10% of the remainder -> 3590 validation, 32,304 training

# ----------------------------------------------------------------------------- representation (Section 4.2)
TFIDF_PARAMS = dict(
    max_features=30_000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=3,
    stop_words="english",
)
SVD_DIM = 300                # + intercept -> d = 301

# ----------------------------------------------------------------------------- detector (Section 4.3)
LAMBDA = 1e-3                # L2 strength, intercept unpenalised
PGTOL = 1e-10                # L-BFGS-B projected-gradient tolerance
MAXITER = 20_000

# ----------------------------------------------------------------------------- noise (Section 5)
NOISE_RATE = 0.05                                    # k = 1615
NOISE_SWEEP = [0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
STRUCTURED_CONDITIONS = [                            # order of Section 5 -> index j
    "ai_to_human",
    "human_to_ai",
    "source_concentrated",
    "prompt_concentrated",
    "instance_dependent",
]
STRUCTURED_J_OFFSET = 0      # j = position in the list above + offset (paper: "index of the condition")
CONCENTRATED_SOURCE = "mistral7binstruct_v2"
CONCENTRATED_PROMPT = "Car-free cities"

# ----------------------------------------------------------------------------- Newton variants
NEWTON_STEPS = [1, 2, 3, 5]

# ----------------------------------------------------------------------------- heuristic baselines (Section 4.6, Appendix B)
GA_FIRST_VERSION = dict(lr=0.05, steps=15)
GA_GRID = dict(lr=[0.01, 0.03, 0.1, 0.3, 1, 3, 10], steps=[1, 3, 10, 30, 100])
NEGGRAD_GRID = dict(lr=[0.3, 1, 3], steps=[30, 100, 300], alpha=[0.01, 0.05, 0.2])
RETAIN_FT_GRID = dict(lr=[1, 3, 10], steps=[10, 30, 100, 300])
FORGET_FT_GRID = dict(lr=[0.01, 0.03, 0.1, 0.3, 1, 3, 10], steps=[1, 3, 10, 30, 100, 300])

# ----------------------------------------------------------------------------- statistics (Section 4.8)
ALPHA = 0.05
CI_LEVEL = 0.90              # 90% score interval <-> TOST at 5%
MARGINS_PP = [0.25, 0.10]    # equivalence margins in percentage points
EXACT_MCNEMAR_BELOW = 25     # exact binomial McNemar if b + c < 25

# ----------------------------------------------------------------------------- membership inference (Section 4.8)
MIA_N_SHADOWS = 64
MIA_SHADOW_SEED = 123
MIA_TARGET_SEEDS = [1000, 1001, 1002, 1003, 1004]

# ----------------------------------------------------------------------------- certification (Sections 4.5, 6.10, App. A/F)
CERT_DELTA = 1e-5
CERT_SIGMAS = [0, 1, 10, 100, 1000, 10_000]
CERT_SEED = 7
CERT_GAMMA = 0.25                         # conservative constant used for beta
CERT_GAMMA_TIGHT = 1.0 / (6 * 3 ** 0.5) / 2   # gamma/2 with gamma = max|psi'| = 1/(6 sqrt 3)
CERT_BATCH_SIZES = [1, 4, 16, 64, 256, 1024, 1615]
CERT_BATCH_SIGMA = 10
SEQUENTIAL_DIVISORS = [1, 4, 16, 62]       # batch size m = round(k / divisor): 1615, 404, 101, 26 for k = 1615

# ----------------------------------------------------------------------------- held-out evaluation (Section 5)
HELDOUT_SEED_BASE = 30_000
GENERATOR_FAMILIES = {
    "GPT": ["chat_gpt_moth", "radekgpt4"],
    "Llama-2": ["llama2_chat", "llama_70b_v1", "NousResearch/Llama-2-7b-chat-hf"],
    "Mistral-7B": ["mistral7binstruct_v1", "mistral7binstruct_v2",
                   "mistralai/Mistral-7B-Instruct-v0.1"],
    "Falcon-180B": ["falcon_180b_v1"],
    "PaLM": ["kingki19_palm", "palm-text-bison1"],
    "Claude": ["darragh_claude_v6", "darragh_claude_v7"],
    "Cohere": ["cohere-command"],
}
# "Undocumented" = radek_500 and the three AI-labelled train_essays rows; always kept in training.

# ----------------------------------------------------------------------------- timing (Section 6.11, App. G)
TIMING_DIMS = [100, 300, 1000]            # SVD dims -> d = 101, 301, 1001
TIMING_NS = [4000, 8000, 16_000, 32_304]
TIMING_REPS = 5
TIMING_REPS_COLD = 3
UPDATE_TIMING_REPS = 3                    # medians of three in the main runs

# ----------------------------------------------------------------------------- near duplicates (Section 3)
NEARDUP_THRESHOLDS = [0.90, 0.99]

# ----------------------------------------------------------------------------- quick mode (smoke test only)
# `python run.py --quick ...` sets NSU_QUICK=1 before anything is imported. It subsamples the corpus and shrinks
# every expensive setting so that the whole pipeline runs in minutes. Its numbers are NOT the paper's numbers.
import os as _os

QUICK = _os.environ.get("NSU_QUICK") == "1"
QUICK_ROWS = 6000
if QUICK:
    OUT_DIR, CACHE_DIR = Path("results_quick"), Path("cache_quick")
    TFIDF_PARAMS = dict(TFIDF_PARAMS, max_features=5000)
    SVD_DIM = 50
    NOISE_SWEEP = [0.02, 0.05]
    MIA_N_SHADOWS = 8
    MIA_TARGET_SEEDS = MIA_TARGET_SEEDS[:2]
    CERT_SIGMAS = [0, 1, 10]
    TIMING_DIMS, TIMING_NS = [20, 50], [1000, 2000]
    SPLIT_SEEDS = [0, 1, 2]
```

## B.2 `data.py`

Loading and checksum, Table 1 composition, five repeated splits, LOGO/LOPO folds.

```python
"""Loading DAIGT V2, checksum, composition tables and the five repeated splits (Section 3, App. D/H)."""
import hashlib
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_dataset(path=C.DATA_PATH, check=True):
    """Return the corpus with an added +/-1 label column `y` and a `family` column."""
    if check:
        digest = sha256(path)
        if digest != C.EXPECTED_SHA256:
            warnings.warn(f"SHA-256 of {path} is {digest}, the paper lists {C.EXPECTED_SHA256}. "
                          "Content checks below still apply.")
    df = pd.read_csv(path)
    assert list(df.columns) == ["text", "label", "prompt_name", "source", "RDizzl3_seven"]
    df["y"] = 2 * df["label"].astype(int) - 1            # 0 human -> -1, 1 AI -> +1
    df["family"] = assign_family(df)
    return df


def assign_family(df):
    fam = pd.Series("Human", index=df.index)
    for name, sources in C.GENERATOR_FAMILIES.items():
        fam[df["source"].isin(sources)] = name
    undocumented = (df["source"] == "radek_500") | ((df["source"] == "train_essays") & (df["label"] == 1))
    fam[undocumented] = "Undocumented"
    return fam


def composition(df):
    """Table 1 and the basic facts of Section 3."""
    facts = dict(
        rows=len(df),
        human=int((df.label == 0).sum()),
        ai=int((df.label == 1).sum()),
        prompts=df.prompt_name.nunique(),
        sources=df.source.nunique(),
        missing=int(df.isna().sum().sum()),
        duplicate_texts=int(df.text.duplicated().sum()),
    )
    by_source = df.groupby(["family", "source", "label"]).size().rename("essays").reset_index()
    by_family = df.groupby("family").size().rename("essays").reset_index()
    return facts, by_source, by_family


def make_split(df, seed):
    """Label-stratified 80/20 train/test, then 90/10 train/val of the training part (same seed).

    Returns integer index arrays (positions in df) for train, val and test.
    """
    idx = np.arange(len(df))
    y = df["label"].to_numpy()
    tr_full, te = train_test_split(idx, test_size=C.TEST_SIZE, stratify=y, random_state=seed)
    tr, va = train_test_split(tr_full, test_size=C.VAL_SIZE, stratify=y[tr_full], random_state=seed)
    return tr, va, te


def partition_tables(df, split):
    """Tables D1 and D2: essays per source and per prompt in each partition."""
    tr, va, te = split
    part = pd.Series("", index=df.index)
    part.iloc[tr], part.iloc[va], part.iloc[te] = "Train", "Val.", "Test"
    d1 = pd.crosstab(df["source"], part)[["Train", "Val.", "Test"]]
    d2 = pd.crosstab(df["prompt_name"], part)[["Train", "Val.", "Test"]]
    return d1, d2


def logo_fold(df, family, fold_index):
    """Leave-one-generator-family-out: AI essays of `family` + 20% of human essays form the test set."""
    rng_seed = C.HELDOUT_SEED_BASE + fold_index
    human = np.where(df["label"].to_numpy() == 0)[0]
    h_tr, h_te = train_test_split(human, test_size=0.20, random_state=rng_seed)
    held_ai = np.where(df["family"].to_numpy() == family)[0]
    other_ai = np.where((df["label"].to_numpy() == 1) & (df["family"].to_numpy() != family))[0]
    train_full = np.concatenate([h_tr, other_ai])
    test = np.concatenate([h_te, held_ai])
    y = df["label"].to_numpy()
    tr, va = train_test_split(train_full, test_size=C.VAL_SIZE, stratify=y[train_full],
                              random_state=rng_seed)
    return tr, va, test, rng_seed


def lopo_fold(df, prompt, fold_index):
    """Leave-one-prompt-out: every essay of `prompt` forms the test set."""
    rng_seed = C.HELDOUT_SEED_BASE + fold_index
    is_p = df["prompt_name"].to_numpy() == prompt
    test = np.where(is_p)[0]
    train_full = np.where(~is_p)[0]
    y = df["label"].to_numpy()
    tr, va = train_test_split(train_full, test_size=C.VAL_SIZE, stratify=y[train_full],
                              random_state=rng_seed)
    return tr, va, test, rng_seed
```

## B.3 `features.py`

Frozen TF-IDF → SVD → L2 → standardise → intercept representation.

```python
"""Frozen, label-independent representation: TF-IDF -> truncated SVD -> L2 norm -> standardise -> [x, 1]
(Section 4.2). Fitted on the training texts only, never on labels."""
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import Normalizer, StandardScaler

import config as C


class Representation:
    def __init__(self, svd_dim=C.SVD_DIM, seed=0, tfidf_params=None):
        self.tfidf = TfidfVectorizer(**(tfidf_params or C.TFIDF_PARAMS))
        self.svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
        self.norm = Normalizer(norm="l2")
        self.scaler = StandardScaler()
        self.fit_seconds = None

    def fit(self, texts):
        t0 = time.perf_counter()
        T = self.tfidf.fit_transform(texts)
        Z = self.svd.fit_transform(T)
        Z = self.norm.fit_transform(Z)
        self.scaler.fit(Z)
        self.fit_seconds = time.perf_counter() - t0
        return self

    def transform_tfidf(self, texts):
        return self.tfidf.transform(texts)              # L2-normalised sparse rows

    def transform(self, texts, add_intercept=True):
        Z = self.scaler.transform(self.norm.transform(self.svd.transform(self.tfidf.transform(texts))))
        if add_intercept:
            Z = np.hstack([Z, np.ones((Z.shape[0], 1))])
        return Z

    @property
    def vocabulary(self):
        return self.tfidf.vocabulary_

    @property
    def idf(self):
        return self.tfidf.idf_


def split_features(df, split, seed, svd_dim=C.SVD_DIM, cache_key=None):
    """Fit the representation on the training texts of a split; return X_train, X_val, X_test, rep.

    Feature matrices are cached as .npz under CACHE_DIR when `cache_key` is given. The fitted
    Representation object itself is only returned when it was fitted in this call (None on cache hit).
    """
    tr, va, te = split
    path = Path(C.CACHE_DIR) / f"{cache_key}.npz" if cache_key else None
    if path is not None and path.exists():
        z = np.load(path)
        return z["Xtr"], z["Xva"], z["Xte"], None
    texts = df["text"].to_numpy()
    rep = Representation(svd_dim=svd_dim, seed=seed).fit(texts[tr])
    Xtr, Xva, Xte = rep.transform(texts[tr]), rep.transform(texts[va]), rep.transform(texts[te])
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, Xtr=Xtr, Xva=Xva, Xte=Xte)
    return Xtr, Xva, Xte, rep
```

## B.4 `detector.py`

L2 logistic regression with unpenalised intercept: objective, gradient, Hessian, L-BFGS-B fit.

```python
"""L2-regularised logistic regression with an unpenalised intercept (Section 4.3, Equation 1).

Mean form:  J_D(theta) = 1/n sum_i log(1 + exp(-y_i x_i^T theta)) + lam/2 ||R theta||^2   (+ b^T theta / n)
Labels are +/-1; the last coordinate of theta is the intercept (feature column of ones).
The optional linear term b^T theta (sum form) is the objective perturbation of Guo et al. (Section 4.5).
"""
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import config as C


def reg_mask(d):
    r = np.ones(d)
    r[-1] = 0.0                      # intercept not penalised
    return r


def objective(theta, X, y, lam=C.LAMBDA, b=None):
    """Mean-form value and gradient."""
    n = X.shape[0]
    z = y * (X @ theta)
    r = reg_mask(theta.size)
    f = np.logaddexp(0.0, -z).mean() + 0.5 * lam * np.sum((r * theta) ** 2)
    g = -(X.T @ (y * expit(-z))) / n + lam * r * theta
    if b is not None:
        f += b @ theta / n
        g = g + b / n
    return f, g


def gradient(theta, X, y, lam=C.LAMBDA, b=None):
    return objective(theta, X, y, lam, b)[1]


def example_grads_sum(theta, X, y):
    """sum_i grad l_i(theta) of the *unregularised* loss, l_i = log(1 + exp(-y_i x_i^T theta))."""
    z = y * (X @ theta)
    return -(X.T @ (y * expit(-z)))


def curvature(theta, X):
    p = expit(X @ theta)
    return p * (1.0 - p)             # sigma(z)(1 - sigma(z)); label independent


def hessian_sum(theta, X):
    """sum_i sigma'_i x_i x_i^T (unregularised, sum form). This is what is cached at training time."""
    s = curvature(theta, X)
    return (X * s[:, None]).T @ X


def hessian(theta, X, lam=C.LAMBDA):
    """Mean-form Hessian H_D(theta) = 1/n sum sigma' x x^T + lam R."""
    return hessian_sum(theta, X) / X.shape[0] + lam * np.diag(reg_mask(theta.size))


@dataclass
class FitResult:
    theta: np.ndarray
    nit: int
    seconds: float
    grad_norm: float


def fit(X, y, lam=C.LAMBDA, theta0=None, b=None, pgtol=C.PGTOL, maxiter=C.MAXITER):
    """L-BFGS-B to a projected-gradient tolerance of 1e-10 (cold start from zero unless theta0 given)."""
    x0 = np.zeros(X.shape[1]) if theta0 is None else np.array(theta0, dtype=float)
    t0 = time.perf_counter()
    res = minimize(objective, x0, args=(X, y, lam, b), jac=True, method="L-BFGS-B",
                   options=dict(gtol=pgtol, ftol=0.0, maxiter=maxiter, maxcor=20))
    secs = time.perf_counter() - t0
    gn = float(np.linalg.norm(gradient(res.x, X, y, lam, b)))
    return FitResult(res.x, int(res.nit), secs, gn)


def decision(theta, X):
    return X @ theta


def predict(theta, X):
    """+/-1 predictions."""
    return np.where(X @ theta >= 0.0, 1, -1)


def predict_proba(theta, X):
    """P(AI) for every row."""
    return expit(X @ theta)


def log_loss(theta, X, y):
    return float(np.logaddexp(0.0, -y * (X @ theta)).mean())
```

## B.5 `unlearning.py`

Newton deletion (Eq. 2), Newton correction (Eq. 3), cached Hessian, multi-step and diagonal variants.

```python
"""Newton-step unlearning (Section 4.4, Appendix A).

Deletion   (Eq. 2):  theta^- = theta* + H_{D\\S}(theta*)^{-1} [k lam R theta* + sum_{i in S} grad l_i(theta*)] / (n - k)
Correction (Eq. 3):  theta~  = theta* - H_D(theta*)^{-1} 1/n sum_{i in S} [grad l(x_i, y~_i) - grad l(x_i, y_i)]
                     (for label flips this is theta* + H_D^{-1} 1/n sum_{i in S} y~_i x_i)
H_{D\\S} is obtained from the Hessian sum cached at training time by subtracting the k forget-set terms,
so the cached update touches no retained example and costs O(k d^2 + d^3).
"""
import time

import numpy as np
from scipy.linalg import solve

import config as C
from detector import example_grads_sum, gradient, hessian, hessian_sum, reg_mask


class HessianCache:
    """sum_{i in D} sigma'_i x_i x_i^T at the deployed parameters, built once at training time."""

    def __init__(self, theta, X):
        t0 = time.perf_counter()
        self.H_sum = hessian_sum(theta, X)
        self.seconds = time.perf_counter() - t0
        self.n = X.shape[0]
        self.theta = theta


def _solve(H, g, diagonal=False):
    if diagonal:                                   # influence-style diagonal approximation
        return g / np.diag(H)
    return solve(H, g, assume_a="pos")


def newton_delete(theta, X_S, y_S, cache, lam=C.LAMBDA, diagonal=False):
    """Equation (2) with the cached Hessian. y_S are the labels the model was trained on."""
    n, k = cache.n, X_S.shape[0]
    r = reg_mask(theta.size)
    H = (cache.H_sum - hessian_sum(theta, X_S)) / (n - k) + lam * np.diag(r)
    delta = k * lam * r * theta + example_grads_sum(theta, X_S, y_S)
    return theta + _solve(H, delta / (n - k), diagonal)


def newton_delete_uncached(theta, X_ret, X_S, y_S, lam=C.LAMBDA):
    """Equation (2) with the Hessian rebuilt from the retained data (the 'uncached'/'full' variant)."""
    n_ret, k = X_ret.shape[0], X_S.shape[0]
    r = reg_mask(theta.size)
    H = hessian(theta, X_ret, lam)
    delta = k * lam * r * theta + example_grads_sum(theta, X_S, y_S)
    return theta + _solve(H, delta / n_ret)


def newton_correct(theta, X_S, y_old, y_new, cache, lam=C.LAMBDA, diagonal=False):
    """Equation (3): remove-then-add Newton step; the cached Hessian is used unchanged."""
    n = cache.n
    H = cache.H_sum / n + lam * np.diag(reg_mask(theta.size))
    g = example_grads_sum(theta, X_S, y_new) - example_grads_sum(theta, X_S, y_old)
    return theta - _solve(H, g / n, diagonal)


def newton_iterations(theta, X_t, y_t, lam=C.LAMBDA, steps=1, b=None):
    """Further full Newton iterations on the target objective (needs a pass over the target set)."""
    out = []
    for _ in range(steps):
        H = hessian(theta, X_t, lam)
        theta = theta - solve(H, gradient(theta, X_t, y_t, lam, b), assume_a="pos")
        out.append(theta.copy())
    return out


def multi_step(theta_first, X_t, y_t, max_steps, lam=C.LAMBDA):
    """Return {1: theta_first, 2: ..., max_steps: ...}; step 1 is Eq. (2)/(3), later steps are full Newton."""
    thetas = {1: theta_first}
    if max_steps > 1:
        for s, th in enumerate(newton_iterations(theta_first, X_t, y_t, lam, max_steps - 1), start=2):
            thetas[s] = th
    return thetas


def residual(theta, X_t, y_t, lam=C.LAMBDA, b=None):
    """||grad J_t(theta)||_2 of the target objective in mean form (zero at the exact target)."""
    return float(np.linalg.norm(gradient(theta, X_t, y_t, lam, b)))
```

## B.6 `baselines.py`

Gradient ascent, NegGrad+, retain-set and forget-set fine-tuning with validation-log-loss tuning.

```python
"""Heuristic unlearning baselines (Section 4.6, Appendix B), tuned on the clean validation log-loss.

GA            : ascent on the mean forget-set loss under the training labels
NegGrad+      : descent on J_{D\\S} combined with ascent on the forget-set loss weighted by alpha
Retain FT     : full-batch gradient descent on J_{D\\S} from theta*
Forget FT     : descent on the mean forget-set loss under the corrected labels (correction analogue of GA)
"""
import itertools
import time

import numpy as np
import pandas as pd

import config as C
from detector import example_grads_sum, gradient, log_loss


def _forget_grad(theta, X_S, y_S):
    return example_grads_sum(theta, X_S, y_S) / X_S.shape[0]


def _direction(kind, theta, X_ret, y_ret, X_S, y_S, lam, alpha):
    """Return the descent direction g such that the update is theta <- theta - lr * g."""
    if kind == "ga":
        return -_forget_grad(theta, X_S, y_S)
    if kind == "neggrad":
        return gradient(theta, X_ret, y_ret, lam) - alpha * _forget_grad(theta, X_S, y_S)
    if kind == "retain_ft":
        return gradient(theta, X_ret, y_ret, lam)
    if kind == "forget_ft":                       # y_S are the corrected labels here
        return _forget_grad(theta, X_S, y_S)
    raise ValueError(kind)


def run(kind, theta0, lr, steps, X_ret=None, y_ret=None, X_S=None, y_S=None,
        lam=C.LAMBDA, alpha=0.0, checkpoints=None):
    """Full-batch gradient path. Returns the final theta, or {step: theta} if checkpoints are given."""
    theta = theta0.copy()
    snaps = {}
    wanted = set(checkpoints or [])
    for t in range(1, steps + 1):
        theta = theta - lr * _direction(kind, theta, X_ret, y_ret, X_S, y_S, lam, alpha)
        if not np.all(np.isfinite(theta)):
            break
        if t in wanted:
            snaps[t] = theta.copy()
    return snaps if checkpoints else theta


GRIDS = {"ga": C.GA_GRID, "neggrad": C.NEGGRAD_GRID,
         "retain_ft": C.RETAIN_FT_GRID, "forget_ft": C.FORGET_FT_GRID}


def tune(kind, theta0, X_val, y_val, X_ret=None, y_ret=None, X_S=None, y_S=None,
         lam=C.LAMBDA, theta_target=None):
    """Grid search on the clean validation log-loss (what a practitioner can compute).

    Returns (best config dict, best theta, grid table). The distance to `theta_target` is recorded
    for analysis only (Appendix B) and is never used for selection.
    """
    grid = GRIDS[kind]
    alphas = grid.get("alpha", [0.0])
    rows, best = [], None
    t0 = time.perf_counter()
    for lr, alpha in itertools.product(grid["lr"], alphas):
        snaps = run(kind, theta0, lr, max(grid["steps"]), X_ret, y_ret, X_S, y_S, lam, alpha,
                    checkpoints=grid["steps"])
        for steps in grid["steps"]:
            th = snaps.get(steps)
            vl = log_loss(th, X_val, y_val) if th is not None else np.inf
            dist = (float(np.linalg.norm(th - theta_target))
                    if (th is not None and theta_target is not None) else np.nan)
            rows.append(dict(method=kind, lr=lr, alpha=alpha, steps=steps, val_logloss=vl, dist_to_target=dist))
            if th is not None and np.isfinite(vl) and (best is None or vl < best[0]):
                best = (vl, dict(lr=lr, alpha=alpha, steps=steps), th)
    table = pd.DataFrame(rows)
    table["search_seconds"] = time.perf_counter() - t0
    return best[1], best[2], table


def timed_rerun(kind, theta0, cfg, reps=C.UPDATE_TIMING_REPS, **data):
    """Median wall-clock of the selected configuration (search time excluded, as in Table 3)."""
    times, theta = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        theta = run(kind, theta0, cfg["lr"], cfg["steps"], alpha=cfg.get("alpha", 0.0), **data)
        times.append(time.perf_counter() - t0)
    return theta, float(np.median(times))
```

## B.7 `noise.py`

Uniform and structured label-noise generators.

```python
"""Label-noise generators (Section 5, seeds as in Appendix H).

Every function returns the positions S (within the training partition) whose labels are wrong.
Corrupted labels are y_noisy = y_clean with S flipped; the verified (corrected) labels are y_clean[S].
"""
import numpy as np

import config as C


def flip(y, S):
    y2 = y.copy()
    y2[S] = -y2[S]
    return y2


def uniform(n, rate, split_seed):
    """Flip round(r n) labels drawn without replacement, RandomState(10000 (s-1) + round(1000 r))."""
    k = int(round(rate * n))
    rng = np.random.RandomState(10_000 * split_seed + int(round(1000 * rate)))
    return np.sort(rng.choice(n, size=k, replace=False))


def structured_seed(condition, split_seed):
    j = C.STRUCTURED_CONDITIONS.index(condition) + C.STRUCTURED_J_OFFSET
    return 20_000 + 100 * split_seed + j


def class_conditional(y, from_label, k, seed):
    """AI -> human (from_label=+1) or human -> AI (from_label=-1): only that class is relabelled."""
    pool = np.where(y == from_label)[0]
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(pool, size=k, replace=False))


def source_concentrated(sources, y, source=C.CONCENTRATED_SOURCE):
    """Every training essay of one generator source relabelled human (k = size of that source)."""
    return np.where((sources == source) & (y == 1))[0]


def prompt_concentrated(prompts, k, seed, prompt=C.CONCENTRATED_PROMPT):
    """k errors drawn only from essays of one prompt (both directions, labels flipped)."""
    pool = np.where(prompts == prompt)[0]
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(pool, size=min(k, pool.size), replace=False))


def instance_dependent(X, theta_clean, k):
    """The k essays closest to the clean model's decision boundary (annotator confusion)."""
    return np.sort(np.argsort(np.abs(X @ theta_clean))[:k])


def make_structured(condition, y, X, sources, prompts, split_seed, theta_clean, k):
    seed = structured_seed(condition, split_seed)
    if condition == "ai_to_human":
        return class_conditional(y, +1, k, seed)
    if condition == "human_to_ai":
        return class_conditional(y, -1, k, seed)
    if condition == "source_concentrated":
        return source_concentrated(sources, y)
    if condition == "prompt_concentrated":
        return prompt_concentrated(prompts, k, seed)
    if condition == "instance_dependent":
        return instance_dependent(X, theta_clean, k)
    raise ValueError(condition)
```

## B.8 `metrics.py`

Detection, fidelity and residual-memorisation measures.

```python
"""Evaluation measures (Section 4.8): detection, fidelity to the exact target, residual memorisation."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from detector import predict, predict_proba
from unlearning import residual


def detection(theta, X, y):
    """Accuracy, and precision/recall/F1 for the AI class (+1), ROC AUC."""
    pred = predict(theta, X)
    prob = predict_proba(theta, X)
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, pos_label=1, zero_division=0),
        recall=recall_score(y, pred, pos_label=1, zero_division=0),
        f1=f1_score(y, pred, pos_label=1, zero_division=0),
        auc=roc_auc_score(y, prob) if np.unique(y).size == 2 else np.nan,
    )


def corrupted_label_confidence(theta, X_S, y_wrong):
    """Mean predicted probability of the wrong training label over S (CC in Table 3)."""
    p_ai = predict_proba(theta, X_S)
    return float(np.mean(np.where(y_wrong == 1, p_ai, 1.0 - p_ai)))


def fidelity(theta, theta_t, X_test, X_t, y_t, X_S, y_wrong, lam):
    """Distance, residual, test disagreement and forget-set agreement with the exact target theta_t."""
    return dict(
        param_dist=float(np.linalg.norm(theta - theta_t)),
        residual=residual(theta, X_t, y_t, lam),
        disagreement=float(np.mean(predict(theta, X_test) != predict(theta_t, X_test))),
        forget_agreement=float(np.mean(predict(theta, X_S) == predict(theta_t, X_S))),
        corrupted_conf=corrupted_label_confidence(theta, X_S, y_wrong),
    )


def gap_closed(theta, theta_noisy, theta_t):
    """100 (1 - ||theta - theta_t|| / ||theta* - theta_t||)  (Figure 1)."""
    return 100.0 * (1.0 - np.linalg.norm(theta - theta_t) / np.linalg.norm(theta_noisy - theta_t))


def group_accuracy(theta, X, y, mask):
    return float(np.mean(predict(theta, X[mask]) == y[mask])) if mask.any() else np.nan


def group_recall(theta, X, y, mask):
    m = mask & (y == 1)
    return float(np.mean(predict(theta, X[m]) == 1)) if m.any() else np.nan
```

## B.9 `stats.py`

McNemar, Tango score interval, score-based TOST, Holm; also a CLI for b, c, N.

```python
"""Paired statistics against the exact target (Section 4.8, Appendix C).

b = test essays the method classifies correctly and the target does not; c = the reverse; N = test size.
- McNemar: exact binomial when b + c < 25, chi-square with continuity correction otherwise.
- Paired accuracy difference D = (b - c)/N with a 90% Tango score interval {D0 : |Z(D0)| <= z_0.95}.
- TOST equivalence with the same score statistic: p = max(1 - Phi(Z(-Dm)), Phi(Z(Dm))).
- Holm adjustment within a family = the five repetitions of one method in one experiment.

Run as a script to compute everything from b, c and N:
    python stats.py --b 4 --c 17 --N 8974
"""
import argparse

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest, chi2, norm
from statsmodels.stats.multitest import multipletests

import config as C


def discordant(pred_method, pred_target, y):
    cm, ct = pred_method == y, pred_target == y
    return int(np.sum(cm & ~ct)), int(np.sum(~cm & ct)), int(y.size)


def mcnemar(b, c):
    if b + c == 0:
        return 1.0, "Exact"
    if b + c < C.EXACT_MCNEMAR_BELOW:
        return float(binomtest(b, b + c, 0.5).pvalue), "Exact"
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return float(chi2.sf(stat, df=1)), "chi2"


def tango_z(b, c, N, d0):
    """Score statistic of Tango (1998), Equation (4)."""
    B = -(b + c) + (2 * N - b + c) * d0
    Cc = -c * d0 * (1 - d0)
    q = (-B + np.sqrt(max(B * B - 8 * N * Cc, 0.0))) / (4 * N)
    num = b - c - N * d0
    var = N * (2 * q + d0 * (1 - d0))
    if abs(num) < 1e-12:
        return 0.0
    if var <= 0:
        return np.inf if num > 0 else -np.inf
    return num / np.sqrt(var)


def tango_ci(b, c, N, level=C.CI_LEVEL):
    """Score interval of the paired difference, as proportions. Z(d0) decreases in d0."""
    z = norm.ppf(1 - (1 - level) / 2)
    d_hat = (b - c) / N
    eps = 1e-12
    lo = brentq(lambda d: tango_z(b, c, N, d) - z, -1 + eps, d_hat) if tango_z(b, c, N, -1 + eps) > z else -1.0
    hi = brentq(lambda d: tango_z(b, c, N, d) + z, d_hat, 1 - eps) if tango_z(b, c, N, 1 - eps) < -z else 1.0
    return lo, hi


def tost_p(b, c, N, margin):
    """Two one-sided tests based on the score statistic; margin as a proportion."""
    return float(max(1 - norm.cdf(tango_z(b, c, N, -margin)), norm.cdf(tango_z(b, c, N, margin))))


def paired_summary(b, c, N):
    p_mcn, test = mcnemar(b, c)
    lo, hi = tango_ci(b, c, N)
    out = dict(b=b, c=c, N=N, test=test, p_mcnemar=p_mcn,
               delta_pp=100 * (b - c) / N, ci_lo_pp=100 * lo, ci_hi_pp=100 * hi)
    for m in C.MARGINS_PP:
        out[f"p_tost_{m:g}pp"] = tost_p(b, c, N, m / 100)
    return out


def holm(pvals):
    return multipletests(np.asarray(pvals, float), alpha=C.ALPHA, method="holm")[1]


def add_holm(df, family_cols=("experiment", "target", "method")):
    """Holm-adjust McNemar and TOST p-values within each family (the five splits of one method)."""
    df = df.copy()
    pcols = ["p_mcnemar"] + [c for c in df.columns if c.startswith("p_tost_")]
    for col in pcols:
        df[col + "_holm"] = df.groupby(list(family_cols))[col].transform(lambda s: holm(s.values))
    df["mcnemar_sig"] = df["p_mcnemar_holm"] < C.ALPHA
    for m in C.MARGINS_PP:
        df[f"equiv_{m:g}pp"] = df[f"p_tost_{m:g}pp_holm"] < C.ALPHA
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, required=True)
    ap.add_argument("--c", type=int, required=True)
    ap.add_argument("--N", type=int, default=8974)
    a = ap.parse_args()
    for k, v in paired_summary(a.b, a.c, a.N).items():
        print(f"{k:>16}: {v}")


if __name__ == "__main__":
    main()
```

## B.10 `mia.py`

Likelihood-ratio membership attack (LiRA) with shadow models.

```python
"""Per-example likelihood-ratio membership attack (LiRA, Carlini et al. 2022), Section 4.8 / 6.8.

Shadows : 64 detectors trained on the retained set plus an independent random half of the corrupted set S,
          using the corrupted labels.
Statistic: the logit of the corrupted label, y_i x_i^T theta.
Scores  : Gaussians fitted per example to its IN and OUT shadow statistics, with variances pooled across
          examples (fixed-variance LiRA), give a per-example log likelihood ratio.
Targets : five models on retained + fresh random half S_in of S; attacked before unlearning and after each
          method removes S_in. Members = S_in, non-members = S \\ S_in. AUC 0.5 = indistinguishable.
"""
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve

import config as C
from detector import fit


def logit_stat(theta, X_S, y_wrong):
    return y_wrong * (X_S @ theta)


def train_shadows(X_ret, y_ret, X_S, y_wrong, lam=C.LAMBDA, n_shadows=C.MIA_N_SHADOWS,
                  seed=C.MIA_SHADOW_SEED, theta_init=None):
    rng = np.random.RandomState(seed)
    k = X_S.shape[0]
    stats = np.empty((n_shadows, k))
    member = np.zeros((n_shadows, k), dtype=bool)
    for j in range(n_shadows):
        half = rng.choice(k, size=k // 2, replace=False)
        member[j, half] = True
        X = np.vstack([X_ret, X_S[half]])
        y = np.concatenate([y_ret, y_wrong[half]])
        th = fit(X, y, lam, theta0=theta_init).theta       # warm start only speeds up a convex fit
        stats[j] = logit_stat(th, X_S, y_wrong)
    return stats, member


class LiRA:
    def __init__(self, shadow_stats, shadow_member):
        s, m = shadow_stats, shadow_member
        cnt_in, cnt_out = m.sum(0), (~m).sum(0)
        self.mu_in = np.where(cnt_in > 0, (s * m).sum(0) / np.maximum(cnt_in, 1), np.nan)
        self.mu_out = np.where(cnt_out > 0, (s * ~m).sum(0) / np.maximum(cnt_out, 1), np.nan)
        res_in = (s - self.mu_in)[m]
        res_out = (s - self.mu_out)[~m]
        self.sd_in = float(np.sqrt(np.mean(res_in ** 2)))
        self.sd_out = float(np.sqrt(np.mean(res_out ** 2)))

    def score(self, stat):
        return (norm.logpdf(stat, self.mu_in, self.sd_in)
                - norm.logpdf(stat, self.mu_out, self.sd_out))


def attack_metrics(scores, is_member, fpr_level=0.01):
    ok = np.isfinite(scores)
    auc = roc_auc_score(is_member[ok], scores[ok])
    fpr, tpr, _ = roc_curve(is_member[ok], scores[ok])
    tpr_at = float(np.interp(fpr_level, fpr, tpr))
    return dict(auc=float(auc), tpr_at_1pct_fpr=tpr_at)
```

## B.11 `certification.py`

Residual bound β, (ε, δ) calculation, batch-size table, sequential removal.

```python
"""Illustrative certified-removal calculation (Sections 4.5, 6.10; Appendices A and F).

Objective perturbation:  L_b(theta; D) = sum_i l_i + lam n/2 ||R theta||^2 + b^T theta,  b ~ N(0, sigma^2 I).
Data-dependent residual bound (sum form):  beta = gamma ||X||_2 ||X v||_4^2,  v = Newton step,
with gamma = 1/4 (conservative, as reported) or gamma_tight = (1/(6 sqrt 3))/2.
||X||_2 is computed exactly as sqrt(lambda_max(X_D^T X_D)) on the full training matrix (upper bound for X_{D\\S}).
(epsilon, delta):  epsilon = c beta / sigma,  c = sqrt(2 ln(1.5/delta)) ~ 4.88 for delta = 1e-5.
Deletion only; no certificate is claimed for label correction.
"""
import time

import numpy as np
from scipy.linalg import eigh, solve

import config as C
from detector import example_grads_sum, fit, hessian, predict, reg_mask
from unlearning import HessianCache, newton_delete


def c_const(delta=C.CERT_DELTA):
    return float(np.sqrt(2.0 * np.log(1.5 / delta)))


def spectral_norm_exact(X):
    """Largest singular value from the d x d Gram matrix (a rigorous value, unlike truncated SVD)."""
    G = X.T @ X
    return float(np.sqrt(eigh(G, eigvals_only=True, subset_by_index=[G.shape[0] - 1, G.shape[0] - 1])[0]))


def beta_bound(X_norm2, X_target, v, gamma=C.CERT_GAMMA):
    xv = X_target @ v
    return float(gamma * X_norm2 * np.sqrt(np.sum(xv ** 4)))      # ||Xv||_4^2 = sqrt(sum (x^T v)^4)


def sum_form_residual(theta, X, y, lam, b):
    """||grad L_b(theta; D)||_2 in sum form (exact residual, reported for reference only)."""
    n = X.shape[0]
    g = example_grads_sum(theta, X, y) + lam * n * reg_mask(theta.size) * theta
    if b is not None:
        g = g + b
    return float(np.linalg.norm(g))


def perturbation(sigma, d, seed=C.CERT_SEED):
    return sigma * np.random.RandomState(seed).standard_normal(d)


def sigma_table(Xtr, y_noisy, S, Xte, yte, lam=C.LAMBDA, sigmas=C.CERT_SIGMAS):
    """Upper part of Table 8: delete all of S in one Newton step for each sigma."""
    ret = np.setdiff1d(np.arange(Xtr.shape[0]), S)
    Xn = spectral_norm_exact(Xtr)
    cc = c_const()
    rows = []
    for sigma in sigmas:
        b = perturbation(sigma, Xtr.shape[1]) if sigma > 0 else None
        th = fit(Xtr, y_noisy, lam, b=b).theta
        cache = HessianCache(th, Xtr)
        th_new = newton_delete(th, Xtr[S], y_noisy[S], cache, lam)
        th_exact = fit(Xtr[ret], y_noisy[ret], lam, theta0=th, b=b).theta
        beta = beta_bound(Xn, Xtr[ret], th_new - th)
        res = sum_form_residual(th_new, Xtr[ret], y_noisy[ret], lam, b)
        acc = lambda t: float(np.mean(predict(t, Xte) == yte))
        rows.append(dict(sigma=sigma, acc_noisy=acc(th), acc_newton=acc(th_new), acc_exact=acc(th_exact),
                         beta=beta, eps_bound=(cc * beta / sigma) if sigma > 0 else np.inf,
                         exact_residual=res, eps_exact_residual=(cc * res / sigma) if sigma > 0 else np.inf,
                         X_spectral_norm=Xn))
    return rows


def batch_table(Xtr, y_noisy, S, lam=C.LAMBDA, sizes=C.CERT_BATCH_SIZES, sigma=C.CERT_BATCH_SIGMA,
                theta=None):
    """Lower part of Table 8: beta and epsilon when only the first m essays of S are removed.

    beta is computed on the unperturbed deployed model and epsilon is reported at sigma = 10.
    """
    th = fit(Xtr, y_noisy, lam).theta if theta is None else theta
    cache = HessianCache(th, Xtr)
    Xn = spectral_norm_exact(Xtr)
    cc = c_const()
    rows = []
    sizes = [m for m in sizes if m < len(S)] + [len(S)]       # the last row is the whole forget set
    for m in sizes:
        Sm = S[:m]
        ret = np.setdiff1d(np.arange(Xtr.shape[0]), Sm)
        v = newton_delete(th, Xtr[Sm], y_noisy[Sm], cache, lam) - th
        beta = beta_bound(Xn, Xtr[ret], v)
        beta_t = beta_bound(Xn, Xtr[ret], v, gamma=C.CERT_GAMMA_TIGHT)
        rows.append(dict(m=m, beta=beta, eps_sigma10=cc * beta / sigma, eps_tight=cc * beta_t / sigma))
    return rows


def sequential_removal(Xtr, y_noisy, S, Xte, yte, theta_del, lam=C.LAMBDA, divisors=C.SEQUENTIAL_DIVISORS):
    """Appendix F: remove S in sequential batches of size m, recomputing the Hessian on the current
    retained set at every step (Algorithm 1 of Guo et al.); per-step residual bounds add up."""
    th0 = fit(Xtr, y_noisy, lam).theta
    Xn = spectral_norm_exact(Xtr)
    rows = []
    for m in [max(1, int(round(len(S) / q))) for q in divisors]:
        th = th0.copy()
        alive = np.ones(Xtr.shape[0], dtype=bool)
        beta_acc, steps = 0.0, 0
        t0 = time.perf_counter()
        for start in range(0, len(S), m):
            B = S[start:start + m]
            alive[B] = False
            Xr = Xtr[alive]
            r = reg_mask(th.size)
            H = hessian(th, Xr, lam)
            delta = len(B) * lam * r * th + example_grads_sum(th, Xtr[B], y_noisy[B])
            v = solve(H, delta / Xr.shape[0], assume_a="pos")
            beta_acc += beta_bound(Xn, Xr, v)
            th = th + v
            steps += 1
        secs = time.perf_counter() - t0
        rows.append(dict(m=m, steps=steps, beta_accumulated=beta_acc,
                         dist_to_exact=float(np.linalg.norm(th - theta_del)),
                         accuracy=float(np.mean(predict(th, Xte) == yte)), seconds=secs))
    return rows
```

## B.12 `experiments.py`

Every experiment of Sections 3 and 6, writing CSV outputs.

```python
"""All experiments of Sections 3 and 6. Each exp_* function writes CSV files under OUT_DIR/<name>/."""
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedKFold

import baselines as BL
import config as C
import noise as NZ
from certification import batch_table, sequential_removal, sigma_table
from data import composition, logo_fold, lopo_fold, make_split, partition_tables
from detector import fit, log_loss, predict, predict_proba
from features import Representation, split_features
from metrics import detection, fidelity, gap_closed, group_accuracy, group_recall
from mia import LiRA, attack_metrics, logit_stat, train_shadows
from stats import add_holm, discordant, paired_summary
from unlearning import (HessianCache, newton_correct, newton_delete, newton_delete_uncached,
                        newton_iterations)


# ============================================================================ helpers
def outdir(name):
    p = C.OUT_DIR / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def timed(fn, reps=C.UPDATE_TIMING_REPS):
    ts, out = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts))


def summarise(df, keys, cols):
    g = df.groupby(keys, sort=False)[cols]
    mean, sd = g.mean(), g.std(ddof=1)
    out = mean.add_suffix("_mean").join(sd.add_suffix("_sd"))
    return out.reset_index()


@dataclass
class Ctx:
    Xtr: np.ndarray
    Xva: np.ndarray
    Xte: np.ndarray
    ytr: np.ndarray            # clean +/-1 labels
    yva: np.ndarray
    yte: np.ndarray
    meta_tr: pd.DataFrame      # source, prompt_name, family of training rows
    meta_te: pd.DataFrame
    seed: int


def make_ctx(df, tr, va, te, seed, cache_key):
    Xtr, Xva, Xte, _ = split_features(df, (tr, va, te), seed, cache_key=cache_key)
    y = df["y"].to_numpy()
    cols = ["source", "prompt_name", "family"]
    return Ctx(Xtr, Xva, Xte, y[tr], y[va], y[te],
               df.iloc[tr][cols].reset_index(drop=True), df.iloc[te][cols].reset_index(drop=True), seed)


def split_ctx(df, s):
    tr, va, te = make_split(df, s)
    return make_ctx(df, tr, va, te, s, cache_key=f"split{s}_d{C.SVD_DIM}")


# ============================================================================ core routine
FULL_SPEC = dict(warm=True, newton_del=[1, 2, 3, 5], diag_del=True, ga_first=True, ga_tuned=True,
                 neggrad=True, retain_ft=True, correction=True, newton_cor=[1, 2, 3, 5], diag_cor=True,
                 forget_ft=True, cross=True)


def run_condition(ctx, S, y_noisy, spec, extra=None, lam=C.LAMBDA):
    """Train the noisy detector, compute both exact targets and every requested update, evaluate all.

    S        : positions (in the training partition) to delete or relabel
    y_noisy  : labels the deployed model is trained on; correction flips the labels in S
    spec     : which methods to run (see FULL_SPEC)
    extra    : optional callable theta -> dict of additional per-model measures
    Returns (rows, predictions, grids, info).
    """
    X, Xte, yte = ctx.Xtr, ctx.Xte, ctx.yte
    n = X.shape[0]
    S = np.asarray(S, dtype=int)
    ret = np.setdiff1d(np.arange(n), S)
    XS, yS = X[S], y_noisy[S]
    y_cor = y_noisy.copy()
    y_cor[S] = -y_noisy[S]
    models, grids = [], {}

    noisy = fit(X, y_noisy, lam)
    th = noisy.theta
    cache = HessianCache(th, X)                          # built once "at training time"
    targets = {}

    # ---------------------------------------------------------------- deletion target
    dcold = fit(X[ret], y_noisy[ret], lam)
    targets["del"] = dict(theta=dcold.theta, X=X[ret], y=y_noisy[ret])
    models += [("del", "noisy", th, noisy.seconds), ("del", "exact_cold", dcold.theta, dcold.seconds)]
    if spec.get("warm"):
        w = fit(X[ret], y_noisy[ret], lam, theta0=th)
        models.append(("del", "exact_warm", w.theta, w.seconds))
    newton_del_thetas = {}
    if spec.get("newton_del"):
        t1, sec = timed(lambda: newton_delete(th, XS, yS, cache, lam))
        newton_del_thetas[1], secs, cur = t1, {1: sec}, t1
        for k in range(2, max(spec["newton_del"]) + 1):
            t0 = time.perf_counter()
            cur = newton_iterations(cur, X[ret], y_noisy[ret], lam, 1)[0]
            secs[k] = secs[k - 1] + time.perf_counter() - t0
            newton_del_thetas[k] = cur
        for k in spec["newton_del"]:
            models.append(("del", f"newton_{k}", newton_del_thetas[k], secs[k]))
    if spec.get("diag_del"):
        t, sec = timed(lambda: newton_delete(th, XS, yS, cache, lam, diagonal=True))
        models.append(("del", "diag_hessian", t, sec))
    data_del = dict(X_ret=X[ret], y_ret=y_noisy[ret], X_S=XS, y_S=yS, lam=lam)
    if spec.get("ga_first"):
        cfg = dict(C.GA_FIRST_VERSION)
        t, sec = BL.timed_rerun("ga", th, cfg, **data_del)
        models.append(("del", "ga_first_version", t, sec))
    for key, kind in [("ga_tuned", "ga"), ("neggrad", "neggrad"), ("retain_ft", "retain_ft")]:
        if spec.get(key):
            cfg, _, grid = BL.tune(kind, th, ctx.Xva, ctx.yva, theta_target=dcold.theta, **data_del)
            t, sec = BL.timed_rerun(kind, th, cfg, **data_del)
            grids[kind] = grid.assign(selected=lambda g, c=cfg: (g.lr == c["lr"]) & (g.steps == c["steps"])
                                      & (g.alpha == c.get("alpha", 0.0)))
            models.append(("del", f"{kind}_tuned", t, sec))

    # ---------------------------------------------------------------- correction target
    if spec.get("correction"):
        ccold = fit(X, y_cor, lam)
        targets["cor"] = dict(theta=ccold.theta, X=X, y=y_cor)
        models += [("cor", "noisy", th, noisy.seconds), ("cor", "exact_cold", ccold.theta, ccold.seconds)]
        if spec.get("warm"):
            w = fit(X, y_cor, lam, theta0=th)
            models.append(("cor", "exact_warm", w.theta, w.seconds))
        if spec.get("newton_cor"):
            t1, sec = timed(lambda: newton_correct(th, XS, yS, y_cor[S], cache, lam))
            thetas, secs, cur = {1: t1}, {1: sec}, t1
            for k in range(2, max(spec["newton_cor"]) + 1):
                t0 = time.perf_counter()
                cur = newton_iterations(cur, X, y_cor, lam, 1)[0]
                secs[k] = secs[k - 1] + time.perf_counter() - t0
                thetas[k] = cur
            for k in spec["newton_cor"]:
                models.append(("cor", f"newton_{k}", thetas[k], secs[k]))
        if spec.get("diag_cor"):
            t, sec = timed(lambda: newton_correct(th, XS, yS, y_cor[S], cache, lam, diagonal=True))
            models.append(("cor", "diag_hessian", t, sec))
        if spec.get("forget_ft"):
            data_cor = dict(X_S=XS, y_S=y_cor[S], lam=lam)
            cfg, _, grid = BL.tune("forget_ft", th, ctx.Xva, ctx.yva, theta_target=ccold.theta, **data_cor)
            t, sec = BL.timed_rerun("forget_ft", th, cfg, **data_cor)
            grids["forget_ft"] = grid.assign(selected=lambda g, c=cfg: (g.lr == c["lr"]) & (g.steps == c["steps"]))
            models.append(("cor", "forget_ft_tuned", t, sec))
        if spec.get("cross") and 1 in newton_del_thetas:       # deletion models vs the correction target
            models += [("cor", "newton_deletion_1", newton_del_thetas[1], np.nan),
                       ("cor", "exact_deletion", dcold.theta, dcold.seconds)]

    # ---------------------------------------------------------------- evaluation
    rows, preds = [], {}
    for target, method, theta, sec in models:
        T = targets[target]
        pm, pt = predict(theta, Xte), predict(T["theta"], Xte)
        b, c, N = discordant(pm, pt, yte)
        row = dict(target=target, method=method, k=int(S.size), seconds=sec,
                   val_logloss=log_loss(theta, ctx.Xva, ctx.yva))
        row.update(detection(theta, Xte, yte))
        row.update(fidelity(theta, T["theta"], Xte, T["X"], T["y"], XS, yS, lam))
        denom = np.linalg.norm(th - T["theta"])
        row["gap_closed"] = gap_closed(theta, th, T["theta"]) if denom > 0 else np.nan
        row.update(paired_summary(b, c, N))
        if extra is not None:
            row.update(extra(theta))
        rows.append(row)
        preds[f"{target}/{method}"] = pm
    info = dict(train_seconds=noisy.seconds, train_iters=noisy.nit, cache_seconds=cache.seconds,
                exact_del_iters=dcold.nit)
    return rows, preds, grids, info


def finish(rows, name, keys, holm_family=("condition", "target", "method")):
    df = pd.DataFrame(rows)
    df = add_holm(df, family_cols=list(holm_family))
    d = outdir(name)
    df.to_csv(d / "per_split.csv", index=False)
    num = [c for c in df.columns if df[c].dtype.kind in "fi" and c not in keys + ["split"]]
    summ = summarise(df, keys, num)
    counts = df.groupby(keys, sort=False)[["mcnemar_sig"] + [f"equiv_{m:g}pp" for m in C.MARGINS_PP]] \
        .sum().reset_index()
    summ = summ.merge(counts, on=keys)
    summ.to_csv(d / "summary.csv", index=False)
    return df, summ


# ============================================================================ Section 3
def exp_dataset(df):
    d = outdir("dataset")
    facts, by_source, by_family = composition(df)
    (d / "facts.json").write_text(json.dumps(facts, indent=2))
    by_source.to_csv(d / "table1_by_source.csv", index=False)
    by_family.to_csv(d / "table1_by_family.csv", index=False)
    for s in C.SPLIT_SEEDS:
        tr, va, te = make_split(df, s)
        d1, d2 = partition_tables(df, (tr, va, te))
        d1.to_csv(d / f"tableD1_sources_split{s}.csv")
        d2.to_csv(d / f"tableD2_prompts_split{s}.csv")
        print(f"split {s}: train {len(tr)}, val {len(va)}, test {len(te)}; "
              f"all prompts/sources present: {(d1.min(axis=1) > 0).all() and (d2.min(axis=1) > 0).all()}")
    print(facts)


def exp_neardup(df, split_seed=0):
    """Max TF-IDF cosine of every test essay to any training essay (first split)."""
    tr, va, te = make_split(df, split_seed)
    texts = df["text"].to_numpy()
    rep = Representation(seed=split_seed)
    rep.tfidf.fit(texts[tr])
    Ttr, Tte = rep.transform_tfidf(texts[tr]), rep.transform_tfidf(texts[te])
    best, arg = np.zeros(len(te)), np.zeros(len(te), dtype=int)
    for start in range(0, len(te), 500):
        sims = csr_matrix(Tte[start:start + 500] @ Ttr.T)
        best[start:start + 500] = sims.max(axis=1).toarray().ravel()
        arg[start:start + 500] = np.asarray(sims.argmax(axis=1)).ravel()
    lab, src = df["label"].to_numpy(), df["source"].to_numpy()
    out = pd.DataFrame(dict(test_pos=np.arange(len(te)), max_cos=best, label=lab[te], source=src[te],
                            neighbour_label=lab[tr][arg]))
    d = outdir("neardup")
    out.to_csv(d / "test_max_cosine.csv", index=False)
    rep_rows = []
    for thr in C.NEARDUP_THRESHOLDS:
        m = best >= thr
        rep_rows.append(dict(threshold=thr, n=int(m.sum()), share=float(m.mean()),
                             human=int((lab[te][m] == 0).sum()),
                             by_source=json.dumps(pd.Series(src[te][m]).value_counts().to_dict()),
                             different_label_neighbour=int((lab[te][m] != lab[tr][arg][m]).sum())))
    pd.DataFrame(rep_rows).to_csv(d / "summary.csv", index=False)
    # effect on accuracy, if the uniform experiment has been run
    pf = C.OUT_DIR / "uniform" / f"preds_split{split_seed}.npz"
    if pf.exists():
        P = np.load(pf)
        yte = df["y"].to_numpy()[te]
        keep = best < C.NEARDUP_THRESHOLDS[0]
        eff = [dict(model=k, acc_all=float(np.mean(P[k] == yte)), acc_without=float(np.mean(P[k][keep] == yte[keep])))
               for k in P.files]
        eff = pd.DataFrame(eff)
        eff["change_pp"] = 100 * (eff.acc_without - eff.acc_all)
        eff.to_csv(d / "accuracy_without_neardups.csv", index=False)
        print("max |accuracy change| without near-duplicates (pp):", eff.change_pp.abs().max())
    print(pd.DataFrame(rep_rows))


# ============================================================================ Sections 6.1-6.3
def exp_uniform(df):
    rows = []
    for s in C.SPLIT_SEEDS:
        ctx = split_ctx(df, s)
        S = NZ.uniform(len(ctx.ytr), C.NOISE_RATE, s)
        y_noisy = NZ.flip(ctx.ytr, S)
        XS, yS_true = ctx.Xtr[S], ctx.ytr[S]
        r, preds, grids, info = run_condition(
            ctx, S, y_noisy, FULL_SPEC,
            extra=lambda t: dict(pred_true_label_on_S=float(np.mean(predict(t, XS) == yS_true))))
        for x in r:
            x.update(split=s, condition="uniform_5pct")
        rows += r
        np.savez_compressed(outdir("uniform") / f"preds_split{s}.npz", **{k.replace("/", "__"): v for k, v in preds.items()})
        for kind, g in grids.items():
            g.to_csv(outdir("uniform") / f"appB_grid_{kind}_split{s}.csv", index=False)
        (outdir("uniform") / f"info_split{s}.json").write_text(json.dumps(info, indent=2))
        print(f"[uniform] split {s} done")
    df_rows, summ = finish(rows, "uniform", ["condition", "target", "method"])
    cols = ["target", "method", "accuracy_mean", "accuracy_sd", "f1_mean", "delta_pp_mean", "param_dist_mean",
            "residual_mean", "corrupted_conf_mean", "mcnemar_sig", "equiv_0.25pp", "equiv_0.1pp", "seconds_mean"]
    print(summ[cols].to_string(index=False))


# ============================================================================ Section 6.4
def exp_sweep(df):
    spec = dict(newton_del=[1, 2], ga_tuned=True)
    rows = []
    for s in C.SPLIT_SEEDS:
        ctx = split_ctx(df, s)
        for rate in C.NOISE_SWEEP:
            S = NZ.uniform(len(ctx.ytr), rate, s)
            r, _, _, _ = run_condition(ctx, S, NZ.flip(ctx.ytr, S), spec)
            for x in r:
                x.update(split=s, condition=f"rate_{rate:g}", rate=rate)
            rows += r
        print(f"[sweep] split {s} done")
    df_rows, summ = finish(rows, "noise_sweep", ["condition", "target", "method"])
    # Table 4 layout
    piv = []
    for rate in C.NOISE_SWEEP:
        sub = summ[summ.condition == f"rate_{rate:g}"].set_index("method")
        piv.append(dict(rate_pct=100 * rate, k=int(sub.loc["noisy", "k_mean"]),
                        exact_acc=sub.loc["exact_cold", "accuracy_mean"],
                        gap_noisy_pp=sub.loc["noisy", "delta_pp_mean"],
                        gap_newton1_pp=sub.loc["newton_1", "delta_pp_mean"],
                        gap_newton2_pp=sub.loc["newton_2", "delta_pp_mean"],
                        gap_ga_tuned_pp=sub.loc["ga_tuned", "delta_pp_mean"],
                        dist_newton1=sub.loc["newton_1", "param_dist_mean"],
                        dist_ga_tuned=sub.loc["ga_tuned", "param_dist_mean"],
                        ga_over_newton1=sub.loc["ga_tuned", "param_dist_mean"] / sub.loc["newton_1", "param_dist_mean"],
                        gap_closed_newton1_pct=sub.loc["newton_1", "gap_closed_mean"],
                        gap_closed_newton1_sd=sub.loc["newton_1", "gap_closed_sd"],
                        eq_newton1=int(sub.loc["newton_1", "equiv_0.25pp"]),
                        eq_newton2=int(sub.loc["newton_2", "equiv_0.25pp"])))
    t4 = pd.DataFrame(piv)
    t4.to_csv(outdir("noise_sweep") / "table4.csv", index=False)
    print(t4.to_string(index=False))


# ============================================================================ Section 6.5
def affected_mask(condition, ctx):
    if condition in ("ai_to_human", "instance_dependent"):
        return ctx.yte == 1
    if condition == "human_to_ai":
        return ctx.yte == -1
    if condition == "source_concentrated":
        return ctx.meta_te["source"].to_numpy() == C.CONCENTRATED_SOURCE
    if condition == "prompt_concentrated":
        return ctx.meta_te["prompt_name"].to_numpy() == C.CONCENTRATED_PROMPT
    raise ValueError(condition)


def exp_structured(df):
    spec = dict(newton_del=[1], ga_tuned=True, correction=True, newton_cor=[1, 2], diag_cor=True)
    rows = []
    for s in C.SPLIT_SEEDS:
        ctx = split_ctx(df, s)
        theta_clean = fit(ctx.Xtr, ctx.ytr).theta
        k = int(round(C.NOISE_RATE * len(ctx.ytr)))
        for cond in C.STRUCTURED_CONDITIONS:
            S = NZ.make_structured(cond, ctx.ytr, ctx.Xtr, ctx.meta_tr["source"].to_numpy(),
                                   ctx.meta_tr["prompt_name"].to_numpy(), s, theta_clean, k)
            mask = affected_mask(cond, ctx)
            r, _, _, _ = run_condition(ctx, S, NZ.flip(ctx.ytr, S), spec,
                                       extra=lambda t, m=mask: dict(group_acc=group_accuracy(t, ctx.Xte, ctx.yte, m)))
            for x in r:
                x.update(split=s, condition=cond)
            rows += r
        print(f"[structured] split {s} done")
    df_rows, summ = finish(rows, "structured", ["condition", "target", "method"])
    t5 = []
    for cond in C.STRUCTURED_CONDITIONS:
        sub = summ[summ.condition == cond].set_index(["target", "method"])
        g = lambda t, m, col: sub.loc[(t, m), col]
        t5.append(dict(condition=cond, k=g("del", "noisy", "k_mean"),
                       acc_noisy=g("del", "noisy", "accuracy_mean"), acc_exact_del=g("del", "exact_cold", "accuracy_mean"),
                       acc_exact_cor=g("cor", "exact_cold", "accuracy_mean"), acc_n1_del=g("del", "newton_1", "accuracy_mean"),
                       acc_n1_cor=g("cor", "newton_1", "accuracy_mean"), acc_n2_cor=g("cor", "newton_2", "accuracy_mean"),
                       acc_diag_cor=g("cor", "diag_hessian", "accuracy_mean"), acc_ga_del=g("del", "ga_tuned", "accuracy_mean"),
                       grp_noisy=g("del", "noisy", "group_acc_mean"), grp_exact_del=g("del", "exact_cold", "group_acc_mean"),
                       grp_exact_cor=g("cor", "exact_cold", "group_acc_mean"), grp_n1_del=g("del", "newton_1", "group_acc_mean"),
                       grp_n1_cor=g("cor", "newton_1", "group_acc_mean"), grp_n2_cor=g("cor", "newton_2", "group_acc_mean"),
                       rho=1 - g("cor", "newton_1", "gap_closed_mean") / 100,
                       eq_n1_del=g("del", "newton_1", "equiv_0.25pp"), eq_n1_cor=g("cor", "newton_1", "equiv_0.25pp"),
                       eq_n2_cor=g("cor", "newton_2", "equiv_0.25pp")))
    t5 = pd.DataFrame(t5)
    t5.to_csv(outdir("structured") / "table5.csv", index=False)
    print(t5.to_string(index=False))


# ============================================================================ Section 6.6
HELDOUT_SPEC = dict(newton_del=[1, 2], ga_tuned=True, correction=True, newton_cor=[1])


def _heldout_run(df, tr, va, te, seed, key, extra_fn):
    ctx = make_ctx(df, tr, va, te, seed, cache_key=key)
    rng = np.random.RandomState(seed)
    k = int(round(C.NOISE_RATE * len(ctx.ytr)))
    S = np.sort(rng.choice(len(ctx.ytr), size=k, replace=False))
    return run_condition(ctx, S, NZ.flip(ctx.ytr, S), HELDOUT_SPEC, extra=extra_fn(ctx))[0], ctx


def exp_logo(df):
    rows = []
    for i, fam in enumerate(C.GENERATOR_FAMILIES):
        tr, va, te, seed = logo_fold(df, fam, i)
        held = df["family"].to_numpy()[te] == fam
        r, ctx = _heldout_run(df, tr, va, te, seed, f"logo{i}_d{C.SVD_DIM}",
                              lambda ctx: (lambda t: dict(heldout_recall=group_recall(t, ctx.Xte, ctx.yte, held))))
        for x in r:
            x.update(split=i, condition=fam, heldout_ai=int(held.sum()))
        rows += r
        print(f"[logo] {fam} done")
    df_rows = pd.DataFrame(rows)
    df_rows.to_csv(outdir("logo") / "per_fold.csv", index=False)
    t6 = df_rows.pivot_table(index="condition", columns=["target", "method"], values="heldout_recall", sort=False)
    t6.columns = [f"recall_{t}/{m}" for t, m in t6.columns]
    dis = df_rows[df_rows.method == "newton_1"].pivot_table(index="condition", columns="target",
                                                             values="disagreement", sort=False) * 100
    t6 = t6.join(dis.add_prefix("disagr_pct_N1_"))
    t6.to_csv(outdir("logo") / "table6.csv")
    print(t6.to_string())


def exp_lopo(df):
    rows = []
    prompts = sorted(df["prompt_name"].unique())
    for i, p in enumerate(prompts):
        tr, va, te, seed = lopo_fold(df, p, i)
        r, _ = _heldout_run(df, tr, va, te, seed, f"lopo{i}_d{C.SVD_DIM}", lambda ctx: None)
        for x in r:
            x.update(split=i, condition=p, heldout_essays=len(te))
        rows += r
        print(f"[lopo] {p} done")
    df_rows = pd.DataFrame(rows)
    df_rows.to_csv(outdir("lopo") / "per_fold.csv", index=False)
    e1 = df_rows.pivot_table(index="condition", columns=["target", "method"], values="accuracy", sort=False)
    e1.columns = [f"acc_{t}/{m}" for t, m in e1.columns]
    dis = df_rows[df_rows.method == "newton_1"].pivot_table(index="condition", columns="target",
                                                             values="disagreement", sort=False) * 100
    e1 = e1.join(dis.add_prefix("disagr_pct_N1_"))
    e1.to_csv(outdir("lopo") / "tableE1.csv")
    print(e1.to_string())
    print("mean held-out accuracy:\n", e1.mean(numeric_only=True))


# ============================================================================ Section 6.7
def confident_learning_flags(X, y_noisy, seed, lam=C.LAMBDA):
    """Five-fold out-of-fold probabilities from the same detector -> cleanlab.filter.find_label_issues."""
    from cleanlab.filter import find_label_issues
    n = X.shape[0]
    probs = np.zeros((n, 2))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for a, h in skf.split(X, y_noisy):
        p = predict_proba(fit(X[a], y_noisy[a], lam).theta, X[h])
        probs[h, 0], probs[h, 1] = 1 - p, p
    issues = find_label_issues(labels=(y_noisy == 1).astype(int), pred_probs=probs)
    return np.where(issues)[0]


def exp_confident(df):
    spec = dict(newton_del=[1], correction=True, newton_cor=[1, 2])
    rows = []
    for s in C.SPLIT_SEEDS:
        ctx = split_ctx(df, s)
        theta_clean = fit(ctx.Xtr, ctx.ytr).theta
        acc_clean = float(np.mean(predict(theta_clean, ctx.Xte) == ctx.yte))
        k = int(round(C.NOISE_RATE * len(ctx.ytr)))
        for cond in ["uniform", "instance_dependent"]:
            S = NZ.uniform(len(ctx.ytr), C.NOISE_RATE, s) if cond == "uniform" else NZ.instance_dependent(ctx.Xtr, theta_clean, k)
            y_noisy = NZ.flip(ctx.ytr, S)
            t0 = time.perf_counter()
            S_hat = confident_learning_flags(ctx.Xtr, y_noisy, s)
            secs = time.perf_counter() - t0
            tp = np.intersect1d(S_hat, S).size
            ret_true = np.setdiff1d(np.arange(len(y_noisy)), S)
            oracle = fit(ctx.Xtr[ret_true], y_noisy[ret_true]).theta
            r, _, _, _ = run_condition(ctx, S_hat, y_noisy, spec)
            acc = {f"{x['target']}/{x['method']}": x["accuracy"] for x in r}
            rows.append(dict(split=s, condition=cond, flagged=int(S_hat.size), precision=tp / max(S_hat.size, 1),
                             recall=tp / S.size, cl_seconds=secs, acc_noisy=acc["del/noisy"],
                             acc_exact_del=acc["del/exact_cold"], acc_newton1_del=acc["del/newton_1"],
                             acc_exact_cor=acc["cor/exact_cold"], acc_newton1_cor=acc["cor/newton_1"],
                             acc_newton2_cor=acc["cor/newton_2"],
                             acc_oracle_deletion=float(np.mean(predict(oracle, ctx.Xte) == ctx.yte)),
                             acc_clean_labels=acc_clean))
        print(f"[confident] split {s} done")
    t7 = pd.DataFrame(rows)
    t7.to_csv(outdir("confident") / "per_split.csv", index=False)
    print(t7.drop(columns="split").groupby("condition").mean(numeric_only=True).to_string())

    # original DAIGT V2 labels, first split, no injected noise
    s = C.SPLIT_SEEDS[0]
    ctx = split_ctx(df, s)
    S_hat = confident_learning_flags(ctx.Xtr, ctx.ytr, s)
    tr, _, _ = make_split(df, s)
    flagged = df.iloc[tr[S_hat]][["source", "prompt_name", "label"]].assign(train_pos=S_hat)
    flagged.to_csv(outdir("confident") / "original_labels_flagged.csv")
    th = fit(ctx.Xtr, ctx.ytr).theta
    if S_hat.size:
        cache = HessianCache(th, ctx.Xtr)
        ret = np.setdiff1d(np.arange(len(ctx.ytr)), S_hat)
        y_cor = NZ.flip(ctx.ytr, S_hat)
        ex_del, ex_cor = fit(ctx.Xtr[ret], ctx.ytr[ret]).theta, fit(ctx.Xtr, y_cor).theta
        n1_del = newton_delete(th, ctx.Xtr[S_hat], ctx.ytr[S_hat], cache)
        n1_cor = newton_correct(th, ctx.Xtr[S_hat], ctx.ytr[S_hat], y_cor[S_hat], cache)
        p0 = predict(th, ctx.Xte)
        summary = dict(
            flagged=int(S_hat.size),
            changed_test_predictions={k: int(np.sum(predict(t, ctx.Xte) != p0))
                                      for k, t in [("exact_del", ex_del), ("exact_cor", ex_cor),
                                                   ("newton1_del", n1_del), ("newton1_cor", n1_cor)]},
            dist_noisy_to_exact_del=float(np.linalg.norm(th - ex_del)),
            dist_newton1_to_exact_del=float(np.linalg.norm(n1_del - ex_del)),
            dist_noisy_to_exact_cor=float(np.linalg.norm(th - ex_cor)),
            dist_newton1_to_exact_cor=float(np.linalg.norm(n1_cor - ex_cor)))
        (outdir("confident") / "original_labels_summary.json").write_text(json.dumps(summary, indent=2))
        print(flagged, summary)


# ============================================================================ Section 6.8
def exp_mia(df, split_seed=0):
    ctx = split_ctx(df, split_seed)
    S = NZ.uniform(len(ctx.ytr), C.NOISE_RATE, split_seed)
    y_noisy = NZ.flip(ctx.ytr, S)
    ret = np.setdiff1d(np.arange(len(y_noisy)), S)
    X_R, y_R = ctx.Xtr[ret], y_noisy[ret]
    X_S, y_wrong = ctx.Xtr[S], y_noisy[S]
    k = S.size
    th_R = fit(X_R, y_R).theta
    t0 = time.perf_counter()
    stats, member = train_shadows(X_R, y_R, X_S, y_wrong, theta_init=th_R)
    print(f"[mia] {C.MIA_N_SHADOWS} shadows in {time.perf_counter() - t0:.1f}s")
    lira = LiRA(stats, member)
    rows = []
    for t, seed in enumerate(C.MIA_TARGET_SEEDS):
        rng = np.random.RandomState(seed)
        S_in = np.sort(rng.choice(k, size=k // 2, replace=False))
        is_member = np.zeros(k, dtype=bool)
        is_member[S_in] = True
        Xt, yt = np.vstack([X_R, X_S[S_in]]), np.concatenate([y_R, y_wrong[S_in]])
        th_t = fit(Xt, yt, theta0=th_R).theta
        cache = HessianCache(th_t, Xt)
        data = dict(X_ret=X_R, y_ret=y_R, X_S=X_S[S_in], y_S=y_wrong[S_in], lam=C.LAMBDA)
        n1 = newton_delete(th_t, X_S[S_in], y_wrong[S_in], cache)
        cfg_ga, _, _ = BL.tune("ga", th_t, ctx.Xva, ctx.yva, **data)
        cfg_ng, _, _ = BL.tune("neggrad", th_t, ctx.Xva, ctx.yva, **data)
        models = {
            "before_unlearning": th_t,
            "exact_retrain": fit(X_R, y_R).theta,
            "newton_1": n1,
            "newton_2": newton_iterations(n1, X_R, y_R, C.LAMBDA, 1)[0],
            "diag_hessian": newton_delete(th_t, X_S[S_in], y_wrong[S_in], cache, diagonal=True),
            "ga_tuned": BL.run("ga", th_t, cfg_ga["lr"], cfg_ga["steps"], **data),
            "neggrad_tuned": BL.run("neggrad", th_t, cfg_ng["lr"], cfg_ng["steps"], alpha=cfg_ng["alpha"], **data),
        }
        for name, th in models.items():
            m = attack_metrics(lira.score(logit_stat(th, X_S, y_wrong)), is_member)
            rows.append(dict(target_model=t, method=name, **m))
    out = pd.DataFrame(rows)
    out.to_csv(outdir("mia") / "per_target.csv", index=False)
    summ = out.groupby("method", sort=False)[["auc", "tpr_at_1pct_fpr"]].agg(["mean", "std"])
    summ.to_csv(outdir("mia") / "summary.csv")
    print(summ.to_string())


# ============================================================================ Section 6.9
def linear_cka(A, B):
    A = A - A.mean(0)
    B = B - B.mean(0)
    return float(np.linalg.norm(B.T @ A, "fro") ** 2
                 / (np.linalg.norm(A.T @ A, "fro") * np.linalg.norm(B.T @ B, "fro")))


def exp_representation(df):
    rows = []
    texts = df["text"].to_numpy()
    for s in C.SPLIT_SEEDS:
        tr, va, te = make_split(df, s)
        ytr, yte = df["y"].to_numpy()[tr], df["y"].to_numpy()[te]
        S = NZ.uniform(len(tr), C.NOISE_RATE, s)
        y_noisy = NZ.flip(ytr, S)
        ret = np.setdiff1d(np.arange(len(tr)), S)
        frozen = Representation(seed=s).fit(texts[tr])
        refit = Representation(seed=s).fit(texts[tr][ret])
        vf, vr = frozen.vocabulary, refit.vocabulary
        shared = sorted(set(vf) & set(vr))
        idf_f = frozen.idf[[vf[t] for t in shared]]
        idf_r = refit.idf[[vr[t] for t in shared]]
        rel = np.abs(idf_r - idf_f) / idf_f
        Zf, Zr = frozen.transform(texts[te], add_intercept=False), refit.transform(texts[te], add_intercept=False)
        Xf_tr, Xf_te = frozen.transform(texts[tr]), frozen.transform(texts[te])
        Xr_ret, Xr_te = refit.transform(texts[tr][ret]), refit.transform(texts[te])
        th_noisy = fit(Xf_tr, y_noisy).theta
        th_frozen = fit(Xf_tr[ret], y_noisy[ret]).theta
        th_full = fit(Xr_ret, y_noisy[ret]).theta
        n1 = newton_delete(th_noisy, Xf_tr[S], y_noisy[S], HessianCache(th_noisy, Xf_tr))
        p_frozen, p_full, p_n1 = predict(th_frozen, Xf_te), predict(th_full, Xr_te), predict(n1, Xf_te)
        b, c, N = discordant(p_full, p_frozen, yte)
        row = dict(condition="representation", target="frozen_retrain", method="full_pipeline_retrain", split=s,
                   vocab_terms_differing=len(set(vf) - set(vr)),
                   idf_median_rel_change_pct=100 * float(np.median(rel)), idf_max_rel_change_pct=100 * float(rel.max()),
                   linear_cka=linear_cka(Zf, Zr),
                   acc_full_pipeline=float(np.mean(p_full == yte)), acc_frozen=float(np.mean(p_frozen == yte)),
                   disagreement_full_vs_frozen=float(np.mean(p_full != p_frozen)),
                   disagreement_newton1_vs_full=float(np.mean(p_n1 != p_full)),
                   refit_seconds=refit.fit_seconds)
        row.update(paired_summary(b, c, N))
        rows.append(row)
        print(f"[representation] split {s} done")
    finish(rows, "representation", ["condition", "target", "method"])


# ============================================================================ Section 6.10, App. F
def exp_certification(df, split_seed=0):
    ctx = split_ctx(df, split_seed)
    S = NZ.uniform(len(ctx.ytr), C.NOISE_RATE, split_seed)
    y_noisy = NZ.flip(ctx.ytr, S)
    d = outdir("certification")
    t8a = pd.DataFrame(sigma_table(ctx.Xtr, y_noisy, S, ctx.Xte, ctx.yte))
    t8a.to_csv(d / "table8_sigma.csv", index=False)
    print(t8a.to_string(index=False))
    t8b = pd.DataFrame(batch_table(ctx.Xtr, y_noisy, S))
    t8b.to_csv(d / "table8_batch.csv", index=False)
    print(t8b.to_string(index=False))
    ret = np.setdiff1d(np.arange(len(y_noisy)), S)
    th_del = fit(ctx.Xtr[ret], y_noisy[ret]).theta
    tf1 = pd.DataFrame(sequential_removal(ctx.Xtr, y_noisy, S, ctx.Xte, ctx.yte, th_del))
    tf1.to_csv(d / "tableF1_sequential.csv", index=False)
    print(tf1.to_string(index=False))


# ============================================================================ Section 6.11, App. G
def exp_timing(df, split_seed=0):
    tr, va, te = make_split(df, split_seed)
    texts = df["text"].to_numpy()[tr]
    y_full = df["y"].to_numpy()[tr]
    rows, rep_rows = [], []
    for dim in C.TIMING_DIMS:
        rep = Representation(svd_dim=dim, seed=split_seed).fit(texts)
        rep_rows.append(dict(d=dim + 1, representation_fit_seconds=rep.fit_seconds))
        X_full = rep.transform(texts)
        perm = np.random.RandomState(0).permutation(len(y_full))
        for n in C.TIMING_NS:
            idx = perm[:min(n, len(perm))]
            X, y = X_full[idx], y_full[idx]
            S = NZ.uniform(len(y), C.NOISE_RATE, split_seed)
            y_noisy = NZ.flip(y, S)
            ret = np.setdiff1d(np.arange(len(y)), S)
            th = fit(X, y_noisy).theta
            cache, t_cache = timed(lambda: HessianCache(th, X), C.TIMING_REPS)
            _, t_cold = timed(lambda: fit(X[ret], y_noisy[ret]), C.TIMING_REPS_COLD)
            _, t_warm = timed(lambda: fit(X[ret], y_noisy[ret], theta0=th), C.TIMING_REPS)
            _, t_cached = timed(lambda: newton_delete(th, X[S], y_noisy[S], cache), C.TIMING_REPS)
            _, t_full = timed(lambda: newton_delete_uncached(th, X[ret], X[S], y_noisy[S]), C.TIMING_REPS)
            rows.append(dict(d=dim + 1, n=len(y), k=S.size, cold_ms=1e3 * t_cold, warm_ms=1e3 * t_warm,
                             cached_ms=1e3 * t_cached, full_ms=1e3 * t_full, cache_ms=1e3 * t_cache,
                             ratio=t_cold / t_cached))
            print(rows[-1])
    pd.DataFrame(rows).to_csv(outdir("timing") / "tableG1.csv", index=False)
    pd.DataFrame(rep_rows).to_csv(outdir("timing") / "representation_fit.csv", index=False)


EXPERIMENTS = dict(dataset=exp_dataset, uniform=exp_uniform, neardup=exp_neardup, sweep=exp_sweep,
                   structured=exp_structured, logo=exp_logo, lopo=exp_lopo, confident=exp_confident,
                   mia=exp_mia, representation=exp_representation, certification=exp_certification,
                   timing=exp_timing)
```

## B.13 `run.py`

Command-line entry point.

```python
"""Command-line entry point.

    python run.py --data dataset.csv all
    python run.py --data dataset.csv uniform sweep structured
    python run.py --data dataset.csv --quick all        # minutes-long smoke test on a 6000-essay subsample
"""
import argparse
import os
import sys

# One BLAS thread, as in the paper (set before NumPy is imported anywhere).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
if "--quick" in sys.argv:
    os.environ["NSU_QUICK"] = "1"

ORDER = ["dataset", "uniform", "neardup", "sweep", "structured", "logo", "lopo", "confident",
         "mia", "representation", "certification", "timing"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="+", choices=ORDER + ["all"])
    ap.add_argument("--data", default="dataset.csv")
    ap.add_argument("--out", default=None, help="results directory (default: results/)")
    ap.add_argument("--quick", action="store_true", help="subsampled smoke test, not the paper's numbers")
    ap.add_argument("--no-checksum", action="store_true")
    args = ap.parse_args()

    from pathlib import Path
    import config as C
    C.DATA_PATH = Path(args.data)
    if args.out:
        C.OUT_DIR = Path(args.out)
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)

    from data import load_dataset
    from experiments import EXPERIMENTS
    df = load_dataset(C.DATA_PATH, check=not args.no_checksum)
    if C.QUICK:
        from sklearn.model_selection import train_test_split
        keep, _ = train_test_split(range(len(df)), train_size=C.QUICK_ROWS, stratify=df["label"], random_state=0)
        df = df.iloc[sorted(keep)].reset_index(drop=True)
        print(f"[quick] subsampled to {len(df)} essays")

    todo = ORDER if "all" in args.experiments else [e for e in ORDER if e in args.experiments]
    for name in todo:
        print(f"\n===== {name} =====")
        EXPERIMENTS[name](df)


if __name__ == "__main__":
    main()
```

## B.14 `requirements.txt`

Pinned versions reported in Section 5.

```text
numpy==2.5.3
scipy==1.18.1
scikit-learn==1.9.1
statsmodels==0.15.0
cleanlab==2.9.0
pandas
```

---

# Part C: Extracting the code from this file

Save the script below as `extract_code.py` in the same folder as this markdown file and run `python extract_code.py`. It writes every file of Part B into `newton_unlearning_code/`. Then copy `dataset.csv` into that folder and follow A.9.

```python
import re
import sys
from pathlib import Path

md = Path(sys.argv[1] if len(sys.argv) > 1 else "Code_and_Documentation.md").read_text(encoding="utf-8")
out = Path("newton_unlearning_code")
out.mkdir(exist_ok=True)
pattern = re.compile(r"^## B\.\d+ `([^`]+)`.*?^`{3}[a-z]*\n(.*?)^`{3}", re.S | re.M)
for name, code in pattern.findall(md):
    (out / name).write_text(code, encoding="utf-8")
    print("wrote", out / name)
```
