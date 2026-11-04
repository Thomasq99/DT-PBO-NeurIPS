# Interpretability study: metric-to-source map

Every metric in `interp/` is taken from, or is a direct instantiation of, a
published evaluation procedure. This file records the mapping so that no
number in the study rests on an ad-hoc construction. PDFs for the first four
sources are in `interpretability-papers/`.

## Sources

- **[CS96]** Craven & Shavlik (1996), *Extracting tree-structured
  representations of trained networks*, NIPS. Defines **fidelity** of an
  extracted tree as agreement with the oracle model on held-out data; uses
  **oracle membership queries so every split is chosen from at least S_min
  instances** (1000 in their experiments); treats a **tree-size limit purely
  as a comprehensibility control**, noting large trees may be required for
  high fidelity.
- **[BKB17]** Bastani, Kim & Bastani (2017), *Interpreting blackbox models
  via model extraction*, arXiv:1705.08504. Global decision-tree explanations
  distilled with **fresh oracle-labelled samples per node** (n = 1000) to
  avoid data starvation; fidelity measured relative to the blackbox on
  held-out data; **stability of extracted trees across re-extractions**;
  user study with forward-simulation questions.
- **[HDE23]** Herbinger, Dandl, Ewald, Loibl & Casalicchio (2023),
  *Leveraging model-based trees as interpretable surrogate models for model
  distillation*, arXiv:2310.03112. **Fidelity (R²) as a function of the
  number of leaves**; **comparisons between tree surrogates at equal leaf
  counts**; **minimum node size of 50 observations**; **stability via the
  Rand index between the partitions two trees induce on a fixed evaluation
  sample**, plus **variation of the leaf count** as a second stability
  signal; finding that smooth interactions require many binary splits in
  *all* tree families studied.
- **[CWS26]** Chakraborty, Wirth & Seifert (2026), *Explainable Bayesian
  Optimization* (TNTRules), xAI 2025, CCIS 2577. The explanation target for
  a BO surrogate includes the **GP posterior standard deviation, not only
  the mean** (their explanation dataset is [X; mu; sigma] and every rule
  consequent is a mu +/- 2 sigma interval); rules are meant to **localize
  the optima** found by BO; taxonomy separating **post-hoc** explanation of
  results from **online** explanation of next-point selection, with their
  method covering only the former.
- **[DVK17]** Doshi-Velez & Kim (2017), *Towards a rigorous science of
  interpretable machine learning*, arXiv:1702.08608. Functionally-grounded /
  human-grounded / application-grounded taxonomy; **forward simulation** as
  an interpretability task.
- **[HB20]** Hase & Bansal (2020), *Evaluating explainable AI: Which
  algorithmic explanations help users predict model behavior?*, ACL.
  **Simulatability = predicting the model's output from the explanation**;
  our automated checks instantiate this functionally (the "user" is the
  explanation itself, queried mechanically).
- **[RSG16]** Ribeiro, Singh & Guestrin (2016), *"Why should I trust you?"
  Explaining the predictions of any classifier*, KDD, Sect. 5.2. Explanation
  faithfulness is **validated on models that are themselves interpretable**,
  where the ground truth is known.
- **[R71]** Rand (1971), *Objective criteria for the evaluation of
  clustering methods*, JASA — the Rand index. **[HA85]** Hubert & Arabie
  (1985), *Comparing partitions*, J. Classification — the adjusted Rand
  index.
- **[K45]** Kendall (1945), *The treatment of ties in ranking problems*,
  Biometrika — symmetric treatment of ties when comparing orderings
  (tau-b); adopted for the tie handling of the pairwise-agreement score
  (both models indifferent = agreement, exactly one indifferent = half
  credit). For continuous reference surfaces this coincides with the
  half-credit-for-candidate-ties rule used in the earlier version of the
  study, so previously reported numbers are unaffected.
- **[C61]** Clark (1961), *The greatest of a finite set of random
  variables*, Operations Research — closed form for E[max] of two jointly
  Gaussian variables. **[LAF22]** Lin, Astudillo, Frazier & Balandat (2022),
  *Preference exploration for efficient Bayesian optimization with multiple
  outcomes*, AISTATS — EUBO. **[ALZF23]** Astudillo, Lin, Zhou & Frazier
  (2023), *qEUBO: A decision-theoretic acquisition function for preferential
  Bayesian optimization*, AISTATS (cited in the paper as
  `astudillo2023qeubo`).
- **[RCB25]** Rodemann et al. (2025), *Explaining Bayesian optimization by
  Shapley values* (ShapleyBO; cited in the paper as `rodemann2025explaining`).
  Explains **each BO proposal per iteration** and attributes it to
  **posterior-mean versus posterior-uncertainty contributions**.
- **[R19]** Rudin (2019), *Stop explaining black box machine learning models
  for high stakes decisions*, Nature MI — inherently interpretable models
  are faithful by construction; post-hoc explanations are approximations.

## Static distillation study (`distill.py`, phase `distill`)

| Quantity | Definition | Source |
|---|---|---|
| Pairwise preference agreement | Held-out agreement between surrogate tree and oracle on the *ordering* of random point pairs, ties 0.5 | Fidelity of [CS96]/[BKB17], measured on preference outputs because PBO consumes utilities only through comparisons ([LAF22]/[ALZF23]) |
| R² to oracle predictions | Standard fidelity R² on held-out points | [HDE23] |
| Fidelity-vs-leaves curve, L90/L95 crossings | Points on the fidelity/leaf-count trade-off curve | [HDE23]; growth uncapped per [CS96] so estimates are uncensored |
| Training-set scaling (`min_obs_per_leaf`) | Oracle-labelled training points scaled to >= 50 per requested leaf so deep trees never starve | S_min queries of [CS96]; per-node samples of [BKB17]; 50-obs node minimum of [HDE23] |
| F@L_DT (size-matched fidelity) | Fidelity of the best post-hoc tree given exactly DT-PBO's leaf budget | Equal-leaf-count comparison protocol of [HDE23] |
| Self-distillation positive control | Identical pipeline pointed at DT-PBO's own utility surface; L99 near DT-PBO's own leaf count bounds the CART-induced bias | Faithfulness validation on interpretable gold-standard models, [RSG16] Sect. 5.2 |
| Posterior-std distillation curve | Same fidelity protocol with the GP posterior sigma(x) as oracle target | sigma(x) is part of the explanation target for BO surrogates, [CWS26]; DT-PBO's sigma lives on the same partition as its mean (one Laplace std per leaf) |
| DT-PBO fidelity = 1 row | Explicit rule traversal reproduces model predictions to 1e-12 | Faithful-by-construction, [R19] |

## Deliberate omissions

- No area-under-fidelity-curve summary is reported: the full curves plus
  threshold crossings and the size-matched point are the published
  constructs; an AUC over leaf budgets has no direct precedent in the
  sources above.
- TNTRules' interval-containment correctness score is not re-implemented:
  outside their interestingness-optimized rule construction it is trivially
  inflated by wide consequents. The posterior-std distillation curve carries
  the same information (what does it cost to also convey sigma?) using the
  study's established fidelity protocol.
