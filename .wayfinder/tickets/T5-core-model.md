# T5 — Select the core mathematical model(s) [grilling]

Type: grilling
Status: resolved
Blocked by: T1, T2, T3

## Question

The central decision: which **explicit mathematical model(s)** power both (a) orphaned-entitlement detection and (b) entitlement recommendation, under our hard constraints (pure categorical, single contaminated snapshot, unsupervised, no synthetic data, medium scale, interpretable, bidirectional). Candidates come from T1/T2/T3 — likely a shortlist combining:

- a **conditional-dependence / PMI core** `score(E | context) = log P(context,E) − log P(context) − log P(E)` (2008 lineage) with robust/contaminated-normal estimation,
- an **association-rule / role-mining layer** defining expected entitlement sets per cohort,
- and possibly a **graph/attributed-graph** model over the manager tree + user–entitlement bipartite graph.

Decide: one unified model, or a hybrid pipeline; how "normal" is estimated from the contaminated snapshot (robust estimation, cohort-conditioning, iterative refinement); the exact score producing both a **remove list** (anomalous haves) and a **recommend list** (cohort-supported missing); and how interpretability is preserved for reviewers.

Blocked by T1, T2, T3. Resolved via `/grilling` with the user; produces the spec's mathematical core.

## Resolution

RESOLVED (grilling with user, 2026-08-16). The core mathematical model is locked. Eight decisions, walked dependency-by-dependency:

**1. Architecture — unified conditional-lift model (not the three-layer ensemble).** One mathematical object powers both directions; Fisher and SoD are guardrails *on* the score, not peer models. The T3 three-layer ensemble is rejected as a primary architecture; MDL/BMF Typed-XOR per-entry bit-cost is available only as an optional diagnostic annotation (not load-bearing; T7 may include or omit).

**2. Estimating "normal" from the contaminated snapshot — cross-cohort shrinkage + one conservative self-cleaning pass.** `P(E|c)=θ_c(E)` via empirical-Bayes shrinkage toward a role-level prior (stabilizes small cohorts + dilutes local contamination), plus one iterative pass (estimate → score → down-weight, not hard-drop, flagged anomalies from the normal pool → re-estimate once). **No contamination-factor τ** (label-free-untunable). Known cost: over-flagging legit specialist cohorts — mitigated by T4's `global_team` clustering; shrinkage strength T6-tunable.

**3. The single score — log-lift / PMI, one quantity two tails:**
```
ℓ(E,c) = log P(E|c) − log P(E) = log θ_c(E) + IDF(E)
```
- **Remove:** for E ∈ held(u), remove_score = −ℓ(E,c) (lift < 1 → held-but-less-characteristic-of-cohort).
- **Recommend:** for E ∉ held(u), recommend_score = +ℓ(E,c) (lift > 1 → cohort-characteristic-and-lacking). This *is* the T1 recommendation inverse `argmax_E P(E|context)` the 2008 paper never took.
IDF and the inverse are inside `ℓ` by construction. E|E' conditional PMI `P(E'|c,E)` is **not** in the core score — scoped to SoD mining (decision 7).

**4. Remove-side rarity (resolving the T3 IDF-inversion tension) — pure lift + rare-held as a reviewer tag.** Pure lift (β=−1) under-flags the classic rare-orphan; globally-rare-held is a reviewer-visible tag, not a score coefficient; no label-free β. Revisit with a *validated* β only if T6 shows rare orphans dropping out of top-K.

**5. Data-floor policy (mechanism fixed; values T6-tunable):**
- **Cohort fallback** (right-to-left when |c| < ~20): (role,dept,global_team) → (role,dept) → (role) → (all); fallback cohort **named in output**.
- **Entitlement support floor** s_min ≈ 10: below it, no lift score emitted; rare-held tag still surfaces them.

**6. Guardrail 1 — significance: stratified two-sided Fisher as paired annotation.** Computed on (E held/not) × (in/out of cohort), stratified by role, two-sided (neg tail → remove-confidence, pos → recommend-confidence). Emitted as p-value + three-way label (significant / not-yet-significant / underpowered). **Not folded into ℓ, not hard-filtered at the score layer.** Any significance-based cut is T6's.

**7. Guardrail 2 — SoD as a constraint layer, never inside ℓ.** Source: mined from negative co-occurrence (the scoped home of E|E' PMI) + hook for external rules; external = hard, mined = soft. Mined SoD is a cue until confirmed (externally or by a support-strength floor mirroring #5). Remove: held forbidden pair → dedicated parallel "SoD conflict" flag. Recommend: hard candidate-veto in T5 (never recommend an entitlement conflicting with held ones); presentation (annotate "blocked by SoD" vs hide) is T6.

**8. Interpretability output contract.** Per-user primary + per-entitlement roll-up secondary, both from one scored tuple:
`(user, entitlement, direction, ℓ, θ_c(E), P(E), n_cohort, n_cohort_holding_E, cohort_level_used, fisher_label, fisher_p, rare_held_tag, sod_status)`
Each flag = one-sentence human reading + structured auditable fields, ranked by pure lift, support context (rates + raw counts + cohort level) on every flag so underpowered cells are self-identifying. Annotations never fold into score or ranking.

**T5/T6 boundary (deliberate):** T5 delivers the score, contaminated-normal estimator, data-floor mechanisms, both guardrails computed+paired, and the full honest output contract (all scored tuples + annotations). T6 owns the **cut** — lift thresholds, top-K per user, FDR/quantile policy, how Fisher significance / underpowered labels filter the list, how SoD-suppressed recommendations are presented, and the label-free validation protocol. T5's raw output is intentionally verbose until T6 applies policy.

**Hand-off to T6:** the score whose thresholding/validation T6 designs is `±ℓ(E,c)` (remove/recommend) with the paired Fisher annotation and the rare-held/SoD tags. The threshold asymmetry between directions and the validation protocol are now specifiable. T7 realizes this core + T4's features + T6's cut.