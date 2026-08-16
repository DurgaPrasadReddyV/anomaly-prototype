# T6 — Thresholding & label-free validation [grilling]

Type: grilling
Status: resolved
Blocked by: T5

## Question

Without labels or a clean baseline, decide how to (a) turn continuous anomaly/recommendation scores into actionable **ranked lists with a defensible cut-off**, and (b) **validate** the prototype. Specifically:

- Thresholding without a training distribution: quantile-based within-cohort, robust z-score on PMI/lift, contamination-rate assumption (e.g. expecting ~X% orphaned), or an FDR-style control adapted to the single-snapshot setting (the 2008 Fisher-vs-training FDR is unavailable — what replaces it?).
- **Recommendation safety:** how to avoid recommending an entitlement merely because a noisy cohort over-holds it (support/confidence floors, manager-hierarchy agreement, SoD checks).
- **Validation protocol:** stability under bootstrap/resampling, cohort-internal consistency, leave-cohort-out, and a **manager spot-check sampling** design (pick a stratified sample of flagged orphaned entitlements for human review) — concrete metrics to report.

Blocked by T5 (the model defines the score whose thresholding/validation we design). Resolved via `/grilling`.

## Resolution

RESOLVED (grilling with user, 2026-08-16). The cut and the label-free validation protocol are locked. Eight decisions, walked dependency-by-dependency. All ⟦tunable⟧ values ship as **named defaults**, revisable after Tier-1 spot-check feedback (per T5's "mechanism fixed, values tunable" pattern).

### Branch (a) — the cut

**1. Primary cut mechanism — quantile / top-K review-budget.** No contamination-rate prior (label-free-untunable, same logic as T5's τ rejection), no calibration-dependent fixed threshold, no FDR-on-Fisher as the cut (tests significance not magnitude + underpowered in small cohorts). The output is honestly "where to spend review attention," not "statistically anomalous."

**2. Direction asymmetry — tighter remove, looser recommend**, quantile computed *within* each direction (never pool +ℓ and −ℓ). Justified by: asymmetric base rate (sparse removes / dense recommends), asymmetric FP cost (revoke-legit-access vs. suggest-unneeded-entitlement), and the SoD hard-veto that already protects only the recommend side.

**3. Budget scope — per-user top-K gated by a within-direction cohort-relative quantile floor.** Clean users → zero flags (don't clear the floor); anomaly-heavy users → capped at K (can't monopolize review). Asymmetric defaults ⟦tunable⟧: `remove K=5 @ top-5% cohort floor`, `recommend K=10 @ top-10% cohort floor`. The lift-sign gate (−ℓ>0 remove / +ℓ>0 recommend) is already T5, not re-litigated.

**4. Fisher annotation role — demote, don't drop.** `significant` → surfaced first within budget + confidence badge; `not-yet-significant` → ranked after, no badge (honest: lift flags it, significance hasn't caught up); `underpowered` → auto-demoted below the cut **unless `rare-held` tag present** — `underpowered + rare-held` still surfaces with an explicit "low-support — verify" caveat (the rare-held tag was designed for exactly these sub-support orphans lift under-flags). Label-free, recall-preserving.

**5. FDR replacement — no formal FDR claim; the budget *is* the multiplicity control.** The family of comparisons ever surfaced is bounded by construction (top-K per user, top-X% per cohort), so there is no unbounded family demanding correction; claiming an FDR we can't validate without labels would repeat T5's τ mistake. Fisher p's stay a per-flag confidence label (decision 4), not a family to correct. Empirical-null q-value available as an **optional T7 diagnostic** (reported alongside lift for power users), never the cut, never a claimed rate.

**6. SoD-suppressed recommendations — separate "SoD-suppressed" roll-up, not inline.** A dedicated section lists each suppressed candidate + the held entitlement it conflicts with + provenance (mined-cue vs. external-confirmed, per T5's soft/hard distinction), outside the main actionable recommend list. Slots into the per-entitlement roll-up secondary output T5 defined. Keeps the actionable list clean while preserving the audit trail and the "held entitlement sits in a forbidden pair" signal. (Remove-side SoD parallel flag is already T5.)

**7. Recommend-safety guardrails — full stack over T5's base** (shrinkage / self-cleaning / global support floor / SoD veto), targeting the "noisy minority over-holds" failure at three independent angles:
- **Cohort holder-count + prevalence floor (hard):** E is recommend-eligible only if held by ⟦≥ k_cohort ≈ 5 distinct cohort members⟧ AND by ⟦≥ ~20% of the cohort⟧. A noisy minority can't single-handedly make E recommendable.
- **Cross-level corroboration (hard):** E's lift must be positive (ℓ>0) at ⟦≥ 2 levels of the fallback chain⟧ (e.g. `(role,dept,global_team)` and `(role,dept)`); if only the finest level is positive → demote with a "local-only — weak corroboration" tag (mirrors decision 4's demote-not-drop).
- **Manager-hierarchy agreement (soft badge):** if the manager-ancestor cohort also holds E above base rate → "manager-corroborated" badge; if not, no penalty (hard-gating would over-restrict genuinely cross-manager global roles).

**Interpretation ratified (user-confirmed):** T5's `s_min≈10` is the **global** support floor for emitting any lift score; the `k_cohort`/prevalence floor here is the additional **cohort-level** recommend-eligibility condition. The two are distinct and both apply.

### Branch (b) — label-free validation

**8. Label-free validation — tiered protocol.**
- **Tier 0 (automated pre-flight, always run, fully label-free):**
  - **Bootstrap stability** — resample the snapshot ⟦B=100⟧, rerun, measure top-K flag overlap (Jaccard@K) + score rank correlation per direction. Detects whether the cut is an artifact of a few influential users.
  - **Cohort-internal consistency** — flagged users should be outliers *within* their cohort; removing them should tighten the cohort's score distribution. Reports a "contamination-pull" statistic.
  - **Leave-cohort-out** — hold out a whole cohort, estimate its members' expected entitlements from the *remaining* cohorts via the fallback chain, check within-cohort ℓ agrees with leave-cohort-out ℓ. Closest analog to generalization without labels.
  - **Gate ⟦tunable⟧:** Tier 0 must pass thresholds (proposed: bootstrap Jaccard@K ≥ 0.6 per direction; leave-cohort-out Spearman ρ ≥ 0.5) before Tier 1 runs — don't spend manager time on an unstable model.
- **Tier 1 (human spot-check, only if Tier 0 passes):** stratified sample of flagged orphaned entitlements across `(cohort_level × Fisher_label × rare_held × lift_band)`, presented to the relevant managers for confirm/deny. Agreement rate per stratum (with CIs) = the only quasi-ground-truth, and **loops back to retune the decision-3 K/quantile defaults**. (Labels gathered *after* the model runs, as validation — not training — so the unsupervised constraint holds.)

**Concrete metrics reported (the spec deliverable):**
- Bootstrap: median + IQR of Jaccard@K (remove) and Jaccard@K (recommend) across B replicates; list of cohorts with bottom-decile stability.
- Cohort-internal: contamination-pull statistic (score-dispersion shift when top-flagged users removed vs. kept).
- Leave-cohort-out: Spearman ρ between within-cohort ℓ and leave-cohort-out ℓ, per fallback level.
- Manager spot-check: agreement rate (orphan-confirmed / sampled) overall and per stratum, with confidence intervals — the output that tunes the budget defaults.

### Hand-off to T7

T7 realizes, end-to-end: **T5's** score/contaminated-normal estimator/data-floor mechanisms/both guardrails computed+paired/full output contract + **T4's** derived features (`dept`, `global_team`, `sub_team`) and hard cohort key `(job_role, dept, global_team)` + **T6's** cut (asymmetric per-user-K with cohort floor, Fisher demotion with rare-held rescue, separate SoD-suppressed roll-up, recommend-safety gate stack) and **T6's** validation harness (Tier-0 automated pre-flight + Tier-1 stratified manager spot-check with feedback loop). All ⟦tunable⟧ values ship as named defaults, revisable after Tier-1 feedback. T7 runs on the user's data shape or a structurally-faithful categorical sample — **never synthetic injected anomalies**.