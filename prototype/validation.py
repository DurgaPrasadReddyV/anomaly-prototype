"""T6 — Tier-0 label-free validation harness.

Tier 0 (automated, fully label-free, always run):
  - Bootstrap stability: resample the snapshot B times, rerun the pipeline,
    measure top-K flag overlap (Jaccard@K) per direction. Median + IQR.
  - Cohort-internal consistency: removing the top-flagged users should tighten
    the cohort score distribution -> a "contamination-pull" statistic
    (dispersion ratio after vs before removal).
  - Leave-cohort-out: hold out a whole cohort, estimate its members' expected
    entitlements from the remaining cohorts via the fallback chain, check
    within-cohort ℓ agrees with leave-cohort-out ℓ (Spearman ρ).

Gate (tunable): Tier 0 must pass (bootstrap Jaccard@K >= jaccard_gate per
direction; leave-cohort-out ρ >= spearman_gate) before Tier 1 runs.

Tier 1 (human spot-check) is SAMPLING ONLY here: a stratified sample across
(cohort_level x Fisher_label x rare_held x lift_band) for managers to
confirm/deny. No labels are gathered by the prototype (the unsupervised
constraint holds); the agreement rate is the quasi-ground-truth that loops back
to retune K/quantile defaults.
"""

import numpy as np

from .config import Config
from .population import Snapshot
from .pipeline import run, flag_set


def _resample(snap: Snapshot, rng) -> Snapshot:
    """Bootstrap resample of users (with replacement); manager tree unchanged."""
    idx = rng.integers(0, snap.n_users, size=snap.n_users)
    return Snapshot(
        user_id=[snap.user_id[i] for i in idx],
        job_role=[snap.job_role[i] for i in idx],
        reporting_manager=[snap.reporting_manager[i] for i in idx],
        project_code=[snap.project_code[i] for i in idx],
        location=[snap.location[i] for i in idx],
        entitlements=[list(snap.entitlements[i]) for i in idx],
        manager_parent=snap.manager_parent,
        manager_depth=snap.manager_depth,
        all_entitlements=snap.all_entitlements,
        all_roles=snap.all_roles,
        all_locations=snap.all_locations,
        all_managers=snap.all_managers,
        n_users=len(idx),
    )


def bootstrap_stability(snap: Snapshot, cfg: Config, base_flags, seed=1):
    rng = np.random.default_rng(seed)
    base_remove = flag_set(base_flags, snap, "remove")
    base_recommend = flag_set(base_flags, snap, "recommend")
    jac_r, jac_c = [], []
    reps = min(cfg.bootstrap_reps, 30)
    for b in range(reps):
        sub = _resample(snap, rng)
        res = run(sub, cfg)
        jr = _jaccard(base_remove, flag_set(res.flags_by_user, sub, "remove"))
        jc = _jaccard(base_recommend, flag_set(res.flags_by_user, sub, "recommend"))
        jac_r.append(jr); jac_c.append(jc)
    return {
        "reps": reps,
        "remove_median": float(np.median(jac_r)),
        "remove_iqr": float(np.percentile(jac_r, 75) - np.percentile(jac_r, 25)),
        "recommend_median": float(np.median(jac_c)),
        "recommend_iqr": float(np.percentile(jac_c, 75) - np.percentile(jac_c, 25)),
        "raw_remove": jac_r,
        "raw_recommend": jac_c,
    }


def _jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def contamination_pull(snap: Snapshot, cfg: Config, model, flags_by_user):
    """Dispersion of held-entry remove-scores before vs after removing the
    top-flagged users. A pull < 1 means the cohort tightened (flagged users
    were inflating dispersion) -> consistency."""
    H = model.H
    held_scores = []
    for i in range(snap.n_users):
        c = model.cohort_of(i)
        for j in np.where(H[i])[0]:
            if model.count_E[j] >= cfg.s_min:
                held_scores.append(-float(c.ell[j]))
    before = np.std(held_scores) if held_scores else 0.0

    n_flag = [(i, len(f["remove"]) + len(f["recommend"])) for i, f in enumerate(flags_by_user)]
    n_flag.sort(key=lambda x: -x[1])
    keep = min(snap.n_users, int(snap.n_users * (1 - cfg.contamination_pull_top_frac)))
    flagged_users = {i for i, _ in n_flag[: snap.n_users - keep]}
    after_scores = []
    for i in range(snap.n_users):
        if i in flagged_users:
            continue
        c = model.cohort_of(i)
        for j in np.where(H[i])[0]:
            if model.count_E[j] >= cfg.s_min:
                after_scores.append(-float(c.ell[j]))
    after = np.std(after_scores) if after_scores else 0.0
    return {"before_std": float(before), "after_std": float(after),
            "pull_ratio": float(after / before) if before else 0.0,
            "removed_users": len(flagged_users)}


def leave_cohort_out(snap: Snapshot, cfg: Config, model, feats, max_cohorts=8):
    """Hold out entire RESOLVED cohorts (role,dept groups with >= min_cohort_size
    members); for their members, recompute ℓ at the coarser (role) level using a
    model fit WITHOUT those members; Spearman ρ between within-cohort ℓ and
    leave-cohort-out ℓ. Closest analog to generalization without labels."""
    from scipy.stats import spearmanr
    # group users by (role, dept) — the level most users resolve at
    by_cohort = {}
    for i in range(snap.n_users):
        key = (snap.job_role[i], feats.dept[i])
        by_cohort.setdefault(key, []).append(i)
    candidates = [(k, v) for k, v in by_cohort.items() if len(v) >= cfg.min_cohort_size]
    candidates = candidates[:max_cohorts]
    rhos = []
    for key, members in candidates:
        keep_idx = [i for i in range(snap.n_users) if i not in set(members)]
        if len(keep_idx) < cfg.min_cohort_size * 2:
            continue
        sub = Snapshot(
            user_id=[snap.user_id[i] for i in keep_idx],
            job_role=[snap.job_role[i] for i in keep_idx],
            reporting_manager=[snap.reporting_manager[i] for i in keep_idx],
            project_code=[snap.project_code[i] for i in keep_idx],
            location=[snap.location[i] for i in keep_idx],
            entitlements=[list(snap.entitlements[i]) for i in keep_idx],
            manager_parent=snap.manager_parent, manager_depth=snap.manager_depth,
            all_entitlements=snap.all_entitlements, all_roles=snap.all_roles,
            all_locations=snap.all_locations, all_managers=snap.all_managers,
            n_users=len(keep_idx),
        )
        res = run(sub, cfg)
        sub_model = res.model
        within, heldout = [], []
        for i in members:
            c = model.cohort_of(i)
            for j in np.where(c.held_count > 0)[0]:
                e = model.ents[j]
                w = float(c.ell[j])
                lo = _coarser_ell(sub_model, snap, i, e)
                if lo is None:
                    continue
                within.append(w); heldout.append(lo)
        if len(within) >= 5:
            rho, _ = spearmanr(within, heldout)
            if not np.isnan(rho):
                rhos.append(float(rho))
    return {"n_cohorts_tested": len(rhos),
            "mean_rho": float(np.mean(rhos)) if rhos else 0.0,
            "median_rho": float(np.median(rhos)) if rhos else 0.0,
            "raw_rhos": rhos}


def _coarser_ell(sub_model, snap, i, e):
    """ℓ(e) at the coarser ROLE level for user i's identity, read from the
    leave-cohort-out sub-model (user i was removed, but the role cohort remains)."""
    role = snap.job_role[i]
    cid = sub_model.cohort_id_by_level["role"].get((role,))
    if cid is None:
        return None
    c = sub_model.cohorts[cid]
    j = sub_model.ent_index.get(e)
    if j is None:
        return None
    return float(c.ell[j])


def tier0(snap: Snapshot, cfg: Config, result, seed=1):
    """Run all Tier-0 checks. `result` is a PipelineResult from the full run."""
    model = result.model
    feats = result.feats
    flags = result.flags_by_user
    boot = bootstrap_stability(snap, cfg, flags, seed=seed)
    pull = contamination_pull(snap, cfg, model, flags)
    lco = leave_cohort_out(snap, cfg, model, feats)
    passed = (boot["remove_median"] >= cfg.jaccard_gate and
              boot["recommend_median"] >= cfg.jaccard_gate and
              lco["mean_rho"] >= cfg.spearman_gate)
    return {"bootstrap": boot, "contamination_pull": pull,
            "leave_cohort_out": lco, "passed": passed}


def tier1_sample(flags_by_user, snap, model, n_per_stratum=2):
    """Stratified sample of flagged orphaned entitlements across
    (cohort_level x Fisher_label x rare_held x lift_band) for manager review.
    Returns a list of sample rows. No labels gathered."""
    bands = [(0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, float("inf"))]

    def band(ell):
        for a, b in bands:
            if a <= abs(ell) < b:
                return f"{a}-{b}"
        return "high"

    strata = {}
    for i, f in enumerate(flags_by_user):
        for t in f["remove"]:
            key = (t.cohort_level, t.fisher_label, t.rare_held, band(t.ell))
            strata.setdefault(key, []).append((snap.user_id[i], t))
    sample = []
    for key, items in strata.items():
        for user_id, t in items[:n_per_stratum]:
            sample.append({
                "stratum": key, "user_id": user_id, "entitlement": t.ent,
                "lift": t.ell, "cohort_level": t.cohort_level,
                "fisher_label": t.fisher_label, "rare_held": t.rare_held,
                "n_cohort": t.n_cohort, "n_holding": t.n_cohort_holding,
            })
    return {"n_strata": len(strata), "sample_size": len(sample), "sample": sample}