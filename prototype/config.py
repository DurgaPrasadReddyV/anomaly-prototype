"""Named tunable defaults for the entitlement anomaly prototype.

Every value marked ⟦tunable⟧ in the T5/T6 resolutions lives here as a named
default. The mechanism is fixed by the spec; only these values move, and they
are revisable after Tier-1 spot-check feedback (per T5's "mechanism fixed,
values tunable" pattern). The TUI's [t] tweak action mutates a *copy* of this
config so the canonical defaults are never silently changed.
"""

from dataclasses import dataclass, field, asdict
from typing import Tuple


@dataclass
class Config:
    # --- Population (prototype only; real data ignores these) ---
    n_users: int = 5000
    n_entitlements: int = 80
    n_roles: int = 25
    n_locations: int = 12
    n_global_projects: int = 30
    seed: int = 42

    # --- T4: feature derivation ---
    dept_depth: int = 2          # manager-ancestor levels up that define `dept`
    manager_tree_depth: int = 3  # depth of the synthetic manager tree
    # global_team clustering of project codes by identity signature
    cluster_distance_threshold: float = 0.35  # agglomerative merge cutoff (1-Jaccard)
    min_cohort_size: int = 20    # below this -> cohort fallback kicks in

    # --- T5: score core ---
    s_min: int = 10              # global support floor: count(E) < s_min -> no lift emitted
    shrinkage_lambda: float = 8.0  # empirical-Bayes weight toward role-level prior for theta_c
    # self-cleaning pass: down-weight (not drop) flagged anomalies from the normal pool, once
    selfclean_quantile: float = 0.95  # held entries above this remove-score quantile get down-weighted
    selfclean_downweight: float = 0.5  # weight applied to flagged entries when re-estimating theta
    # rare-held tag: an entitlement held by the user that is globally rare
    rare_held_prevalence: float = 0.02  # P(E) <= this -> globally rare

    # --- T5: Fisher guardrail ---
    fisher_alpha: float = 0.05
    underpowered_min_cell: int = 5    # expected cell count below this in every role stratum -> underpowered
    underpowered_min_stratum_n: int = 20  # role stratum smaller than this contributes no p

    # --- T5: SoD constraint layer ---
    sod_cooccur_pvalue: float = 0.01    # negative-co-occurrence Fisher p below this -> mined forbidden pair (soft cue)
    sod_expected_ratio: float = 0.25    # observed/expected co-occurrence below this also flags a forbidden pair
    sod_min_support: int = 10           # both E,E' must have global support >= this to be mined
    sod_external_rules: Tuple = ()      # external (hard) forbidden pairs, filled from real policy later

    # --- T6: the cut (asymmetric per-user top-K with cohort-relative quantile floor) ---
    remove_k: int = 5
    remove_quantile_floor: float = 0.95   # top-5% within-direction cohort-relative floor
    recommend_k: int = 10
    recommend_quantile_floor: float = 0.90  # top-10% within-direction cohort-relative floor

    # --- T6: recommend-safety gate stack (over T5 base) ---
    k_cohort: int = 5             # min distinct cohort members holding E for recommend eligibility
    recommend_prevalence_floor: float = 0.20  # min cohort prevalence for recommend eligibility
    corroboration_levels: int = 2  # min fallback-chain levels with lift>0 for a recommend
    # manager-agreement is a soft badge, no gate

    # --- T6: Tier-0 validation ---
    bootstrap_reps: int = 30      # B; spec default 100, lowered for prototype speed
    jaccard_gate: float = 0.60    # per-direction bootstrap Jaccard@K must reach this
    spearman_gate: float = 0.50   # leave-cohort-out rho must reach this
    contamination_pull_top_frac: float = 0.10  # top-flagged users removed for the dispersion-shift stat

    def snapshot(self) -> "Config":
        """An independent copy for the TUI to mutate without touching defaults."""
        return Config(**asdict(self))

    def items(self):
        return asdict(self).items()


DEFAULTS = Config()