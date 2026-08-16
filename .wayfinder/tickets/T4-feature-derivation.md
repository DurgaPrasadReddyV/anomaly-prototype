# T4 — Define the feature-derivation & peer-cohort model [grilling]

## Question

Decide how to **derive relational features from the given categorical snapshot only**, and how to define a user's **peer cohort** used by both detection and recommendation. Specifically:

- **Manager hierarchy → department/org-unit:** the reporting-manager chain is a tree. How many levels up (2? 3?) defines "department"? Walked deterministically from the manager column, or learned? How to handle cycles/broken chains.
- **Global same-project teams:** users with the same project code at different locations can form an equivalent "team" — define the equivalence (project code alone? project + sub-function? project + manager-cluster) and whether location should be a *feature* or a *cohort key*.
- **Peer cohort definition:** is a peer group a conjunction of fixed feature values (role ∧ department ∧ project ∧ location), a learned cluster/embedding, or a soft (weighted) neighborhood? This drives both "anomalous for your peers" and "what your peers have."
- **High-arity handling:** manager IDs and entitlements are high-arity — does that force embedding/graph cohorts over rule-conjunction cohorts?

Blocked by T2 and T3 (informed by what the SOTA/IAM research says is tractable and effective). Resolved via `/grilling` + `/domain-modeling` with the user.

## Resolution

RESOLVED (grilling with user, 2026-08-15). Locked decisions:

**Derived features — all from the snapshot, NONE using access/entitlements (avoids the T3 circularity trap):**

1. **`dept(u)` — department from manager hierarchy.** Walk `reporting_manager` up `d≈2–3` levels; two users share a department ⇔ they share that ancestor node. Broken chains/cycles → singleton dept. *Math: tree-ancestor equivalence at depth d on the manager graph.*
2. **`global_team(u)` — real project across locations, recovered by clustering.** Project codes are manager/location-local, so code equality ≠ same project. For each code `p`, build an **identity signature** `s(p) = [role-mix histogram, dept histogram, location set, manager-ancestor set]` from members' *non-access* attributes, then cluster codes by signature similarity (agglomerative, Jaccard/χ²). Near-identical signatures merge → one global team. **Entitlements are NOT in the signature** — only identity attributes.
3. **`sub_team(u)` — splitting one code's many projects.** `sub_team` = the 2nd-level reporting manager (one below the multi-project manager). Used as a within-code refinement, not a hard cohort key.

**Entitlements:** a **flat** set of IDs → XOR split and lift run over one flat high-cardinality space → support floors + probability shrinkage are load-bearing (T1/T2).

**Hard peer-cohort key:** **`(job_role, dept, global_team)`**.
- **Location** is a **soft** ranking/tie-break signal, NOT a membership key (user confirmed it over-segments global roles).
- **`sub_team`** refines within a multi-project code only when a cohort is internally heterogeneous.
- Cohorts are **identity-only** — never defined from access patterns.

Hand-off to T5: the core model now operates over cohorts keyed by `(role, dept, global_team)` with a flat entitlement space; the remaining decision is the mathematical model(s) for the within-cohort lift + the bidirectional remove/recommend scoring + significance.