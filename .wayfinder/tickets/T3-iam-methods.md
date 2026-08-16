# T3 — Survey IAM / role-mining & access-recommendation methods [research]

## Question

Survey the **identity-and-access-management-specific** literature and adjacent recommendation methods that apply to our problem: from a single snapshot of categorical user features + entitlements, **detect orphaned entitlements** (user has, shouldn't) and **recommend missing ones** (peers have, user lacks) — unsupervised, no synthetic data, pure categorical, medium scale. Cover:

1. **RBAC role mining / role engineering** — CompleteMiner, FastMiner, role-mining algorithms (RMA), graph/cluster-based role mining, minimum-description-length role mining. How roles induce "expected entitlements" and flag deviations.
2. **Separation-of-Duty (SoD)** and constraint mining for access anomalies.
3. **Access certification / access-review automation with ML** — least-privilege analysis, peer-group deviation, published industry/academic approaches (and the public methods behind SailPoint/Saviynt/Veza-style IGA tooling, to the extent disclosed).
4. **Permission/entitlement recommendation** — association-rule-based access recommendation, collaborative filtering / matrix factorization over user×entitlement, graph-based (user–permission bipartite) recommendation, itemset/collaborative recommenders for access requests.
5. **User-clustering / peer-group definition** for access review (how "peers" are defined from features like role/project/location/manager).

For each: precise **math formulation** (the objective/score), **data assumptions** (clean baseline needed? contamination tolerated? labels?), **scalability** at 10k–100k users with high-arity entitlements, **interpretability** for reviewers, and crucially **how detection and recommendation are two directions of the same model** (or where they diverge). Note where the method assumes history or labels we don't have.

Deliverable: write to `C:/Users/dpven/source/anomaly/.wayfinder/research/iam-methods.md`. End with the **2–3 most promising method families** for our constraints, each with the math and the bridge between "remove" and "recommend." Return a concise summary as your final message.

## Resolution

RESOLVED (research subagent). Full findings: `C:/Users/dpven/source/anomaly/.wayfinder/research/iam-methods.md` (1017 lines, 10 sections).

Bidirectional residual is the domain's core insight: every role-mining method yields `E = UPA XOR (UA ∘ PA)`, split into **E⁻** (orphaned → remove) and **E⁺** (missing → recommend). Key specifics:
- **MDL4BMF Typed-XOR** gives the cleanest split with per-entry bit-cost as anomaly score. Basic RMP's 0-consistency forces contaminants into roles (no anomalies); only delta-approx, MDL, and probabilistic models tolerate contamination.
- **SoD/constraint mining is remove-only by construction** (`NOT(u has p AND u has q)`) — add side needs the dual positive association. **Stratified two-sided Fisher contingency** is the one statistical machine yielding both tails; must stratify by peer features to fix the i.i.d. violation. **FaME's M^T M** sparse-matmul trick makes O(m²) co-occurrence pairs tractable (900M pairs in minutes).
- Vendor access-cert ML converges on **percentage-of-peers** framing; **Oracle patent** is the cleanest bidirectional formulation (same individual-vs-aggregate deviation → remove for outlier+has, recommend for inlier+lacks). Synthesized bridge: **IDF inverts between directions** — remove favors rare-held (high IDF/low prevalence); recommend favors common-missing (low IDF/high prevalence).
- **Boolean MF (Asso)** gives an interpretable bidirectional split (E_u uncovered 1s = orphans, E_o overcovered 0s = missing); real-valued MF/BPR are opaque and popularity-biased; use robust/trimmed MF so orphans don't poison factors.
- **Peer-group circularity** (peers defined by access get polluted by anomalous access) is broken by **identity-attribute GROUP-BY** (role + project + location + manager); hybrid (identity scope + entitlement Jaccard refinement) is the sweet spot.

Top 3 families: **(A)** identity-stratified IDF-weighted peer-deviation centroid (most interpretable/robust/scalable); **(B)** MDL/BMF Typed-XOR error split (most principled bridge, single solve → E⁺/E⁻ with bit-cost scores); **(C)** stratified two-sided Fisher/SoD (interpretable remove via SoD, positive tail = recommend, SoD doubles as guardrail). Compose into a three-layer ensemble with **separate add/remove thresholds** due to asymmetric error profiles.