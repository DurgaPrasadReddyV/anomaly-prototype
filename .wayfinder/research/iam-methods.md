# IAM Methods Survey: Unsupervised Categorical Entitlement Anomaly Detection & Recommendation

**Date:** 2026-08-15
**Scope:** Wayfinder research survey for detecting orphaned entitlements (remove) and recommending missing ones (add) from a single snapshot of categorical user features + entitlement assignments.

---

## 1. Problem Statement and Constraints

**Input (single snapshot):**
- Categorical user features: location, project code, job role, reporting manager
- Entitlement assignments: binary user x entitlement matrix A, A[u,e]=1 iff user u holds entitlement e

**Goal (bidirectional):**
- **Orphaned (remove):** user has an entitlement they shouldn't (leftover from old roles/projects)
- **Missing (recommend):** peers have an entitlement, user lacks it

**Hard constraints:**
- Unsupervised; NO synthetic data; NO labels
- Pure categorical features; NO continuous/behavioral signals
- NO change history / NO audit logs / NO usage data (single snapshot only)
- Medium scale: 10k-100k users
- High-arity entitlements (thousands to tens of thousands)
- Interpretable for human access reviewers
- Bidirectional (same model supports remove + recommend, or explicit articulation of where they diverge)

**Explicit non-goals (history-dependent methods marked for contrast):**
- "Unused access" detection (requires usage logs) — out of scope
- Temporal/behavioral anomaly detection (requires history) — out of scope

---

## 2. The Remove/Recommend Duality — Cross-Cutting Framing

A central finding across all five research streams: **the two directions share a mathematical structure but diverge in their failure modes and their rarity weighting.** Every method admits a pair of scores:

```
score_remove(u,e)   : quantifies "u has e but probably shouldn't"   (A[u,e]=1, evidence weak)
score_recommend(u,e): quantifies "u lacks e but probably should"    (A[u,e]=0, evidence strong)
```

**The universal asymmetry (the load-bearing insight, assembled from multiple sources):**
- **Remove** favors RARE entitlements the user holds (high IDF, held, peer-prevalence low)
- **Recommend** favors COMMON entitlements the user lacks (low IDF, lacking, peer-prevalence high)

Formally, with `idf(e) = log(N / df(e))` where `df(e)` = number of users holding e:

```
score_remove(u,e)   = idf(e) * [A[u,e]=1] * deviation(u, peers_u)        # rare-held => suspicious
score_recommend(u,e)= -idf(e)* [A[u,e]=0] * prevalence_g(e)             # common-missing => suspicious
```

The IDF weight INVERTS between directions. No single published source states this explicitly, but it is the natural synthesis of:
- SailPoint's "Rare Access = held by <1%" (remove side, high-IDF) + ">70% of peers have it" (recommend side, low-IDF)
- Oracle patent US12568087B2's symmetric outlier logic (inlier without access => recommend grant)
- The peer-clustering literature's identity-attribute-robust centroid

**Where the bridge breaks (universal failure modes):**
1. **Popularity bias floods recommend.** Proven for MF/BPR (Zhu et al. WSDM 2021): popular entitlements get inflated scores for everyone => false adds. Mitigations: BiRank symmetric normalization; NCE depopularization; popularity-discount factor.
2. **Cold-start hurts recommend more than remove.** A user with a rare profile has few peers; user-based recommend unreliable. Item-based similarity and graph methods are more robust.
3. **Legitimately-rare/standalone entitlements cause remove false positives.** An entitlement every user gets by default (no antecedents) or a genuinely-correct rare grant looks orphaned. Mitigation: require positive incompatibility evidence (anti-association rule) rather than mere absence of support; or require the entitlement to be "bundle-typical" before flagging.
4. **SoD is invisible to CF/MF/PPR.** Low similarity reads as "unrelated," not "forbidden." Anti-association rules and constraint-aware BMF are the right tools.
5. **Compression/minimality is not anomaly ranking.** Every role-mining objective optimizes compactness; the residual is a byproduct, not the objective. No method directly optimizes anomaly-ranking quality.
6. **"Noise" conflates legitimate-rare with orphaned.** Single-snapshot mining cannot distinguish "user legitimately has a rare entitlement" from "user was mistakenly granted it." Disentangling requires business-context attributes (which we have) or history (which we don't).

---

## 3. Stream 1 — RBAC Role Mining / Role Engineering

### 3.1 Methods surveyed

| Method | Source | Objective | Snapshot OK? | Bridge strength |
|---|---|---|---|---|
| CompleteMiner (CM) | Vaidya et al. CCS 2006 | Enumerate all intersections; priority = \|e(r)\|*alpha + \|n(r)\| | Yes | Weak (post-hoc residual only; 0-consistent => E empty) |
| FastMiner (FM) | Vaidya et al. CCS 2006 | Pairwise intersections only; same priority | Yes | Weak (same as CM) |
| Role Mining Algorithm (RMA) | Vaidya et al. TISSEC 2010 | min k=\|R\| s.t. UA o PA = UPA (0-consistent); delta-approx allows delta errors | Yes | Moderate (delta-approx/min-noise gives E but delta is budget, not ranking) |
| Edge-RMP / HPe | Vaidya et al. JCS 2009; Molloy SACMAT 2009 | min \|UA\|+\|PA\| | Yes | Weak (admin-edge minimization orthogonal to anomaly) |
| Graph/cluster (ORCA) | Schlegelmilch & Steffens SACMAT 2005 | Graph-cut clustering of bipartite UPA | Yes | Weak-Moderate (clustering absorbs outliers) |
| Graph embedding | Abolfathi et al. HICSS 2020; IRMAOC 2025 | node2vec + k-means; LFM overlapping communities | Yes | Moderate (scalable but opaque) |
| **MDL role mining (MDL4BMF)** | Miettinen & Vreeken TKDD 2014; Vavilis et al. ARES 2016 | min L(A,H) = L(H) + L(E); Typed XOR splits E into E+ (missing) and E- (orphaned) | Yes | **Strong** (typed XOR is exactly the bidirectional split; bit-cost = surprise) |
| Role hierarchy (HM/FCA) | Molloy et al. SACMAT 2008; Colantonio IFIP 2008 | Formal concept lattice; minimize WSC | Yes | Moderate (best interpretability; worst scalability; blows up under noise) |
| Kuhlmann et al. 2003 | SACMAT 2003 | Industrial clustering + business validation | Yes | Implicit only |
| Coyne & Weil (survey) | IT Professional 2013 | RBAC-A hybrid; roles + attributes | N/A (conceptual) | Conceptual justification for conditioning on business attributes |
| **Probabilistic (Frank/Buhmann/Basin)** | SACMAT 2010; TISSEC 2013; JMLR 2012 | Generative model; P(p\|u,model) | Yes | **Strongest** (surprising-presence=orphaned; surprising-absence=missing from one model) |

### 3.2 Key formulations

**RMA / Boolean Matrix Decomposition (the core):**
```
Given UPA (n x m Boolean), find roles R, UA (n x k), PA (k x m) s.t. UA o PA = UPA (Boolean product)
- Basic RMP:     min k = |R|  s.t. UA o PA = UPA           (0-consistent; NP-complete)
- delta-Approx:  min k  s.t. |UA o PA XOR UPA| <= delta    (allows noise; NP-complete)
- Min-noise:     given k, min |UA o PA XOR UPA|            (minimizes residual for fixed k)
- Edge-RMP:      min |UA| + |PA|  s.t. 0-consistency       (NP-hard, independent of basic RMP)
```

**The generic residual-based bridge (applies to ALL role-mining methods):**
```
E = UPA XOR (UA o PA)
E- (orphaned) = UPA AND NOT(UA o PA)   # user has p, no mined role covers p => remove
E+ (missing)  = (UA o PA) AND NOT UPA   # a mined role of u grants p, u lacks p => recommend
```

**MDL4BMF (the cleanest theoretical bridge):**
```
L(A, H) = L(H) + L(E)            # total description length = model cost + error cost
Best factorization minimizes L(A,H).
Typed XOR Data-to-Model (TXD) encoding splits E into:
  E+ (additive errors)  = (B o C) AND NOT A   # model says 1, data says 0 => MISSING
  E- (subtractive errors)= A AND NOT(B o C)  # data says 1, model says 0 => ORPHANED
Per-entry bit cost = log(v choose w) gives a natural anomaly score (more surprising = more bits).
```

**Probabilistic role mining (Frank/Buhmann/Basin) — MAC / DDM:**
```
Mixture noise model:
  p_mix(x | z, beta, r, epsilon) = prod_{i,d} [ epsilon * p_N(x_id | r) + (1-epsilon) * p_S(x_id | L_i, beta) ]
  where p_S is structural emission (noisy-OR over assigned roles), p_N is global noise Bernoulli(r)

Generative model gives P(p | u, model):
  Orphaned  = P(p|u,model) low AND user has p   (surprising presence)
  Missing   = P(p|u,model) high AND user lacks p (surprising absence)
```

### 3.3 Data assumptions
- ALL role-mining methods take a single snapshot of UPA; NO labels, NO history, NO audit logs required.
- Basic RMP assumes a CLEAN baseline (0-consistency forces contaminants into roles => E empty => no anomalies).
- delta-Approx / Min-noise / MDL / probabilistic models TOLERATE contamination (explicit noise/error term).
- The "clean UPA^0 exists" assumption (Frank et al.) is an assumption, not verified; systematic mis-provisioning violates it.

### 3.4 Scalability
- All variants NP-complete/NP-hard. Exact ILP infeasible at 10k-100k users.
- CM: exponential in distinct initial roles (worst case 2^|R_initial|). Impractical.
- FM: O(n^2 * m). Manageable with sampling.
- MDL4BMF: NP-hard; Asso greedy hierarchical with MDL early stopping; near-convex in k enables binary search. Tested to ~thousands of rows.
- Graph embedding (Abolfathi): 108k users x 4k entitlements, 56M assignments, NMF + thresholding, 96-99% accuracy.
- HM/FCA: concept lattice exponential worst-case; could not compute on some larger datasets.
- Probabilistic MAC/EM: O(n*k*d) per iteration; feasible at 10k, needs minibatching beyond.

### 3.5 Interpretability
- Roles = permission sets (readable). But role-mining objectives optimize compactness, not interpretability; mined roles can be "synthetic and unintuitive" (Frank et al. SACMAT 2010).
- MDL: strong — bit-cost gives information-theoretic "why this entitlement is anomalous."
- HM/FCA: strongest — concept lattice gives roles WITH semantic hierarchy (junior subset senior). Worst scalability.
- Probabilistic: P(p|u) is a calibrated probability — most reviewer-friendly anomaly score.

### 3.6 Where the bridge breaks (role mining specific)
1. Compression/minimality != anomaly ranking. The residual E is a byproduct, never the objective.
2. "Noise" conflates legitimate-rare with orphaned. Only business attributes (which we have) or history (which we don't) can disentangle.
3. The "missing" direction is weaker than "orphaned." Compression has no notion of "should"; only the probabilistic framing gives a principled "should" via high P(p|u) but absent.
4. Model-order selection (k, delta) is sensitive and unknown a priori.

### 3.7 Key sources
- Vaidya et al. CCS 2006 (CM/FM): https://doi.org/10.1145/1180405.1180424
- Molloy et al. SACMAT 2009 (evaluation): https://www.cs.purdue.edu/homes/ninghui/papers/eval_role_mining_sacmat09.pdf
- Vaidya et al. TISSEC 2010 (RMP formal): https://doi.org/10.1145/1805974.1805983
- Miettinen & Vreeken MDL4BMF TKDD 2014: https://doi.org/10.1145/2601437
- Vavilis et al. Role Mining with Missing Values ARES 2016: https://zannone.win.tue.nl/publication/VAVI-EGNE-PETK-ZANN-16-ARES.pdf
- Frank, Buhmann, Basin SACMAT 2010 (Inference RMP): https://doi.org/10.1145/1809842.1809851
- Frank, Buhmann, Basin TISSEC 2013 (probabilistic): https://people.inf.ethz.ch/basin/pubs/tissec-rolemining2013.pdf
- Frank, Buhmann, Basin JMLR 2012 (MAC): https://jmlr.org/papers/volume13/frank12a/frank12a.pdf
- Mitra et al. survey 2016: https://doi.org/10.1145/2871148
- Schlegelmilch & Steffens ORCA 2005: https://doi.org/10.1145/1063979.1064008
- Abolfathi et al. HICSS 2020: https://doi.org/10.24251/hicss.2020.242
- Kuhlmann, Shohat, Schimpf SACMAT 2003: https://doi.org/10.1145/775412.775435
- Coyne & Weil IT Professional 2013: https://doi.org/10.1109/mitp.2013.37
- Colantonio et al. IFIP SEC 2008: https://dl.ifip.org/db/conf/sec/sec2008/ColantonioPO08.pdf

---

## 4. Stream 2 — Separation-of-Duty (SoD) and Constraint/Policy Mining

### 4.1 Central thesis
**SoD is remove-only by construction.** Every SoD formulation is a constraint of the form `NOT(u has p AND u has q)` (or a cardinality bound). It can only flag co-occurrences that should NOT exist. No SoD method, however mined, proposes a missing entitlement. For the add side you need the dual: positive association / peer similarity. SoD's only constructive role on the add side is as a **guardrail** (never recommend an entitlement that creates a violation).

### 4.2 Methods surveyed

| Approach | Source | Snapshot OK? | Side served | Scalability |
|---|---|---|---|---|
| Static SoD (SSoD) / SMER | Gligor et al. 1998; Ahn & Sandhu 2000; Li et al. TISSEC 2007 | Yes (checks given policy) | Remove | O(\|constraints\| x \|users\|) |
| Anti-Apriori constraint mining | Ma et al. 2012 | **Yes** | Remove | O(m^2) pairs; single-scan |
| **Fisher exact / negative association** | DISCOVER 2016; MOCA 2016; Mexican 2020; FaME 2021 | **Yes** | **Remove (neg tail) + Add (pos tail)** | O(m^2); FaME matmul trick: 900M pairs in min |
| Bauer positive association rules | Bauer et al. SACMAT 2008 | Reinterpretable to snapshot (treat assignments as transactions) | Add (native) | Apriori exponential; FPGrowth linear-ish |
| Constrained role mining (EBMD) | Lu et al. IEEE TDSC 2012 | Yes | Both (indirect, role-embedded) | NP-hard; MIP heuristics |
| Log-based policy mining | Molloy et al. SACMAT 2012; Sanders & Yue ACSAC 2019; Baumgrass 2012 | **NO (needs logs)** | Both (gold standard, unavailable) | N/A |
| **Negative+Positive ABAC rule mining** | Iyer & Masoumzadeh SACMAT 2018 | **Yes** | **Both (native)** | O(n^2 d^5) |
| Commercial recommenders | SailPoint, Google IAM, RadiantOne, Okta | Mixed (peer-OK, usage-needs-history) | Remove + Add (split engines) | Varies |

### 4.3 Key formulations

**Static SoD (SSoD):**
```
ssod(RS, k): no user may be authorized for k or more roles in conflicting set RS (at most k-1).
Permission-centric (stronger): for all u, for all cp in CP: |permissions(roles*(u)) intersect cp| <= 1
```

**Anti-Apriori (Ma et al.) — negative association rules from a snapshot:**
```
Input: binary UPA matrix M (m users x n permissions)
Mine anti-association rules of three forms: X => NOT Y, NOT X => Y, NOT X => NOT Y
support(X) = fraction of users holding itemset X
confidence(X => NOT Y) = support(X union NOT Y) / support(X)  # fraction of X-holders who do NOT hold Y
High-confidence X => NOT Y  =>  mutually-exclusive-permissions constraint (candidate SoD)
```

**Fisher exact test on the 2x2 contingency table (the statistically rigorous version):**
```
For each entitlement pair (p, q):
           q=1    q=0
  p=1     n_11   n_10
  p=0     n_01   n_00

Under independence: E[n_11] = (n_11+n_10)(n_11+n_01)/N
One-sided Fisher exact test (hypergeometric): p-value for observing n_11 or fewer co-occurrences.
  Significant low p-value (after multiple-testing correction) => p,q mutually exclusive => SoD candidate.
Odds ratio OR = (n_11 * n_00) / (n_10 * n_01);  OR < 1 => negative association.

BIDIRECTIONAL USE OF THE SAME TABLE:
  Negative tail (OR << 1, low p): p,q mutually exclusive  => user holding both => REMOVE one
  Positive tail (OR >> 1, high p): p,q strongly co-occur   => user holding p, lacking q => RECOMMEND q
```

**Critical caveat (DISCOVER):** Fisher/Binomial tests assume i.i.d. per-user baseline probabilities. Access data violates this (a developer's baseline differs from a marketer's). FIX: stratify the contingency test by the categorical features we have (job role, project code, location, manager) — test exclusivity WITHIN a peer stratum. This is both statistically necessary and interpretability-positive ("in your job role, X and Y never co-occur").

**FaME scalability trick (the key enabler for high-arity):**
```
All-pairs contingency tables via a single sparse matrix product:  C = M^T * M
C[i,j] = n_11(i,j) for all pairs at once.
Then apply log-Fisher per pair. Reports ~100x speedup; 900 million pairs in minutes.
For m=10^4 entitlements: ~5x10^7 pairs, tractable. For m=10^5: ~5x10^9, borderline but
support-threshold pruning (drop rare entitlements) + Duan & Street correlation upper bounds
make it feasible.
```

**Bauer positive association rules (the add-side dual):**
```
Apriori over access assignments (reinterpreted from logs to snapshot transactions).
Rule premise -> conclusion, e.g. A AND B -> D
support(itemset) = fraction of users where itemset jointly present
confidence(A AND B -> D) = P(A,B,D)/P(A,B)
Misconfiguration (missing) = user where premise holds (A,B true) but conclusion does NOT (D false).
  => recommend add D.
Feedback scoring (needs history for tuning; rule-mining itself snapshot-feasible).
Best params: minsup 0.3-0.5, minconf 0.3-0.5.
Reported: 58% coverage of intended policy, 44% reduction in high-latency accesses.
```

**Positive + Negative ABAC rule mining (Iyer & Masoumzadeh — the one genuinely bidirectional single-snapshot method):**
```
Extends PRISM rule miner to extract BOTH PERMIT and DENY ABAC rules from an access-control state.
Rules = conjunctions of attribute expressions (attribute-value pairs) + effect (PERMIT/DENY).
DENY-overrides conflict resolution; DENY as default.
Complexity O(n^2 d^5). Finding: ~77% of policies requiring DENY rules cannot be represented
with PERMIT rules alone — negative rules are necessary.
  PERMIT rule matching user but user lacks entitlement => RECOMMEND (add)
  DENY rule matching user but user holds entitlement => REMOVE
```

### 4.4 Data assumptions
- SSoD checking, Anti-Apriori, Fisher contingency, ABAC rule mining: **all snapshot-sufficient, no history, no labels.**
- Bauer positive rules: originally needs logs; reinterpretable to snapshot (assignments as transactions).
- Log-based methods (Molloy generative, Sanders & Yue, Baumgrass): **do NOT survive** our no-history constraint. They define the gold-standard bidirectional framework (measure over- and under-privilege directly via usage) but are unavailable. They confirm that true bidirectional detection ideally uses usage; our snapshot-only setting forces substituting peer assignment patterns for usage patterns.

### 4.5 Interpretability ranking (remove side)
1. Pairwise SoD with stats: "X and Y never co-occur in your role (p=3e-7, OR=0.02); you hold both." Best remove message.
2. ABAC DENY rules: "Users in your project+role are denied Y; you hold it." Attribute-stratified.
3. Anti-association rules: "Users with X essentially never hold Y (conf 0.95); you hold both."

### 4.6 Bidirectional bridge (SoD-specific)
SoD is remove-only. The bridge to recommend is ORTHOGONAL: you pair SoD mining (remove) with positive association mining (add) from the same snapshot. The Fisher contingency framework is the one place where the bidirectional bridge is natural — run a two-sided test per pair; negative tail for remove, positive tail for add. SoD as a guardrail: every add recommendation must be filtered through the mined SoD set — never recommend an entitlement that creates a violation. This is the only constructive role SoD plays on the add side.

### 4.7 Key sources
- Ahn & Sandhu RCL 2000: https://profsandhu.com/journals/tissec/p207-ahn.pdf
- Li et al. SMER/SSoD TISSEC 2007: https://dl.acm.org/doi/10.1145/1237500.1237501
- Ma et al. Anti-Apriori 2012: https://www.sciencedirect.com/science/article/pii/S0895717711000719
- Lu et al. EBMD IEEE TDSC 2012: https://dl.acm.org/doi/10.1109/TDSC.2012.21
- Bauer et al. SACMAT 2008: https://users.ece.cmu.edu/~lbauer/papers/2008/sacmat08-misconfig.pdf
- Iyer & Masoumzadeh SACMAT 2018: https://www.cs.albany.edu/~amir/papers/iyer2018sacmat.pdf
- DISCOVER bioRxiv 2016: https://doi.org/10.1101/052803
- FaME CSBJ 2021: https://doi.org/10.1016/j.csbj.2021.08.001
- Mexican KDD 2020: https://doi.org/10.1145/3394486.3403124
- Duan & Street correlation search: https://www.biz.uiowa.edu/faculty/nstreet/research/correlationsearch.pdf
- Sanders & Yue ACSAC 2019: https://par.nsf.gov/servlets/purl/10175651
- Molloy, Park, Chari SACMAT 2012: https://dl.acm.org/doi/10.1145/2295136.2295145

---

## 5. Stream 3 — Access Certification / Access-Review Automation with ML

### 5.1 Methods surveyed (academic + vendor + patent)

| Method | Type | Snapshot OK? | Peer definition | Remove | Recommend | Math public? |
|---|---|---|---|---|---|---|
| Frank MAC / probabilistic role mining | Academic | Yes | NN by attributes; Hamming on access vectors | via residual X-X_hat | via residual X_hat-X | Yes (full) |
| Ion & Jana "Apples and Oranges" | Academic (Google) | Yes | categories / NB classifier | Yes (unexpectedness) | NO (not in paper) | Yes |
| AVF (Attribute Value Frequency) | Academic | Yes | global frequency | user-level only | NO | Yes |
| Mehri et al. K-prototypes | Academic | **NO (needs logs)** | K-prototypes clusters | runtime deny | NO | Partial |
| Decision Support Portal | Academic | Yes (static) | peer comparison | Yes (excessive) | Yes (missing + assoc rules) | Partial (SSRN) |
| **SailPoint (patent US10341430B1 + docs)** | Vendor/patent | Yes | **Jaccard graph + Louvain** | Yes (>70%/rare) | Partial (onboarding) | **Yes (patent)** |
| Saviynt Intelligence Engine | Vendor | Partial (usage needs hist) | 40 attrs, proprietary | Yes (outlier) | Yes (rec engine) | NO |
| Veza Authorization Graph | Vendor | Partial (activity needs hist) | authz graph | Yes (dormant/SoD) | Yes (profiles) | NO |
| Okta Governance Analyzer | Vendor | **NO (usage hist)** | undisclosed | Yes (revoke) | NO | NO |
| Ping AIC | Vendor | Yes | roles+attrs | NO | Yes (request recs) | NO |
| Omada Peer Access Analysis | Vendor | Yes | context assignments | Yes (low match warn) | Partial | Yes (simple %) |
| Microsoft Entra peer outlier | Vendor | Yes | org-chart manager chain | Yes (Deny) | NO | NO |
| **Oracle patent US12568087B2** | Patent | Yes | attribute groupings | **Yes (outlier+has)** | **Yes (inlier+lacks)** | **Yes (claims)** |
| U.S. Bank patent US20260032129 | Patent | Yes | org role | Yes (high threat) | NO (upper tail only) | Yes (z-score + Gamma CDF) |
| Andromeda patent US12634293 | Patent | Partial | cloud groups/job titles | Yes (excessive) | Yes (new-user peer) | Partial |

### 5.2 Key formulations

**SailPoint patent US10341430B1 (the most directly applicable published method):**
```
1. Each identity = binary entitlement vector. Edge between every pair sharing >=1 entitlement.
2. Edge weight = Jaccard similarity: J(A,B) = |Ent(A) intersect Ent(B)| / |Ent(A) union Ent(B)|
3. Edge pruning: remove edges with weight < threshold tau (init ~0.50, or from histogram gap)
4. Community detection = Louvain (also Fast-greedy, Label Propagation, Stochastic Block Modeling)
   Modularity Q = (1/2m) sum_ij [A_ij - k_i*k_j/2m] delta(c_i, c_j)  is peer-group quality metric
5. Feedback loop: adjust tau -> re-prune -> re-cluster -> recompute Q until Q >= Q_target
6. Per-node: clique (e.g. 0.83), mean_sim (e.g. 0.78). Low mean_sim to assigned group => outlier.

Outlier score 0-100 from factors:
  Peer Access Similarity = % similarity to closest peer
  Rare Access = % of entitlements held by <1% of all identities
  Standalone Entitlements = #entitlements not in any role/access profile
  Entitlement count vs peer average; role uniqueness; single-entitlement roles

Recommendation threshold:
  > 70% of peers have it  => thumbs up (keep)
  <= 70% (or unique)      => thumbs down (revoke)
```

**Oracle patent US12568087B2 (the cleanest bidirectional formulation found):**
```
1. Preprocess: categorical attributes -> numerical (one-hot/label/ordinal)
2. Aggregate similarity score (peer group coherence): for each attribute grouping
   (by manager, by job code, by location, by org), compute pairwise similarity scores
   between users sharing that attribute AND the access permission.
   WeightedSimilarity(A,B) = sum_k (w_k * match(A_k,B_k)) / sum_k w_k
   AggregateScore = f(weighted peer similarity scores across attributes)
3. IndividualSimilarity(target) = (1/N) sum_i Similarity(target, peer_i)
4. Outlier classification: |IndividualScore - AggregateScore| >= threshold => OUTLIER (review)
                          < threshold => INLIER (approve)
5. BIDIRECTIONAL:
   Existing access + outlier => review/remove; higher threshold => AUTO-REVOKE
   Existing access + inlier  => keep/approve
   Requested access + outlier => review (may deny); higher threshold => AUTO-REJECT
   Requested access + inlier  => approve; high-similarity => AUTO-GRANT
6. Weight adjustment: agree with recs for attribute X => increase w_X; disagree => decrease.
```

**Ion & Jana "Apples and Oranges" (least-privilege violators):**
```
Peer group g_a for user a. For each privilege p in P_a:
  N_g = |g_a|, N_gp = #users in g_a using p
  Relative frequency X_gp = N_gp / N_g
  If X_gp < threshold (0.10 Chrome, 0.05 Android): unexpectedness_a += W_p
Output: integer unexpectedness score = count of atypical security-sensitive privileges.
ASYMMETRIC BY DESIGN — only detects over-privilege (remove). No recommend direction.
```

**U.S. Bank patent (z-score + Gamma CDF):**
```
Sum inherent risk scores of entitlements per node => S_node
Peer-group mean mu_g and std sigma_g of S_node
Deviation metric = (S_node - mu_g) / sigma_g   (z-score)
Threat score = Gamma_CDF_transform(metric)   (handles skew)
REMOVE-ONLY (high threat). The z-score is symmetric in principle (negative z = under-privileged)
but the patent only uses the upper tail. Bridge breaks for recommend; the symmetry is there
mathematically but not operationalized.
```

**Omada peer access analysis (simplest, most interpretable):**
```
PeerMatch(user, entitlement) = (#peers holding entitlement) / (#peers in context group) * 100
RiskScore = sum_category ( w_category * sum_tag risk_value )
In request/approval: high peer match = approve; low peer match = warning/risk.
Snapshot OK, no history, no labels. Trivially scales to 100k+.
```

### 5.3 Data assumptions — the history boundary
- **Snapshot-only vendors:** SailPoint (outliers/rare-access), Omada (peer %), Ping (peer recs), Microsoft Entra (org-chart outlier). These work from current assignments only.
- **History-required vendors:** Saviynt (usage patterns, certification history), Veza (activity insight), Okta (usage history, past decisions), AWS IAM Access Analyzer (CloudTrail). These conflate "unused" (history) with "orphaned/outlier" (snapshot) in marketing; the methods are distinct. For our snapshot-only setting, restrict to peer-deviation + rarity signals and explicitly exclude "unused access."
- **AVF:** single-pass O(n*m), no peer baseline, but flags outlier USERS not outlier entitlements — weak for per-entitlement remove/recommend.

### 5.4 The IDF-asymmetry bridge (synthesized, not in any single source)
The composite that fits our problem, assembled from the pieces:
```
For REMOVE:  risk_remove(u,e) = idf(e) * [A[u,e]=1] * deviation(u, peers_u)
  where deviation = 1 - cos(u, c_g), c_g = mean entitlement vector of peer group g
  flag if risk_remove > tau_remove
  # rare entitlement (high idf) you hold, with high peer deviation => suspicious

For RECOMMEND: risk_missing(u,e) = -idf(e) * [A[u,e]=0] * prevalence_g(e)
  where prevalence_g(e) = fraction of peers holding e
  flag if prevalence_g(e) > tau_recommend (e.g. 0.70 SailPoint, 0.75 Saviynt) AND idf(e) < ceiling
  # common entitlement (low idf) peers have, that you lack => suspicious

ASYMMETRY: remove favors RARE-HELD (high idf * held * deviation)
          recommend favors COMMON-MISSING (low idf * lacking * high peer prevalence)
The SAME peer-deviation model (cosine to peer centroid) gives both directions,
but the idf weighting INVERTS between directions.
```

### 5.5 Scalability
- Jaccard/cosine on sparse binary vectors via inverted index: standard (SailPoint patent). Edge construction "if >=1 shared entitlement" makes pairwise similarity tractable at 100k users with high-arity entitlements. MinHash gives O(nnz) approximate Jaccard.
- Oracle feature-match on short categorical vectors: very cheap but scores entitlements one at a time (outer loop over entitlements).
- AVF: O(n*m) single-pass but only user-level.
- Frank MAC EM: heaviest (~O(N*K*D)); needs minibatching beyond ~10k.

### 5.6 Interpretability
Industry converges on a **percentage-of-peers framing** as the human-readable score: "X% of your peers have this" (SailPoint 70%, Saviynt 75%, Omada configurable), "this entitlement is held by <1% of all identities." Each factor shown to reviewer with configurable thresholds.

### 5.7 Key sources
- SailPoint patent US10341430B1: https://patents.google.com/patent/US10341430B1/en
- SailPoint outliers docs: https://documentation.sailpoint.com/saas/help/ai/access_insights/outliers.html
- SailPoint recommendations docs: https://documentation.sailpoint.com/saas/help/ai/access_recs/recommendations.html
- Oracle patent US12568087B2: https://patents.google.com/patent/US12568087B2/en
- U.S. Bank patent: https://www.patents-review.com/a/20260032129-node-entitlement-access-risk-scoring.html
- Frank MAC JMLR: https://jmlr.org/papers/v13/frank12a.html
- Frank TISSEC: https://people.inf.ethz.ch/basin/pubs/tissec-rolemining2013.pdf
- Ion & Jana arXiv: https://arxiv.org/abs/1510.07308
- AVF paper: http://www.enriquegortiz.com/publications/outlierDetection_ictai07.pdf
- Mehri et al.: https://doi.org/10.1145/3600160.3604988
- Decision Support Portal: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3852123
- Saviynt Intelligence: https://saviynt.com/intelligence
- Veza access reviews: https://veza.com/product/access-reviews/
- Okta Governance Analyzer: https://help.okta.com/en-us/Content/Topics/identity-governance/governance-analyzer/governance-analyzer.htm
- Ping AIC: https://docs.pingidentity.com/pingoneaic/identity-governance/end-user/end-user-recommendations.html
- Omada policy & risk: https://documentation.omadaidentity.com/docs/theoretical-overview/policy-risk/
- Microsoft Entra peer outlier: https://learn.microsoft.com/en-us/entra/id-governance/review-recommendations-access-reviews
- AWS IAM Access Analyzer unused: https://aws.amazon.com/blogs/security/iam-access-analyzer-simplifies-inspection-of-unused-access-in-your-organization/
- IDF theory (Church & Gale): https://aclanthology.org/W95-0110.pdf

---

## 6. Stream 4 — Permission / Entitlement Recommendation

### 6.1 Methods surveyed

| Family | Representative source | Snapshot OK? | Interpretability | Bridge |
|---|---|---|---|---|
| Association rules | Bauer SACMAT 2008; Ma 2012 (anti); SSRN portal 2021 | Yes | **Best** (conf, lift readable) | Add: lift>1 antecedent held; Remove: no supporting antecedent OR anti-assoc X=>NOT e |
| Collaborative filtering (user/item) | Sarwar WWW 2001; Pan ICDM 2008; Hu/Koren ICDM 2008 | Yes (zeros are observed negatives — better than implicit) | Medium | Add: P(u,e) high & A=0; Remove: A=1 & P(u,e) low |
| Matrix factorization (SVD/NMF/BPR/BMF) | Rendle UAI 2009; Lu ICDE 2008; Miettinen (Asso) | Yes | BMF: yes (roles); real MF/BPR: NO | **BMF Asso: E_u=orphan, E_o=missing — cleanest split** |
| Graph-based (PPR/BiRank/GraphSAGE) | He WSDM 2016; Haveliwala WWW 2002; Lofgren WSDM 2016 | Yes | PPR: medium (walk-path auditable); embeddings: NO | Add: high stationary p_e & A=0; Remove: held e with low p_e |
| Itemset (FPGrowth/Fpmax/Fpclose) | Han DMKD 2004; Grahne FIMI 2003; Schlegel EDBT 2011 | Yes | **Excellent** (closed itemset = role bundle) | Add: partial bundle match; Remove: held e not in any matched bundle |

### 6.2 Key formulations

**Association rules (the most interpretable family):**
```
support(X) = |{u : X subseteq T_u}| / N          # T_u = u's entitlement set
confidence(X->Y) = support(X union Y) / support(X) = P(Y|X)
lift(X->Y) = P(X,Y) / (P(X)*P(Y)) = conf(X->Y)/P(Y)   # lift>1 => Y over-represented given X
conviction(X->Y) = (1-P(Y)) / (1-conf(X->Y))         # =inf for implication, 1 for independence

RECOMMEND (add) for entitlement e not held by u:
  score_add(u,e) = max_{X subseteq T_u, X->e} [ conf(X->e) * lift(X->e) ]
  # users with your entitlements also have e

REMOVE (orphan) for entitlement e held by u:
  score_remove(u,e) = 1 - max_{Y: Y->e is high-lift rule} [ fraction of Y held by u ]
  # e has no supporting context
  OR use anti-association rules X -> NOT e: if u holds X (which implies NOT-e) yet holds e => violation

DIVERGENCE:
  Recommend flood-prone (popular entitlements appear as consequents of many rules => popularity bias)
  Remove more robust to popularity (orphaned rare entitlement triggers same "no support" signal)
  Remove false positives for legitimately-standalone entitlements (baseline entitlements with no antecedent)
  Mitigation: exclude high-global-support entitlements from remove; require positive incompatibility evidence
```

**Collaborative filtering:**
```
User-based: sim(u,v) = cos(r_u, r_v) over entitlement vectors
  predict r_hat(u,e) = sum_{v in N_k(u)} sim(u,v)*r(v,e) / sum|sim|
Item-based: sim(i,j) = |{u: A[u,i]=1 AND A[u,j]=1}| / sqrt(supp(i)*supp(j))   (cosine)
  predict P(u,e) = sum_{i in T_u} sim(e,i) / sum|sim|

One-class CF (critical distinction):
  Our snapshot zeros are OBSERVED NEGATIVES (user does not currently hold), not implicit-feedback
  "missing" (unobserved-maybe-positive). This is BETTER than classic OC-CF for access control.
  AMAN (all missing as negative) is closer to correct for entitlements than for purchases.
  BUT: an entitlement a user SHOULD hold but doesn't yet is a true-positive mislabeled as negative.
  Down-weighting zeros (Hu/Koren confidence weighting) still advisable for recommend direction.

  score_add(u,e)    = P(u,e) (peer-weighted) when A[u,e]=0
  score_remove(u,e) = A[u,e] - P(u,e) when A[u,e]=1 (low peer support)

DIVERGENCE:
  Popularity bias floods RECOMMEND (proven for MF/BPR by Zhu et al. WSDM 2021: dot-product
    inherently produces popularity bias). REMOVE comparatively robust.
  Cold-start hurts RECOMMEND more than REMOVE in user-based CF.
  CF cannot surface SoD conflicts (low similarity = "unrelated" not "forbidden").
  Item-based CF more robust to cold-start than user-based for remove direction.
```

**Matrix factorization:**
```
Real-valued MF (SVD/NMF/ALS): min ||A - U V^T||_F^2 + lambda(||U||_F^2 + ||V||_F^2)
  U in R^{N x k}, V in R^{M x k}, k = latent rank. Reconstruction A_hat = U V^T.
Confidence-weighted (Hu/Koren): min sum c_ui (a_ui - u_u . v_e)^2 + lambda(...)
  where c_ui = alpha*a_ui + b (high if observed, low if missing)

BPR (pairwise ranking): training set D_S = {(u,i,j) | i in I_u+ AND j in I\I_u+}
  J = sum_{(u,i,j) in D_S} ln sigma(x_hat_ui - x_hat_uj) - lambda_Theta ||Theta||^2
  Maximizes AUC per user.

Boolean MF (role mining): find Boolean U, V minimizing ||A - U o V|| (Boolean product)
  Asso: builds factors from confidence-tau association matrix; reports:
    E_u (uncovered 1s in A that are 0 in reconstruction) = HELD BUT UNSUPPORTED = ORPHANS
    E_o (overcovered 0s in A that are 1 in reconstruction) = NOT HELD BUT PREDICTED = MISSING
  coverage c = 1 - e_u - e_o

BIDIRECTIONAL (inherently from reconstruction error):
  score_add(u,e)    = A_hat[u,e] - A[u,e]  when A[u,e]=0  (high reconstructed, not held)
  score_remove(u,e) = A[u,e] - A_hat[u,e]  when A[u,e]=1  (held, low reconstructed)
  BMF Asso: E_u = orphans, E_o = missing — cleanest interpretable bidirectional split in literature

ROBUSTNESS CAVEAT: vanilla ALS lets orphans poison the factors. Use robust loss
  (pseudo-Huber / trimmed) so high-reconstruction-error entries are downweighted during fitting
  (arXiv 2412.20802). Critical when orphans are expected.
```

**Graph-based (PPR / BiRank):**
```
Personalized PageRank: p = alpha (I - (1-alpha) M)^-1 p_0
  M = row-normalized transition matrix, p_0 = personalized seed (mass on u's held entitlements)
  score_add(u,e)    = p_e (stationary mass at unheld e). High mass at unheld => graph-proximate.
  score_remove(u,e)= (held e) * (1 - normalized p_e / max_{e' in T_u} p_{e'})
    A held entitlement receiving LOW PPR mass despite being a seed => graph-isolated => orphan.
    Cleaner: rerun PPR WITHOUT e in seed; if p_e (mass reaching e from rest of T_u) is low, e unsupported.

BiRank (bipartite, both sides scored, symmetric normalization suppresses popularity bias):
  p = alpha S^T u + (1-alpha) p_0 ;  u = beta S p + (1-beta) u_0
  S = D_u^{-1/2} W D_p^{-1/2}  (symmetric normalization)
  Converges to unique stationary ranking; closed form exists.
  Symmetric normalization is the principled fix for popularity bias that plagues CF/MF/PPR.

DIVERGENCE:
  Popularity bias in PPR RECOMMEND: high-degree entitlements accumulate mass => spurious adds.
    BiRank symmetric normalization is the fix.
  REMOVE robust to popularity but sensitive to graph structure: a legitimately rare entitlement
    held by a user whose peers don't hold it looks orphaned even when correct.
    Mitigation: weight categorical user-feature edges so structural peers not just access peers
    define proximity; or require BOTH low PPR and low association-rule support before flagging remove.
```

**Itemset / frequent-pattern (FPGrowth / Fpmax / Fpclose):**
```
Frequent itemset: X is frequent iff supp(X) >= minsup
Closed itemset: X is closed iff no proper superset Z > X has supp(Z)=supp(X)
Maximal itemset: X is maximal iff no proper superset Z > X is frequent
Each closed/maximal itemset = candidate "role-bundle"

RECOMMEND (add): find closed/maximal itemsets Z with Z intersect T_u non-empty and Z not subseteq T_u
  score_add(u,e) = max_{Z: e in Z, Z\{e} subseteq T_u} supp(Z)/supp(Z\{e})  # = conf(Z\{e} -> e)
  # you hold most of a known role-bundle Z; the missing member e is your add candidate

REMOVE (orphan): for held e, find maximal itemsets containing e
  if u holds e but holds NONE of the maximal itemsets containing e => e unbundled => orphan
  score_remove(u,e) = 1 - max_{Z contains e} |Z intersect T_u| / |Z|
  # low fraction of any containing bundle held => orphan

DIVERGENCE:
  RECOMMEND bundle-centric: only fires when user matches a partial bundle. Unique legitimate
    profiles get no add recs (high precision, low recall).
  REMOVE opposite failure: legitimately-standalone entitlement (baseline or rare-correct) appears
    in no frequent bundle => flagged orphan. Mitigation: only flag remove when e DOES appear in
    frequent bundles (so it's a "role entitlement") but u matches none of them.
  Maximal itemsets cleaner for add (no redundant supersets); closed cleaner for remove (preserve support counts).
```

### 6.3 The unified bidirectional score table

Every family admits a (recommend, remove) score pair from a single model fit:

| Family | score_add(u,e), A[u,e]=0 | score_remove(u,e), A[u,e]=1 |
|---|---|---|
| Assoc. rules | max_{X subseteq T_u, X->e} conf*lift | 1 - max_{Y->e} frac(Y subseteq T_u); or anti-assoc X->NOT e |
| User-CF | P(u,e) (peer-weighted) | A[u,e] - P(u,e) (low peer support) |
| Item-CF | sum_{i in T_u} sim(e,i) | 1 - sum_{i in T_u} sim(e,i)/max |
| MF (real) | A_hat[u,e] | A[u,e] - A_hat[u,e] |
| BMF/Asso | E_o entries (overcovered 0s) | E_u entries (uncovered 1s) |
| BPR | x_hat_ui rank position | low x_hat_ui despite held |
| PPR/BiRank | stationary p_e | 1 - p_e relative to held peers |
| Itemset (maximal) | conf(Z\{e}->e) for partial bundle | 1 - max bundle-fit for e |

### 6.4 Key sources
- Bauer et al. SACMAT 2008 misconfig: https://users.ece.cmu.edu/~lbauer/papers/2008/sacmat08-misconfig.pdf
- Ma et al. anti-association: https://www.sciencedirect.com/science/article/pii/S0895717711000719
- SSRN Access Certification portal: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3852123
- Sarwar et al. item-based CF WWW 2001: https://cgi.di.uoa.gr/~antoulas/m111/papers/item-based-cf.pdf
- Deshpande & Karypis TOIS 2004: https://dl.acm.org/doi/10.1145/963770.963776
- Pan et al. One-Class CF ICDM 2008: https://cseweb.ucsd.edu/classes/fa17/cse291-b/reading/04781145.pdf
- Verstrepen et al. binary positive-only CF: https://www.kdd.org/exploration_files/19-1-Article1.pdf
- Zhu et al. popularity-opportunity bias WSDM 2021: https://people.engr.tamu.edu/caverlee/pubs/Ziwei_WSDM_2021.pdf
- NCE-PLRec SIGIR 2019: https://ssanner.github.io/papers/sigir19_nceplrec.pdf
- BPR UAI 2009: https://arxiv.org/abs/1205.2618
- Robust matrix completion arXiv 2024: https://arxiv.org/html/2412.20802v2
- Lu/Vaidya/Atluri BMF ICDE 2008: https://doi.org/10.1109/icde.2008.4497438
- Asso BMF evaluation: https://ceur-ws.org/Vol-1649/147.pdf
- EBMD constraint-aware IEEE TDSC: https://dl.acm.org/doi/10.1109/TDSC.2012.21
- BiRank arXiv: https://arxiv.org/abs/1708.04396
- Haveliwala topic-sensitive PPR: https://nlp.stanford.edu/pubs/haveliwala2003personalizing.pdf
- Lofgren bidirectional PPR WSDM 2016: https://doi.org/10.1145/2835776.2835823
- GraphSAGE NeurIPS 2017: https://papers.nips.cc/paper_files/paper/2017/file/5dd9db5e033da9c6fb5ba83c7a7ebea9-Paper.pdf
- GEBE bipartite embedding SIGMOD 2022: https://doi.org/10.1145/3514221.3517838
- FP-growth: http://borgelt.net/papers/fpgrowth.pdf
- Fpmax: http://www.philippe-fournier-viger.com/spmf/fpmax.pdf
- Fpclose: http://philippe-fournier-viger.com/spmf/fpclose.pdf
- CFP-growth EDBT 2011: https://openproceedings.org/2011/conf/edbt/SchlegelGL11.pdf

---

## 7. Stream 5 — User Clustering / Peer-Group Definition

### 7.1 The central tension: identity-based vs access-based peers

This stream surfaced a critical methodological tension that pervades the whole problem:

**If peers are defined by ACCESS vectors (what entitlements you have), then anomalous access pollutes the clusters — the anomalies you want to detect are exactly the contamination that distorts the detector.** This is the circularity problem. If peers are defined by IDENTITY attributes (job role, project, location, manager — which we have), the circularity is broken: a user's anomalous entitlements cannot reconfigure who their peers are, so the centroid is a valid baseline for both directions.

| Dimension | Identity GROUP-BY | Categorical clustering (k-modes) | Access-vector clustering (MAC/LDA/DBSCAN) | Hybrid (identity scope + Jaccard) |
|---|---|---|---|---|
| Snapshot OK? | Yes | Yes | Yes (but see circularity) | Yes |
| Contamination | Robust individual; vulnerable team-level | Robust (peers w/o access) | **Circular** — anomalies pollute beta/density/topics | Bounded — scoping contains to one peer set |
| Scalability (100k) | O(n) | O(n*k*m) | O(n*k*d) EM; DBSCAN O(n^2) | O(nnz) via MinHash + Louvain |
| Interpretability | **Highest** (self-documenting) | High (mode vector label) | Low (latent roles/topics) | Medium-high ("same role, k closest by access") |
| Empty/sparse handling | Fall-back hierarchy / boundary attribute / ratio threshold | Soft clustering avoids empty | Absorbs sparse into broad clusters | k-NN always returns k peers |
| Bidirectional bridge | c_g[e] mean vector; clean | c_g[e]; clean | c_g[e] from beta; **contaminated** | c_g[e] from identity-scoped peers; bounded |

### 7.2 Methods

**Rule-based / GROUP-BY (the preferred baseline for access review):**
```
g(a) = { u : features(u) = a },  a = (job_role, project, location, manager, ...)
Equivalently SQL GROUP BY job_role, project_code, location, manager_id
Peer-group centroid: c_g[e] = (1/|g|) sum_{u in g} A[u,e]
  recommend_e : c_g[e] >= tau_high AND A[u,e]=0
  remove_e   : A[u,e]=1 AND c_g[e] <= tau_low
Vendor implementations:
  One Identity Manager: flags IncludeManager, IncludePrimaryDepartment; auto-approve when
    peer group factor >= ApprovalThreshold (default 0.9); empty group or below => deny.
  RoboMQ Hire2Retire: same-job-title within manager's org subtree; fall-back to boundary
    attribute (Department/Location), then org-wide.
  Axonius Peer Group Simulator: side-by-side member-vs-group drift; configurable min team size.
  Omada: "percentage of peers with the same access"; low/medium/high risk thresholds.
```

**k-modes (Huang 1997/1998) — categorical clustering:**
```
Simple-matching (Hamming) dissimilarity: d(X,Y) = sum_j delta(x_j, y_j),  delta=0 if equal else 1
k-modes minimizes: min sum_{l=1..k} sum_{x in C_l} d_H(x, mu_l)
  centroid mu_l = mode (most frequent category per attribute)
O(n*k*m) per iteration; scales easily to 100k users.
Interpretability: each cluster has a mode vector (representative conjunction) => label "Senior Eng, Project X, Site Y"
  (less crisp than strict GROUP-BY since members need not match mode exactly)
Sensitive to initial modes (local optima; ~13.9% prob global optimum); use multiple restarts.
```

**k-prototypes (Huang 1998) — mixed numeric + categorical:**
```
d_2(X,Y) = sum_{j=1..p} (x_j - y_j)^2 + gamma * sum_{j=p+1..m} delta(x_j, y_j)
Cost: P(W,Q) = sum_l [ sum_i w_{i,l} sum_{j=1..p} (x_{i,j}-q_{l,j})^2 + gamma sum_i w_{i,l} sum_{j=p+1..m} delta ]
gamma balances numeric vs categorical influence.
```

**Gower distance:**
```
S_{ij} = sum_k w_{ijk} s_{ijk} / sum_k w_{ijk},   d_{ij} = 1 - S_{ij}
nominal: s=1 if equal else 0; continuous: 1 - |x_i - x_j|/R_k; ordinal: rank-normalized
Pairwise Gower is O(n^2) — bottleneck for 100k (10^10 pairs). Use PAM/CLARA sampling or approx NN.
```

**Mixture of Bernoullis / MAC (Frank, Buhmann, Basin) — access-vector clustering:**
```
source k emits x_{id}=0 with prob beta_{kd} (Bernoulli); user's observed bit = Boolean OR over roles
p_MAC(X | Z, beta, r, epsilon) = prod_{i,d} [ epsilon * p_N(x_id | r) + (1-epsilon) * p_flat(x_id | Z, beta) ]
Standard mixture-of-Bernoullis EM:
  gamma_{uk} = pi_k p_k(x_u) / sum_{k'} pi_{k'} p_{k'}(x_u)
  p_{kj} = sum_u gamma_{uk} A_{u,j} / sum_u gamma_{uk},   pi_k = (1/n) sum_u gamma_{uk}
CIRCULARITY: anomalous access pollutes beta_kd — orphaned entitlement inflates beta for absorbing cluster,
  missing entitlement lowers it. The anomalies you want are the contamination that distorts the detector.
```

**LDA / Author-Topic Model for roles (IBM patents 8983877, 9769208):**
```
permissions = words, users = documents, roles = topics
Author-Topic: user attributes (department, location, manager) = authors; ties roles to identity
Reported 1000x faster than MAC. Predictive provisioning for new users.
```

**DBSCAN over binary entitlement vectors (high-dim concern):**
```
epsilon-neighborhood range queries degenerate to O(n^2) at high dim (spatial indexes lose effectiveness)
Fixes: sDBSCAN (random projections, subquadratic, NeurIPS 2024), SRRDBSCAN (LSH, EDBT 2025),
       KNN-DBSCAN (kNN graphs + MST, 65B points in 20D, ACM TOPC 2024)
CIRCULARITY: DBSCAN's "noise" points are the outliers, but the density estimate defining
  core/border/noise is itself distorted by the anomalies.
Interpretability: poor. Clusters of "users with similar entitlement sets" are opaque without post-hoc profiling.
```

**Hybrid (identity scope + access Jaccard) — the sweet spot:**
```
peers = same job role (hard filter), then nearest-k by entitlement Jaccard (refinement)
SailPoint patent 10848499: identity graph, edges = Jaccard similarity
  sim(u,v) = |Ent(u) intersect Ent(v)| / |Ent(u) union Ent(v)|
  edges pruned below threshold; community detection (Louvain/Leiden) clusters identities
  Scoping attributes (job title, dept, location) subgraph BEFORE community detection
  => "peers = same job role AND high entitlement Jaccard"
Visa patent 11481485: k-NN peers using TF-IDF cosine over profile/access; ARD for multi-period
MinHash gives O(nnz) approximate Jaccard at scale; Louvain near-linear.
Interpretability: "same job role, plus the k closest-by-access colleagues" — reviewer-understandable.
Bounded contamination: identity scoping means anomalous user only contaminates their own peer set,
  not global cluster structure.
```

### 7.3 Peer-group quality / validity — the minimum-support problem
- High-arity conjunctions (job x project x location x manager) produce empty/tiny groups (n<5) => c_g[e] unreliable.
- Vendor handling: One Identity denies when peer group factor < 0.9 (ratio threshold, not absolute min). RoboMQ hierarchical fall-back (manager subtree -> boundary attribute -> org-wide). Evolveum classifies un-analyzable users/roles as "Unclassified" and excludes.
- Too-large groups dilute signal. Mitigate with hybrid (refine by access Jaccard nearest-k) or split on additional attribute.
- Rare-item dilemma (Hoque 2012): min-support too high misses rare entitlements (the orphans we care about); too low causes combinatorial explosion. Fixes: MSapriori (multiple min supports), Apriori-Rare, NBD-Apriori-FR.

### 7.4 Evolveum MidPoint outlier detection (full algorithm, verbatim steps)
```
1. For each user find a peer group
2. Compute role frequencies within each group
3. Utilize weighted z-score on role frequency data to identify anomalies
4. Apply min frequency threshold filter to anomalies
5. For each user containing anomaly, compute overall outlier score
6. Mark user as outlier if overall score > Outlier confidence threshold

Scores:
  distribution_score = 1 - cumulative_prob(zscore)
  pattern_score      = 1 - assignment_count(top_pattern) / assignment_count(peer group)
  item_factor_score  = 1 - mean(weighted attribute density for each user attribute)
  role_member_score  = 1 - size(role members) / size(all users)
  coverage_score      = 1 - size(role members in peer group) / size(users of peer group)
  mean_anomaly_score  = mean of the five above
  peer_group_score    = mean(assignment_freq, outlier_pattern_score, average_item_factor, peer_group_density)
  overall_score       = mean(mean_anomaly_score, peer_group_score)
```

### 7.5 Recommendation from this stream
**Define peers primarily by IDENTITY attributes (job role + project + location + manager, with hierarchical fall-back for sparse groups) and, optionally, refine within that scope by entitlement Jaccard (the hybrid pattern).** This preserves interpretability for human reviewers and breaks the circularity. Pure access-vector clustering (MAC, LDA, DBSCAN) is more semantically precise but introduces the circularity where anomalies pollute the detector; if used, requires robust estimation (trimming / TCLUST / explicit noise mixtures like MAC's epsilon*p_N term).

### 7.6 Key sources
- One Identity peer config: https://docs.oneidentity.com/bundle/one-identity-manager_attestation-administration_10.0/page/sources/att/attconfigurepeergroupanalysis.htm
- RoboMQ boundary attribute: https://docs.robomq.io/Design/Peer_Based_Entitlements/
- Axonius simulator: https://docs.axonius.com/docs/peer-group-simulator
- Omada policy/risk: https://documentation.omadaidentity.com/docs/theoretical-overview/policy-risk/
- Huang 1998 DMKD (k-modes/k-prototypes): https://link.springer.com/article/10.1023/A:1009769707641
- Gower distance: https://en.wikipedia.org/wiki/Gower%27s_distance
- Frank et al. TISSEC 2013 (MAC): https://people.inf.ethz.ch/basin/pubs/tissec-rolemining2013.pdf
- Frank et al. JMLR 2012: https://jmlr.org/papers/volume13/frank12a/frank12a.pdf
- IBM Patent 8983877 (LDA/ATM): https://exa.ai/library/legal/patent/4bfyyl64pv3hd1clwy216c
- sDBSCAN NeurIPS 2024: https://proceedings.neurips.cc/paper_files/paper/2024/file/31421b112e5f7faf4fc577b74e45dab2-Paper-Conference.pdf
- SailPoint Patent 10848499: https://exa.ai/library/legal/patent/8vgm7y32x59h37b99696c6
- Visa Patent 11481485: https://exa.ai/library/legal/patent/m12qh1p0vfctj3dsptq1xc
- Hoque 2012 rare association: https://doi.org/10.5120/8398-2001
- Evolveum MidPoint outlier detection: https://docs.evolveum.com/midpoint/reference/master/roles-policies/roles/outlier-detection/
- SailPoint Identity Outliers: https://documentation.sailpoint.com/saas/help/ai/access_insights/outliers.html
- Omada Access Intelligence: https://documentation.omadaidentity.com/docs/features/OIA/access-intelligence/
- Oracle OIRI: https://docs.oracle.com/en/middleware/idm/identity-role-intelligence/amiri/overview-oracle-identity-role-intelligence.html
- Colantonio stability CoSE 2010: https://doi.org/10.1016/j.cose.2010.01.001
- Contamination/circularity (Ulmer 2023): https://arxiv.org/html/2308.13352v1
- García-Escudero trimming WIREs 2024: https://wires.onlinelibrary.wiley.com/doi/10.1002/wics.1658

---

## 8. Cross-Cutting Analysis

### 8.1 Data-assumption matrix (does it survive our constraints?)

| Method family | Needs labels? | Needs history? | Snapshot OK? | Tolerates contamination? |
|---|---|---|---|---|
| Role mining (basic RMP, CM, FM, Edge) | No | No | Yes | NO (0-consistent forces contaminants into roles => E empty) |
| Role mining (delta-approx, min-noise) | No | No | Yes | Partial (delta is budget, not ranking) |
| MDL role mining (MDL4BMF) | No | No | Yes | **Yes** (error term E is first-class; typed XOR splits E+/E-) |
| Probabilistic role mining (Frank MAC) | No | No | Yes | **Yes** (explicit noise mixture epsilon*p_N) |
| SoD checking (SSoD/SMER) | No | No | Yes | N/A (checks given policy) |
| Anti-Apriori constraint mining | No | No | **Yes** | Yes (mines from current UPA) |
| Fisher contingency (stratified) | No | No | **Yes** | Yes (statistical test on co-occurrence) |
| Bauer positive rules | No | Yes (logs) | Reinterpretable to snapshot | N/A |
| ABAC positive+negative rule mining | No | No | **Yes** | Yes |
| Peer-group deviation (SailPoint/Oracle/Omada) | No | No | **Yes** | Yes (peers defined without access => robust) |
| CF / MF / BPR | No | No | Yes | Partial (orphans poison factors unless robust loss) |
| Boolean MF (Asso) | No | No | Yes | **Yes** (E_u/E_o split) |
| Graph PPR/BiRank | No | No | Yes | Yes (mass propagation robust to sparse outliers) |
| Itemset FPGrowth/Fpmax | No | No | Yes | Yes (support threshold) |
| Log-based policy mining | No | **YES** | **NO** | N/A (gold standard, unavailable) |
| Vendor "unused access" (AWS, Okta, Veza, Saviynt) | No | **YES** | **NO** | N/A |

**Survivors (snapshot-only, no labels, no history):** MDL role mining, probabilistic MAC, Anti-Apriori, stratified Fisher contingency, ABAC rule mining, peer-group deviation (identity-based), CF/MF/PPR/Itemset (with robustness caveats), Boolean MF Asso.

### 8.2 Scalability at 10k-100k users / high-arity entitlements

| Method | Complexity | Feasibility at 100k x high-arity |
|---|---|---|
| Identity GROUP-BY peer centroid | O(n) hash agg | **Trivial** (the baseline) |
| k-modes categorical clustering | O(n*k*m) | Fine (m = #categorical features, small) |
| Peer-group cosine/Jaccard (inverted index) | O(nnz) per query | **Fine** with MinHash; standard approach |
| MDL4BMF (Asso greedy) | NP-hard; greedy O(iter*nnz*k) | Feasible with greedy + MDL early stopping |
| Probabilistic MAC EM | O(n*k*d) per iter | Needs minibatching beyond ~10k |
| Fisher all-pairs (FaME matmul) | O(m^2) pairs + one sparse matmul | **900M pairs in minutes**; m=10^4 OK, m=10^5 borderline w/ pruning |
| Anti-Apriori | O(m^2) pairs, single scan | OK with minsup pruning |
| FPGrowth/Fpmax/Fpclose | ~linear in N (2 scans, tree-bounded) | Fine; CFP-growth handles 25M transactions |
| Boolean MF (exact ILP) | NP-hard | Infeasible; use greedy/Asso or NMF+threshold |
| Real-valued MF (ALS/SVD) | O(iter*nnz*k) | Fine (sparse Lanczos / ALS) |
| BPR-MF (SGD over triplets) | O(iter*|D_S|*k) | Fine (Netflix-scale proven) |
| PPR/BiRank | O(nnz) per iteration | **Excellent** (sparse-friendly, bidirectional PPR scales to billions) |
| Graph embedding (node2vec/GEBE) | O(walks * dim) | node2vec fine at 100k; GEBE/AnchorGNN for >100k |
| Role hierarchy (FCA lattice) | Exponential worst-case | **Infeasible** at scale without aggressive pruning |

### 8.3 Interpretability ranking for access reviewers

1. **Percentage-of-peers** ("X% of your peers have this"; "<1% of all identities hold this") — SailPoint, Omada, Saviynt converge here. Self-documenting.
2. **Association rules** ("users with A,B also have Z, conf 0.92, lift 4.1") — directly auditable.
3. **SoD pairwise with stats** ("X and Y never co-occur in your role, p=3e-7, OR=0.02; you hold both") — most interpretable remove message.
4. **ABAC PERMIT/DENY rules** ("users in your project+role are granted/denied Y") — attribute-stratified, bidirectional.
5. **Closed/maximal itemsets as role-bundles** ("you hold 4 of 5 entitlements in role-bundle Z") — readable.
6. **Identity GROUP-BY peer groups** ("all Senior Engs on Project X at Site Y") — self-documenting grouping.
7. **MDL bit-cost** ("encoding this as an error costs N bits; inside a role costs M bits; M>N") — information-theoretic, moderately interpretable.
8. **BMF roles** (Boolean factor = a permission set) — interpretable as RBAC roles.
9. **PPR walk-paths** ("mass flowed from your entitlements through shared users to e") — moderately auditable.
10. **Probabilistic P(p|u)** — calibrated probability, reviewer-friendly score but role semantics latent.
11. **Real-valued MF / BPR / embeddings** — **opaque**, fails access-reviewer requirement.
12. **DBSCAN / LDA / MAC access-vector clusters** — opaque without post-hoc profiling.

---

## 9. The 2-3 Most Promising Method Families for Our Constraints

Given: single snapshot, categorical features + entitlements, unsupervised, no labels, no history, 10k-100k users, high-arity entitlements, interpretable, bidirectional.

### Family A — Identity-Stratified Peer-Deviation with IDF-Weighted Centroid

**The most directly applicable, interpretable, and robust method.** Combines the peer-group clustering research (Stream 5) with the access-certification ML research (Stream 3) and the IDF-asymmetry insight. This is the SailPoint/Oracle/Omada pattern, grounded in primary literature, with the unstated IDF bridge made explicit.

**Peer-group definition (identity-based, hierarchical fall-back):**
```
g(u) = { v : job_role(v)=job_role(u) AND project(v)=project(u) AND location(v)=location(u) }
If |g(u)| < min_size (e.g. 5):
  drop the most specific attribute (manager -> location -> project) and recompute
  fall-back hierarchy: (job,project,location,manager) -> (job,project,location) -> (job,project) -> (job) -> org
Optionally refine within scope: peers = same job role, then nearest-k by entitlement Jaccard (MinHash, O(nnz))
```

**Centroid and scores:**
```
c_g[e] = (1/|g|) sum_{v in g} A[v,e]        # fraction of peers holding entitlement e (peer prevalence)
idf(e) = log(N / df(e))                       # rarity; df(e) = #users holding e globally

REMOVE (orphaned) score:
  score_remove(u,e) = idf(e) * A[u,e] * (1 - c_{g(u)}[e])
  # high idf (rare entitlement) * held * low peer-prevalence => suspicious
  flag if score_remove(u,e) > tau_remove AND c_{g(u)}[e] < prevalence_low (e.g. 0.10)
  Reviewer message: "You hold <e>, held by <X%> of your peers (job=P, project=Q); <e> is rare org-wide (<1%)."

RECOMMEND (missing) score:
  score_recommend(u,e) = c_{g(u)}[e] * (1 - A[u,e]) * (1 / (1 + idf(e)))
  # high peer-prevalence * lacking * low idf (common entitlement) => suspicious absence
  flag if score_recommend(u,e) > tau_recommend AND c_{g(u)}[e] > prevalence_high (e.g. 0.70)
  Reviewer message: "<X%> of your peers (job=P, project=Q) hold <e>; you do not. <e> is common org-wide."

GUARDRAIL: filter all recommend candidates through mined SoD set — never recommend an entitlement
that would create a violation with an entitlement the user already holds.
```

**Why it fits our constraints:**
- Snapshot-only: yes (peers defined by identity attributes from the snapshot; centroid from current assignments).
- No labels/history: yes.
- Contamination: **broken** — peers defined WITHOUT looking at access vectors, so a user's anomalous entitlements cannot reconfigure who their peers are. c_g is a valid baseline for both directions. (Residual team-level contamination possible if whole team over-entitled; mitigated by org-wide idf and cross-functional checks.)
- Scalability: O(nnz) via MinHash + inverted index; trivially 100k+ users.
- Interpretability: **highest** — percentage-of-peers + rarity framing, self-documenting peer groups.
- Bidirectional bridge: **the SAME centroid c_g drives both directions; IDF inverts between them** (remove = rare-held, recommend = common-missing). The bridge is clean and symmetric modulo the IDF weight.

**Where the bridge diverges:**
- Recommend flood-prone for very common entitlements (popularity bias) — mitigated by the idf denominator and prevalence_high threshold.
- Remove false positives for legitimately-standalone entitlements — mitigated by requiring c_g[e] < prevalence_low (rare AMONG peers) AND idf(e) high (rare globally); both conditions together reduce false positives.
- Does not capture SoD conflicts — pair with Family C below as a guardrail.

### Family B — MDL Boolean Matrix Factorization with Typed-XOR Error Split

**The most principled bidirectional bridge, with a per-entry anomaly score from information theory.** From Streams 1 and 4. The typed XOR split is exactly the orphaned/missing distinction, and MDL's model-order selection automatically separates structure from noise.

**Formulation:**
```
Find Boolean U in {0,1}^{N x k}, V in {0,1}^{k x M} minimizing total description length:
  L(A, H) = L(H) + L(E)
  where H = (U, V) is the model (roles), E = A XOR (U o V) is the error matrix
  L(H) = cost to encode factor matrices U, V
  L(E) = cost to encode errors

Typed XOR Data-to-Model (TXD) encoding splits E into:
  E+ (additive errors)   = (U o V) AND NOT A   # model says 1, data says 0 => MISSING (recommend)
  E- (subtractive errors)= A AND NOT(U o V)   # data says 1, model says 0 => ORPHANED (remove)
  Per-entry bit cost = log(v choose w)        # natural anomaly score (more surprising = more bits)

RECOMMEND (add):    score_add(u,e)    = bit_cost(E+[u,e])   # high bit cost = model strongly expects e, user lacks it
REMOVE (orphan):    score_remove(u,e) = bit_cost(E-[u,e])   # high bit cost = model strongly denies e, user holds it

Greedy Asso algorithm with MDL early stopping (add factors until compression stops improving);
MDL scores near-convex in k => binary search over k.
Use ROBUST variant: trimmed/pseudo-Huber loss during fitting so orphans don't poison the factors.
Interpretability: roles = permission sets (RBAC); bit-cost gives "why anomalous" in info-theoretic terms.
```

**Why it fits our constraints:**
- Snapshot-only: yes (single UPA).
- No labels/history: yes.
- Contamination: **yes, explicitly** — the error matrix E is the definition of "structure ends, noise begins"; MDL chooses k that best separates them. Robust/trimmed variant prevents orphans poisoning factors.
- Scalability: NP-hard exact; greedy Asso + MDL early stopping feasible at 10k users; for 100k users with high-arity, use NMF + thresholding (Abolfathi: 108k x 4k at 96-99% accuracy) as the scalable proxy, then apply the typed-error split to the NMF reconstruction.
- Interpretability: moderate-strong — roles are permission sets; bit-cost is information-theoretic. Less crisp than percentage-of-peers for a non-technical reviewer, but stronger anomaly ranking.
- Bidirectional bridge: **best-fit of all methods surveyed** — the SAME single BMF solve yields both E+ (missing) and E- (orphaned) directly, with per-entry bit-cost as anomaly score. No post-hoc asymmetry needed.

**Where the bridge diverges:**
- Compression != anomaly ranking: MDL minimizes total L(H)+L(E); the per-entry bit cost is a proxy for surprise, not a calibrated anomaly probability. A genuinely-rare-but-correct entitlement looks identical to an error in E.
- "Should" is weak: MDL says "doesn't compress" not "shouldn't be there." Disentangling legit-rare from orphaned requires business attributes (condition the factorization on peer groups — combine with Family A).
- Model-order k sensitive to encoding choice (NF/NI vs TXD give different k).

**Enhancement (combine A + B):** Run BMF WITHIN each identity-stratified peer group (factorize A restricted to g(u)). Then E-/E+ are deviations from the peer-group's role structure, not global structure. This marries MDL's principled error split with peer-group conditioning, addressing both the legit-rare-conflation and the interpretability gap.

### Family C — Stratified Pairwise Association Mining (Two-Sided Fisher + Anti-Apriori)

**The most interpretable bidirectional lens for entitlement pairs, with SoD as a native byproduct.** From Streams 2 and 4. The two-sided Fisher contingency test is the one place where remove and recommend emerge from the same statistical machinery, and SoD constraints fall out as the negative tail.

**Formulation:**
```
For each entitlement pair (p, q), build 2x2 contingency table STRATIFIED by peer group
(peer group = identity GROUP-BY as in Family A, not global):
           q=1    q=0
  p=1     n_11   n_10
  p=0     n_01   n_00

One-sided Fisher exact test (hypergeometric):
  Negative tail (OR << 1, low p): p,q mutually exclusive within peer stratum
    => user holding both => REMOVE one (SoD violation candidate)
  Positive tail (OR >> 1, high p): p,q strongly co-occur within peer stratum
    => user holding p, lacking q => RECOMMEND q

Anti-Apriori (Ma et al.) as the lighter-weight alternative:
  High-confidence X => NOT Y (minsup, minconf) => SoD constraint => remove if both held
  High-confidence X => Y (standard Apriori) => positive association => recommend Y if X held, Y lacking

Scalability: FaME matrix-mul trick
  C = M^T * M  gives all n_11 counts in one sparse matmul; then log-Fisher per pair.
  ~100x speedup; 900M pairs in minutes. For m=10^4: ~5x10^7 pairs, tractable.
  Prune: support threshold (drop rare entitlements), Duan & Street correlation upper bounds
  (skip pairs that cannot exceed threshold).

SoD as guardrail on Family A/B recommendations:
  mined_soD = {(p,q) : Fisher_neg_tail(p,q) significant within any peer stratum}
  recommend(u,e) only if NOT EXISTS p in T_u: (p,e) in mined_soD
```

**Why it fits our constraints:**
- Snapshot-only: yes (contingency table from current assignments).
- No labels/history: yes.
- Contamination: yes — stratification by peer group (the i.i.d. fix from DISCOVER) means the test is within homogeneous strata, not globally. A contaminated user only affects their own stratum's table.
- Scalability: O(m^2) pairs via FaME matmul; 900M pairs in minutes; feasible at m=10^4-10^5 with pruning.
- Interpretability: **strongest for remove** ("X and Y never co-occur in your role, p=3e-7, OR=0.02; you hold both"). Positive tail gives "users holding X (which you have) almost always also hold Y; you lack Y." Directly auditable.
- Bidirectional bridge: **natural via two-sided test** — negative tail = remove, positive tail = recommend, from the SAME contingency table. SoD is the remove-side byproduct; positive association is the recommend-side byproduct. SoD doubles as a guardrail on recommendations.

**Where the bridge diverges:**
- SoD is remove-only; the recommend direction is the positive tail (positive association), which is a different family (collaborative/peer-similarity) wearing the same statistical hat.
- Stratification reduces sample size per stratum (power loss for rare pairs in small peer groups) — mitigate with hierarchical fall-back (collapse strata until n_11 is estimable).
- O(m^2) pair explosion at very high arity — need support pruning + correlation upper bounds.

### Synthesis: how the three families compose

The three families are **complementary, not competing**, and the strongest design combines all three:

```
LAYER 1 (Family A — identity-stratified peer-deviation centroid):
  Primary remove/recommend scores via c_g[e] and idf(e). Most interpretable.
  Defines "peers" and "normal" in business language reviewers trust.

LAYER 2 (Family C — stratified pairwise association / SoD):
  Pairwise SoD guardrail on Layer 1 recommendations (never recommend a violating pair).
  Pairwise positive-association fill-in where Layer 1 is sparse (cold peer groups).
  Highest-interpretability justifications for remove ("these never co-occur").

LAYER 3 (Family B — MDL/BMF typed-XOR within peer groups):
  Global/peer-group role structure via Boolean factorization.
  E+/E- give a principled anomaly score where Layer 1's percentage is too coarse.
  Robust to contamination; fills cold-start gaps.
  Less interpretable alone but enriched by Layer 1's peer context.

COMBINE: take the union of candidates from all three layers; for each (u,e) produce a single
(add_score, remove_score, reason) triple where reason is the highest-interpretability justification
available (SoD rule > peer-percentage > association rule > bundle-fit > bit-cost > PPR).
Threshold SEPARATELY for add vs remove because their error profiles differ
(popularity bias floods add; legit-rare false-positives plague remove).
```

This mirrors the structure of the SSRN Decision Support Portal (outlier + associative mining, static + interactive, add + remove), the FMR LLC patent (CF + content + outlier + confidence), and the commercial IAM platforms (SailPoint, Oracle, Omada), but grounds each layer in primary recommenders / role-mining / constraint-mining literature with explicit math and the bidirectional bridge made explicit.

---

## 10. Open Questions / Gaps for Downstream Design

1. **Threshold calibration without labels.** All methods require thresholds (tau_remove, tau_high, prevalence thresholds, minsup, minconf, MDL k). Without labels, calibration is via: reviewer-feedback loop (weak supervision, as in Oracle patent weight adjustment), statistical significance (Fisher p-value with multiple-testing correction), or MDL's automatic model-order selection. Need a principled unsupervised thresholding strategy.

2. **Legit-rare vs orphaned disambiguation.** The hardest unsolved problem. Single-snapshot methods cannot distinguish "user legitimately has a rare entitlement" from "user was mistakenly granted it." Mitigations: (a) condition on business attributes (peers define "should"), (b) require positive incompatibility evidence (anti-association) rather than mere absence of support, (c) cross-functional checks (is the entitlement held by ANY user in a comparable role elsewhere in the org?), (d) human review of flagged candidates (which is the use case).

3. **High-arity scalability ceiling.** FaME handles m=10^4 entitlements; m=10^5 is borderline for pairwise methods. Item-based CF, FPGrowth, and PPR scale better than all-pairs Fisher. For m>10^5, lead with item-based CF + PPR + identity-stratified centroid; use pairwise Fisher only on the frequent-entitlement subset.

4. **Team-level contamination.** If an entire team is over-entitled, the peer-group centroid normalizes bad practice. Mitigations: org-wide idf(e) still flags rare entitlements; cross-functional checks compare against other teams in the same role; Evolveum's "unclassified" exclusion for groups the algorithm cannot analyze.

5. **Cold-start users / new joiners.** A new user with no peers in their exact conjunction falls back through the hierarchy. The hybrid identity-scope + Jaccard pattern (Family A) always returns k peers. MAC's generative model can predict via attribute-conditioned roles (IBM Author-Topic Model).

6. **Recommendation vs request.** The Oracle patent scores a REQUESTED entitlement; our problem requires proactively enumerating all missing entitlements for existing users. This is a straightforward extension (enumerate all e where inlier(user,e) AND A[u,e]=0) but increases the candidate set size — need ranking and the SoD guardrail to avoid overwhelming reviewers.

---

*End of survey. The full findings are above; the 2-3 most promising method families are detailed in Section 9 with explicit math and the remove/recommend bridge for each.*