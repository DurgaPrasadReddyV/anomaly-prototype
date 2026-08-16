# T2 — Survey post-2008 categorical anomaly-detection SOTA [research]

## Question

Survey anomaly-detection methods published **2008–2026** applicable to **pure categorical** data, **unsupervised**, **single snapshot** (no clean baseline, no time series, no synthetic injection), at **medium scale** (10k–100k users). The killer requirement: the same model must also support the **inverse direction — recommendation** (suggest categorical values a record *should* have that it lacks). Cover at least these families, and any others you find important:

1. **Association-rule / PMI / conditional-dependence outlier** detection (lineage of the 2008 conditional method) — e.g. association-rule-based outlier mining, negative-rule outliers.
2. **Graph & attributed-graph anomaly** — DOMINANT, AnomalyDAE, ONE-GCN, SpecAE, and graph-structural outlier methods; note how a manager-hierarchy tree and user–entitlement bipartite graph map onto these.
3. **Categorical embeddings + autoencoder reconstruction error** — entity embeddings, categorical VAEs, mixed-type autoencoders.
4. **Distance/density-based for categorical** — Hamming/Gower/Jaccard kNN outlier, categorical isolation-forest variants, SCiForest, histogram/condensed-neighborhood methods.
5. **Information-theoretic / subspace / pattern-based** — entropy-based, subspace outlier, frequent-itemset-contrast outlier.
6. **Probabilistic graphical models** — modern Bayesian-network structure learning, Markov-random-field / log-linear models for high-arity categoricals.

For each family: give the **precise mathematical formulation** (the score/objective, the "normal" it estimates, and how a record is scored), its **data assumptions** (does it need a clean baseline? tolerate contamination?), **scalability** to 10k–100k users with high-arity features, **interpretability**, and **bidirectional/recommendation feasibility** (can the same model produce a ranked "missing values" list?). Cite key papers + the standard surveys (Chandola/Banerjee/Kumar 2009; Goldstein & Uchida 2016; Aggarwal's categorical-outlier chapters). Be explicit about which methods **cannot** work under single-snapshot-no-clean-baseline.

Deliverable: write to `C:/Users/dpven/source/anomaly/.wayfinder/research/categorical-sota.md`. End with a **ranked shortlist (top 3–5)** for our exact constraints, each with the math and the single reason it fits. Return a concise summary as your final message.

## Resolution

RESOLVED (research subagent). Full findings: `C:/Users/dpven/source/anomaly/.wayfinder/research/categorical-sota.md`.

Decisive discriminant for our constraints = **bidirectional fit**: the anomaly score and the "missing values this record should have" must come from the same model.

Top shortlist (ranked):
1. **PMI/conditional + CompreX MDL** — one model, two directions (anomaly and recommendation are the two signs of one lift matrix), parameter-free, scalable. Strongest fit.
2. **Bayesian-network structure learning** (high-arity mitigations: parent-limit, tree-CPTs) — best interpretability, native posterior-based recommendation `P(E | context)`.
3. **Graph autoencoder on user–entitlement bipartite graph** (AnomalyDAE / GC-MC / LightGCN) — the only family that exploits the manager hierarchy; reconstruction error = anomaly, absent-edge probability = recommendation.
4. **Tabular masked-reconstruction transformer** (NPT-AD / SAINT / Mult-VAE) — SOTA accuracy, single-pass decode for recommendation; less interpretable.
5. **Frequency-weighted kNN (Hamming/Gower/Jaccard) + HBOS** — cheap, interpretable, contamination-robust fallback; neighbour-voting recommendation; distance-concentration weakness in high dimensions.

Ruled out for us: supervised classifiers, one-class methods needing a clean majority, time-series, synthetic-injection/diffusion trained on clean data, KL-to-a-fixed-reference.