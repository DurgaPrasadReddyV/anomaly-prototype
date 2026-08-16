# SOTA: Unsupervised Categorical Entitlement Anomaly Detection & Recommendation

**Scope.** Pure-categorical records (one row per user, entitlement-like features each taking one of many discrete values), **unsupervised**, **single snapshot** (no clean baseline, no time series, no synthetic-injection training), **medium scale** (10k–100k users, high-arity features, i.e. each feature has many discrete values and there are many features). Critical bidirectional requirement: the **same model** must (a) score a record as anomalous and (b) recommend categorical values the record *should* have but lacks.

**Notation.** Record `x = (x_1, …, x_d)`, `x_j ∈ {1…K_j}` (high arity ⇒ `K_j` large). Dataset `D = {x^(i)}_{i=1}^n`. For the manager-hierarchy / entitlement setting we additionally have a manager tree `T` (each user rolls up to a manager, managers roll up to directors, …) and/or a bipartite graph `G = (U ∪ E, R)` where `U` = users, `E` = entitlements (or entitlement features), `R` = "user has entitlement/value".

**Reading guide.** Each family gives: (i) precise math — the score/objective, what "normal" it estimates, how a record is scored; (ii) data assumptions; (iii) scalability to 10k–100k × high-arity; (iv) interpretability; (v) bidirectional / recommendation feasibility.

---

## 0. Foundational surveys (cross-family)

- **Chandola, Banerjee, Kumar (2009), "Anomaly Detection: A Survey", ACM Computing Surveys 41(3).** The taxonomy reference. Covers rule-based (§4.4), nearest-neighbour (§5), clustering (§6), information-theoretic (§8) for categorical data; cites Boriah/Chandola/Kumar categorical-similarity work, He/Xu/Deng (2005) categorical-optimisation outlier, Wei et al. HOT hypergraph test. https://doi.org/10.1145/1541880.1541882
- **Goldstein & Uchida (2016), "A Comparative Evaluation of Unsupervised Anomaly Detection Algorithms for Multivariate Data", PLOS ONE 11(4):e0152173.** Benchmarks 19 algorithms (k-NN, kth-NN, LOF, COF, INFLO, LoOP, LOCI, aLOCI, CBLOF, uCBLOF, LDCOF, CMGOS, HBOS, rPCA, OC-SVM, η-OC-SVM). Mainly numeric; categorical handled by 0/1 encoding. Key takeaways: k-NN best for global, LOF for local but slow O(n²); **HBOS** (independence assumption, histogram) fastest and surprisingly strong; high dim defeats everyone. https://doi.org/10.1371/journal.pone.0152173
- **Aggarwal, "Outlier Analysis" (2nd ed., Springer, 2017), Ch. 8 "Outlier Detection in Categorical, Text, and Mixed Attribute Data".** The canonical categorical-outlier reference. Covers probabilistic, linear (PCA-after-encoding), proximity (aggregate statistical similarity, contextual similarity), binary/transaction subspace, **FP-Outlier**. Ch. 5 high-dimensional outlier detection addresses distance concentration and subspace methods. https://doi.org/10.1007/978-3-319-47578-3
- **Rousseeuw & Hubert (2018), "Anomaly Detection by Robust Statistics", WIREs Data Min. Knowl. Discov.** Robust-statistics viewpoint (MCD, LTS, robust PCA). Mostly numeric; relevant for the "what is a clean baseline" discussion. https://wis.kuleuven.be/stat/robust/papers/publications-2018/rousseeuwhubert-anomalydetection-wires-dmkd-2018.pdf

---

## 1. Association-rule / PMI / conditional-dependence outlier

**Lineage of the "2008 conditional method."** The defining paper is **Das, Schneider, Neill (KDD'08), "Anomaly Pattern Detection in Categorical Datasets"**, building on Das & Schneider (KDD'07) "Detecting anomalous records in categorical datasets" and Song/Wu/Jermaine/Ranka (IEEE TKDE 2007) "Conditional Anomaly Detection". http://www.cs.cmu.edu/~neill/papers/kdd08.pdf — the conditional method scores the **dependence ratio** between two disjoint attribute sets A and B.

### 1a. Conditional-dependence outlier (the 2008 method)

**Math.** For disjoint attribute sets `A`, `B` and a record `t` with values `a_t`, `b_t`:

```
r(a_t, b_t) = P(a_t, b_t) / [ P(a_t) · P(b_t) ]      (lift / PMI-like ratio)
```

Under the null of independence `r = 1`. A record is flagged anomalous when `r` is **small** (negative dependence: the joint combination is much rarer than independence predicts) — i.e. the combination `(a_t, b_t)` should commonly co-occur but does *not* for this record, or the combination is unexpectedly rare. Score `-log r` (or `1/r`) gives a per-record anomaly score; aggregate over attribute-set pairs to get an overall record score. "Normal" = the empirical marginal/joint distribution under independence.

**Assumptions.** Unsupervised, single snapshot, no labels. Tolerates contamination (ratios are computed from the full sample; rare combinations stand out regardless). Does **not** need a clean baseline — it uses the whole population's marginals. Sensitive to small-cell estimation: with high-arity features, `P(a_t, b_t)` is estimated from few co-occurrences, so smoothing (Dirichlet / back-off) is essential.

**Scalability.** Computing all pairwise `P(a,b)` is `O(d² · n)` plus a count pass; with high arity the contingency tables are sparse, so hashed counts keep it feasible for 10k–100k × tens-of-features. Higher-order (k-tuple) combinations blow up combinatorially; restrict to pairs/triples or mine only "interesting" subsets.

**Interpretability.** Excellent: the offending attribute pair `(A,B)` and the specific values `(a_t,b_t)` are the explanation; you can verbalise "value a_t rarely co-occurs with b_t".

**Bidirectional / recommendation.** **Native and strong.** The same lift table is a recommendation engine: if a record has `a_t` and `r(a_t, b) > 1` (positive lift, i.e. `b` is expected given `a_t`), but the record lacks `b`, recommend `argmax_b r(a_t, b)`. Negative-lift outliers and positive-lift recommendations are the two faces of the same PMI matrix. This is the single most natural fit for the bidirectional requirement.

### 1b. Association-rule-based outlier (FPOF / AROD / NDI)

**Math (FPOF, He/Xu/Deng/Fan 2005).** Mine frequent itemsets `I` with support `≥ minsup`. For a transaction `t` define

```
FPOF(t) = Σ_{I ⊆ t, I frequent} support(I)            (high ⇒ normal)
```

A low FPOF means the record contains few patterns that are collectively common → outlier. Invert for the score `1/FPOF(t)` or `max_I - FPOF(t)`. https://doi.org/10.2298/csis0501103h

**NDI-OD** (Koufakou/Secretan/Georgiopoulos): same idea but uses **non-derivable itemsets** (a far smaller family than all frequent itemsets) → much faster on high-dimensional categorical data with similar accuracy. https://stars.library.ucf.edu/scopus2010/2321

**AROD / negative-association-rule outlier.** Standard association-rule outlier (AROD) flags records that *violate* high-confidence rules `A ⇒ B`. Negative-rule outlier mining extends this: mine rules `A ⇒ ¬B` (negative association) and flag records where `A` holds and `B` also holds. https://ieeexplore.ieee.org/document/6416653/

**Assumptions.** Unsupervised, single snapshot, no labels. **No clean baseline needed** — the "norm" is the set of frequent itemsets of the whole population, which is contamination-robust because frequent patterns are by definition majority patterns (a small anomalous minority barely moves supports). Needs a `minsup` threshold (a tunable hyperparameter; can be auto-set via MDL — see CompreX).

**Scalability.** Frequent-itemset mining is the bottleneck. FPOF with `minsup=0.1, l=5` is fine for 10k–100k × tens of features; on high-arity (many distinct values per feature) the itemset lattice explodes — use **closed/maximal itemsets** or NDI to keep it tractable. CompreX (below) is the scalable modern descendant.

**Interpretability.** Excellent: the offending/frequent itemset is the explanation.

**Bidirectional / recommendation.** **Native.** The mined rule set `A ⇒ B` with confidence `c` *is* a recommender: for a record matching `A` but missing `B`, recommend `B` ranked by `confidence · lift`. FPOF's "low FPOF" outliers are precisely records missing the patterns they "should" contain.

### 1c. CompreX (Akoglu/Tong/Vreeken/Faloutsos, CIKM 2012)

**Math.** MDL-based, parameter-free. Partition features into groups `F_g` by information gain; build one **code table** `CT_g` per group. Pattern code length via Shannon:

```
L(code(p)) = -log( usage(p) / total_usage )          (short code for frequent patterns)
score(t)   = Σ_g L( π_{F_g}(t) | CT_g )               (total bits to encode t)
```

"Normal" = the code tables that compress the data best. A record needing many bits (poorly compressed) is an outlier. https://doi.org/10.1145/2396761.2396816

**Assumptions.** Unsupervised, single snapshot, **parameter-free** (MDL picks #groups, #patterns, thresholds), no labels, no clean baseline. Robust to contamination (MDL is dominated by the majority).

**Scalability.** Reported linear-ish in `n` and `d` in practice (`O(m²n)` worst case). Works on 10k–100k × high-arity; pattern mining per group is the cost.

**Interpretability.** Excellent: each record's score decomposes by feature-group code table, and the specific patterns that cost the most bits are the explanation.

**Bidirectional / recommendation.** **Strong.** Given a record's observed values, the code tables give a probability/length for each candidate missing value `v` for feature `j`; recommend the value minimising `L` (most compressible = most expected). Same model, same inference.

### 1d. Contrast-set mining (Bay & Pazzani, STUCCO, 1999/2001)

**Math.** A contrast set is a conjunction `(A_i = v_i) ∧ …` whose **support distribution differs significantly across groups** `G_1 … G_k` (chi-square + effect size + Bonferroni). "Normal" = no group differences. http://stephenbay.net/papers/stucco.dmkd.pdf

**Mapping to our setting.** Groups = manager-trees / departments / sub-organisations. A contrast set over entitlements identifies entitlement combinations whose frequency differs across the hierarchy — i.e. an entitlement pattern that is normal in one subtree but anomalous in another. This is the natural mechanism for **contextual** entitlement anomalies relative to a manager subtree rather than the global population.

**Assumptions.** Needs ≥2 groups to contrast. In single-snapshot, the "groups" come from the manager tree (a column we already have), so this is compatible. No labels, no clean baseline.

**Scalability.** Breadth-first with pruning; fine for 10k–100k records with moderate arity; high-arity features make the contrast-set lattice large — prune aggressively on effect size.

**Interpretability.** Excellent (the contrast set is the explanation, with the groups named).

**Bidirectional / recommendation.** Moderate: a contrast set tells you *which group* a record's pattern belongs to; to recommend a missing value, look at the contrast sets that distinguish the record's group and suggest the value(s) that match the group's characteristic pattern. Less direct than PMI/lift.

---

## 2. Graph & attributed-graph anomaly

**Why a graph helps.** Two natural graph views of entitlement data: (a) **manager-hierarchy tree** `T` (users → managers → directors) — a structural prior saying "users under the same manager should look similar"; (b) **user–entitlement bipartite graph** `G = (U ∪ E, R)` — link = "user has entitlement". Both are attributed (users have categorical profile features). Graph methods exploit both attribute similarity *and* structural proximity.

### 2a. DOMINANT (Ding/Li/Bhanushali/Liu, SDM 2019)

**Math.** GCN encoder `Z = GCN(A, X)`, two decoders reconstruct structure `Â = σ(Z Z^T)` and attributes `X̂ = Z W`. Per-node anomaly score:

```
score(v) = α · ‖x_v - x̂_v‖₂  +  (1-α) · ‖a_v - â_v‖₂
```

where `a_v` is the row of the adjacency. "Normal" = reconstructions under the homophily assumption that neighbours share attributes. https://github.com/kaize0409/GCN_AnomalyDetection_pytorch

### 2b. AnomalyDAE (Fan/Zhang/Li, ICASSP 2020)

**Math.** Dual autoencoder: structure autoencoder (graph-attention encoder + inner-product decoder) and attribute autoencoder (MLP). Anomaly score = combined reconstruction error on both structure and attributes:

```
score(v) = α · ‖a_v - â_v‖₂  +  (1-α) · ‖x_v - x̂_v‖₂
```

Graph attention lets the model weight neighbours (handles the case where some manager-tree neighbours are *not* similar). Beats DOMINANT by up to 22% AUC. https://doi.org/10.48550/arxiv.2002.03665

### 2c. SpecAE (Li/Huang/Li/Du/Zou, CIKM 2019)

**Math.** Spectral conv (Laplacian smoothing) + deconv (Laplacian sharpening). Latent representation concatenates `[Z_X; Z_{Xerr}; Z_G; Z_{Gerr}]` where `Z_Xerr = dis(X, X̂)`, `Z_Gerr = dis(X, X̃)`. Fits a **GMM** on the latent; high-energy (low-likelihood) samples are anomalies. Laplacian sharpening counteracts over-smoothing (a problem for anomaly detection because anomalies' neighbours are usually *normal*, and standard GCN smoothing hides the anomaly). https://doi.org/10.1145/3357384.3358074

### 2d. ONE / GUIDE / OCGNN / CoLA (PyGOD library)

**ONE** (Attributed Network Embedding for outlier detection): jointly does embedding and outlier scoring. **OCGNN** = one-class GCN (generalises OC-SVM to graphs). **CoLA** = contrastive self-supervised on attributed graphs. All in the PyGOD library — the practical entry point. https://docs.pygod.org/

**Mapping the manager tree onto these.** Build `A` as a *k*-NN graph from manager-tree distance (same manager → edge weight 1; same director → 0.5; …) optionally combined with attribute similarity. `X` = one-hot/embedded entitlement features. DOMINANT/AnomalyDAE then flag users whose attributes don't reconstruct from their manager-subtree neighbourhood — a structural-context-aware outlier. The bipartite view: `A` = user–entitlement bipartite adjacency, `X` = side features; link reconstruction error (`‖a_v - â_v‖`) flags users with anomalous entitlement sets, attribute reconstruction flags users with anomalous profile features.

**Assumptions.** Unsupervised, single snapshot, no labels, no clean baseline. **Contamination tolerance varies**: DOMINANT/AnomalyDAE are reconstruction-based and robust (anomalies don't help reconstruct); OC-GNN / one-class variants assume the bulk is normal — sensitive if contamination is high (>15–20%). Need a graph; we have one (manager tree / bipartite).

**Scalability.** GCN methods are `O(|E|·d_hidden)` per epoch; for 10k–100k nodes and a sparse manager-tree / bipartite graph this is very tractable on a single GPU. The bipartite user–entitlement graph can be dense (each user has many entitlements) — use sampling (GraphSAGE-style) or a sparse bipartite GCN (LightGCN). High-arity *attribute* features are fine after embedding.

**Interpretability.** Medium: a per-node score decomposable into structure-error vs attribute-error, but the "why" requires post-hoc inspection of which entitlements reconstruct poorly. The bipartite view is more interpretable: a high structure-error means the user's entitlement set is unlike their graph neighbourhood's.

**Bidirectional / recommendation.** **Strong on the bipartite view.** The structure decoder `Â = σ(Z Z^T)` predicts a probability for every *missing* user–entitlement edge — i.e. ranked recommended entitlements. This is exactly **GC-MC / LightGCN** (graph autoencoder matrix completion, KDD'18 / SIGIR'20). So a single graph-autoencoder gives both: high reconstruction error = anomaly, high decoder probability on a currently-absent edge = recommendation. The manager-tree view recommends the *profile* a user should have to match their subtree.

---

## 3. Categorical embeddings + autoencoder reconstruction error

**Strategy.** Embed each categorical feature into a Euclidean vector (entity embedding), then train an autoencoder (AE / VAE / transformer) to reconstruct the embedding/one-hot input; reconstruction error is the anomaly score; the decoder is the recommender (mask a feature, decode the most likely value).

### 3a. Entity embeddings (Guo & Berkhahn, arXiv 2016)

**Math.** For feature `j` with `K_j` categories, learn embedding matrix `E_j ∈ ℝ^{K_j × d_j}`. Replacing one-hot `e_j(x_j)` with `E_j[x_j]`. Embedding dimension `1 ≤ d_j ≤ K_j - 1`. Trained end-to-end with a downstream loss; similar categories land nearby. https://arxiv.org/abs/1604.06737

**For unsupervised anomaly.** Embeddings are normally trained with a target; in fully-unsupervised single-snapshot use, train them as part of an autoencoder objective (below). The embedding captures category similarity (rare categories get useful neighbours) which pure one-hot lacks — important with high-arity features where most categories are rare.

### 3b. Tabular autoencoders: TabNet (Arik & Pfister, AAAI 2021), SAINT (Somepalli et al., 2021), NPT-AD (Thimonier et al., ICML 2024)

**TabNet.** Sequential attentive encoder-decoder; masked self-supervised pretraining masks feature columns (Bernoulli) and the decoder reconstructs the masked features from the unmasked ones. Reconstruction loss is normalised squared error. https://arxiv.org/pdf/1908.07442

**SAINT.** Transformer with **self-attention** (across features of one row) **+ intersample attention** (across rows in a batch — learned nearest neighbours). Projects both categorical and continuous features into a shared `d`-dim space. Contrastive (CutMix + mixup) + denoising pretraining. https://doi.org/10.48550/arxiv.2106.01342

**NPT-AD (the anomaly-specific one).** Non-Parametric Transformers reconstruct masked features using both feature-feature and sample-sample dependencies; reconstruction error over a deterministic mask bank = anomaly score. SOTA on 31 tabular benchmarks. https://proceedings.mlr.press/v235/thimonier24a.html

**Math (mask-reconstruction anomaly score).** For masks `M`:

```
L(θ) = E_{x, M} Σ_j M_j · ℓ( x_j,  f_θ( (1-M)·x )_j )     (train on "normal")
score(x) = (1/|M|) Σ_{m ∈ M-bank} Σ_j m_j · ℓ( x_j, f_θ((1-m)·x)_j )
```

"Normal" = the reconstruction distribution learned on the whole data (contamination tolerated because the model fits the majority).

**Categorical loss.** For a categorical feature use **cross-entropy** over the `K_j` classes (or negative log-likelihood of a softmax decoder), not squared error. `ℓ_j = -log p_θ(x_j | (1-m)·x)`.

### 3c. Categorical / multinomial VAE (Mult-VAE, Liang et al. WWW 2018)

**Math.** Generative model: `z_u ~ N(0,I)`, `π(z_u) = softmax(f_θ(z_u))`, `x_u ~ Mult(N_u, π(z_u))`. ELBO with **partial regularisation** β:

```
L_β(x_u) = E_{q_φ(z|x_u)}[ log p_θ(x_u | z_u) ]  −  β · KL( q_φ(z_u|x_u) ‖ N(0,I) ),   β ∈ [0,1]
```

Multinomial likelihood forces a fixed probability budget over items (better proxy for top-N ranking than Gaussian/logistic). Originally for collaborative filtering (users × items) — *directly* a user-entitlement recommender. https://doi.org/10.1145/3178876.3186150

**Anomaly + recommendation in one.** Reconstruction log-likelihood `log p_θ(x_u | z_u)` is the anomaly score (low = anomalous); `argmax_v p_θ(v | z_u)` over absent items `v` is the recommendation. **Same model, same forward pass.** β controls the anomaly/recommendation trade-off (low β = better recon = better recommendation but looser anomaly boundary; tune by KL annealing).

### 3d. Categorical-latent VAEs (VQ-VAE, Gumbel-softmax CVAE)

Discrete-latent VAEs (VQ-VAE codebooks, categorical-latent VAEs with Gumbel-softmax reparameterisation) put the discreteness in the *latent* space. Anomaly score = NLL of latent codes under a prior (AR model) + L1 reconstruction. Less obviously useful for our setting (we want categorical *inputs*, not latent codes) but available. https://doi.org/10.1109/isbi48211.2021.9433778

**Assumptions (whole family).** Unsupervised, single snapshot, no labels, no clean baseline. **Contamination tolerance**: AEs/VAEs trained to minimise average reconstruction error are biased toward the majority — robust to a small anomalous fraction; if contamination is high the model learns to reconstruct anomalies too (use robust losses, β annealing, or one-class variants like Deep SVDD). Need to choose embedding dimensions, mask probabilities, β.

**Scalability.** 10k–100k users is comfortable on a single GPU for an MLP/transformer AE. Embedding tables for high-arity features are `K_j × d_j` parameters — with many high-arity features this dominates memory; use **hashing trick** / **quadratic embeddings** (quadratic memory `O(√K)` per feature, see Guo & Berkhahn discussion) or shared vocab embeddings if features share a value space (entitlements often do).

**Interpretability.** Low-to-medium: per-feature reconstruction error is interpretable ("this feature reconstructed badly"), but the model is a black box. Mask-based methods give per-feature contributions. SHAP-style attribution works but is costly.

**Bidirectional / recommendation.** **Native and excellent — this is the strongest family for the bidirectional requirement.** The decoder *is* the recommender: mask feature `j` for a record, decode, `argmax_v p_θ(v | rest)` is the recommended value; rank by probability or by reconstruction-likelihood gain. Mult-VAE in particular was designed exactly as a recommender; its anomaly score (low likelihood) and recommendation (high-likelihood absent items) come from the same `p_θ`. SAINT's intersample attention also gives a "what do similar users have that you lack" recommendation.

---

## 4. Distance / density-based for categorical

### 4a. kNN outlier with categorical similarity (Boriah/Chandola/Kumar, SDM 2008)

**Math.** For record `x`, score = distance to `k`-th nearest neighbour (or average of `k` nearest):

```
kNN-score(x) = d(x, x_{(k)})      (k-th NN distance; large = outlier)
```

Similarity `s(x,y) = (1/d) Σ_j sim_j(x_j, y_j)`. The **Overlap/Hamming** measure: `sim_j = 1` if `x_j=y_j` else 0. 14 data-driven variants evaluated (e.g. Goodall, Occurrence Frequency, Inverse Occurrence Frequency, Value Difference Metric). Frequency-based measures weight a match by `1/freq(value)` so a rare-value match counts more. https://doi.org/10.1137/1.9781611972788.22

**Gower** for mixed types: normalised per-feature; for pure categorical reduces to Overlap with optional frequency weighting. **Jaccard** for set-valued (entitlement-as-set) records: `J(x,y) = |x∩y| / |x∪y|`, dissimilarity `1 - J`.

**Assumptions.** Unsupervised, single snapshot, no labels, no clean baseline. Tolerates contamination (the score is relative). Distance-concentration problem in high dimensions: with many features the difference between nearest and farthest neighbour vanishes (Aggarwal Ch. 5) — use subspace / feature selection / frequency-weighted similarity.

**Scalability.** Naïve `O(n²)`. For 10k–100k use **kNN indexing** (ball tree with Hamming, or LSH for Jaccard/cosine on one-hot) → `O(n log n)`-ish. High-arity features make one-hot vectors huge and sparse; use **minhash** for Jaccard or **simhash** for cosine. This is the cheapest family to deploy.

**Interpretability.** Medium: "your nearest neighbours are these, you differ on these features" — concrete and useful.

**Bidirectional / recommendation.** **Simple and effective.** Recommend the values most common among the `k` nearest neighbours that `x` lacks: `rec_j(x) = mode{ y_j : y ∈ kNN(x) }` (or a ranked list by frequency among neighbours). This is **item-based collaborative filtering** in disguise. One model, same kNN index, both directions.

### 4b. HBOS (Histogram-based outlier score, Goldstein & Uchida 2016)

**Math.** Per-feature histogram; per-record score = `Σ_j -log P_j(x_j)` where `P_j` is the (normalised, possibly log-scaled) bin height. Independence assumption across features. Fastest method in the Goldstein benchmark; surprisingly strong. https://doi.org/10.1371/journal.pone.0152173

**For categorical:** histograms are just category frequency tables — `P_j(v) = count_j(v)/n`. Score `Σ_j -log P_j(x_j)`. Equivalent to a **naive-Bayes-like** independence model; a record with several rare category values scores high.

**Assumptions.** Unsupervised, single snapshot, no clean baseline, no labels. Strong independence assumption — bad if features are correlated (entitlements usually are). Contamination-robust (rare values stay rare).

**Scalability.** `O(n·d)` — trivially scales to millions. High-arity: just per-category counts, fine.

**Interpretability.** Excellent: per-feature `-log P_j` contributions, name the offending categories.

**Bidirectional / recommendation.** **Strong.** For a missing feature `j`, recommend `argmax_v P_j(v)` (the most common category) — or, better, condition on observed features and use the per-pair marginals (which bridges to §1a). One model, both directions.

### 4c. Categorical isolation forest variants / SCiForest (Liu/Ting/Zhou, ECML-PKDD 2010)

**Math (iForest adapted to categorical).** Random recursive splits on categorical features: split by single category vs rest, or by random subset, using **Shannon entropy** gain (C4.5-style). Anomaly score from average path length (short path = easy to isolate = outlier). **SCiForest** uses a guided split criterion `d_gain(S) = (σ(S) - 0.5(σ(S_l)+σ(S_r)))/σ(S)` to isolate clustered anomalies. https://mlanthology.org/ecmlpkdd/2010/liu2010ecmlpkdd-detecting/ — see the **isotree** library for a fast C++ implementation with native categorical splits (`categ_split_type`, `scoring_metric="density"`). https://github.com/david-cortes/isotree

**Assumptions.** Unsupervised, single snapshot, no clean baseline. Contamination-tolerant (random splits ignore the minority).

**Scalability.** `O(n)` with subsampling (`sample_size=256`); scales to millions. High-arity fine.

**Interpretability.** Medium: path-length-based, less directly explainable than HBOS/kNN, but isotree gives per-feature split importance.

**Bidirectional / recommendation.** Weak: iForest doesn't give a probability over missing values directly. Workaround: train a categorical predictive model on the leaves, or use the per-feature importance to rank candidate features — but this family is **not** a natural recommender.

---

## 5. Information-theoretic / subspace / pattern-based

### 5a. Entropy-based / subspace outlier (EPOD; ENCLUS lineage)

**Math.** Find subspaces `S` with low entropy (high density) and high interest gain (correlated attributes); score each record by kNN distance aggregated over the interesting subspaces:

```
score(x) = Σ_{S ∈ interesting}  d_S(x, x_{(k,S)})
```

ENCLUS (Cheng/Fu/Zhang 1999) entropy criterion: subspace `S` interesting if `H(S)` low and `interest(S) = Σ_{j∈S} H(j) - H(S)` high. EPOD (2023) combines entropy-based subspace selection with kNN scoring, linear scalability, beats LOF/HiCS/OutRank. https://doi.org/10.21203/rs.3.rs-3020334/v1

**Assumptions.** Unsupervised, single snapshot, no clean baseline, no labels. Contamination-tolerant.

**Scalability.** Subspace search is exponential in `d`; restrict by entropy pruning. For high-arity categorical, entropy is over the `K_j`-way contingency — use sparse estimation. Works at 10k–100k.

**Interpretability.** Medium-high: the interesting subspace *is* the explanation (the features that jointly make a record anomalous).

**Bidirectional / recommendation.** Weak-to-medium: the subspace tells you *which features matter*, not which value to recommend. Combine with a conditional-distribution estimate (§1a/§6) over the subspace to recommend values.

### 5b. FPOF / frequent-pattern-contrast (already in §1b)

The information-theoretic / pattern-based family overlaps heavily with §1: FPOF, CompreX (MDL), **ZERO++** (Pang et al. JAIR 2016 — counts zero-appearances of attribute-value combinations in low-dim subspaces, linear time, constant space), **MarP** (marginal probability). All define "normal" as the set of frequently-occurring patterns; outliers are records lacking frequent patterns. https://www.jair.org/index.php/jair/article/view/11035

### 5c. CBRW — coupled biased random walks (Pang/Cao/Chen, IJCAI 2016)

**Math.** Build a graph of feature-value nodes; biased random walk estimates per-value outlier scores by modelling intra- and inter-feature value couplings. Outlier score of a record = aggregation of its values' scores. Handles diversified frequency distributions and noisy features — 2–5 orders of magnitude faster than CompreX/FPOF. https://www.ijcai.org/Proceedings/16/Papers/272.pdf

**Assumptions/Scalability.** Single snapshot, unsupervised, no clean baseline. Linear-ish; works on high-arity.

**Bidirectional.** Medium: value scores can be turned into "which value would lower my score most", but it's a value-outlierness measure not a conditional probability.

---

## 6. Probabilistic graphical models

### 6a. Bayesian-network structure learning for categorical data

**Math.** Learn DAG `G` over features maximising a score `S(G) = Σ_j score_j( X_j | Parents_G(j) )` (BIC/MDL, BDeu, AIC) under acyclicity. Conditional probability tables `P(X_j = v | Parents = c)`. Record likelihood:

```
log P(x) = Σ_j log P( x_j | parents_G(j)(x) )
score(x) = -log P(x)     (low likelihood = anomaly)
```

"Normal" = the joint distribution factorised by the learned BN. **Recommendation**: for a missing feature `j`, posterior `P(X_j = v | observed features) = Σ over parents-compat. CPT entries` — `argmax_v` is the recommendation; rank by posterior. **One model, both directions.** Score-based learning (hill-climbing / GES / branch-and-bound) and constraint-based (PC with G²/χ² conditional-independence tests) are the two main families. https://jmlr.org/papers/volume12/decampos11a/decampos11a.pdf ; https://link.springer.com/article/10.1007/s10994-022-06145-4

**High-arity caveat (critical).** CPT size is `O(K_j · Π_{p∈Parents} K_p)` — explodes with high-arity parents. Mitigations: (i) limit #parents (de Campos & Ji prove optimal graph has `O(log n)` parents per node — Corollary 3); (ii) **context-specific independence** / decision-tree CPTs; (iii) embed categories and use low-rank CPT factorisations; (iv) **partitioned PC** (Huang & Zhou 2022) divide-and-conquer to handle high-arity. Ke et al. (2025) show **BIC and BDe** outperform log-likelihood (which overfits) as arity grows; the BDe hyperparameter `iss/α` must be tuned to arity and `n`. https://doi.org/10.21203/rs.3.rs-5675273/v1

**Anomaly detection with BNs.** Rashidi/Hashemi/Hamzeh (2011) use BNs for anomaly detection in categorical datasets (intrusion detection). Song/Wu/Jermaine/Ranka (TKDE 2007) "Conditional Anomaly Detection" is the BN-style conditional method (EM to learn, separates environmental vs result attributes).

**Assumptions.** Unsupervised, single snapshot, no labels, no clean baseline (structure learning from full data is contamination-robust because scores penalise complexity). Need acyclicity (BN) or accept undirected (MRF).

**Scalability.** Exact score-based learning is NP-hard but branch-and-bound (de Campos & Ji) handles ~70 nodes exactly, ~100 approximately. For our scale (tens of features, 10k–100k rows) this is fine; the bottleneck is high-arity CPTs (mitigations above).

**Interpretability.** **Best in class.** The DAG *is* the explanation of dependencies; a low-likelihood record decomposes per-feature into `log P(x_j | parents)` — name the offending (feature, parents-configuration) pair.

**Bidirectional / recommendation.** **Native and excellent.** `P(X_j = v | observed)` over candidate values `v` is exactly a ranked recommendation; the BN is the canonical generative recommender for categorical data.

### 6b. Markov random field / log-linear models for high-arity categoricals

**Math.** Undirected graph; joint distribution factorises over cliques `C`:

```
P(x) = (1/Z) exp( Σ_C  θ_C · f_C(x_C) )       (log-linear)
score(x) = -log P(x) = -Σ_C θ_C·f_C(x_C) + log Z
```

**Mixed graphical models** (Laby et al. 2016) combine Ising (categorical/binary) and Gaussian (continuous) factors for anomaly detection + localisation via per-variable conditional likelihoods and CUSUM. https://doi.org/10.48550/arxiv.1607.05974 **Schmidt & Murphy (2010)** convex structure learning with group-L1 over higher-order (beyond-pairwise) potentials. https://www.cs.ubc.ca/~schmidtm/Documents/2010_AISTATS_Revised.pdf **Lauritzen-Chen likelihood** (Shpitser 2023) gives a non-redundant variationally independent MRF likelihood. https://proceedings.mlr.press/v206/shpitser23a/shpitser23a.pdf

**Assumptions/Scalability.** Inference cost scales with the treewidth; high-arity categorical potentials make `Z` (partition function) intractable → need pseudo-likelihood or convex approximations. For 10k–100k rows with tens of features, pseudo-likelihood learning is feasible; exact inference is not. Less plug-and-play than BNs.

**Interpretability.** Good (clique potentials are interpretable).

**Bidirectional / recommendation.** Conditional probabilities `P(X_j | rest)` are available via the Markov blanket; recommend `argmax`. Conceptually native, but inference is the engineering headache.

---

## 7. Methods that CANNOT work under single-snapshot-no-clean-baseline

Be explicit:

- **Supervised / semi-supervised classifiers** (random forest, XGBoost on labelled anomalies, neural-net classifiers) — need labelled anomalies; we have none.
- **One-class methods that require a clean training set** — vanilla OC-SVM and Deep SVDD *can* tolerate some contamination but their theory assumes the training set is (mostly) the normal class; if you cannot guarantee that, the boundary is wrong. **Do not use as the primary method when contamination may be high.**
- **Time-series / sequence methods** (CUSUM, change-point, online drift detection, LSTM-prediction-error anomaly) — we have one snapshot, no time axis.
- **Diffusion-based / synthetic-injection anomaly methods** (DDPM/normalising-flow anomaly detection that requires training on clean data, or generating synthetic anomalies as a supervision signal) — explicitly excluded by the brief.
- **Robust-statistics baselines needing a clean majority** (MCD, robust PCA with high breakdown point) assume ≥50% clean; with high contamination they break — usable only as a sanity baseline.
- **Information-theoretic methods that need a reference distribution** (KL-divergence-to-a-specified `P_0`) — we don't have a `P_0`; only entropy-based / MDL methods (which derive their own code book) are admissible.
- **Contrast-set mining across groups that don't exist in our data** — fine *only because* the manager tree supplies groups; without a grouping column it degenerates.
- **GraphSAGE/GraphSAGE-based link prediction trained with supervised edge labels** — the *unsupervised* variants (graph autoencoder, LightGCN with BPR on observed positives only) are admissible; supervised link predictors are not.

---

## 8. Recommendation-feasibility synthesis (the bidirectional requirement)

| Family | Anomaly score | Recommendation mechanism | Bidirectional fit |
|---|---|---|---|
| Conditional / PMI / association rules (§1) | negative-lift / low FPOF / high MDL cost | `argmax_b lift(a_t, b)` over absent `b` | **Excellent** — same lift matrix |
| CompreX (§1c) | bits to encode record | value minimising code length | **Excellent** |
| BN structure learning (§6a) | `-log P(x)` | posterior `P(X_j | observed)` | **Excellent** — canonical generative recommender |
| Graph autoencoder / Mult-VAE (§2, §3c) | reconstruction error / `-log p(x|z)` | decoder over absent edges/values | **Excellent** |
| Tabular AE / SAINT / NPT-AD (§3b) | masked reconstruction error | decode masked feature | **Excellent** |
| kNN + categorical similarity (§4a) | k-th NN distance | mode among neighbours | **Good** (CF-style) |
| HBOS (§4b) | `Σ -log P_j(x_j)` | `argmax_v P_j(v)` (or conditional) | **Good** |
| iForest / SCiForest (§4c) | path length | none native | **Weak** |
| Subspace / entropy (§5a) | subspace kNN | none native (need +conditional model) | **Weak** |
| MRF / log-linear (§6b) | `-log P(x)` | Markov-blanket conditional | **Good but inference hard** |

---

## 9. Ranked shortlist for the exact constraints

Constraints recap: pure-categorical, unsupervised, single snapshot (no clean baseline, no time series, no synthetic injection), medium scale (10k–100k, high-arity), bidirectional (anomaly + recommend missing values) in one model.

### #1 — Conditional-dependence / PMI + CompreX-style MDL code tables (§1a + §1c)

**Core math.** Per attribute-pair `lift(a,b) = P(a,b)/[P(a)P(b)]`; anomaly score `Σ_{pairs} -log lift` (negative dependence = anomaly); recommendation `argmax_{b absent} lift(a_t, b)`. Extended with MDL code tables (CompreX) for parameter-free, scalable, high-arity pattern handling.

**Decisive reason.** This is the **lineage of the 2008 conditional method** and is the *only* family where anomaly and recommendation are literally the two signs of the same PMI/lift matrix — no second model, no approximation. Parameter-free (MDL), contamination-robust (frequent patterns dominate), single-snapshot-native, interpretable (the offending/expected value is named), and scales linearly in `n`.

### #2 — Bayesian-network structure learning with high-arity mitigations (§6a)

**Core math.** Learn DAG `G` maximising BIC/BDe; `score(x) = -Σ_j log P(x_j | parents(x))`; recommend `argmax_v P(X_j=v | observed)` via CPT marginalisation. Use parent-limit `O(log n)`, context-specific independence / tree-CPTs, partitioned PC for high arity.

**Decisive reason.** **Best interpretability** (DAG = dependency explanation) and the canonical generative recommender for categorical data; single snapshot, unsupervised, no clean baseline; the high-arity problem is well-studied and mitigable. The only reason it's #2 not #1 is engineering cost (structure learning + CPT storage) vs. the PMI matrix.

### #3 — Graph autoencoder on the user–entitlement bipartite graph (§2 + §3c; AnomalyDAE / GC-MC / LightGCN / Mult-VAE)

**Core math.** Encoder `Z = GCN(A, X)`; structure decoder `Â = σ(Z Z^T)`; anomaly score `α‖a_v-â_v‖ + (1-α)‖x_v-x̂_v‖`; recommendation `argmax_{e ∉ N(v)} Â_{v,e}` (highest-probability absent entitlement). Manager tree becomes a k-NN graph or hierarchical prior.

**Decisive reason.** **The only family that exploits the manager hierarchy / bipartite structure we actually have.** Link reconstruction = anomaly (high error) and recommendation (high-probability absent edge) in one decoder; scales to 10k–100k on one GPU; single-snapshot, unsupervised, contamination-tolerant (reconstruction-based).

### #4 — Tabular masked-reconstruction transformer (§3b; NPT-AD / SAINT)

**Core math.** Mask features, train transformer to reconstruct; `score(x) = mean over mask-bank of Σ_j m_j · CE(x_j, f_θ((1-m)·x)_j)`; recommend `argmax_v f_θ((1-m)·x)_{j,v}` for masked `j`. Intersample attention = learned nearest neighbours.

**Decisive reason.** **SOTA tabular anomaly detection** (NPT-AD beats all on 31 benchmarks) and recommendation via the *same* mask-and-decode pass; handles high-arity via embeddings; single snapshot, unsupervised. Slightly less interpretable than #1/#2 and needs GPU training.

### #5 — kNN with frequency-weighted categorical similarity + HBOS as the cheap baseline (§4a + §4b)

**Core math.** `score(x) = d(x, x_{(k)})` with frequency-weighted Overlap/Jaccard; HBOS `score(x) = Σ_j -log P_j(x_j)` as the degenerate k=0 version. Recommendation: `rec_j(x) = mode{ y_j : y ∈ kNN(x) }`.

**Decisive reason.** **Trivially scalable, no training, fully interpretable, contamination-tolerant, single-snapshot-native.** The fallback when you need something in production tomorrow; bidirectional via neighbour voting. Weaker on correlated features and high dimensions (distance concentration) — hence #5 not higher.

---

## Key references (consolidated)

- Chandola, Banerjee, Kumar (2009) *Anomaly Detection: A Survey* ACM Comp. Surveys 41(3). https://doi.org/10.1145/1541880.1541882
- Goldstein & Uchida (2016) *A Comparative Evaluation of Unsupervised Anomaly Detection Algorithms for Multivariate Data* PLOS ONE 11(4):e0152173. https://doi.org/10.1371/journal.pone.0152173
- Aggarwal (2017) *Outlier Analysis* 2nd ed., Springer, Ch. 8. https://doi.org/10.1007/978-3-319-47578-3
- Boriah, Chandola, Kumar (2008) *Similarity Measures for Categorical Data* SDM. https://doi.org/10.1137/1.9781611972788.22
- Das, Schneider, Neill (2008) *Anomaly Pattern Detection in Categorical Datasets* KDD'08. http://www.cs.cmu.edu/~neill/papers/kdd08.pdf
- Das & Schneider (2007) *Detecting anomalous records in categorical datasets* KDD'07. https://doi.org/10.1145/1281192.1281219
- Song, Wu, Jermaine, Ranka (2007) *Conditional Anomaly Detection* IEEE TKDE. https://doi.org/10.1109/TKDE.2007.1009
- He, Xu, Deng, Fan (2005) *FP-outlier: Frequent pattern based outlier detection* CSIS. https://doi.org/10.2298/csis0501103h
- Koufakou, Secretan, Georgiopoulos *Non-Derivable Itemsets for Fast Outlier Detection* https://stars.library.ucf.edu/scopus2010/2321
- Akoglu, Tong, Vreeken, Faloutsos (2012) *CompreX: Fast and Reliable Anomaly Detection in Categorical Data* CIKM. https://doi.org/10.1145/2396761.2396816
- Bay & Pazzani (2001) *Detecting Group Differences: Mining Contrast Sets* DMKD 5(3). http://stephenbay.net/papers/stucco.dmkd.pdf
- Pang, Cao, Chen (2016) *CBRW: Outlier Detection in Complex Categorical Data by Modelling Feature Value Couplings* IJCAI. https://www.ijcai.org/Proceedings/16/Papers/272.pdf
- Pang et al. (2016) *ZERO++* JAIR. https://www.jair.org/index.php/jair/article/view/11035
- Pang, Xu, Cao, Zhao (2017) *Selective Value Coupling Learning for Detecting Outliers in High-Dimensional Categorical Data* CIKM. https://doi.org/10.1145/3132847.3132994
- Ding, Li, Bhanushali, Liu (2019) *DOMINANT: Deep Anomaly Detection on Attributed Networks* SDM. https://github.com/kaize0409/GCN_AnomalyDetection_pytorch
- Fan, Zhang, Li (2020) *AnomalyDAE: Dual Autoencoder for Anomaly Detection on Attributed Networks* ICASSP. https://doi.org/10.48550/arxiv.2002.03665
- Li, Huang, Li, Du, Zou (2019) *SpecAE: Spectral Autoencoder for Anomaly Detection in Attributed Networks* CIKM. https://doi.org/10.1145/3357384.3358074
- PyGOD library. https://docs.pygod.org/
- Guo & Berkhahn (2016) *Entity Embeddings of Categorical Variables* arXiv:1604.06737. https://arxiv.org/abs/1604.06737
- Arik & Pfister (2021) *TabNet: Attentive Interpretable Tabular Learning* AAAI. https://arxiv.org/pdf/1908.07442
- Somepalli, Goldblum, Schwarzschild, Bruss, Goldstein (2021) *SAINT* arXiv:2106.01342. https://doi.org/10.48550/arxiv.2106.01342
- Thimonier, Popineau, Rimmel, Doan (2024) *Beyond Individual Input for Deep Anomaly Detection on Tabular Data (NPT-AD)* ICML. https://proceedings.mlr.press/v235/thimonier24a.html
- Liang, Krishnan, Hoffman, Jebara (2018) *Variational Autoencoders for Collaborative Filtering (Mult-VAE)* WWW. https://doi.org/10.1145/3178876.3186150
- van den Berg, Kipf, Welling (2018) *Graph Convolutional Matrix Completion (GC-MC)* KDD. https://www.kdd.org/kdd2018/files/deep-learning-day/DLDay18_paper_32.pdf
- He et al. (2020) *LightGCN* SIGIR. https://hexiangnan.github.io/papers/sigir20-LightGCN.pdf
- Liu, Ting, Zhou (2010) *SCiForest: On Detecting Clustered Anomalies* ECML-PKDD. https://mlanthology.org/ecmlpkdd/2010/liu2010ecmlpkdd-detecting/ ; isotree impl. https://github.com/david-cortes/isotree
- de Campos & Ji (2011) *Efficient Structure Learning of Bayesian Networks Using Constraints* JMLR 12. https://jmlr.org/papers/volume12/decampos11a/decampos11a.pdf
- Huang & Zhou (2022) *Partitioned Hybrid Learning of Bayesian Network Structures* Machine Learning 111. https://link.springer.com/article/10.1007/s10994-022-06145-4
- Ke, Keenan, Smith (2025) *Evaluation of Bayesian Network Scoring Functions in Polychotomous Data Analysis* https://doi.org/10.21203/rs.3.rs-5675273/v1
- Rashidi, Hashemi, Hamzeh (2011) *Anomaly Detection in Categorical Datasets Using Bayesian Networks* LNCS. https://doi.org/10.1007/978-3-642-23887-1_78
- Laby et al. (2016) *Anomaly Detection and Localisation using Mixed Graphical Models* arXiv:1607.05974. https://doi.org/10.48550/arxiv.1607.05974
- Schmidt & Murphy (2010) *Convex Structure Learning in Log-Linear Models: Beyond Pairwise Potentials* AISTATS. https://www.cs.ubc.ca/~schmidtm/Documents/2010_AISTATS_Revised.pdf
- Rousseeuw & Hubert (2018) *Anomaly Detection by Robust Statistics* WIREs DMKD. https://wis.kuleuven.be/stat/robust/papers/publications-2018/rousseeuwhubert-anomalydetection-wires-dmkd-2018.pdf