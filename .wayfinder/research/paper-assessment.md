# Paper Assessment: Das, Schneider, Neill — *Anomaly Pattern Detection in Categorical Datasets* (KDD 2008)

Prepared for the wayfinder effort on **unsupervised categorical entitlement anomaly detection & recommendation**.

Assessment is grounded in the paper (`C:/Users/dpven/source/anomaly/paper.txt`). Post-2008 context is flagged with explicit uncertainty; no citations are fabricated.

---

## 0. Our constraints, restated

- Pure categorical data; **single current snapshot**; **unsupervised**; **no synthetic data injection**; **no labels**; **no clean training set / baseline**; **no time series**.
- Medium scale: 10k–100k users (records).
- High-arity features likely (manager IDs, entitlements, possibly thousands of distinct values).
- **Bidirectional**: must also *recommend* entitlements a user should have (inverse of detection). The paper is detection-only; this is a gap we must fill ourselves.
- Relational features derived from the data only (manager hierarchy → department; same project across locations → team).

The paper's own operating assumption (§1, §2.3) is: a **sufficiently large, *mostly clean*, *separate* training dataset** that defines "normal," plus an unlabeled test dataset that may contain anomalous patterns. The paper explicitly says it "can tolerate the presence of a small percentage of anomalies in the training set" but still assumes a distinct, predominantly-clean baseline. **Our problem has no such baseline.** That single difference is the lens for everything below.

---

## 1. Bayesian-Network likelihood local detector (§2.1)

### Math (as stated)
- Learn Bayes Net structure on the **training** data (paper uses the optimal reinsertion algorithm [12]) and do maximum-likelihood estimation of the parameters.
- For a test record `t`, compute the likelihood `P(t | BN)`; use `log P(t | BN)` as the anomalousness score.
- **Lower log-likelihood ⇒ more anomalous.**

Formally, for a BN over attributes `X_1, …, X_n` with parents `Pa(X_i)`:

```
log P(t | BN) = Σ_i log P( X_i = t_i | Pa(X_i) = t_Pa(i) )
```

where each conditional is an MLE from training counts (with the usual add-α smoothing implied).

### Data assumption
A clean (or near-clean) **training** set from which both the graph structure and the conditional probability tables (CPTs) are estimated. "Normal" = the joint distribution encoded by the BN.

### Does the assumption hold in a single contaminated snapshot?
- **Partially.** If we fit the BN on the single snapshot (treating it as "mostly normal"), the parameter estimates are biased by the anomalies — but if anomalies are a minority (the paper itself only tolerates "a small percentage"), the bias in MLE counts is small. The bigger practical problems for us are:
  1. **High-arity sparsity.** With manager IDs / entitlements of arity in the thousands and only 10k–100k records, most parent-configurations `Pa(X_i)=v` are seen 0–2 times. CPT entries are then dominated by the smoothing constant, and legitimate rare-but-correct combinations (e.g. a specific manager–entitlement pairing that is valid but uncommon) get near-zero likelihood and are flagged as anomalies. This is the curse of dimensionality hitting the BN hardest exactly where our data is hardest.
  2. **No clean threshold calibration.** The paper calibrates the local detector's cutoff via `PositiveRate` on the *training* set (Step 2: flag the top `PositiveRate` fraction of training records as the false-positive baseline). With no clean training set, this calibration is not available; we can only flag the top-X% of the snapshot by score, which is a defensible unsupervised heuristic but loses the "expected false-positive rate on clean data" semantics that Step 3's Fisher test depends on.
  3. **Structure learning cost.** Optimal reinsertion is expensive; on 10k–100k rows with high-arity CPTs it is feasible but the learned structure will be noisy.

### Transfer verdict: **PARTIAL**
- The likelihood-score idea transfers as a *robust density-estimation* step: fit a BN on the snapshot (ideally with leave-one-out / held-out scoring so a record is not scored against counts that include itself), and flag low-likelihood records.
- It does **not** transfer as a calibrated detector, because the clean-baseline threshold (`PositiveRate` on training) is unavailable.
- For high-arity entitlement/manager features the BN is the weakest of the paper's components for us; expect heavy smoothing and/or grouping of rare values to be mandatory.

---

## 2. Conditional anomaly detector (§2.1, from Das & Schneider 2007 [4])

### Math (as stated)
For a test record `t`, and any two **disjoint** sets of attributes `A` and `B` (with `|A|, |B| ≤ k`; paper uses `k = 2`, and `k = 1` for KDD Cup 99):

```
r(a_t, b_t) = P(a_t, b_t) / ( P(a_t) · P(b_t) )
```

where `a_t`, `b_t` are the value-combinations taken by `A`, `B` in `t`, and the probabilities are estimated from **training** counts.

- **Low `r` ⇒ strong negative dependence** between `a_t` and `b_t` in the training data ⇒ observing them together in `t` is anomalous.
- A low `r` also "ensures we have seen enough cases of `a_t` and `b_t` in the training data" — i.e. the ratio is only trustworthy when the marginals are well-estimated.
- A threshold `α = 0.02` is applied to `r` (only `r < α` counts as significant).
- **Record score = maximum product of `r`-values over all possible partitions of the attributes** of `t`.

**Notation clarification / interpretation.** `r(a,b) = P(a,b)/(P(a)P(b))` is exactly `exp(PMI(a,b))` where `PMI(a,b) = log P(a,b) − log P(a) − log P(b)` is the pointwise mutual information. So:
- `r = 1` ⟺ `a ⊥ b` (independence);
- `r < 1` ⟺ negative PMI (negative association / "unexpected together");
- `r > 1` ⟺ positive PMI (more common together than expected).

The paper flags **low** `r` as anomalous, i.e. it detects *unexpected negative co-occurrence*. The "max product over partitions" is the most charitable partition (the one that makes the record look most normal); if even that best-case product is low, the record is flagged. So **low score ⇒ anomalous** (consistent with the BN detector, where low log-likelihood ⇒ anomalous).

### Data assumption
Probabilities from a **clean training** set, with enough support for both `a_t` and `b_t` individually to make `r` meaningful. The `α`-threshold is implicitly a support filter, not just a magnitude filter.

### Does the assumption hold in a single contaminated snapshot?
- **The PMI ratio itself is computable on a single snapshot** (it is a pure co-occurrence statistic — no labels, no clean baseline required). That part is fine *in principle*.
- **The support condition fails for high-arity features.** In a 10k–100k-row snapshot with manager IDs and entitlements of arity in the thousands, most `(a_t, b_t)` pairs occur 0 or 1 times. Then `P(a_t, b_t) ≈ 0` and `P(a_t)P(b_t) ≈ 0`, making `r` a 0/0 (or a tiny/tiny) ratio that is numerically meaningless. The paper's own `α = 0.02` filter and the "we have seen enough cases" rationale both presuppose a large clean baseline — they do not hold.
- **The `α` threshold loses its calibration** without a clean training distribution to set it against; it becomes a tuning knob rather than a significance cutoff.
- **Contamination bias:** rare co-occurrences that are *actually anomalous* would, if anything, *raise* the snapshot's `P(a_t, b_t)` estimate slightly, pushing `r` *up* toward 1 and *masking* the very anomaly we want to flag. This is a subtle but real concern: in a contaminated single snapshot, the anomalous co-occurrences contaminate the baseline they are being compared against.

### Transfer verdict: **PARTIAL**
- The **PMI / `r`-ratio** is unsupervised and single-snapshot-compatible *as a statistic*. We can and should use it.
- But we must add: (a) **support filtering** (require `count(a_t) ≥ m` and `count(b_t) ≥ m` for some `m`, e.g. 5–10, before trusting `r` — the paper's `min_size = 10` for the pattern search is the natural analogue); (b) **shrinkage / smoothing** of `P(a,b)` (e.g. add-λ or Bayesian smoothing toward `P(a)P(b)`) to avoid 0/0; (c) a **re-derived significance rule** that does not lean on a clean training distribution.
- The **max-product-over-partitions** aggregation is computable on the snapshot; it is a reasonable way to combine pairwise PMI signals. It is also expensive (`k=2` over many attributes), but the AD-tree machinery (§4 below) addresses that.
- **Recommendation angle (forward-looking, not in the paper):** for a flagged pair `(a_t, b_t)` with low `r`, the natural *inverse* is `b* = argmax_b P(b | a_t)` — the value of `B` most consistent with `a_t` under the learned snapshot distribution. This is the seed of a recommendation engine and falls out of the same conditional model. The paper does not take this step; we must.

---

## 3. Pattern search over rules `R : A = a_j` + one-sided Fisher's exact test vs. training + FDR (§2.3)

### Math (as stated)
After Step 1–2 (score all records in test and training with the local detector; flag the top `PositiveRate` fraction of *each* as positives), search over every rule `R : A = a_j` with `|A| ≤ k`. For each rule, build the 2×2 table (Table 2 in the paper):

```
                       Test                  Train
  Match R, positives    C(R)+_test            C(R)+_train
  Match R, negatives    C(R)_test − C(R)+_test   C(R)_train − C(R)+_train
```

- **Null H0:** the proportion of detected positives is the same in the test and training subsets matching `R`.
- **Alt H1 (one-sided):** `C(R)+_test` is *higher* than expected under independence (i.e. test subset has an elevated anomaly rate vs. the clean training baseline).
- Compute p-value via **one-sided Fisher's exact test** (Stirling's approximation for factorials).
- **Multiple-testing correction:** Benjamini–Hochberg FDR [2]; paper uses `α = 0.9` *for evaluation* (to sweep a wide recall range), and notes real deployments pick `α` per desired FDR.

This is precisely WSARE-2's contingency-table test, but with the count being **local-detector positives within `R`** rather than **total records within `R`** — i.e. it conditions on `{L=1} | R` instead of counting records matching `R`.

### Data assumption
**Two datasets:** an unlabeled test set (containing the anomalies) and a separate, predominantly-clean training set (providing the expected false-positive rate per rule). The Fisher test is a *between-dataset* comparison. The null distribution is "test behaves like clean training."

### Does the assumption hold in a single contaminated snapshot?
- **No, not as written.** With one contaminated snapshot there is no clean training column in the 2×2 table. You cannot run a *between-dataset* Fisher's exact test of "test positives vs. training positives" when you have only one dataset.
- **Possible adaptation (not in the paper):** re-derive the null as a *within-snapshot* comparison. Split the single snapshot by rule `R` into "matches `R`" vs. "does not match `R`", and ask whether the local-detector-positive rate is higher inside `R` than outside `R`:

  ```
                          matches R       does not match R
    local-det positives    C(R)+            C_total+ − C(R)+
    local-det negatives    C(R) − C(R)+     (N − C(R)) − (C_total+ − C(R)+)
  ```

  One-sided Fisher's test on this table asks "is the anomaly rate elevated in subgroup `R` relative to the rest of the snapshot?" This is a legitimate, well-defined test, and the BH-FDR machinery still applies across the rule family. **But the semantics change:** we are now detecting *concentration* of anomalies in a subgroup, not *elevation above a clean baseline*. For entitlement abuse ("is manager M's team more anomalous than the rest of the org?") this is arguably the *right* question.
  - **Caveat (circularity):** the "rest of the snapshot" baseline is itself contaminated. If anomalies are uniformly spread across subgroups, no `R` stands out; if they are concentrated, `R` lights up. The test is well-powered only for *concentrated* anomaly processes — which is exactly the paper's own assumption ("underlying process … affects only a particular subset of the data"). So the adaptation aligns with the paper's generative model, just with a contaminated reference instead of a clean one.
  - **Caveat (multiple-testing):** the rule family is huge (see §5); FDR control under dependence among rules (the paper itself notes "multiple rules can correspond to very similar subsets") is a known concern for BH. The paper uses BH as-is; post-2008 work on dependent-FDR exists but is not in this paper.

### Transfer verdict: **PARTIAL (with adaptation)**
- The *exact* Fisher-vs-clean-training formulation is **NO** for us.
- The *adapted within-snapshot* Fisher-vs-rest-of-snapshot formulation is **YES** and is the most valuable statistical idea in the paper for our setting. It preserves the rule-search + FDR machinery and matches our "concentration of entitlement anomalies under a manager / team / department" use case.
- We must explicitly re-derive the null, accept the contaminated-reference caveat, and treat FDR as a tuning knob (the paper's own `α = 0.9` for eval shows they treat it flexibly).

---

## 4. Computational speedups: AD-trees, `min_size` rare-value dropping, zero-positive pruning (§2.4)

### Math / mechanics (as stated)

**(a) AD-trees** [11]. Build once per dataset (paper builds separate trees for test and train). After the single build scan, any conjunctive count query `C(R)`, `C(R)+` is answered in time **independent of the number of records**. A `leaflist size` parameter trades memory for query time. The paper appends a Boolean "positive" attribute to each record so that `C(R)+` is itself a conjunctive count (`R ∧ L=1`).

**(b) `min_size` rare-value dropping.** Set a lower bound `min_size` on `C(R)_test`. If a value `x_j` of attribute `X` occurs fewer than `min_size` times in the test set, *any* rule containing `x_j` will have `C(R)_test < min_size` and is ignored. Such `x_j` are "rare values"; collapse all rare values of each attribute to a single generic `rare` token and ignore that token in rule enumeration. Paper uses `min_size = 10`. This **reduces effective arity** and therefore both AD-tree memory and the rule count.

**(c) Zero-positive pruning.** If a rule `R` has `C(R)+_test = 0`, then every extension `R' ⊃ R` also has `C(R')+_test = 0`; prune the whole subtree.

### Data assumption
None of these depend on a clean training set. They are data-structure / combinatorial optimizations that operate on whatever dataset you hand them. AD-tree builds on test and train *separately*; with a single snapshot we build one tree.

### Does the assumption hold in a single contaminated snapshot?
Yes, trivially — these are computational, not statistical. The only nuance is that `min_size` operates on `C(R)_test` in the paper; in our within-snapshot adaptation (§3) we would apply `min_size` to `C(R)` (size of subgroup `R` in the snapshot) — same idea, identical effect.

`min_size` is **especially important** for us because our features are high-arity: most manager IDs and many entitlements occur < 10 times in a 10k–100k snapshot. Collapsing them to a generic `rare` token is not just an optimization here — it is a *necessity* to prevent the rule search and the PMI estimates from being dominated by noise.

### Transfer verdict: **YES (all three)**
- AD-trees: directly applicable; build one on the snapshot. For 10k–100k rows and high arity, memory may be the binding constraint; the `leaflist` knob and `min_size` collapse together control it. (Post-2008 note, uncertain: AD-trees have largely been displaced in practice by columnar/OLAP engines and approximate counters; the *capability* they provide is standard in modern data systems, so we are not constrained to the literal AD-tree data structure.)
- `min_size`: directly applicable and **load-bearing** for our high-arity case. Set `min_size` ≈ 10–50.
- Zero-positive pruning: directly applicable; in the within-snapshot variant it becomes "if no local-detector positives match `R`, prune extensions."

---

## 5. Rule explosion `O(n^k · a^k)` (§2.4)

### Math (as stated)
Total number of rules = `O( n^k · a^k )`, where `n` = number of attributes and `a` = max arity. Paper uses `k = 2` (and `k = 1` for the 41-attribute KDD Cup 99 set).

### Data assumption
Combinatorial property of the attribute space; independent of clean/dirty data.

### Does the assumption hold in a single contaminated snapshot?
Yes — the count is the same regardless of contamination. The question for us is whether the numbers are tractable *for our scale*:
- If we run the rule search on **raw high-arity features** (manager ID, entitlement) with `a ≈ 10^3–10^4`, then for `k = 2` and even `n = 10`: `n^k · a^k = 10^2 · (10^4)^2 = 10^{10}` rules — intractable.
- After `min_size` collapsing of rare values, effective `a` drops dramatically (most managers / entitlements are rare); effective `a` may fall to ~10–100 for the *common* values. Then `k = 2` becomes `10^2 · 10^2 = 10^4`–`10^6` rules — tractable.
- **Derived low-arity relational features** (department from manager hierarchy, team from shared project, location) have `a` in the tens, making `k = 2` and even `k = 3` cheap. This is where the pattern search is most affordable and most interpretable.

### Transfer verdict: **YES (the analysis holds), and it is a real design constraint.**
The paper's `O(n^k a^k)` result applies directly. For us it dictates: (i) apply `min_size` aggressively to collapse rare high-arity values, and (ii) run the `k ≥ 2` pattern search primarily on **derived low-arity relational features** (department, team, location), treating raw manager/entitlement IDs as *attributes to be explained* (i.e. the things the local detector flags), not as grouping keys for the pattern search. This neatly matches our domain: we want "anomalous entitlements concentrated in Department D / Team T", not "anomalous entitlements concentrated under manager ID #4821".

---

## 6. Catalogue of stated limitations and future-work items (paper text + post-2008 status, with uncertainty flags)

### From §5 (Conclusion and Future Work)

1. **"We plan to evaluate our methods on real, known disease outbreaks in the future."** (Their ED experiments use the BARD anthrax simulator, not real outbreaks.)
   - Post-2008 status: **uncertain.** Neill continued prolifically in spatial/syndromic surveillance (spatial scan, FastScan/Likelihood-ratio scan methods); whether APD specifically was evaluated on real outbreak data I cannot confirm without fabricating. The adjacent WSARE line (Wong, Moore, Cooper, Wagner) was extended to BN-based baselines (WSARE-3) and used in real biosurveillance, but that is a sibling method, not APD itself.

### From throughout the paper

2. **Clean-training-set assumption with only "small percentage" contamination tolerance** (§1: "we typically have unlabeled training data, in which we assume that no anomalies are present, but our methods can tolerate the presence of a small percentage of anomalies in the training set").
   - Post-2008 status: **directly addressed by a now-mature literature on contaminated / unsupervised AD.** Confirmed (web search, not fabricated): Latent Outlier Exposure (Qiu et al., ICML 2022); USDR / "Generic Framework for Fully-Unsupervised AD with Contaminated Data" (Ulmer et al., 2023); "Estimating the Contamination Factor's Distribution" (Perini et al., ICML 2023). These explicitly handle the "no clean training set, single contaminated dataset" regime. **Uncertain:** none of these are categorical-first in the APD sense; most are numeric/residual-based, though Chawda et al. 2022 ("Unsupervised AD for Auditing Data", arXiv:2210.14056) addresses categorical encodings for unsupervised AD on high-cardinality categorical auditing data.

3. **Evaluation relies on synthetic anomaly injection** (PIERS §3.1 uses `CreatePattern` to alter attribute values; ED uses the BARD simulator; KDD Cup 99 has labeled attacks but the paper still subsamples to 1%).
   - Post-2008 status: synthetic injection remains a common evaluation crutch; the field has not fully solved this. **Uncertain** about APD specifically. Our problem forbids synthetic injection entirely, so this limitation is irrelevant to us *as a constraint* but is a caution about how much to trust the paper's reported precision/recall numbers.

4. **Recall ceiling from significant patterns covering "only a small subset of the true anomalies"** (§2.3: "The significant patterns may cover only a small subset of the true anomalies present, giving a low recall rate.").
   - The paper's workaround is to append the rest of the records (ranked by local detector score) to extend the precision-recall curve. This is an acknowledged weakness, not resolved.
   - Post-2008 status: **uncertain** whether later work improved APD recall specifically. The general lesson (pattern search boosts precision at the cost of recall) is well known across the anomaly-detection literature.

5. **Conditional method does not score every record** (§4, re ED dataset: "The conditional method does not assign a score to every record, but only scores the records that it flags as anomalies. Hence, it does not extend beyond recall rate 0.5 as the remaining anomalies are not detected by the method.").
   - This is a real coverage gap: records the conditional method does not flag get no score.
   - Post-2008 status: **uncertain.** For us it means we must fall back to the BN likelihood (or another full-coverage scorer) when we need a score for every user (e.g. for ranking-based recommendation).

6. **WSARE-AUG gives degenerate results** (§4: the only rule it finds is the global "more anomalies in test than train," providing no improvement over the baseline).
   - The paper presents this as a negative finding justifying APD's design. Not a limitation of APD per se, but a caution that naive augmentation does not work.

7. **High-arity attributes** ("some of the attributes such as the shipper name and commodity have very high arity in the order of a few thousand").
   - The paper addresses this only via `min_size` collapsing (§2.4). It does not propose a principled handling of high-arity categorical structure (e.g. embedding, hierarchy-aware smoothing).
   - Post-2008 status: **substantially advanced.** Entity embeddings (Mikolov-style and successor work), target encoding, and graph-based entity representations are standard post-2013. For *categorical anomaly* specifically, the MDL-clustering line (Gombau et al. 2020, arXiv:2006.07916 — confirmed via search) and CompreX-style compressed-codelength scoring address heterogeneous/high-arity categorical AD. **Uncertain** on the exact degree of adoption in identity/entitlement tooling.

8. **Rule redundancy** ("due to the strong dependence between different variables, multiple rules can correspond to very similar subsets of the data").
   - The paper measures this with the Jaccard index (§4) but does not *resolve* it (no rule deduplication or merging is proposed).
   - Post-2008 status: subgroup-discovery literature (e.g. closed- / non-redundant subgroup mining) addresses this; **uncertain** whether APD itself was extended with closed-itemset pruning. This is an obvious improvement we should adopt.

9. **`k` capped at 2–3** for tractability.
   - The paper notes `k = 2` generally and `k = 1` for the 41-attribute KDD set. No method is given for scaling `k`.
   - Post-2008 status: subgroup mining with larger `k` via pruning (e.g. FP-growth-style, optimistic estimate pruning) is well developed; **uncertain** whether integrated into APD successors.

10. **AD-tree memory tradeoff is not deeply analyzed** (only `leaflist size` is mentioned as a knob).
    - Post-2008 status: largely moot — modern columnar engines and approximate counters serve the same need. **Uncertain** on direct APD successors.

11. **Single anomalous-process assumption** (§1: "anomalies are generated by some underlying process which affects only a particular subset of the data").
    - The method assumes a coherent subgroup generated by one process. If entitlement anomalies are *scattered* (many isolated bad actors, no shared subgroup), the pattern-search step has nothing to find.
    - Post-2008 status: this is a *modeling* assumption, not something later literature "solves." It remains a live concern for us: entitlement abuse may or may not cluster by manager/team/department. We should treat cluster-detection as a *bonus* on top of per-record detection, not as the primary signal.

12. **Detection only — no recommendation / inverse direction.**
    - The paper is silent on recommending what a record *should* contain. This is not listed as a limitation by the authors (it was out of scope), but it is the largest gap relative to *our* bidirectional requirement.
    - Post-2008 status: **uncertain** whether any APD successor added a recommendation inverse. The natural inverse (argmax of the conditional / BN model) is obvious but not in this paper.

13. **FDR under rule dependence.** BH-FDR assumes independence (or mild dependence); the paper itself notes rules overlap heavily.
    - Post-2008 status: dependent-FDR procedures (BY, structured FDR) are well established post-2008; **uncertain** whether any were integrated into an APD successor.

---

## 7. Cross-cutting judgment against the single-snapshot, unsupervised, contaminated constraint

| Component | Relies on clean training set? | Transferable to single contaminated snapshot? | Verdict |
|---|---|---|---|
| (1) BN likelihood local detector | Yes (to learn structure + CPTs, and to set the `PositiveRate` threshold) | Partially — fit on snapshot with LOO scoring; lose threshold calibration; high-arity sparsity hurts | **PARTIAL** |
| (2) Conditional PMI detector `r = P(a,b)/(P(a)P(b))`, max over partitions | Yes (for probability estimates and the `α` support threshold) | PMI is unsupervised and snapshot-computable; support filtering and re-calibration needed; high-arity sparsity is the main obstacle; recommendation inverse is available but not in the paper | **PARTIAL** |
| (3) Rule search + one-sided Fisher vs. training + FDR | **Yes, fundamentally** — the test is a between-dataset comparison | Not as written. A *within-snapshot* reformulation (subgroup `R` vs. rest-of-snapshot) preserves the Fisher + FDR machinery and matches our concentration-of-abuse question | **PARTIAL** (with adaptation; the original form is NO) |
| (4a) AD-trees | No | Directly applicable; build one tree on the snapshot | **YES** |
| (4b) `min_size` rare-value dropping | No | Directly applicable; **load-bearing** for high-arity | **YES** |
| (4c) Zero-positive pruning | No | Directly applicable | **YES** |
| (5) `O(n^k a^k)` rule explosion | No | Holds as-is; forces us to restrict `k ≥ 2` to derived low-arity relational features and rely on `min_size` for raw high-arity | **YES** (as a constraint we must design around) |

---

## 8. Bottom line for our prototype

- **Use the PMI/conditional detector (component 2) as a per-record scorer, not the BN.** `r = P(a,b)/(P(a)P(b))` is unsupervised, single-snapshot-safe, and gives a direct path to the recommendation inverse (`b* = argmax_b P(b | a_t)`). Add a hard support filter (`count(a_t), count(b_t) ≥ m`) and shrinkage on `P(a,b)` to survive high-arity sparsity. The BN detector is weaker here because high-arity CPTs are too sparse.
- **Re-cast the pattern search (component 3) as a *within-snapshot* concentration test, not a test vs. clean training.** For each rule `R`, run a one-sided Fisher's exact test of "anomaly rate inside `R`" vs. "anomaly rate in the rest of the snapshot," with BH-FDR over the rule family. This is the single most valuable statistical idea in the paper once adapted; it directly answers "is Department/Team/Manager-subgroup `R` unusually entitled?" Make the contaminated-reference caveat explicit in our writeup.
- **Run the `k ≥ 2` pattern search only on derived low-arity relational features** (department from manager hierarchy, team from shared project, location, job family). Treat raw high-arity IDs (manager ID, entitlement ID) as the *attributes being explained* by the local detector, not as grouping keys. This keeps `O(n^k a^k)` tractable and the rules interpretable.
- **Adopt `min_size` rare-value collapsing aggressively** (component 4b) — it is both a speedup and a noise filter, and it is mandatory for our high-arity manager/entitlement columns. Keep AD-trees (4a) and zero-positive pruning (4c) as-is. `min_size ≈ 10–50`.
- **The paper does not address recommendation at all — we must build the inverse ourselves.** The cleanest seed: for a flagged record with low-`r` pair `(a_t, b_t)`, recommend `b* = argmax_b P(b | a_t)` (and rank by the gap `log P(b*|a_t) − log P(b_t|a_t)`). This falls out of the same conditional model and is the natural counterpart to detection. Validate against held-out relational structure (e.g. peers in the same team/department) rather than against injected labels.