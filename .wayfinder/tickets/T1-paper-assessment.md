# T1 — Assess the 2008 paper for this problem [research]

## Question

Read `C:/Users/dpven/source/anomaly/paper.txt` (Das, Schneider, Neill — *Anomaly Pattern Detection in Categorical Datasets*, KDD 2008). Produce a precise, math-forward assessment of **what transfers and what doesn't** to our problem:

- pure categorical, single current snapshot, unsupervised, no synthetic data, no clean training set, medium scale (10k–100k users), bidirectional (detect orphaned entitlements + recommend missing ones), relational features derived from the data only.

For each component — (1) Bayesian-network likelihood local detector, (2) conditional anomaly detector `r(a,b)=P(a,b)/(P(a)P(b))` and its max-over-partitions score, (3) the pattern search over rules `R:A=a_j` + Fisher exact test vs. training + FDR, (4) AD-tree / `min_size` / pruning speedups — state: the exact math, the data assumption it relies on, whether that assumption holds in a single contaminated snapshot, and a transfer verdict (yes / partial / no) with reasons.

Then catalogue the paper's **stated limitations and future-work items**, and for each note (from your own knowledge, flagging uncertainty) whether the post-2008 literature has since resolved it. Do not inject synthetic data or assume labels — judge everything against the single-snapshot unsupervised constraint.

Deliverable: write findings to `C:/Users/dpven/source/anomaly/.wayfinder/research/paper-assessment.md` (create the dir). Include the key formulas in plain text. End with a 5-bullet "bottom line for our prototype." Then return a concise summary as your final message.

## Resolution

RESOLVED (research subagent). Full findings: `C:/Users/dpven/source/anomaly/.wayfinder/research/paper-assessment.md`.

Key takeaways for downstream tickets:
- Transferable math: **conditional PMI** `r=P(a,b)/(P(a)P(b))` (snapshot-computable, unsupervised) + **within-snapshot rule reformation** (Fisher/FDR kept, clean training dropped) + AD-tree/`min_size`/pruning speedups.
- The paper's recommendation inverse is **unused** — we must add `b* = argmax_b P(b | a_t)` for the "recommend" direction.
- High-arity (manager/entitlement IDs) forces: support floors, probability shrinkage, and pushing `k≥2` pattern search onto **derived low-arity** features (department, team, location) rather than raw IDs.
- Post-2008 contamination-robust methods to weigh in T2/T5: Latent Outlier Exposure, USDR, contamination-factor estimation, MDL-clustering categorical AD; baseline Isolation Forest (2008).
- Thirteen paper limitations catalogued; the clean-training limitation is the one our single-snapshot setting inherits and must solve.