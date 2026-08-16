# Entitlement Anomaly Prototype (T7) — PROTOTYPE, throwaway

> Throwaway code that answers a question. The logic modules are portable and
> worth lifting into real code; the TUI is the throwaway shell.

## The question

**Does the unified conditional-lift model (T5) on T4's derived features, with
T6's cut and Tier-0 validation, actually produce sensible flagged-orphan and
recommended-entitlement output end-to-end on data of this shape?**

Realizes the spec locked in the wayfinder tickets T4 / T5 / T6:
- **T4 features** — `dept` (manager-ancestor equivalence), `global_team`
  (project codes clustered by an identity signature to recover the real project
  across locations), `sub_team`; hard cohort key `(job_role, dept, global_team)`.
- **T5 core** — `ℓ(E,c)=log P(E|c)−log P(E)`; `remove=−ℓ` over held, `recommend=+ℓ`
  over unheld (the 2008 paper's unused inverse); cross-cohort (role-prior)
  shrinkage + one self-cleaning pass; cohort fallback chain; support floor
  `s_min`; rare-held tag; stratified two-sided Fisher as annotation; SoD
  constraint layer (mined negative-co-occurrence + external rules hook).
- **T6 cut** — asymmetric per-user top-K with a within-direction cohort-relative
  quantile floor (clean users → 0, heavy users → capped at K); Fisher
  demote-not-drop with rare-held rescue; separate SoD-suppressed roll-up;
  recommend-safety gate stack (cohort holder-count + prevalence floor, cross-level
  corroboration, manager-agreement badge).
- **T6 validation** — Tier-0 (bootstrap Jaccard@K, cohort-internal
  contamination-pull, leave-cohort-out Spearman ρ) + Tier-1 stratified spot-check
  sampler (no labels gathered).

The data is a **faithful synthetic categorical population** (realistic
correlations and natural variation — **no planted/labeled anomalies**, per the
spec). A real-data loader is included so your data drops in later.

## Run (one command)

```bash
pip install numpy scipy scikit-learn
python -m prototype                 # interactive TUI (default)
python -m prototype --report        # pipeline + sample-user report, then exit
python -m prototype --validate      # pipeline + Tier-0 validation, then exit
python -m prototype --data users.csv --delim |   # run on real data
```

TUI keys: `[r]` run/re-run · `[s]` report · `[v]` Tier-0 validate · `[u]` user ·
`[c]` cohort · `[e]` entitlement · `[t]` tweak tunable · `[1]` Tier-1 sample · `[q]` quit.

After `[t]` change a tunable, press `[r]` to re-run with the new value — the
interesting moments are "wait, that flag shouldn't have vanished / appeared",
which is the whole point.

## Real data schema (CSV)

`user_id, job_role, reporting_manager, project_code, location, entitlements`

`entitlements` = `"E1|E2|E3"` (or `;`/`,`-delimited, or a JSON array). The
manager tree is inferred from `reporting_manager`. Same Snapshot shape as the
synthetic generator, so the pipeline is data-source agnostic.

## Files

| file | role |
|---|---|
| `config.py` | every T5/T6 tunable as a named default |
| `population.py` | faithful synthetic categorical snapshot (no injected anomalies) |
| `loader.py` | real-data loader (CSV/JSON) |
| `features.py` | T4 derived features + cohort key (pure) |
| `model.py` | T5 conditional-lift core + guardrails (pure) |
| `cut.py` | T6 thresholding + recommend-safety gates (pure) |
| `validation.py` | T6 Tier-0 + Tier-1 sampler (pure) |
| `report.py` | sample-user report (pure) |
| `pipeline.py` | shared features→model→cut runner |
| `tui.py` | throwaway interactive shell |
| `__main__.py` | one-command entry point |