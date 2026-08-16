"""Short human-readable report: flagged orphaned + recommended entitlements for
a sample of users. Each flag = one-sentence reading + structured auditable
fields (T5 #8 output contract), ranked by pure lift."""

from .pipeline import PipelineResult
from .population import Snapshot
from .config import Config


def _read(t):
    if t.direction == "remove":
        bits = [f"holds {t.ent}"]
        bits.append(f"held by {t.n_cohort_holding}/{t.n_cohort} of "
                    f"{t.cohort_level} peers")
        tags = []
        if t.rare_held:
            tags.append("rare-held")
        if t.fisher_label == "significant":
            tags.append("Fisher-significant")
        if t.fisher_label == "underpowered" and t.rare_held:
            tags.append("low-support — verify")
        if t.sod_status == "conflict":
            tags.append("SoD conflict")
        tag = f" [{', '.join(tags)}]" if tags else ""
        return (f"REMOVE {t.ent}: held by only {t.n_cohort_holding}/{t.n_cohort} "
                f"of {t.cohort_level} peers (θ_c={t.theta:.3f}, P={t.p_global:.3f}, "
                f"ℓ={t.ell:+.2f}){tag}")
    else:
        tags = []
        if t.fisher_label == "significant":
            tags.append("Fisher-significant")
        if t.manager_corroborated:
            tags.append("manager-corroborated")
        if any("local-only" in n for n in t.notes):
            tags.append("local-only")
        tag = f" [{', '.join(tags)}]" if tags else ""
        return (f"RECOMMEND {t.ent}: held by {t.n_cohort_holding}/{t.n_cohort} "
                f"of {t.cohort_level} peers but not by this user "
                f"(θ_c={t.theta:.3f}, P={t.p_global:.3f}, ℓ={t.ell:+.2f}){tag}")


def _structured(t):
    return (f"    (user, ent, dir, ℓ, θ_c, P, n_cohort, n_hold, level, "
            f"fisher, p, rare, SoD, mgr) = "
            f"({t.ent}, {t.direction}, {t.ell:+.3f}, {t.theta:.3f}, {t.p_global:.3f}, "
            f"{t.n_cohort}, {t.n_cohort_holding}, {t.cohort_level}, "
            f"{t.fisher_label}, {t.fisher_p:.3g}, {t.rare_held}, {t.sod_status}, "
            f"{t.manager_corroborated})")


def report(snap: Snapshot, result: PipelineResult, cfg: Config, n_sample=5):
    lines = []
    lines.append("=" * 78)
    lines.append("ENTITLEMENT ANOMALY PROTOTYPE — REPORT")
    lines.append("=" * 78)
    s = result.stats
    lines.append(f"Users: {s['n_users']}  | flagged: {s['n_users_flagged']}  "
                 f"| clean: {s['clean_users']}  | remove flags: {s['n_remove_flags']}  "
                 f"| recommend flags: {s['n_recommend_flags']}  "
                 f"| SoD-suppressed: {s['n_sod_suppressed']}")
    lines.append(f"Cohorts (L0): {len({tuple(k) for k in result.feats.cohort_key})}  "
                 f"| global teams recovered: {len(set(result.feats.global_team))}  "
                 f"| depts: {len(set(result.feats.dept))}  "
                 f"| mined SoD pairs: {len(result.model.sod_mined)}")
    lines.append("")

    # rank users by flag count; show top flagged + one clean
    counts = [(i, len(f["remove"]) + len(f["recommend"]))
              for i, f in enumerate(result.flags_by_user)]
    counts.sort(key=lambda x: -x[1])
    sample = [i for i, _ in counts[:n_sample]]
    clean = next((i for i, c in reversed(counts) if c == 0), None)
    if clean is not None:
        sample.append(clean)

    for i in sample:
        uid = snap.user_id[i]
        f = result.flags_by_user[i]
        lines.append(f"\n— user {uid}  role={snap.job_role[i]}  dept={result.feats.dept[i]}  "
                     f"team={result.feats.global_team[i]}  ({len(f['remove'])} remove, "
                     f"{len(f['recommend'])} recommend) —")
        for t in f["remove"][: cfg.remove_k]:
            lines.append("  " + _read(t))
            lines.append(_structured(t))
        for t in f["recommend"][: cfg.recommend_k]:
            lines.append("  " + _read(t))
            lines.append(_structured(t))
        if not f["remove"] and not f["recommend"]:
            lines.append("  (clean — no flags above cohort floor)")

    # SoD-suppressed roll-up (a few)
    if result.sod_suppressed:
        lines.append("\n— SoD-suppressed recommendations (separate roll-up) —")
        for t in result.sod_suppressed[:8]:
            prov = [n for n in t.notes if "provenance" in n]
            conflict = [n for n in t.notes if "conflicts" in n]
            lines.append(f"  user {snap.user_id[t.user_idx]}: would-recommend {t.ent}  "
                         f"{conflict[0] if conflict else ''}  "
                         f"{prov[0] if prov else ''}")

    return "\n".join(lines)