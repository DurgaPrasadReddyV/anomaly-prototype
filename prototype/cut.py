"""T6 — the cut: turn continuous lift scores into actionable ranked lists.

Cut = asymmetric per-user top-K review-budget (no contamination prior, no
FDR-as-cut, no calibration threshold). Tighter remove, looser recommend,
quantile computed WITHIN each direction. A per-user top-K is gated by a
within-direction cohort-relative quantile floor so clean users get zero flags
and anomaly-heavy users cap at K (defaults: remove K=5 @ top-5%, recommend
K=10 @ top-10%, tunable).

Fisher annotation demotes, never drops: significant -> first + badge;
not-yet-significant -> ranked after; underpowered -> demoted below the cut
UNLESS rare-held (rescued with "low-support — verify").

SoD-suppressed recommendations go to a SEPARATE roll-up (candidate + conflicting
held entitlement + provenance), not the inline actionable list.

Recommend-safety gate stack (over T5's base): cohort holder-count + prevalence
floor (hard) ∧ cross-level corroboration (>= 2 fallback levels positive, else
demote-tag) ∧ manager-agreement (soft badge).
"""

from collections import defaultdict
import numpy as np

from .config import Config
from .model import AnomalyModel, FlagTuple, FALLBACK_LEVELS


class Cutter:
    def __init__(self, cfg: Config, model: AnomalyModel):
        self.cfg = cfg
        self.model = model
        self.dept_members = None

    def _dept_memberships(self):
        if self.dept_members is None:
            dm = defaultdict(list)
            for i, d in enumerate(self.model.feats.dept):
                dm[d].append(i)
            self.dept_members = dm
        return self.dept_members

    # ---------- main entry ----------
    def apply(self):
        """Apply the cut. Returns (flags_by_user, sod_suppressed, stats).
        flags_by_user: list over users of dict {'remove':[FlagTuple], 'recommend':[FlagTuple]}.
        sod_suppressed: list of FlagTuple (recommend candidates vetoed by SoD) with provenance.
        stats: summary counts."""
        cfg = self.cfg
        model = self.model
        N = model.N

        # 1. gather raw tuples per user, and per (cohort, direction) score pools for the floor
        per_user = [None] * N
        pool = defaultdict(list)   # (cid, direction) -> list of scores
        sod_suppressed = []

        for i in range(N):
            tuples, c, held_set = model.raw_tuples(i)
            # separately capture SoD-suppressed recommend candidates (vetoed inside raw_tuples already;
            # recompute here to record them for the roll-up)
            for j in np.where(c.held_count > 0)[0]:
                e = model.ents[j]
                if e in held_set or model.count_E[j] < cfg.s_min:
                    continue
                if model.ell_at_level(i, e, c.level) <= 0:
                    continue
                conflict = model._sod_conflict_held(held_set, e)
                if conflict is not None:
                    is_ext = frozenset((model.ent_index[e], model.ent_index[conflict])) in model.sod_external
                    sod_suppressed.append(FlagTuple(
                        user_idx=i, ent=e, direction="recommend",
                        ell=float(c.ell[j]), theta=float(c.theta[j]),
                        p_global=float(model.P_E[j]), n_cohort=c.n,
                        n_cohort_holding=int(c.held_count[j]), cohort_level=c.level,
                        sod_status="suppressed",
                        notes=[f"conflicts with held {conflict}",
                               "provenance: external-confirmed" if is_ext else "provenance: mined-cue"],
                    ))
            per_user[i] = (tuples, c, held_set)
            for t in tuples:
                score = -t.ell if t.direction == "remove" else t.ell
                pool[(c.cid, t.direction)].append(score)

        # 2. cohort-relative quantile floor per (cohort, direction)
        floor = {}
        for key, scores in pool.items():
            if len(scores) < 5:
                floor[key] = -np.inf   # tiny cohort: no floor, let top-K alone decide
            else:
                q = cfg.remove_quantile_floor if key[1] == "remove" else cfg.recommend_quantile_floor
                floor[key] = float(np.quantile(scores, q))

        # 3. per-user: apply floor, recommend-safety gates, Fisher demotion, top-K
        flags_by_user = []
        for i in range(N):
            tuples, c, held_set = per_user[i]
            flags_by_user.append(self._cut_user(i, tuples, c, held_set, floor))

        stats = self._stats(flags_by_user, sod_suppressed)
        return flags_by_user, sod_suppressed, stats

    # ---------- per-user cut ----------
    def _cut_user(self, i, tuples, c, held_set, floor):
        cfg = self.cfg
        model = self.model
        remove, recommend = [], []

        for t in tuples:
            score = -t.ell if t.direction == "remove" else t.ell
            if score < floor.get((c.cid, t.direction), -np.inf):
                continue   # below cohort-relative quantile floor -> dropped (clean-user zeroing)

            # Fisher annotation (lazy)
            p, label = model.fisher(c, t.ent)
            t.fisher_p = p
            t.fisher_label = label

            if t.direction == "remove":
                remove.append(t)
            else:
                # recommend-safety gate stack (hard gates first)
                n_hold = t.n_cohort_holding
                prev = n_hold / t.n_cohort if t.n_cohort else 0
                if n_hold < cfg.k_cohort or prev < cfg.recommend_prevalence_floor:
                    continue   # hard gate: noisy minority can't make E recommendable
                # cross-level corroboration: ℓ>0 at >= corroboration_levels fallback levels
                pos_levels = sum(1 for lvl in FALLBACK_LEVELS if model.ell_at_level(i, t.ent, lvl) > 0)
                if pos_levels < cfg.corroboration_levels:
                    t.notes.append("local-only — weak corroboration")  # demote, not drop
                # manager-agreement (soft badge): dept cohort holds E above base rate
                dm = self._dept_memberships()
                dept = model.feats.dept[i]
                members = dm[dept]
                j = model.ent_index.get(t.ent)
                if j is not None and members:
                    dept_prev = sum(model.H[m, j] for m in members) / len(members)
                    if dept_prev > t.p_global:
                        t.manager_corroborated = True
                recommend.append(t)

        # Fisher demote-not-drop + top-K
        remove = self._fisher_order_and_topk(remove, cfg.remove_k, direction="remove")
        recommend = self._fisher_order_and_topk(recommend, cfg.recommend_k, direction="recommend")
        return {"remove": remove, "recommend": recommend}

    def _fisher_order_and_topk(self, flags, K, direction):
        cfg = self.cfg

        def bucket(t):
            # significant(0) -> not-yet(1) -> demoted-but-kept(2) -> dropped-below-cut(3)
            if t.fisher_label == "significant":
                return 0
            if t.fisher_label == "not-yet-significant":
                return 1
            if t.fisher_label == "underpowered":
                if getattr(t, "rare_held", False):
                    t.notes.append("low-support — verify")
                    return 2  # rare-held rescue (both directions)
                if direction == "remove":
                    # remove-side orphans are low-cohort-support by construction -> always
                    # underpowered; dropping them would starve recall (T7 finding 1).
                    # Demote in RANKING (after powered flags) with a verify caveat, but keep.
                    t.notes.append("low-support — verify")
                    return 2
                return 3  # recommend: demoted below the cut (spec; FP cost is real)
            return 1  # n/a treated as not-yet

        scored = []
        for t in flags:
            b = bucket(t)
            if b == 3:
                continue  # demoted below the cut
            score = -t.ell if direction == "remove" else t.ell
            scored.append((b, -score, t))
        scored.sort(key=lambda x: (x[0], x[1]))
        return [t for _, _, t in scored[:K]]

    # ---------- stats ----------
    def _stats(self, flags_by_user, sod_suppressed):
        n_users_flagged = sum(1 for f in flags_by_user if f["remove"] or f["recommend"])
        n_remove = sum(len(f["remove"]) for f in flags_by_user)
        n_recommend = sum(len(f["recommend"]) for f in flags_by_user)
        return {
            "n_users": len(flags_by_user),
            "n_users_flagged": n_users_flagged,
            "n_remove_flags": n_remove,
            "n_recommend_flags": n_recommend,
            "n_sod_suppressed": len(sod_suppressed),
            "clean_users": len(flags_by_user) - n_users_flagged,
        }