"""T5 — the unified conditional-lift core + guardrails (pure module).

One mathematical object powers both directions (T5 #1):

    ℓ(E, c) = log P(E|c) − log P(E) = log θ_c(E) + IDF(E)

  remove    : for E held by u,  remove_score = −ℓ(E, c_u)   (lift < 1 -> held-but-
             less-characteristic-of-cohort -> orphan candidate)
  recommend : for E unheld by u, recommend_score = +ℓ(E, c_u) (lift > 1 -> cohort-
             characteristic-and-lacking -> the 2008 paper's unused inverse)

"Normal" P(E|c)=θ_c(E) is estimated from the contaminated snapshot by
cross-cohort (role-level) empirical-Bayes shrinkage + ONE conservative
self-cleaning pass (estimate -> score -> down-weight, not drop, flagged
anomalies -> re-estimate once). No contamination-factor τ (label-free-untunable).

Guardrails live ON the score, never inside it:
  - stratified two-sided Fisher (by role, combined p) -> significant /
    not-yet-significant / underpowered label (annotation only).
  - SoD as a constraint layer: mined negative-co-occurrence (soft cue) + an
    external-rules hook (hard). Remove = parallel "SoD conflict" flag;
    Recommend = hard candidate-veto.

Data floors: cohort fallback (role,dept,global_team)->(role,dept)->(role)->(all)
at |c| < min_cohort_size, with the level used NAMED in output; entitlement
support floor s_min (below it no lift emitted; rare-held tag still surfaces).

Fisher is computed lazily for surfaced candidates (cut.py calls .fisher()) so
the expensive contingency work is bounded to flags that actually reach the cut.
"""

from dataclasses import dataclass, field
import math
import numpy as np

try:
    from scipy.stats import fisher_exact, combine_pvalues
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

from .config import Config
from .population import Snapshot
from .features import Features


# cohort fallback chain, finest -> coarsest
FALLBACK_LEVELS = ["role,dept,global_team", "role,dept", "role", "all"]


@dataclass
class Cohort:
    cid: int
    level: str
    members: list           # user indices
    role: object            # shared role if level includes role, else None
    n: int
    held_count: np.ndarray  # [nE] count of members holding each E
    theta: np.ndarray       # [nE] shrunk P(E|c)
    ell: np.ndarray         # [nE] log-lift vs global


@dataclass
class FlagTuple:
    user_idx: int
    ent: int
    direction: str          # 'remove' or 'recommend'
    ell: float
    theta: float
    p_global: float
    n_cohort: int
    n_cohort_holding: int
    cohort_level: str
    fisher_label: str = "n/a"
    fisher_p: float = float("nan")
    rare_held: bool = False
    sod_status: str = "none"   # none / conflict (held) / suppressed (recommend)
    manager_corroborated: bool = False
    notes: list = field(default_factory=list)


class AnomalyModel:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.fitted = False

    # ---------- fit ----------
    def fit(self, snap: Snapshot, feats: Features):
        self.snap = snap
        self.feats = feats
        cfg = self.cfg
        N, nE = snap.n_users, len(snap.all_entitlements)
        self.N, self.nE = N, nE
        ent_index = {e: i for i, e in enumerate(snap.all_entitlements)}
        self.ent_index = ent_index
        self.ents = snap.all_entitlements

        # held matrix [N, nE]
        H = np.zeros((N, nE), dtype=bool)
        for i, held in enumerate(snap.entitlements):
            for e in held:
                j = ent_index.get(e)
                if j is not None:
                    H[i, j] = True
        self.H = H

        # global support / prevalence
        self.count_E = H.sum(axis=0)
        with np.errstate(divide="ignore"):
            self.P_E = np.where(self.count_E > 0, self.count_E / N, 1e-12)
        self.idf = -np.log(self.P_E)
        self.rare_mask = self.P_E <= cfg.rare_held_prevalence   # globally rare

        # role prevalence P(E|role) — the shrinkage prior
        role_of = np.array([snap.all_roles.index(r) for r in snap.job_role])
        self.role_of = role_of
        nR = len(snap.all_roles)
        role_counts = np.bincount(role_of, minlength=nR)
        role_held = np.zeros((nR, nE))
        for r in range(nR):
            role_held[r] = H[role_of == r].sum(axis=0)
        with np.errstate(divide="ignore"):
            self.P_E_role = np.where(role_counts[:, None] > 0,
                                     role_held / np.maximum(role_counts[:, None], 1), 0.0)

        # cohort membership at each fallback level
        self._build_cohorts(feats)

        # resolve per-user cohort (finest level with size >= min_cohort_size)
        self.user_cid = np.empty(N, dtype=int)
        self.user_level = [None] * N
        for i in range(N):
            for lvl_idx, lvl in enumerate(FALLBACK_LEVELS):
                key = self._level_key(i, lvl)
                cid = self.cohort_id_by_level[lvl].get(key)
                if cid is not None and self.cohorts[cid].n >= cfg.min_cohort_size:
                    self.user_cid[i] = cid
                    self.user_level[i] = lvl
                    break
            else:
                # fall back to 'all'
                self.user_cid[i] = self.cohort_id_by_level["all"][("all",)]
                self.user_level[i] = "all"

        # θ and ℓ (pass 1)
        self._estimate_theta()
        self._compute_ell()

        # self-cleaning pass: down-weight flagged held anomalies, re-estimate once
        self._selfclean()

        # SoD constraint layer
        self._mine_sod()
        self.fitted = True
        return self

    # ---------- cohort construction ----------
    def _level_key(self, i, lvl):
        f = self.feats
        if lvl == "role,dept,global_team":
            return (self.snap.job_role[i], f.dept[i], f.global_team[i])
        if lvl == "role,dept":
            return (self.snap.job_role[i], f.dept[i])
        if lvl == "role":
            return (self.snap.job_role[i],)
        return ("all",)

    def _build_cohorts(self, feats):
        N, nE = self.N, self.nE
        self.cohorts = []
        self.cohort_id_by_level = {lvl: {} for lvl in FALLBACK_LEVELS}

        # collect members per key per level
        members_by_level = {lvl: {} for lvl in FALLBACK_LEVELS}
        for i in range(N):
            for lvl in FALLBACK_LEVELS:
                k = self._level_key(i, lvl)
                members_by_level[lvl].setdefault(k, []).append(i)

        for lvl in FALLBACK_LEVELS:
            for key, idxs in members_by_level[lvl].items():
                cid = len(self.cohorts)
                self.cohort_id_by_level[lvl][key] = cid
                role = key[0] if lvl != "all" else None
                self.cohorts.append(Cohort(
                    cid=cid, level=lvl, members=idxs, role=role, n=len(idxs),
                    held_count=np.zeros(nE), theta=np.zeros(nE), ell=np.zeros(nE),
                ))
        # index members for fast held_count
        for c in self.cohorts:
            c.held_count = self.H[c.members].sum(axis=0)

    # ---------- estimation ----------
    def _theta_for(self, c: Cohort):
        cfg = self.cfg
        emp = c.held_count / c.n
        if c.role is not None:
            prior = self.P_E_role[self.snap.all_roles.index(c.role)]
        else:
            prior = self.P_E
        theta = (c.n * emp + cfg.shrinkage_lambda * prior) / (c.n + cfg.shrinkage_lambda)
        # avoid exact zeros so log is finite; keep support floor as the gate, not log
        return np.clip(theta, 1e-9, 1.0)

    def _estimate_theta(self):
        for c in self.cohorts:
            c.theta = self._theta_for(c)

    def _compute_ell(self):
        for c in self.cohorts:
            c.ell = np.log(c.theta) + self.idf   # log θ_c(E) − log P(E)

    def _selfclean(self):
        cfg = self.cfg
        # flag held entries whose remove_score (-ell) is in the top selfclean_quantile within their cohort
        adjusted = {c.cid: c.held_count.astype(float).copy() for c in self.cohorts}
        for c in self.cohorts:
            if c.level == "all":
                continue   # ℓ≡0 at the global level -> self-cleaning has no signal there
            held_mask = self.H[c.members]              # [n_c, nE]
            scores = np.broadcast_to(-c.ell, (len(c.members), self.nE))  # remove score per (member,E)
            held_scores = scores[held_mask]
            if held_scores.size < 5:
                continue
            thr = np.quantile(held_scores, cfg.selfclean_quantile)
            # flag only genuine positive orphan signal (strict >), never the degenerate
            # all-scores-equal case (which would otherwise flag every held entry)
            flagged = held_mask & (scores > thr) & (scores > 0)
            if flagged.any():
                # down-weight each flagged (member,E) by (1 - downweight)
                reduction = flagged.sum(axis=0).astype(float) * (1 - cfg.selfclean_downweight)
                adjusted[c.cid] = c.held_count.astype(float) - reduction
                np.clip(adjusted[c.cid], 0, None, out=adjusted[c.cid])
        # re-estimate θ once using adjusted counts
        for c in self.cohorts:
            adj = adjusted[c.cid]
            emp = adj / c.n
            if c.role is not None:
                prior = self.P_E_role[self.snap.all_roles.index(c.role)]
            else:
                prior = self.P_E
            c.theta = np.clip((c.n * emp + cfg.shrinkage_lambda * prior) / (c.n + cfg.shrinkage_lambda), 1e-9, 1.0)
            c.ell = np.log(c.theta) + self.idf

    # ---------- SoD mining ----------
    def _mine_sod(self):
        """Mine separation-of-duty as WITHIN-ROLE negative co-occurrence.

        A pair (E,E') is a mined forbidden pair only if, *within roles where
        both entitlements actually appear*, holders rarely hold both — i.e. the
        mutual exclusion is within a duty, not an artifact of role segregation
        (different roles holding different entitlements). Conditioning within
        role removes the T7 finding-2 over-mining: cross-role pairs no longer
        qualify because there aren't >=2 roles where both have holders.
        """
        cfg = self.cfg
        H = self.H
        nE = self.nE
        nR = len(self.snap.all_roles)
        role_of = self.role_of
        role_counts = np.bincount(role_of, minlength=nR)
        H_by_role = [H[role_of == r] for r in range(nR)]
        sup = self.count_E
        eligible = np.where(sup >= cfg.sod_min_support)[0]
        min_role_holders = 10  # both E,E' must have this many holders in a role to count it
        min_elig_roles = 3     # mutual exclusion must hold across several roles

        pairs = set()
        for ia in range(len(eligible)):
            a = eligible[ia]
            for ib in range(ia + 1, len(eligible)):
                b = eligible[ib]
                # eligible roles: both entitlements have enough holders within the role
                elig_roles = [r for r in range(nR)
                              if H_by_role[r][:, a].sum() >= min_role_holders
                              and H_by_role[r][:, b].sum() >= min_role_holders]
                if len(elig_roles) < min_elig_roles:
                    continue  # can't be a within-role constraint -> role-segregation artifact
                both_sum = a_only = b_only = neither = 0
                exp_sum = 0.0
                for r in elig_roles:
                    Ha, Hb = H_by_role[r][:, a], H_by_role[r][:, b]
                    nr = role_counts[r]
                    both = int((Ha & Hb).sum())
                    both_sum += both
                    a_only += int((Ha & ~Hb).sum())
                    b_only += int((~Ha & Hb).sum())
                    neither += int((~Ha & ~Hb).sum())
                    exp_sum += self.P_E_role[r, a] * self.P_E_role[r, b] * nr
                if exp_sum <= 0:
                    continue
                ratio = both_sum / exp_sum
                # SoD = mutual exclusion: many hold each, (almost) nobody holds both,
                # across multiple roles. Strict, high-precision (mined is a cue only).
                mined = (both_sum == 0) or (both_sum <= 1 and ratio < 0.05)
                if mined:
                    pairs.add(frozenset((a, b)))
        # external (hard) rules
        ext = set()
        for pair in cfg.sod_external_rules:
            ia = self.ent_index.get(pair[0]); ib = self.ent_index.get(pair[1])
            if ia is not None and ib is not None:
                ext.add(frozenset((ia, ib)))
        self.sod_mined = pairs
        self.sod_external = ext
        self.sod_all = pairs | ext

    def _sod_conflict_held(self, held_set, E):
        """Does held entitlement E form a forbidden pair with another held E'?"""
        j = self.ent_index.get(E)
        if j is None:
            return None
        for other in held_set:
            if other == E:
                continue
            o = self.ent_index.get(other)
            if o is not None and frozenset((j, o)) in self.sod_all:
                return other
        return None

    def _sod_veto_recommend(self, held_set, E):
        """Hard veto: would recommending E create a forbidden pair with a held E'?"""
        return self._sod_conflict_held(held_set, E) is not None

    # ---------- per-user raw scored tuples (T5's honest verbose output) ----------
    def cohort_of(self, i):
        return self.cohorts[self.user_cid[i]]

    def cohort_at_level(self, i, level):
        key = self._level_key(i, level)
        cid = self.cohort_id_by_level[level].get(key)
        return self.cohorts[cid] if cid is not None else None

    def ell_at_level(self, i, E, level):
        """ℓ(E, c) evaluated at a specific fallback level (for cross-level corroboration)."""
        c = self.cohort_at_level(i, level)
        j = self.ent_index.get(E)
        if c is None or j is None:
            return 0.0
        return float(c.ell[j])

    def raw_tuples(self, i):
        """Yield FlagTuple candidates (before the T6 cut): remove over held E,
        recommend over unheld-but-cohort-held E, after support floor + lift-sign gate."""
        cfg = self.cfg
        c = self.cohort_of(i)
        held = self.snap.entitlements[i]
        held_set = set(held)
        tuples = []
        # remove: held E with support >= s_min
        for e in held:
            j = self.ent_index.get(e)
            if j is None or self.count_E[j] < cfg.s_min:
                continue
            ell = float(c.ell[j])
            remove = -ell
            if not (remove > 0):      # lift-sign gate: −ℓ > 0  <=> ℓ < 0
                continue
            tuples.append(FlagTuple(
                user_idx=i, ent=e, direction="remove", ell=ell,
                theta=float(c.theta[j]), p_global=float(self.P_E[j]),
                n_cohort=c.n, n_cohort_holding=int(c.held_count[j]),
                cohort_level=c.level, rare_held=bool(self.rare_mask[j]),
            ))
        # recommend: unheld E that the cohort holds, support >= s_min
        for j in np.where(c.held_count > 0)[0]:
            e = self.ents[j]
            if e in held_set or self.count_E[j] < cfg.s_min:
                continue
            if self._sod_veto_recommend(held_set, e):
                continue   # hard veto at the score layer (T5)
            ell = float(c.ell[j])
            if not (ell > 0):         # lift-sign gate: +ℓ > 0
                continue
            tuples.append(FlagTuple(
                user_idx=i, ent=e, direction="recommend", ell=ell,
                theta=float(c.theta[j]), p_global=float(self.P_E[j]),
                n_cohort=c.n, n_cohort_holding=int(c.held_count[j]),
                cohort_level=c.level,
            ))
        return tuples, c, held_set

    # ---------- Fisher guardrail (lazy, for surfaced candidates) ----------
    def fisher(self, c: Cohort, E):
        """Stratified two-sided Fisher on (E held/not) x (in/out of cohort),
        stratified by role. Combines per-role p's via Fisher's method.
        Returns (p, label)."""
        cfg = self.cfg
        j = self.ent_index.get(E)
        if j is None or not _HAVE_SCIPY:
            return float("nan"), "n/a"
        role_of = self.role_of
        H = self.H
        # cohort membership mask
        in_mask = np.zeros(self.N, dtype=bool)
        in_mask[c.members] = True
        held_e = H[:, j]
        # strata = roles present in (cohort ∪ rest). Use roles present in cohort mainly.
        roles_present = sorted(set(role_of[c.members]))
        ps = []
        for r in roles_present:
            stratum = role_of == r
            if stratum.sum() < cfg.underpowered_min_stratum_n:
                continue
            in_s = stratum & in_mask
            out_s = stratum & ~in_mask
            a = int((in_s & held_e).sum())
            b = int((in_s & ~held_e).sum())
            cc = int((out_s & held_e).sum())
            d = int((out_s & ~held_e).sum())
            # expected cell min
            total = a + b + cc + d
            if total == 0:
                continue
            exp_min = min((a + cc) * (a + b), (b + d) * (a + b),
                          (a + cc) * (b + d), (b + d) * (cc + d)) / total
            if exp_min < cfg.underpowered_min_cell:
                continue
            _, p = fisher_exact(np.array([[a, b], [cc, d]]), alternative="two-sided")
            if not math.isnan(p):
                ps.append(p)
        if not ps:
            return float("nan"), "underpowered"
        # Fisher's method combine
        if len(ps) == 1:
            combined = ps[0]
        else:
            stat = -2.0 * sum(math.log(p) for p in ps if p > 0)
            # chi-square with 2k df
            from scipy.stats import chi2
            combined = float(chi2.sf(stat, df=2 * len(ps)))
        if combined < cfg.fisher_alpha:
            return combined, "significant"
        return combined, "not-yet-significant"