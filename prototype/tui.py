"""Thin interactive TUI shell over the pure pipeline (PROTOTYPE — throwaway).

The logic lives in the pure modules; this only drives it and surfaces state.
On every action it clears the screen and re-renders one stable frame: current
state, the last action's panel, and the keyboard shortcuts.

Windows keystrokes via msvcrt; falls back to line input elsewhere.
"""

from .config import Config
from .population import Snapshot
from .pipeline import run
from .report import report as build_report
from .validation import tier0, tier1_sample

try:
    import msvcrt
    _WIN = True
except Exception:
    _WIN = False

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

B = "\x1b[1m"; D = "\x1b[2m"; R = "\x1b[0m"
CLEAR = "\x1b[2J\x1b[H"

TWEAKABLES = [
    ("remove_k", "remove K", [3, 5, 8, 10]),
    ("recommend_k", "recommend K", [5, 10, 15, 20]),
    ("remove_quantile_floor", "remove floor", [0.90, 0.95, 0.98]),
    ("recommend_quantile_floor", "recommend floor", [0.80, 0.90, 0.95]),
    ("s_min", "support floor", [5, 10, 15, 20]),
    ("k_cohort", "k_cohort", [3, 5, 8]),
    ("recommend_prevalence_floor", "prevalence", [0.10, 0.20, 0.30]),
]


class TUI:
    def __init__(self, snap: Snapshot, cfg: Config):
        self.snap = snap
        self.cfg = cfg
        self.result = None
        self.val = None
        self.tier1 = None
        self.panel = "home"
        self.selected = None
        self.message = ""

    # ---------- run ----------
    def run_pipeline(self):
        self.message = "running pipeline…"
        self._render()
        self.result = run(self.snap, self.cfg)
        self.val = None
        self.panel = "home"
        self.message = f"pipeline done — {self.result.stats['n_users_flagged']} users flagged"

    def run_validation(self):
        if self.result is None:
            self.message = "run pipeline first ([r])"
            return
        self.message = "running Tier-0 validation (bootstrap + leave-cohort-out)…"
        self._render()
        self.val = tier0(self.snap, self.cfg, self.result)
        self.tier1 = tier1_sample(self.result.flags_by_user, self.snap, self.result.model)
        self.panel = "validation"
        self.message = f"Tier-0 {'PASSED' if self.val['passed'] else 'NOT PASSED'}"

    # ---------- frame ----------
    def _header(self):
        s = self.snap
        n_cohorts = len({tuple(k) for k in []}) if self.result is None else \
            len({tuple(k) for k in self.result.feats.cohort_key})
        gt = len(set([])) if self.result is None else len(set(self.result.feats.global_team))
        dept = len(set([])) if self.result is None else len(set(self.result.feats.dept))
        lines = [
            "=" * 78,
            f" {B}ENTITLEMENT ANOMALY PROTOTYPE — T7{R}  {D}[PROTOTYPE — throwaway]{R}",
            "=" * 78,
            f" Dataset: {s.n_users} users | {len(s.all_entitlements)} entitlements | "
            f"{n_cohorts} cohorts (L0) | {gt} global teams | {dept} depts",
        ]
        if self.result is not None:
            st = self.result.stats
            lines.append(f" Last run: {st['n_users_flagged']} flagged | "
                         f"{st['n_remove_flags']} remove | {st['n_recommend_flags']} "
                         f"recommend | {st['n_sod_suppressed']} SoD-suppressed | "
                         f"{st['clean_users']} clean")
        else:
            lines.append(f" {D}Last run: none yet — press [r] to run{R}")
        c = self.cfg
        lines.append(f" Tunables: remove K={c.remove_k} @{int(c.remove_quantile_floor*100)}%  "
                     f"recommend K={c.recommend_k} @{int(c.recommend_quantile_floor*100)}%  "
                     f"s_min={c.s_min}  k_cohort={c.k_cohort}  "
                     f"prev={int(c.recommend_prevalence_floor*100)}%  λ={c.shrinkage_lambda}")
        return lines

    def _shortcuts(self):
        return [
            "",
            f" {B}[r]{R} run/re-run   {B}[s]{R} report   {B}[v]{R} Tier-0 validate   "
            f"{B}[u]{R} user   {B}[c]{R} cohort   {B}[e]{R} entitlement",
            f" {B}[t]{R} tweak tunable   {B}[1]{R} Tier-1 sample   {B}[q]{R} quit",
        ]

    def _render(self):
        out = self._header()
        out.append("")
        if self.message:
            out.append(f" {D}* {self.message}{R}")
            out.append("")
        out.extend(self._panel())
        out.extend(self._shortcuts())
        print(CLEAR + "\n".join(out))

    def _panel(self):
        if self.panel == "home":
            return [f" {D}home — press a key{R}"]
        if self.panel == "user" and self.selected is not None:
            return self._user_panel(self.selected)
        if self.panel == "validation" and self.val is not None:
            return self._validation_panel()
        if self.panel == "tier1" and self.tier1 is not None:
            return self._tier1_panel()
        if self.panel == "report":
            return build_report(self.snap, self.result, self.cfg).splitlines()
        return [f" {D}—{R}"]

    def _user_panel(self, i):
        if self.result is None:
            return [" run pipeline first ([r])"]
        f = self.result.flags_by_user[i]
        uid = self.snap.user_id[i]
        lines = [f" {B}user {uid}{R}  role={self.snap.job_role[i]}  "
                 f"dept={self.result.feats.dept[i]}  team={self.result.feats.global_team[i]}"]
        lines.append(f" held: {','.join(map(str, self.snap.entitlements[i]))}")
        lines.append(f" {B}REMOVE{R} ({len(f['remove'])}):")
        for t in f["remove"]:
            lines.append(f"   {t.ent}  ℓ={t.ell:+.2f}  θ_c={t.theta:.3f}  "
                         f"{t.n_cohort_holding}/{t.n_cohort} peers  {t.cohort_level}  "
                         f"{t.fisher_label}  {'rare ' if t.rare_held else ''}"
                         f"{'SoD-conflict' if t.sod_status=='conflict' else ''}")
        lines.append(f" {B}RECOMMEND{R} ({len(f['recommend'])}):")
        for t in f["recommend"]:
            mgr = "mgr✓ " if t.manager_corroborated else ""
            lo = "local-only " if any("local-only" in n for n in t.notes) else ""
            lines.append(f"   {t.ent}  ℓ={t.ell:+.2f}  θ_c={t.theta:.3f}  "
                         f"{t.n_cohort_holding}/{t.n_cohort} peers  {t.cohort_level}  "
                         f"{t.fisher_label}  {mgr}{lo}")
        return lines

    def _validation_panel(self):
        v = self.val
        b = v["bootstrap"]; p = v["contamination_pull"]; l = v["leave_cohort_out"]
        return [
            f" {B}Tier-0 validation{R}  →  {'PASSED' if v['passed'] else 'NOT PASSED'}",
            f" bootstrap (B={b['reps']}): remove Jaccard@K median={b['remove_median']:.2f} "
            f"(IQR {b['remove_iqr']:.2f}) | recommend median={b['recommend_median']:.2f} "
            f"(IQR {b['recommend_iqr']:.2f})",
            f" contamination-pull: std before={p['before_std']:.3f} after={p['after_std']:.3f} "
            f"ratio={p['pull_ratio']:.3f} (removed {p['removed_users']} users)",
            f" leave-cohort-out: ρ mean={l['mean_rho']:.2f} median={l['median_rho']:.2f} "
            f"({l['n_cohorts_tested']} cohorts)",
            f" gates: Jaccard≥{self.cfg.jaccard_gate}  ρ≥{self.cfg.spearman_gate}",
        ]

    def _tier1_panel(self):
        t = self.tier1
        lines = [f" {B}Tier-1 spot-check sample{R}  ({t['n_strata']} strata, "
                 f"{t['sample_size']} sampled — no labels gathered)",
                 f" {D}stratum = (cohort_level × Fisher_label × rare_held × lift_band){R}"]
        for row in t["sample"][:12]:
            lines.append(f"   {row['user_id']}  ent={row['entitlement']}  lift={row['lift']:+.2f}  "
                         f"{row['cohort_level']}  {row['fisher_label']}  "
                         f"rare={row['rare_held']}  {row['n_holding']}/{row['n_cohort']}")
        return lines

    # ---------- input helpers ----------
    def _key(self):
        if _WIN:
            ch = msvcrt.getch()
            try:
                return ch.decode("latin-1").lower()
            except Exception:
                return ""
        return input("> ").strip().lower()[:1]

    def _prompt(self, msg):
        print(f"\n {msg}", end=" ", flush=True)
        return input().strip()

    # ---------- dispatch ----------
    def _select_user(self):
        raw = self._prompt("user id (e.g. U00123) or index:")
        if not raw:
            return
        if raw in self.snap.user_id:
            self.selected = self.snap.user_id.index(raw)
        elif raw.isdigit():
            idx = int(raw)
            if 0 <= idx < self.snap.n_users:
                self.selected = idx
        if self.selected is not None:
            self.panel = "user"
            self.message = f"selected {self.snap.user_id[self.selected]}"

    def _cohort_summary(self):
        if self.result is None:
            self.message = "run pipeline first ([r])"; return
        from collections import Counter
        cnt = Counter(self.result.feats.cohort_key)
        sizes = sorted(cnt.values(), reverse=True)
        self.panel = "home"
        self.message = (f"cohorts: {len(cnt)} L0 | largest {sizes[:3]} | "
                        f"median size {sizes[len(sizes)//2]} | "
                        f"<min_size {sum(1 for s in sizes if s < self.cfg.min_cohort_size)}")

    def _entitlement_lookup(self):
        if self.result is None:
            self.message = "run pipeline first ([r])"; return
        raw = self._prompt("entitlement id:")
        model = self.result.model
        j = model.ent_index.get(raw if raw.lstrip('-').isdigit() else raw)
        if j is None and raw.lstrip('-').isdigit():
            j = model.ent_index.get(int(raw))
        if j is None:
            self.message = f"unknown entitlement {raw}"; return
        e = model.ents[j]
        holders = int(model.count_E[j])
        lines = [f" {B}entitlement {e}{R}  holders={holders}/{model.N}  "
                 f"P={model.P_E[j]:.4f}  IDF={model.idf[j]:.2f}  "
                 f"{'rare' if model.rare_mask[j] else 'common'}",
                 f" ℓ by a few cohorts:"]
        shown = 0
        for c in model.cohorts:
            if c.held_count[j] > 0 and shown < 6:
                lines.append(f"   level={c.level}  n={c.n}  holding={int(c.held_count[j])}  "
                             f"θ_c={c.theta[j]:.3f}  ℓ={c.ell[j]:+.2f}")
                shown += 1
        self.panel = "home"
        self.message = "\n".join(lines)

    def _tweak(self):
        names = " | ".join(f"{i}:{lbl}" for i, (_, lbl, _) in enumerate(TWEAKABLES))
        raw = self._prompt(f"tweak ({names}) — type index:")
        try:
            idx = int(raw)
            attr, lbl, presets = TWEAKABLES[idx]
        except (ValueError, IndexError):
            self.message = "cancelled"; return
        cur = getattr(self.cfg, attr)
        try:
            ni = presets.index(cur)
        except ValueError:
            ni = -1
        nxt = presets[(ni + 1) % len(presets)]
        setattr(self.cfg, attr, nxt)
        self.message = f"{lbl} = {cur} → {nxt}  (press [r] to re-run)"

    def loop(self):
        self._render()
        while True:
            k = self._key()
            if k == "q":
                print(R)
                break
            elif k == "r":
                self.run_pipeline()
            elif k == "s":
                if self.result is None:
                    self.message = "run pipeline first ([r])"
                else:
                    self.panel = "report"; self.message = ""
            elif k == "v":
                self.run_validation()
            elif k == "u":
                self._select_user()
            elif k == "c":
                self._cohort_summary()
            elif k == "e":
                self._entitlement_lookup()
            elif k == "t":
                self._tweak()
            elif k == "1":
                if self.result is None:
                    self.message = "run pipeline first ([r])"
                else:
                    self.tier1 = tier1_sample(self.result.flags_by_user, self.snap, self.result.model)
                    self.panel = "tier1"; self.message = ""
            elif k == "":
                pass
            else:
                self.message = f"unknown key '{k}'"
            self._render()