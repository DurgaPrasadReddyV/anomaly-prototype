"""T4 — derived features & peer-cohort model (pure module).

All derived features come from the snapshot using ONLY identity attributes
(job_role, reporting_manager, project_code, location) — never access/
entitlements — so peer cohorts stay identity-defined and never circular
(T3's access-pollution trap).

  dept(u)        : manager-ancestor at depth `dept_depth` (tree-ancestor
                   equivalence). Broken chains/cycles -> singleton dept.
  global_team(u) : project codes are location/manager-local, so code equality
                   != same project. For each code, build an identity signature
                   [role-mix histogram, dept histogram, location set,
                   manager-ancestor set] from members' NON-access attributes,
                   cluster codes by signature similarity (agglomerative,
                   cosine on histograms + Jaccard on sets), merge near-identical
                   -> one global team. Recovers the real project across locations.
  sub_team(u)    : 2nd-level reporting manager (one below the multi-project
                   manager) — a within-code refinement, not a hard cohort key.

Hard peer-cohort key = (job_role, dept, global_team). Location is a soft
ranking signal (not a membership key); sub_team refines within a code only.
"""

from dataclasses import dataclass
import numpy as np

try:
    from sklearn.cluster import AgglomerativeClustering
    _HAVE_SKLEARN = True
except Exception:
    _HAVE_SKLEARN = False

from .config import Config
from .population import Snapshot


@dataclass
class Features:
    dept: list
    global_team: list
    sub_team: list
    cohort_key: list           # (job_role, dept, global_team) tuples
    code_to_team: dict
    code_signatures: dict


def _walk_up(manager_parent, start, steps):
    """Walk `steps` parents up. Returns (ancestor, reached_root_early)."""
    cur = start
    for _ in range(steps):
        nxt = manager_parent.get(cur, cur)
        if nxt == cur:
            return cur, True  # hit root/self-loop before reaching depth
        cur = nxt
    return cur, False


def _ancestor_set(manager_parent, start, depth):
    """Set of ancestor ids up to `depth` levels (for the signature)."""
    out = set()
    cur = start
    for _ in range(depth):
        out.add(cur)
        nxt = manager_parent.get(cur, cur)
        if nxt == cur:
            break
        cur = nxt
    return frozenset(out)


def _code_signatures(snap, dept_of_user):
    """Build per-code identity signatures from members' non-access attributes."""
    codes = sorted(set(snap.project_code))
    role_index = {r: i for i, r in enumerate(snap.all_roles)}
    dept_set = sorted(set(dept_of_user))
    dept_index = {d: i for i, d in enumerate(dept_set)}

    sigs = {}
    members = {c: [] for c in codes}
    for i, c in enumerate(snap.project_code):
        members[c].append(i)

    for c in codes:
        idxs = members[c]
        n = len(idxs)
        role_mix = np.zeros(len(snap.all_roles))
        dept_hist = np.zeros(len(dept_set))
        loc_set = set()
        anc_set = set()
        for i in idxs:
            role_mix[role_index[snap.job_role[i]]] += 1
            dept_hist[dept_index[dept_of_user[i]]] += 1
            loc_set.add(snap.location[i])
            anc_set |= _ancestor_set(snap.manager_parent, snap.reporting_manager[i], 2)
        if n > 0:
            role_mix /= n
            dept_hist /= n
        sigs[c] = {
            "role_mix": role_mix,
            "dept_hist": dept_hist,
            "loc_set": frozenset(loc_set),
            "anc_set": frozenset(anc_set),
            "n": n,
        }
    return codes, sigs


def _cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _jaccard(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b) if (a or b) else 0.0


def _cluster_codes(codes, sigs, threshold):
    """Agglomerative clustering on a hybrid distance:
    0.5*(1 - cosine(role_mix⊕dept_hist)) + 0.5*(1 - jaccard(loc∪ancestor)).
    Returns code -> team_id."""
    n = len(codes)
    if n == 0:
        return {}
    code_to_team = {}
    if n == 1 or not _HAVE_SKLEARN:
        # fallback: each code its own team (sklearn missing or single code)
        for i, c in enumerate(codes):
            code_to_team[c] = i
        return code_to_team

    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = sigs[codes[i]], sigs[codes[j]]
            hist_i = np.concatenate([si["role_mix"], si["dept_hist"]])
            hist_j = np.concatenate([sj["role_mix"], sj["dept_hist"]])
            cos = _cosine(hist_i, hist_j)
            jac = _jaccard(si["loc_set"] | si["anc_set"], sj["loc_set"] | sj["anc_set"])
            d = 0.5 * (1 - cos) + 0.5 * (1 - jac)
            dist[i, j] = dist[j, i] = d

    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=threshold,
    )
    labels = model.fit_predict(dist)
    for c, lab in zip(codes, labels):
        code_to_team[c] = int(lab)
    return code_to_team


def derive(snap: Snapshot, cfg: Config) -> Features:
    dept, sub_team = [], []
    for i in range(snap.n_users):
        anc, broke = _walk_up(snap.manager_parent, snap.reporting_manager[i], cfg.dept_depth)
        dept.append(f"D{anc}" if not broke else f"SINGLE:{snap.user_id[i]}")
        # sub_team = 2nd-level manager = parent of the user's reporting manager
        parent_mgr = snap.manager_parent.get(snap.reporting_manager[i], snap.reporting_manager[i])
        sub_team.append(parent_mgr)

    codes, sigs = _code_signatures(snap, dept)
    code_to_team = _cluster_codes(codes, sigs, cfg.cluster_distance_threshold)

    global_team, cohort_key = [], []
    for i in range(snap.n_users):
        gt = code_to_team.get(snap.project_code[i], -1)
        global_team.append(f"GT{gt}")
        cohort_key.append((snap.job_role[i], dept[i], f"GT{gt}"))

    return Features(
        dept=dept,
        global_team=global_team,
        sub_team=sub_team,
        cohort_key=cohort_key,
        code_to_team=code_to_team,
        code_signatures=sigs,
    )