"""Faithful synthetic categorical population generator (PROTOTYPE data source).

Generates a single current snapshot of categorical user features + entitlement
assignments with realistic correlations and natural variation — and **no
planted, labeled anomalies**. The spec (T7) forbids synthetic *injected*
anomalies (we must not manufacture ground-truth orphans to measure recall
against); this generator only builds a realistic contaminated population whose
orphan/recommend cases arise naturally from the generative process and are
detected by the model, then validated label-free (Tier-0).

Structure is designed to exercise every T4 mechanism:
  - a reporting-manager tree (depth 3) so `dept` (ancestor equivalence) is real;
  - location-LOCAL project codes: the same global project carries different
    codes at different locations, so code equality != same project and
    `global_team` clustering must recover the real project from the identity
    signature;
  - role- and project-driven entitlement profiles + a background of globally
    rare entitlements + light cross-role drift, producing natural cohort
    variation (some users miss a characteristic entitlement -> recommend
    candidate; some hold drift/rare not typical of their cohort -> remove
    candidate). Nothing is labeled.
"""

from dataclasses import dataclass, field
import numpy as np

from .config import Config


@dataclass
class Snapshot:
    user_id: list
    job_role: list
    reporting_manager: list
    project_code: list
    location: list
    entitlements: list          # list of sorted lists of entitlement ids (ints)
    manager_parent: dict        # manager_id -> parent_id (root maps to itself)
    manager_depth: dict         # manager_id -> depth in tree
    all_entitlements: list
    all_roles: list
    all_locations: list
    all_managers: list
    n_users: int

    def column(self, name):
        return getattr(self, name)


def _build_manager_tree(rng, depth, fanouts):
    """Build a manager tree. fanouts[i] = branching factor at level i.
    Returns parent map and depth map. Root is 0, parent of root is 0."""
    parent = {0: 0}
    depth_of = {0: 0}
    frontier = [0]
    next_id = 1
    for d in range(1, depth + 1):
        fanout = fanouts[d - 1]
        new_frontier = []
        for node in frontier:
            n_children = max(1, int(rng.poisson(fanout)))
            for _ in range(n_children):
                parent[next_id] = node
                depth_of[next_id] = d
                new_frontier.append(next_id)
                next_id += 1
        frontier = new_frontier
    return parent, depth_of, list(parent.keys())


def generate(cfg: Config) -> Snapshot:
    rng = np.random.default_rng(cfg.seed)

    # --- manager tree (root=0, depth 3) ---
    fanouts = [5, 5, 6]  # ~5 VPs, ~25 directors, ~150 leaf managers
    if cfg.manager_tree_depth != 3:
        fanouts = [5] * cfg.manager_tree_depth
    manager_parent, manager_depth, all_managers = _build_manager_tree(
        rng, cfg.manager_tree_depth, fanouts
    )
    leaf_managers = [m for m in all_managers if manager_depth[m] == cfg.manager_tree_depth]
    if not leaf_managers:
        leaf_managers = all_managers

    # --- domains ---
    roles = [f"R{i}" for i in range(cfg.n_roles)]
    locations = [f"L{i}" for i in range(cfg.n_locations)]
    ents = list(range(cfg.n_entitlements))
    global_projects = list(range(cfg.n_global_projects))

    # each global project is present at 2-4 locations (spans locations by design)
    project_locations = {
        g: list(rng.choice(cfg.n_locations, size=rng.integers(2, 5), replace=False))
        for g in global_projects
    }

    # location-local project codes: (global_project, location) -> opaque code
    code_map = {}
    for g in global_projects:
        for loc_idx in project_locations[g]:
            code_map[(g, loc_idx)] = f"P{len(code_map):04d}"

    # --- entitlement profiles (correlations, not anomalies) ---
    # role profile: each role characteristically holds a subset of entitlements
    role_profile = {}  # role_idx -> {ent: hold_prob}
    for ri in range(cfg.n_roles):
        k = int(rng.integers(8, 16))
        chosen = rng.choice(cfg.n_entitlements, size=k, replace=False)
        role_profile[ri] = {int(e): float(rng.uniform(0.78, 0.95)) for e in chosen}

    # project profile: smaller subset, lower hold prob
    project_profile = {}
    for g in global_projects:
        k = int(rng.integers(4, 9))
        chosen = rng.choice(cfg.n_entitlements, size=k, replace=False)
        project_profile[g] = {int(e): float(rng.uniform(0.55, 0.8)) for e in chosen}

    # background rare entitlements: a few globally rare, held by ~1-3% of users
    n_rare = max(6, cfg.n_entitlements // 8)
    rare_ents = rng.choice(cfg.n_entitlements, size=n_rare, replace=False)
    rare_hold_prob = {int(e): float(rng.uniform(0.01, 0.03)) for e in rare_ents}

    # --- assign users ---
    user_id, job_role, reporting_manager, project_code, location, entitlements = [], [], [], [], [], []

    # spread users across leaf managers roughly evenly
    leaves = leaf_managers
    per_leaf = max(1, cfg.n_users // len(leaves))

    uid = 0
    # director (depth 2) of a leaf manager -> used to correlate role with dept
    def director_of(m):
        p = manager_parent[m]
        for _ in range(cfg.manager_tree_depth - 2):
            if p == manager_parent[p]:
                break
            p = manager_parent[p]
        return p

    director_role_bias = {d: int(rng.integers(0, cfg.n_roles)) for d in {director_of(m) for m in leaves}}

    while uid < cfg.n_users:
        m = leaves[uid % len(leaves)]
        d = director_of(m)
        # role biased toward the director's org role but not fixed
        if rng.random() < 0.6:
            ri = director_role_bias[d]
        else:
            ri = int(rng.integers(0, cfg.n_roles))

        g = int(rng.choice(global_projects))
        locs_for_g = project_locations[g]
        loc_idx = int(rng.choice(locs_for_g))
        code = code_map[(g, loc_idx)]

        # build entitlement set from profiles + background + drift
        held = set()
        for e, p in role_profile[ri].items():
            if rng.random() < p:
                held.add(e)
        for e, p in project_profile[g].items():
            if rng.random() < p:
                held.add(e)
        for e, p in rare_hold_prob.items():
            if rng.random() < p:
                held.add(e)
        # drift: small chance to hold one entitlement characteristic of an adjacent role
        if rng.random() < 0.05:
            other_ri = int(rng.integers(0, cfg.n_roles))
            if other_ri != ri and role_profile[other_ri]:
                held.add(int(rng.choice(list(role_profile[other_ri].keys()))))

        user_id.append(f"U{uid:05d}")
        job_role.append(roles[ri])
        reporting_manager.append(m)
        project_code.append(code)
        location.append(locations[loc_idx])
        entitlements.append(sorted(held))
        uid += 1

    return Snapshot(
        user_id=user_id,
        job_role=job_role,
        reporting_manager=reporting_manager,
        project_code=project_code,
        location=location,
        entitlements=[list(h) for h in entitlements],
        manager_parent=manager_parent,
        manager_depth=manager_depth,
        all_entitlements=ents,
        all_roles=roles,
        all_locations=locations,
        all_managers=all_managers,
        n_users=len(user_id),
    )