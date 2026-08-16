"""Real-data loader interface (drops in later; prototype runs on population.py).

Expected schema (one row per user):
  user_id, job_role, reporting_manager, project_code, location, entitlements

`entitlements` may be a delimited string ("E1|E2|E3" or "E1;E2") or a JSON array
("[1, 2, 3]"). `reporting_manager` values are treated as manager ids; the
manager tree is inferred by walking each manager's own reporting line (a
manager that is also a user has a reporting_manager row). Broken chains and
self-loops collapse to a root (parent = self), which features.py maps to a
singleton dept.

The loader returns the same Snapshot shape population.py produces, so the rest
of the pipeline is data-source agnostic.
"""

import csv
import json
import os
from .population import Snapshot


def _parse_entitlements(raw, delim="|"):
    if raw is None or raw == "":
        return []
    s = raw.strip()
    if s.startswith("["):
        try:
            return [str(x) for x in json.loads(s)]
        except Exception:
            pass
    for d in (delim, ";", ","):
        if d in s:
            return [p.strip() for p in s.split(d) if p.strip()]
    return [s]


def _infer_manager_tree(reporting_managers, user_ids):
    """Walk each manager's reporting line via user rows to build parent + depth."""
    user_mgr = {uid: mgr for uid, mgr in zip(user_ids, reporting_managers)}
    all_managers = set(reporting_managers) | set(user_mgr.values())
    parent, depth = {}, {}

    def up(m):
        # parent of a manager = the reporting_manager recorded for the user whose id == m, if any
        return user_mgr.get(m, m)

    for m in all_managers:
        chain = [m]
        cur = m
        seen = {m}
        # walk up, guarding against cycles
        while True:
            nxt = up(cur)
            if nxt is None or nxt == cur or nxt in seen:
                break
            seen.add(nxt)
            chain.append(nxt)
            cur = nxt
        # assign parents along the discovered chain
        for i, node in enumerate(chain):
            if node not in parent:
                parent[node] = chain[i + 1] if i + 1 < len(chain) else node
        # depth = distance to root (last node in chain)
        for i, node in enumerate(chain):
            depth.setdefault(node, i)
        root = chain[-1]
        depth.setdefault(root, 0)
        parent.setdefault(root, root)
    # ensure every manager present
    for m in all_managers:
        parent.setdefault(m, m)
        depth.setdefault(m, 0)
    return parent, depth, sorted(all_managers, key=lambda x: str(x))


def _build_snapshot(rows):
    user_ids = [r["user_id"] for r in rows]
    roles = sorted({r["job_role"] for r in rows})
    locs = sorted({r["location"] for r in rows})
    ents = sorted({e for r in rows for e in r["entitlements"]}, key=lambda x: str(x))
    mgrs_raw = [r["reporting_manager"] for r in rows]
    parent, depth, all_managers = _infer_manager_tree(mgrs_raw, user_ids)
    return Snapshot(
        user_id=user_ids,
        job_role=[r["job_role"] for r in rows],
        reporting_manager=mgrs_raw,
        project_code=[r["project_code"] for r in rows],
        location=[r["location"] for r in rows],
        entitlements=[r["entitlements"] for r in rows],
        manager_parent=parent,
        manager_depth=depth,
        all_entitlements=ents,
        all_roles=roles,
        all_locations=locs,
        all_managers=all_managers,
        n_users=len(rows),
    )


def load_csv(path, delim="|"):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for raw in reader:
            rows.append({
                "user_id": raw["user_id"],
                "job_role": raw["job_role"],
                "reporting_manager": raw["reporting_manager"],
                "project_code": raw["project_code"],
                "location": raw["location"],
                "entitlements": _parse_entitlements(raw.get("entitlements", ""), delim=delim),
            })
    return _build_snapshot(rows)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows = [{
        "user_id": r["user_id"],
        "job_role": r["job_role"],
        "reporting_manager": r["reporting_manager"],
        "project_code": r["project_code"],
        "location": r["location"],
        "entitlements": [str(x) for x in r["entitlements"]],
    } for r in data]
    return _build_snapshot(rows)


def load(path, delim="|"):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        return load_json(path)
    return load_csv(path, delim=delim)