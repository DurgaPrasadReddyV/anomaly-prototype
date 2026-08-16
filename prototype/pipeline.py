"""Shared end-to-end pipeline: features -> model -> cut.

Factored so the TUI, the report, and the Tier-0 validation harness all run the
exact same path (validation re-runs it on bootstrap resamples and leave-cohort-
out folds).
"""

from dataclasses import dataclass
from .config import Config
from .population import Snapshot
from .features import Features, derive as derive_features
from .model import AnomalyModel
from .cut import Cutter


@dataclass
class PipelineResult:
    feats: Features
    model: AnomalyModel
    flags_by_user: list
    sod_suppressed: list
    stats: dict


def run(snap: Snapshot, cfg: Config) -> PipelineResult:
    feats = derive_features(snap, cfg)
    model = AnomalyModel(cfg).fit(snap, feats)
    flags_by_user, sod_suppressed, stats = Cutter(cfg, model).apply()
    return PipelineResult(feats=feats, model=model, flags_by_user=flags_by_user,
                          sod_suppressed=sod_suppressed, stats=stats)


def flag_set(flags_by_user, snap, direction):
    """Set of (user_id, ent) for one direction, capped per-user by the cut's K."""
    s = set()
    for i, f in enumerate(flags_by_user):
        for t in f[direction]:
            s.add((snap.user_id[i], t.ent))
    return s