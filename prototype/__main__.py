"""Entry point: `python -m prototype`.

Modes:
  python -m prototype                 # interactive TUI (default)
  python -m prototype --report        # run pipeline + print the sample-user report
  python -m prototype --validate      # run pipeline + Tier-0 validation report
  python -m prototype --data path.csv # load real data instead of the synthetic population
"""

import argparse
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from .config import DEFAULTS
from .population import generate
from .loader import load
from .pipeline import run
from .report import report as build_report
from .validation import tier0, tier1_sample
from .tui import TUI


def _load_data(path, delim, cfg):
    if path:
        return load(path, delim=delim)
    return generate(cfg)


def main():
    p = argparse.ArgumentParser(prog="python -m prototype")
    p.add_argument("--report", action="store_true", help="print the sample-user report and exit")
    p.add_argument("--validate", action="store_true", help="run Tier-0 validation and exit")
    p.add_argument("--data", help="path to real data (CSV/JSON) instead of synthetic population")
    p.add_argument("--delim", default="|", help="entitlement delimiter for CSV (default |)")
    p.add_argument("--n", type=int, default=None, help="override synthetic population size")
    args = p.parse_args()

    cfg = DEFAULTS.snapshot()
    if args.n is not None:
        cfg.n_users = args.n
    snap = _load_data(args.data, args.delim, cfg)

    if args.validate:
        result = run(snap, cfg)
        print(build_report(snap, result, cfg, n_sample=3))
        print("\n" + "=" * 78 + "\nTIER-0 VALIDATION\n" + "=" * 78)
        v = tier0(snap, cfg, result)
        b, pl, l = v["bootstrap"], v["contamination_pull"], v["leave_cohort_out"]
        print(f"bootstrap (B={b['reps']}): remove J@K={b['remove_median']:.2f} "
              f"recommend J@K={b['recommend_median']:.2f}")
        print(f"contamination-pull ratio={pl['pull_ratio']:.3f}")
        print(f"leave-cohort-out ρ={l['mean_rho']:.2f} ({l['n_cohorts_tested']} cohorts)")
        print(f"→ Tier-0 {'PASSED' if v['passed'] else 'NOT PASSED'} "
              f"(gates Jaccard≥{cfg.jaccard_gate}, ρ≥{cfg.spearman_gate})")
        return

    if args.report:
        result = run(snap, cfg)
        print(build_report(snap, result, cfg))
        return

    TUI(snap, cfg).loop()


if __name__ == "__main__":
    main()