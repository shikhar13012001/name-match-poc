"""
Run the whole thing end to end.

    python -m src.run_all                 # uses data/seed_pairs.csv
    python -m src.run_all path/to/my.csv  # uses your own seed file

Then:
    python -m src.api        # Flask API on :5001
    streamlit run app.py     # UI
"""
from __future__ import annotations

import sys
import time

from . import config as C
from . import generate_data, train


def main(seed_path: str | None = None) -> None:
    t0 = time.time()
    print("=" * 70)
    print("PAYER-NAME RECORD LINKAGE — FULL PIPELINE")
    print("=" * 70)
    print(f"seed CSV : {seed_path or C.SEED_CSV}")
    print(f"accounts : {C.N_ACCOUNTS}   months: {C.N_MONTHS}")
    print(f"split    : train={C.SPLIT_TRAIN} valid={C.SPLIT_VALID} test={C.SPLIT_TEST}")
    print(f"trust N  : {C.TRUST_PROMOTION_THRESHOLD}")
    print("=" * 70)

    print("\n--- STEP 1: GENERATE ---")
    stats = generate_data.main(seed_path)

    print("\n--- STEP 2: TRAIN + EVALUATE + REPLAY ---")
    metrics = train.main()

    b = metrics.get("business", {})
    print("\n" + "=" * 70)
    print(f"DONE in {time.time() - t0:.1f}s")
    print("=" * 70)
    print(f"  events                : {stats['events']:,}")
    print(f"  pairs                 : {stats['pairs']:,}")
    print(f"  FS  test PR-AUC       : {metrics.get('fs_test', {}).get('pr_auc')}")
    print(f"  ML  test PR-AUC       : {metrics.get('ml_test', {}).get('pr_auc')}")
    print(f"  auto-resolution rate  : {b.get('auto_resolution_rate')}")
    print(f"  false auto-approvals  : {b.get('false_auto_approvals')}")
    print("\nNext:")
    print("  streamlit run app.py     # the demo UI")
    print("  python -m src.api        # the REST API")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
