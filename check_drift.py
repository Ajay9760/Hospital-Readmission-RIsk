"""Compare two CSVs and report per-column PSI.   Exit code 1 if any column shows major drift.

    python check_drift.py reference.csv current.csv [--columns time_in_hospital,age]
"""
import argparse
import sys

import pandas as pd

from monitoring import drift_report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("current")
    ap.add_argument("--columns", help="comma-separated subset to check")
    args = ap.parse_args(argv)
    ref, cur = pd.read_csv(args.reference, na_values="?"), pd.read_csv(args.current, na_values="?")
    cols = args.columns.split(",") if args.columns else None
    report = drift_report(ref, cur, cols)
    print(report.to_string(index=False))
    return 1 if (report["status"] == "drift").any() else 0


if __name__ == "__main__":
    sys.exit(main())
