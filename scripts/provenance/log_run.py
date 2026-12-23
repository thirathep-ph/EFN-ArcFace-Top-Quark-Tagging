"""Append one row to experiments/RUN_LEDGER.md.

Date (UTC) and short git HEAD are filled in automatically; the artifact must exist on
disk, so a ledger row can never point at nothing.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "experiments" / "RUN_LEDGER.md"


def git_short_head() -> str:
    out = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    if out.returncode != 0 or not out.stdout.strip():
        raise SystemExit(f"ERROR: git rev-parse --short HEAD failed: {out.stderr.strip()}")
    return out.stdout.strip()


def main() -> int:
    p = argparse.ArgumentParser(
        description="Append one row to experiments/RUN_LEDGER.md.",
        epilog="Example: log_run.py --run-id main_s16_m05 --script "
               "'scripts/train_arcface.py --scale 16 --seed 42' --artifact "
               "experiments/robustness_s16_m05/checkpoint.pt --seed 42 "
               "--wall-time 4.91h --hardware 'Windows GPU via torch-directml'",
    )
    p.add_argument("--run-id", required=True)
    p.add_argument("--script", required=True)
    p.add_argument("--artifact", required=True, action="append",
                   help="artifact path, relative to the repo root; repeatable")
    p.add_argument("--seed", required=True)
    p.add_argument("--wall-time", required=True)
    p.add_argument("--hardware", required=True)
    p.add_argument("--ledger", default=str(LEDGER), help=argparse.SUPPRESS)
    args = p.parse_args()

    missing = [a for a in args.artifact if not (REPO / a).is_file()]
    if missing:
        print(f"ERROR: artifact not found, refusing to append: {', '.join(missing)}",
              file=sys.stderr)
        return 2

    ledger = Path(args.ledger)
    if not ledger.is_file():
        print(f"ERROR: ledger not found: {ledger}", file=sys.stderr)
        return 2

    cell = lambda s: str(s).replace("|", "\\|")
    row = "| {run} | {date} | `{commit}` | `{script}` | {arts} | {seed} | {wall} | {hw} |\n".format(
        run=cell(args.run_id),
        date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        commit=git_short_head(),
        script=cell(args.script),
        arts=", ".join(f"`{cell(a)}`" for a in args.artifact),
        seed=cell(args.seed),
        wall=cell(args.wall_time),
        hw=cell(args.hardware),
    )
    text = ledger.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text += "\n"
    ledger.write_text(text + row, encoding="utf-8", newline="\n")
    print(row.rstrip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
