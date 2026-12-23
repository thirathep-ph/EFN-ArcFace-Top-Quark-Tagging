# Run ledger

Append-only record of training/eval runs. One row per run; append with
`scripts/provenance/log_run.py` (it appends to the end of this file, which is why the
table is last). The numbers these runs back are gated by the paper repo's
`scripts/paper_checks/` and live in `experiments/**/*.json` — see `docs/PROVENANCE.md`.

`date` is the run's artifact date (UTC where known). `git commit` is the commit the row
was recorded or last checked at; where training predates the first commit that tracked
its artifacts, that column cannot be the training commit and the run is flagged in the
notes below.

Notes:

- `main_s16_m05`: gated test accuracy 0.918403 (404k test events) from
  `experiments/arcface_seed_metrics.json` key `42`; the checkpoint is tracked
  in git as a force-added exception (with `checkpoint_cpu.pt` alongside). `history.json` reports
  final `val_acc` 0.9175 and wall time 17669 s; accuracy above is the disjoint test set.
  Training predates the first commit tracking these artifacts, so `84002a0` is the
  commit this row was recorded at, not the training commit.

| run-id | date | git commit | script | artifact(s) | seed | wall time | hardware |
|---|---|---|---|---|---|---|---|
| `main_s16_m05` | 2026-06-24 | `84002a0` | `scripts/train_arcface.py --scale 16 --seed 42` | `experiments/robustness_s16_m05/checkpoint.pt`, `experiments/robustness_s16_m05/history.json` | 42 | 4.91 h (17669 s) | Windows GPU via torch-directml (`privateuseone:0`), single device |
