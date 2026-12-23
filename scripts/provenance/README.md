# scripts/provenance

Helpers behind `docs/PROVENANCE.md`. Stdlib only; nothing here is imported by training
or analysis code, and nothing here writes a paper number.

## `make_model_card.py`

Prints a Hugging-Face-style card (or writes it to `--out`) for
`experiments/robustness_s16_m05/`.
It reads `arcefn/config.json`, `experiments/arcface_seed_metrics.json`,
`experiments/robustness_s16_m05/history.json`, the `LICENSE`, the checkpoint SHA-256
and `git rev-parse HEAD`. A missing or disagreeing value exits non-zero instead of
emitting a placeholder.

```powershell
.\.venv\Scripts\python.exe scripts\provenance\make_model_card.py
.\.venv\Scripts\python.exe scripts\provenance\make_model_card.py --out <upload-dir>\README.md
```

The card is generated at upload time, never committed — it carries the current commit
hash.

## `log_run.py`

Appends one row to `experiments/RUN_LEDGER.md`. Date and short HEAD are automatic; an
`--artifact` that does not exist on disk is refused.

```powershell
.\.venv\Scripts\python.exe scripts\provenance\log_run.py `
  --run-id my_run --script "scripts/train_arcface.py --quick" `
  --artifact experiments/robustness_s16_m05/history.json `
  --seed 42 --wall-time 12m --hardware "<gpu-name>"
```

The ledger is append-only: never edit or reorder existing rows. Fix a bad row by
appending a corrected row that names the run-id again.
