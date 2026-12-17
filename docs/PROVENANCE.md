# Provenance policy

Short version: the repo is the source of truth, hosted services are mirrors, and no
paper number is ever read from a hosted service.

## What is authoritative

`experiments/**/*.json` and `experiments/ssot_paper_numbers.json` in this repository.
Every paper number resolves through the SSOT (`scripts/analysis/create_ssot.py` ->
`experiments/ssot_paper_numbers.json`) and is checked by the companion paper
repository's gate, which freezes copies of these artifacts under
`experiments_frozen/` with its own SSOT. If a hosted service and the repo
disagree, the repo wins and the hosted copy is wrong.

Editing a gated number anywhere other than `experiments/` is a bug, not a provenance
update.

## Model hub (Hugging Face): not used

No hub mirror is published. The canonical checkpoint is tracked in this
repository (`experiments/robustness_s16_m05/checkpoint.pt`); this repository is
the only home of the model artifacts. A versioned archive copy with a DOI is
the planned external mirror; until then the repo is authoritative.

## Run ledger: in-repo, append-only

`experiments/RUN_LEDGER.md` is a plain table committed with the repo: run-id, date, git
commit, script, artifact(s), seed, wall time, hardware. One row per run, appended by
`scripts/provenance/log_run.py`.

Rationale: a committed table survives a free tier being deleted, a service changing
its API, or an account lapsing, and it is readable without any tooling. `dvc` or a
self-hosted MLflow can be layered on top later without moving the numbers.

## Why not online MLflow for the paper

- The gate verifies files in this repo; it cannot verify a remote tracking server.
- Free tiers delete artifacts and expire tracking servers.
- A stale remote run record would silently disagree with the repo, and a number that
  exists only remotely is an unverifiable number.

A hosted tracker is fine for process metrics only (loss curves, epoch timings). It is
never the home of a gated number.

## Known gap

The main checkpoint predates the first commit that tracked its artifacts: training was
not committed at the time. The checkpoint is now tracked in this repository;
`experiments/RUN_LEDGER.md` records the artifact date and the commit each row was
checked at, so the gap is not repeated.
