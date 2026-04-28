# 2026-04-28 22:07 — working_safemhlb push cleanup for GitHub

Prepared the repository for pushing `working_safemhlb` to `https://github.com/SinanIbraim/test`.

## What changed

- rewrote `working_safemhlb` history to remove oversized/generated artifacts that would block or heavily burden a GitHub push
- removed tracked virtualenv contents from branch history
- removed tracked training snapshots from:
  - `run/experiments/`
  - `Semi-working/run_snapshot/`
  - `Working safe_mlhb/run_snapshot/`
- removed editor/cache directories from branch history:
  - `.vscode/`
  - `.pytest_cache/`
- created backup branch before rewrite:
  - `backup/working_safemhlb_precleanup_2026-04-28_2201`

## Preventive repo metadata

Added `.gitignore` entries so regenerated local artifacts are less likely to be recommitted:

- `.venv/`
- `.pytest_cache/`
- `.vscode/`
- `run/experiments/`
- `run/session_logs/`
- `Semi-working/run_snapshot/`
- `Working safe_mlhb/run_snapshot/`

Also ignored common heavy sub-artifacts under `results/` such as checkpoint zips, tensorboard logs, videos, and live recordings.

## Outcome

The cleaned `working_safemhlb` branch no longer contains the previously detected 500MB+ virtualenv libraries or 70–96MB model checkpoints that made the direct push impractical.