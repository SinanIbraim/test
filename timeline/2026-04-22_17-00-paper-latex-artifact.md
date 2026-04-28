# 2026-04-22 17:00 — paper LaTeX artifact added

## Scope

Added a dedicated paper workspace under `Paper/` and wrote a single self-contained LaTeX source file:

- `Paper/calf_barrier_clean_paper.tex`

## What the file contains

The paper describes the implemented method from the repository code and README, including:

- recurrent actor and critic architecture,
- sequence replay and burn-in,
- reward, safety, barrier, and Lyapunov losses,
- runtime shield and fallback logic,
- nominal and MPC fallback behavior,
- reward shaping and curriculum,
- evaluation workflows, logging, and validation notes.

## Notes

The paper was written as one standalone `.tex` file intended to compile with `pdflatex` from the repository, while keeping paper-related assets grouped under `Paper/`.
