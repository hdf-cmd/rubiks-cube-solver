# rubiks-cube-solver

[![make.fun · rubiks-cube-solver-01-run-20261206](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/hdf-cmd/rubiks-cube-solver/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/hdf-cmd/rubiks-cube-solver/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)

A Rubik's Cube solver in a single TypeScript file, built for the
make.fun bounty ["Build the best Rubik's Cube solver, 6 December 2026"](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206).

## How it works

Kociemba's two-phase algorithm, written from scratch: cubie-level move
tables and pruning tables are generated at startup, phase 1 drives the
cube into the G1 subgroup with IDA*, and phase 2 finishes inside G1.
Phase-1 solutions are enumerated by increasing length and each is
paired with a phase-2 search bounded by the best total found so far,
under a fixed node budget per cube (never wall-clock based, so output
is fully deterministic).

## How to run

```
node main.ts
```

Reads `/input/<id>/cube.txt` for each instance and writes
`/output/<id>/solution.txt`. `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
override the directories for local runs.
