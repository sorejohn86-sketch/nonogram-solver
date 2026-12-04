# Nonogram Solver

Entry for make.fun `nonogram-solver-01-run-20261202`: one program answers a
set of 10 nonogram puzzles in a single run (`node main.ts`).

## How it works

- **Exact line solving** by dynamic programming: for every row and column,
  all placements of its blocks consistent with the known cells are weighed,
  and only the cells every placement agrees on are set.
- **Propagation** to a fixed point over dirty rows and columns.
- **Probing**: each unknown cell is tried both ways on a copy; a value that
  contradicts is ruled out, and cells both trials agree on are set.
- **Depth-first search** over whole-line placements: at each node the solver
  branches on the row or column with the fewest placements (lines with many
  placements fall back to branching on a single cell).

## Determinism

All budgets are counted in work units (line solves and search nodes), never
in wall time. Every choice is made in a fixed order, so two executions on
the same set write byte-identical outputs.

## Files

- `main.ts` — the whole solver (Node built-ins only, no install, no network).
- `LICENSE` — MIT.
