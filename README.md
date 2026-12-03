# Nonogram solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/gboy60134-ai/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/gboy60134-ai/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Built for make.fun's ["Build the best nonogram solver" bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202) — make your own bounty on [make.fun](https://make.fun/r/ba64hgf4).

`main.ts` is the whole solver (Node 22, no dependencies): it answers 10
nonogram puzzles (15×15 to 70×70) in one run of at most 60 seconds, writing
`/output/<id>/solution.txt` for each. It is deterministic — a fixed work
budget counted in line-DP calls, no clock, no randomness — so two runs of the
same input write identical bytes.

How it works:

- **Exact line solving.** A forward/backward placement DP per line, run to a
  fixed point over dirty rows and columns, so every cell the clues alone
  settle is settled.
- **Depth-first search over whole line placements.** At a stuck node the line
  with the fewest feasible placements (among the lines with the fewest unknown
  cells) is picked, its placements are enumerated, and each placement is tried
  in turn. One placement fixes a whole line at once, which prunes far harder
  than guessing one cell.
- **Cell probing.** When a line is too wide to enumerate, each unknown cell is
  tried both ways; a value that contradicts the clues forces the other. This
  is what cracks the mid-size puzzles the placement search alone leaves
  behind.
- **Deterministic work budget.** Work is counted in line-DP calls (800,000
  for the whole set, capped per puzzle by size class: 30,000 / 250,000 /
  180,000). A puzzle that spends its budget is answered with its best partial
  grid, so the run always finishes inside 60 seconds and the other puzzles
  still score.

## Practice results (kit's practice set, scored with the kit's checker)

| Puzzle | Size | Result |
| --- | --- | --- |
| i001 | 22×17 | solved |
| i002 | 23×20 | solved |
| i003 | 30×24 | solved |
| i004 | 26×21 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007–i010 | 60–70 | unsolved (budget spent) |

**Score 600,000** (6 of 10 puzzles, ~21 s locally) — three times the house
baseline line-guess 1.0.0, which scores 200,000 on the same set. Two fresh
random sets drawn with the kit's own generator also scored 600,000 each, so
the result is not fitted to the practice set. Output is byte-identical across
repeated runs, including on a mounted `/output` volume.
