[![](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)[![](https://make.fun/badge/nonogram-solver-01-run-20261202/Tigapandax/nonogram-solver-akun1/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)[![](https://make.fun/badge/nonogram-solver-01-run-20261202/Tigapandax/nonogram-solver-akun1/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

# Nonogram solver

Entry for [Build the best nonogram solver, 2 December 2026](https://make.fun/c/nonogram-solver-01-run-20261202) on make.fun.

Exact line DP over a block automaton (forward/backward completion counts) drives
propagation; belief propagation over the line factors guides a resumable DFS with
sound singleton probing, batch decimation of confident cells, and
activity/impact-guided branching. A small portfolio of deterministic
configurations runs under one work budget (no clock), so two executions write
identical bytes.
