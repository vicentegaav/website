# Frequency-structured SDF estimation: go / no-go study

The verdict and full results are in [REPORT.md](REPORT.md). The verdict is **NO-GO**.

To reproduce everything:

```bash
./run_all.sh
```

Requires Python ≥ 3.11 and the packages in `requirements.txt`.

- `src/`: data loading (JKP), one-sided Haar decomposition, the M1/M2/M3 estimators, CV, evaluation (R², strategies, momentum, bootstrap, Ledoit–Wolf test) and simulation DGPs
- `tests/`: reconstruction identity, one-sidedness, solver vs closed form, M2 → M1 limit, nesting checks
- `scripts/`: end-to-end runners
- `results/`, `figures/`: outputs

This folder starts with an underscore so that the Quarto website build ignores it.
