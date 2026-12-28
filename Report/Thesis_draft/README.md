# Thesis draft (methods, no results)

From the motivation to the experiments: market-clearing problems, the two designs as mixed complementarity problems,
equivalent bids, market model, test system, forecasts, artificial errors, metrics and the experiments.

- `thesis_draft.tex` (+ `sec_mcp.tex`, included) -> `Thesis_draft_methods.pdf`. Compile twice with `pdflatex thesis_draft.tex`.
- `fig/`: every figure the draft includes (the infographics as compiled PDFs, the rest copied from the M2 report and the lecture notes).
- `infographics/`: sources of the infographics; each `.tex` is a standalone TikZ page (`pdflatex <name>.tex`),
  `artificial_errors.py` draws `artificial_errors.png` (matplotlib).

| Source | Figure |
|---|---|
| `optimisation_loop.tex` | whole plan (loop 0-6) |
| `exptab.tex` | experiments table (AE and LR tracks) |
| `expdiag.tex` | experiments as a chain |
| `metrics.tex` | metrics table |
| `bids_from_optimisation.tex` | how the bids come from the battery's optimisation (2-hour battery example) |
| `artificial_errors.py` | artificial errors: shared and own error |
