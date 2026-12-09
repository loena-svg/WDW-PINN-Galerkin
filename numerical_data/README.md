# Supplementary numerical data

The `Data/` directory contains all 200 numerical files from the revised supplementary package, with the 188 original files unchanged. Subdirectories A–H and I–IX correspond to the original experiments and studies. `Revision_R1/` contains the additional numerical analyses:

- `E_AD.csv`: automatic differentiation and Gauss–Legendre quadrature at orders 256, 512 and 1024, with fixed original FD QR/Ritz modes.
- `H_fixed_recomputed.csv`: 200 state evaluations across ten checkpoints and two QR/Ritz protocols.
- `gap_absolute.csv`: shift-independent mean absolute energy and all-pair gap errors.
- `IX_turning.csv`: archived root candidates and their turning-point positions.
- `IX_rerun_comparison.csv`, `IX_rerun_metrics.csv`, `IX_rerun_report.json`: archived IX reexecution comparisons.
- `tail_probability.csv`, `tail_after_root.csv`: probabilities beyond turning points and first unmatched roots, respectively.
- `packet_gram.csv`, `packet_summary.csv`, `packet_observables.csv`: packet Gram matrices, raw norms and normalized observables.

Run `python tools/verify_integrity.py` from the repository root to verify the SHA-256 manifest. The numerical supplement is not a record of new training.
