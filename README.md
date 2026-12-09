# WDW-PINN-Galerkin

Computational reproducibility materials for **Beyond Eigenvalue Accuracy: Modal Validation and Robustness of an Orthovariational Neural Subspace Solver for the Wheeler–DeWitt Equation**.

This repository contains the archived numerical experiments and trained neural checkpoints, together with the additional numerical evaluations introduced during peer review. The principal diagnostic result is that excellent modal overlaps do not guarantee correct nodal counts. The root-matching and tail diagnostics are empirical numerical assessments, not rigorous certificates of root completeness.

## Repository layout

| Directory | Contents |
|---|---|
| `experiments_A_H/` | Original experiment codes A–H, with the combined A/B workflow in `AB/` and associated historical numerical outputs. |
| `studies_I_IX/` | Original studies I–IX, with archived inputs and outputs needed for post-processing. |
| `reviewer_1/` | Complementary revision scripts, E/H and VIII/IX checkpoints and reference outputs. |
| `numerical_data/Data/` | The complete revised numerical supplement: 188 original files and 12 additional files. |
| `tools/` | Non-destructive reproduction and integrity verification commands. |
| `docs/` | Source inventory, cleanup history and validation results. |
| `software_registration/` | Registration and rights information. |

Original file and array names are retained where needed by the scripts. Some identical checkpoints are intentionally present in multiple input directories to preserve the standalone operation of the corresponding studies. Four small nested ZIP input archives are required by legacy readers in studies IV and VII. Unnecessary virtual environments, editor configuration, platform-specific launchers, logs and cached plots are excluded. Historical numerical outputs are distinct from the unchanged supplementary data. No manuscript PDF or journal submission files are included.

## Installation

Use Python 3.13 (tested with 3.13.5). From the repository root:

```sh
python -m venv .venv
```

Activate the environment using the command appropriate for your shell (`source .venv/bin/activate` on POSIX shells or `.venv\Scripts\activate` in Windows Command Prompt). Then install the pinned dependencies:

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

CPU execution is sufficient for the archived-model tests. The validation environment used PyTorch 2.10.0+cpu; consult the official PyTorch installation instructions if a platform-specific CPU wheel is required. Dependency versions are recorded in `requirements.txt`. The tests were performed in an already installed environment, not a new network installation. Use only trusted checkpoint files: some legacy PyTorch loaders deserialize full checkpoint objects.

## Verify and reproduce the central results

Run from the repository root:

```sh
python tools/verify_integrity.py
python tools/reproduce.py --scope review
```

The second command copies the relevant scripts and inputs into a separate working directory under `runs/reproduction/` and does not overwrite the archived files. It does not train neural networks. Use `--output runs/another_run` for repeat executions. It runs the complementary numerical post-processing, E/H checkpoint evaluation, VIII finite-interval Airy root matching, and IX candidate diagnostics. It writes comparison results to `validation.csv`, with a separate log for each procedure. Numeric comparisons use absolute tolerance 1e-10 and relative tolerance 1e-7; intermediate IX feature differences can occur due to floating-point variation. Candidate labels and aggregate diagnostic results are compared separately. The IX labels are expected to comprise 754 candidates, 360 matched and 394 unmatched.

The E/H evaluation uses the four selected E checkpoints and ten H checkpoints. The root-matching assessment uses eight checkpoints. Packet normalization uses original archived wavefunctions and energies; it is a complementary reconstruction introduced during revision, not the unavailable original packet-plotting script. The new revision figures are saved as vector PDFs and 600-dpi PNGs.

For additional non-training procedures:

```sh
python tools/reproduce.py --scope all --output runs/full_validation
```

This also executes D, G, H and studies I, II, IV, V, VI and VII. The archived inputs for IV, V and VII are kept intentionally, so these are independent evaluations of the supplied historical inputs, not a newly trained end-to-end workflow. Execution status for these additional procedures does not constitute a comparison of every historical output. See `docs/validation.csv` for the checks performed on this package.

## Individual experiments and training

See `docs/experiments.md` for entry points. The original training programs are included for transparency, but the public reproduction commands above do not launch training. Exact reproduction of trained parameters across hardware/software environments is not asserted. Training scripts and the original A/B plotting script should be executed in a disposable copy because they may write to their local results directories. Smoke tests are not scientific results.

## Numerical data and integrity

`numerical_data/Data/` is an exact byte-for-byte copy of the revised numerical supplement. See `numerical_data/README.md` for its organization. `MANIFEST_SHA256.txt` verifies repository file integrity. The cleanup log records code and metadata transformations; only the original uploaded archives remain the unmodified historical versions of the source programs. This repository does not establish a formal mathematical guarantee of nodal correctness or provenance for every renamed historical numerical field.

## Citation and software rights

Please cite the associated manuscript as listed in `CITATION.cff`. Three programs associated with the original methodology are registered with INPI under the ownership of UERJ: WDW-Galerkin (BR512026008918-2), WDW-MultiState (BR512026008921-2) and WDW-ONS (BR512026008923-9). See [software registration and intellectual property](software_registration/README.md) for the official titles and registered software authors. Intellectual property rights remain with their respective holders. No general redistribution or commercial-use license is granted.
