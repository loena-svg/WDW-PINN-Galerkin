# Experiment and study entry points

Run a script from its own directory, in a disposable working copy, unless using `tools/reproduce.py` from the repository root. The legacy entry points retain their original numerical methods, settings and input naming. Commands listed for training programs are entry-point names, not a claim that training was rerun during validation.

| Stage | Directory | Entry point | Purpose |
|---|---|---|---|
| A | `experiments_A_H/A` | `experimento_A_otimizado.py` | Original reference benchmark and training |
| A/B | `experiments_A_H/AB` | `mestre_AB.py`, `experimento_A.py`, `experimento_B.py` | Combined original workflow; `--integrate-only` uses archived outputs |
| A/B plotting | `experiments_A_H/AB` | `gerar_figuras_autofuncoes_AB.py` | Archived eigenfunction plots |
| C | `experiments_A_H/C` | `experimento_C_v2.py` | Modal recovery and domain selection |
| D | `experiments_A_H/D/WDW_Experimento_D_Gaps_Energia_VSCode` | `experimento_D_gaps.py` | Historical spectral gap analysis; the runner supplies explicit A/B/C CSV paths |
| E | `experiments_A_H/E` | `experimento_E_ablation.py` | Original controlled ablation training |
| F | `experiments_A_H/F` | `experimento_F_seeds.py` | Original seed-robustness training |
| G | `experiments_A_H/G` | `experimento_G_galerkin.py --extended` | Extended Galerkin convergence |
| H | `experiments_A_H/H` | `experimento_H_residual_independente.py --checkpoint-dir input_checkpoints` | Original dense-grid assessment |
| I | `studies_I_IX/I` | `experimento_I.py` | Modal validation |
| II | `studies_I_IX/II` | `experimento_II.py` | Spatial resolution and nodal sensitivity |
| III | `studies_I_IX/III` | `experimento_III.py --preset full` | Controlled parametrization training |
| IV | `studies_I_IX/IV` | `analise_IV.py` | Archived modal and residual-gap diagnostics |
| V | `studies_I_IX/V` | `analise_V.py` | Diagnostic validation |
| VI | `studies_I_IX/VI` | `etapa_VI.py --preset full` | Independent-grid evaluation |
| VII | `studies_I_IX/VII` | `etapa_VII.py --preset full` | Retrospective nodal certification feasibility |
| VIII | `studies_I_IX/VIII` | `etapa_VIII.py --preset full` | Finite-interval Airy root matching |
| IX | `studies_I_IX/IX` | `etapa_IX.py --preset full` | Root-candidate diagnostics |

## Revision entry points

From `reviewer_1/`:

```sh
python revision_postprocess.py ../numerical_data/Data postprocess_output
python checkpoint_evaluation.py EH EH_output
```

From `reviewer_1/IX/` (in a working copy):

```sh
python etapa_VIII.py --preset full
python etapa_IX.py --preset full
```

The original data-only supplement ZIP is also accepted by `revision_postprocess.py`, but the extracted `numerical_data/Data` directory is sufficient. The historical gap analysis D uses the original definitions; `revision_postprocess.py` implements the shift-independent absolute error analysis reported in the revised paper. The same distinction applies to the original H evaluation and the revised fixed/recomputed QR/Ritz assessment.
