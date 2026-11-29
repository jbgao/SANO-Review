# Code for "Approximation Theory of Coordinate-Adaptive Neural Operators"

This repository contains the code, configurations and raw results for every experiment reported in Section 6 of the paper, together with the scripts that produce its results tables and its figures (the data figure from the raw results, the two illustrative figures from stated toy models).

All four experiments were **pre-registered**. Each folder's `config.json` fixes the settings and the decision rule before any full run, and the settings were not changed afterwards. Each experiment trains its own models from scratch; nothing is shared between experiments except the `sano/` package (the Darcy experiments only).

## What reproduces what

| Paper | Folder | What it is |
|---|---|---|
| Table 2, smooth column | [`E2_smooth_darcy/`](E2_smooth_darcy) | Darcy flow, smooth coefficients, $n=512$; 3 models × 5 seeds |
| Table 2, high-contrast columns; Figure 2 | [`E4_high_contrast_darcy/`](E4_high_contrast_darcy) | Darcy flow, two-phase coefficients (12 : 3), $n=128, 512, 1024$, plus a learning-rate check at $n=512$; 65 jobs |
| Table 3, all columns except "best of 5" | [`E5_width_gap/`](E5_width_gap) | The family used in the proof of Theorem 4.9 (Proposition 4.8) in 1D: linear-reconstruction decoders, the rank-one adaptive term, FNOs; 195 jobs |
| Table 3, "best of 5" column | [`E5b_width_gap_restarts/`](E5b_width_gap_restarts) | The same family, five restarts per seed, restart selected on final training loss; 375 jobs |
| Section 6.4 (resolution consistency) | [`E6_resolution_consistency/`](E6_resolution_consistency) | The smooth-Darcy SANO and FNO of E2 (retrained, same seeds; 33×33 errors reproduce E2), evaluated on 64 smooth fields at 33…1025 nodes per side; first-order slopes; 10 jobs, about 45 min on a laptop GPU |
| Tables 2–3, Figure 2 (rendering) | [`paper/`](paper) | `make_tables.py` and `make_figures.py` read the per-seed result files above |
| Figure 1 | [`paper/make_figures.py`](paper/make_figures.py) (`fig1_motivation`) | Illustrative toy computation (a moving feature in a sine dictionary); no trained models |
| Discrete width family, Section 6.3 | [`paper/width_discrete_check.py`](paper/width_discrete_check.py) | Orthogonality of the $M=13$ copies and $1-r/M$ for the best rank-$r$ subspace ($r=1,4,8,12$); CPU, under a second |

The folder names carry the internal experiment labels (E2, E4, E5, E5b, E6), which also appear in the configuration comments. Labels that are missing (E1, E3) were exploratory runs that the paper does not report.

## Layout

```
sano/                    model and data package used by the Darcy experiments (E2, E4)
  models.py              FNO baselines (fno_bc receives grid coordinates), building blocks
  full_sano.py           SANO: spectral branch + adaptive low-rank integral correction with certified warp
  data.py                Darcy generator: conservative five-point finite differences, harmonic-mean face coefficients
tests/                   unit tests for sano/ (pytest)
E2_smooth_darcy/         \
E4_high_contrast_darcy/   | one folder per experiment: config.json, training script, launcher,
E5_width_gap/             | smoke test, summary script, raw results
E5b_width_gap_restarts/  |
E6_resolution_consistency/ /  (the 1025x1025 test fields and FD truth are regenerated from their seeds; checkpoints not included)
paper/                   scripts that turn the raw results into Tables 2-3 and Figures 1-2, and the discrete width check
requirements.txt
```

Each experiment folder contains:
- `config.json`: every setting, the model arms, the data seeds and the **pre-registered criteria** (the `criteria` block);
- a training script (`e1d_run.py`, `e4_run.py`, `e5_run.py`, `e5b_run.py`, `e6_run.py`) that trains one job or, with `--all`, every job of the config;
- `run_all.sh`: runs all jobs, `PAR` at a time on one GPU, then the summary;
- `smoke.sh`: an end-to-end test of every program on tiny data, in a few minutes;
- `summarize.py`: per-cell means and standard deviations and the pre-registered verdicts, written to `results/summary.md` and `results/summary.json`;
- `results/`: one JSON file per training job (final training loss, test error per sample, parameter count, training time, seed), the per-job logs, the summary, and the launcher log.

E5 and E5b do not use the `sano/` package; their models (PCA-Net, DeepONet, the rank-one adaptive term, 1D FNO) are in `e5_models.py`.

## Requirements

Python 3.10 or later (tested with 3.12) and

```bash
python -m pip install -r requirements.txt
```

The experiments need `torch`, `numpy` and `scipy` (`pytest` for the unit tests); the `paper/` scripts also need `pandas` and `matplotlib`. The reported runs used torch 2.6 with CUDA 12.6. A CUDA GPU is strongly recommended for full runs.

## Checking the reported numbers without retraining

The raw per-job results are included, so the tables and the figures can be regenerated directly:

```bash
cd paper
python make_tables.py tab_results tab_width    # writes tab_results_tabular.tex and tab_width_tabular.tex
python make_figures.py e4_data_curve fig1_motivation   # writes <name>.pdf/.png for each (Figures 2, 1)
python width_discrete_check.py                         # prints the discrete width check of Section 6.3
```
Each experiment's verdicts can be recomputed from its own raw results:

```bash
cd E4_high_contrast_darcy && python summarize.py      # same for E2, E5, E5b
cd E5b_width_gap_restarts && python verify_e5b.py results   # independent recomputation of the E5b verdicts
```

## Rerunning an experiment

From inside the experiment folder, run the smoke test first, then the full run. `PY` selects the Python interpreter (default `python`), `PAR` the number of jobs run at once on the GPU, and `GPU` the device.

```bash
cd E5_width_gap
PY=python bash smoke.sh                 # ends with SMOKE TEST PASSED
PY=python PAR=8 GPU=0 bash run_all.sh   # all jobs, then summarize.py
```

E5 and E5b also have `start.sh`, which starts `run_all.sh` under `nohup` so that the run survives a dropped connection, and `watch.sh`, which follows the log. Finished jobs (existing `results/*.json`) are skipped when a run is restarted, so **move the shipped `results/` folder aside before rerunning**, or the launcher will skip every job.

Data are generated on the first run from fixed seeds (given in each `config.json`) and cached in `data_cache/`; nothing needs to be downloaded. The Darcy data are solved with the finite-difference solver in `sano/data.py`; the E5 family is exact and needs no solver.

| Experiment | Jobs | Hardware used | Wall time |
|---|---|---|---|
| E2 | 15 | laptop GPU (6 GB), `PAR=2` | about 1.3 h |
| E4 | 65 | one NVIDIA H200, `PAR=8` | about 1.9 h |
| E5 | 195 | one NVIDIA H200, `PAR=8` | about 1.4 h |
| E5b | 375 | one NVIDIA H200, `PAR=12` | about 1.7 h |

Results are reproducible up to GPU nondeterminism: seeds fix the data, the initialisation and the batch order, but nondeterministic GPU kernels can change the last digits of a rerun.

## Pre-registered criteria, in brief

- **Darcy (E2, E4):** model $B$ beats model $A$ if its mean test relative $L^2$ error over five seeds is at least $5\%$ lower **and** the mean paired gap is at least twice the standard deviation of the paired differences. The claim is refuted if $B$ is not better on average, and inconclusive otherwise.
- **Width gap (E5, E5b):** the same rule with a $50\%$ threshold, comparing a model with the best linear-reconstruction decoder with $r\le32$ at $\varepsilon=0.01$ (primary) and at $\varepsilon=0.02, 0.04$ (secondary).
- **E5b selection:** for each (model, width, seed), the restart with the lowest final training loss on the full training set is kept; test data are never used for selection. The restart protocol was chosen after E5 had been run, as the paper states.

The exact thresholds and comparisons are in the `criteria` block of each `config.json`.

## License

The code is released under the MIT License; see [`LICENSE`](LICENSE).
