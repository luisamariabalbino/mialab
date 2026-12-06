# Medical Image Analysis Laboratory

Welcome to the medical image analysis laboratory (MIALab).
This repository contains all code you will need to get started with classical medical image analysis.

During the MIALab you will work on the task of brain tissue segmentation from magnetic resonance (MR) images.
We have set up an entire pipeline to solve this task, specifically:

- Pre-processing
- Registration
- Feature extraction
- Voxel-wise tissue classification
- Post-processing
- Evaluation

After you complete the exercises, dive into the 
    
    pipeline.py 

script to learn how all of these steps work together. 

During the laboratory you will get to know the entire pipeline and investigate one of these pipeline elements in-depth.
You will get to know and to use various libraries and software tools needed in the daily life as biomedical engineer or researcher in the medical image analysis domain.

Enjoy!

----

Found a bug or do you have suggestions? Open an issue or better submit a pull request.

## luisa-branch: brain-mask evaluation, PyRadiomics, TorchIO, SHAP, Boruta and cross-validation

What changed compared to `main`:

| Step | What it does now |
|---|---|
| Registration | Applies the provided affine transform (`sitk.Resample`); nearest-neighbour for labels and brain mask |
| Skull stripping | Sets every voxel outside the registered brain mask to 0 |
| Normalization | Z-score with mean and std computed **inside the brain mask only** (TorchIO `ZNormalization`); background stays 0 |
| Features (33) | Atlas X/Y/Z, T1/T2 intensity, T1/T2 gradient, T1/T2 Gaussian and LoG at 1, 2, 4 mm, PyRadiomics first-order (Mean, Variance, Entropy, Skewness, Kurtosis, Minimum, Maximum) for T1 and T2 |
| Optional GLCM (+8) | `--glcm`: PyRadiomics Contrast, Correlation, JointEntropy, Idm for T1/T2, computed on a 2 mm grid (`--texture_spacing`) and resampled back |
| Training sampling | Random voxels per label inside the brain mask (seeded) |
| Feature analysis | SHAP per structure (multiclass forest) and Boruta per structure (structure vs rest, repeated over seeds, with a random-noise control) |
| Models | `multiclass_all` (baseline), `ovr_all` (one forest per class, all features), `ovr_selected` (one forest per class, each structure uses its Boruta-selected features) |
| Evaluation | Dice and HD95; prediction **and** ground truth are skull-stripped with the brain mask before the metrics |
| Robustness | `--cv_folds K` cross-validation (feature selection redone inside every fold), `--repeats R` different seeds, paired Wilcoxon tests |
| Artifacts (TorchIO) | `--artifacts noise biasfield blur motion ghosting noise_post`: evaluation images are also corrupted with TorchIO artifacts at two strengths (`--artifact_levels low high`), optionally several random draws (`--artifact_repetitions`); feature stability and model robustness are reported |
| Metrics | Dice, HD95, precision, recall (over- vs under-segmentation) and predicted/true volume in mm3 |

### Install

```bash
pip install -r requirements.txt   # installs PyRadiomics from GitHub (the PyPI release does not build on recent Python)
```

### Run

```bash
# robustness run (recommended): 4-fold cross-validation over all 20 training subjects, 3 seeds
python pipeline.py --cv_folds 4 --repeats 3

# same 5 validation subjects as Mario's experiments
python pipeline.py --validation_subjects 100307 100408 105014 113619 114419

# final run only: train on all training subjects, evaluate on data/test
python pipeline.py

# robustness to image artifacts (TorchIO): which features are stable, which model degrades least
python pipeline.py --cv_folds 4 --artifacts noise biasfield blur motion ghosting noise_post --save_slices 100307

# post-processing: every model is also evaluated after keeping only its largest connected region(s)
python pipeline.py --cv_folds 4 --glcm --postprocess --save_slices 100307
```

`--postprocess` keeps the largest connected region of white and grey matter and the two largest (left and right) of
hippocampus, amygdala and thalamus; all other predicted voxels of that structure become background
(`LargestComponents` in `mialab/filtering/postprocessing.py`). The cleaned results appear as `<model>_pp` next to the
raw ones, and `statistics.csv` compares them (`ovr_all_pp vs ovr_all`, ...). Decide on post-processing with
cross-validation, before the final test-set run.

The artifact analysis runs in the first repeat only and recomputes all features of every evaluation subject once
per artifact (radiomics included, not cached), so it adds roughly 1-2 minutes per subject and artifact.
Avoid combining it with `--glcm`.

Add `--data_atlas_dir <path> --data_train_dir <path>` if the data is not in `../data`.
Other options: `--glcm`, `--texture_spacing 2`, `--no_filters`, `--no_radiomics`, `--cache_dir` (radiomics maps are
cached, so only the first run is slow), `--boruta_seeds 42 7 21 84 123`, `--n_per_class 500`, `--skip_selection`,
`--no_segmentations`.

Rough timing: first-order radiomics takes about a minute per subject (only once, then cached). GLCM on the 2 mm grid
is much slower (time one subject first). Boruta takes several minutes per fold and repeat.

### Outputs (in `mia-result/<timestamp>/`)

- `comparison_mean_std.csv`: mean and std of Dice and HD95 per structure and model
- `statistics.csv`: paired Wilcoxon signed-rank tests over subjects (`ovr_selected` vs `ovr_all`, `multiclass_all` vs
  `ovr_all`), with mean/median difference and how many subjects got better or worse. With only 5 subjects the
  two-sided p-value can never be below 0.05; cross-validation gives 20 paired subjects.
- `selection_stability.csv/png`: how often each feature was selected per structure across folds and repeats
- `results_all.csv`: every subject, structure, metric, model, fold and repeat
- `feature_analysis/<fold>_repeat<r>/`: SHAP and Boruta tables and heatmaps, `selected_features.json`
- `<subject>_<model>_SEG.mha`: segmentations (first repeat)
- `settings.json`: features, splits, seeds and forest settings used

With `--artifacts`:

- `feature_stability.csv/png`: per feature and artifact, the correlation between its values on the clean and the
  corrupted image (brain voxels, averaged over subjects); 1 = unchanged
- `feature_quality.csv`: features ranked by stability, next to how often Boruta selected them per structure.
  A good feature is selected *and* stable
- `robustness_summary.csv`: mean Dice/HD95 of each model on clean (`none`) and corrupted images
- `robustness_statistics.csv`: Wilcoxon tests (`ovr_selected` vs `ovr_all`, ...) separately for each artifact
- `robustness_paired_changes.csv`: per subject, model, structure and metric, the change corrupted minus clean
- `slices/<subject>/`: with `--save_slices`, one image per condition with the ground-truth (green) and predicted
  (magenta) outline of `--slice_structure` (default Amygdala) for every model
- Artifact strengths are in `LEVELS` in `mialab/utilities/robustness.py`:

  | Artifact | low | high | Applied |
  |---|---|---|---|
  | `noise` | std 2.5 % of the 99th percentile | 5 % | raw images |
  | `biasfield` | coefficient 0.25 | 0.5 | raw images |
  | `blur` | 0.75 mm | 1.5 mm | raw images |
  | `motion` | 2.5 degrees / 2.5 mm | 5 degrees / 5 mm | raw images |
  | `ghosting` | 4 ghosts, intensity 0.25 | 4 ghosts, intensity 0.5 | raw images |
  | `noise_post` | std 0.1 (z-score units) | 0.2 | inside the brain, after normalization (as in `marco-robustness`) |

  `high` reproduces the single strength (and the same random draws) of the first artifact run. Each condition gets
  a fixed seed per subject, artifact, strength and repetition, so all three models see the same corrupted images.

How to read the comparison: `ovr_all` vs `ovr_selected` is the effect of feature selection (same architecture,
only the inputs differ); `multiclass_all` vs `ovr_all` is the effect of the architecture.

Note: post-processing was removed from the pipeline because `ImagePostProcessing` is still an empty placeholder.
