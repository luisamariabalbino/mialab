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

## luisa-branch: brain-mask evaluation, PyRadiomics, TorchIO, SHAP and Boruta

What changed compared to `main`:

| Step | What it does now |
|---|---|
| Registration | Applies the provided affine transform (`sitk.Resample`); nearest-neighbour for labels and brain mask |
| Skull stripping | Sets every voxel outside the registered brain mask to 0 |
| Normalization | Z-score with mean and std computed **inside the brain mask only** (TorchIO `ZNormalization`); background stays 0 |
| Features | Atlas X/Y/Z, T1 and T2 intensity, T1 and T2 gradient, PyRadiomics voxel features for T1 and T2 (first-order by default) |
| Training sampling | Random voxels per label, restricted to the brain mask |
| Feature analysis | SHAP per structure (multiclass forest) and Boruta per structure (structure vs rest, repeated over seeds, with a random-noise control) |
| Models | `multiclass_all` (baseline), `ovr_all` (one forest per class, all features), `ovr_selected` (one forest per class, each structure uses its Boruta-selected features) |
| Evaluation | Dice and HD95; prediction **and** ground truth are skull-stripped with the brain mask before the metrics |

### Install

```bash
pip install -r requirements.txt   # installs PyRadiomics from GitHub (the PyPI release does not build on recent Python)
```

### Run

```bash
# develop on validation subjects held out from data/train (same 5 as Mario's experiments);
# they are excluded from training and evaluated instead of data/test
python pipeline.py --validation_subjects 100307 100408 105014 113619 114419
# full defaults
python pipeline.py
```

Useful options: `--no_radiomics`, `--glcm` (adds GLCM texture features; very slow, roughly hours per subject),
`--cache_dir` (radiomics maps are cached here, so only the first run is slow), `--boruta_seeds 42 7 21`,
`--n_per_class 500`, `--skip_selection`.

### Outputs (in `mia-result/<timestamp>/`)

- `comparison_mean.csv`: mean Dice and HD95 per structure for the three models
- `results_<model>.csv`, `results_summary_<model>.csv`: per subject and summary results
- `feature_analysis/shap_importance.csv`, `shap_relative_importance.png`
- `feature_analysis/boruta_confirmation_rates.csv`, `boruta_confirmation_rates.png`, `selected_features.json`
- `<subject>_<model>_SEG.mha`: segmentations
- `settings.json`: features, seeds and forest settings used

How to read the comparison: `ovr_all` vs `ovr_selected` is the effect of feature selection (same architecture,
only the inputs differ); `multiclass_all` vs `ovr_all` is the effect of the architecture.

Note: post-processing was removed from the pipeline because `ImagePostProcessing` is still an empty placeholder.
