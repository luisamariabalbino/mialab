"""Robustness analysis with TorchIO image artifacts.

Two questions are answered, both on the evaluation subjects only:

1. Feature stability: which features stay (almost) the same when the image gets an artifact?
   For every feature, the Pearson correlation between its values on the clean image and on the artifact image
   (over brain voxels) is computed. 1 = unchanged, 0 = unrelated.
2. Model robustness: how much do the three models (multiclass_all, ovr_all, ovr_selected) lose when they segment
   artifact images? Models are trained on clean images only.

Artifacts are applied to the raw (native) T1w and T2w images before registration, skull stripping and
normalization, i.e. where a scanner would introduce them. The exception is ``noise_post``: Gaussian noise in
z-score units added inside the brain AFTER normalization (a controlled stress test of features and classifiers,
as in Marc's run_robustness.py). Every artifact has two strengths (``low``, ``high``) and a seed per subject,
artifact, strength and repetition, so all models see exactly the same corrupted images.
"""
import hashlib
import typing as t

import numpy as np
import pandas as pd
import SimpleITK as sitk

#: Artifact names accepted by --artifacts. All but noise_post are applied to the raw images.
ARTIFACTS = ['noise', 'biasfield', 'blur', 'motion', 'ghosting', 'noise_post']
#: Artifacts applied after normalization (inside the brain mask)
POST_NORMALIZATION_ARTIFACTS = ['noise_post']

#: Strength of each artifact per level. 'high' equals the single strength of the first artifact run.
LEVELS = {
    # Gaussian noise std as a fraction of the 99th intensity percentile of the raw image
    'noise': {'low': 0.025, 'high': 0.05},
    # TorchIO RandomBiasField coefficient
    'biasfield': {'low': 0.25, 'high': 0.5},
    # Gaussian blur standard deviation in mm
    'blur': {'low': 0.75, 'high': 1.5},
    # (max rotation in degrees, max translation in mm) of 2 simulated head movements
    'motion': {'low': (2.5, 2.5), 'high': (5.0, 5.0)},
    # (number of ghosts, ghost intensity 0-1)
    'ghosting': {'low': (4, 0.25), 'high': (4, 0.5)},
    # Gaussian noise std in z-score units, added inside the brain after normalization (Marc: 0.1 and 0.2)
    'noise_post': {'low': 0.1, 'high': 0.2},
}


def _transform(name: str, image: sitk.Image, level: str = 'high'):
    """Builds the TorchIO transform for an artifact at a given strength level."""
    import torchio as tio

    if name not in LEVELS:
        raise ValueError('Unknown artifact "{}". Choose from {}'.format(name, ARTIFACTS))
    strength = LEVELS[name][level]
    if name == 'noise':
        arr = sitk.GetArrayViewFromImage(image)
        std = strength * float(np.percentile(arr[arr > 0], 99)) if np.any(arr > 0) else 0.0
        return tio.RandomNoise(mean=0, std=(std, std))
    if name == 'noise_post':
        return tio.RandomNoise(mean=0, std=(strength, strength))
    if name == 'biasfield':
        return tio.RandomBiasField(coefficients=strength)
    if name == 'blur':
        return tio.RandomBlur(std=(strength, strength))
    if name == 'motion':
        return tio.RandomMotion(degrees=strength[0], translation=strength[1], num_transforms=2)
    if name == 'ghosting':
        return tio.RandomGhosting(num_ghosts=(strength[0], strength[0]), intensity=(strength[1], strength[1]))
    raise ValueError('Unknown artifact "{}"'.format(name))


def artifact_seed(subject_id: str, artifact: str, modality: str, level: str = 'high', repetition: int = 0) -> int:
    """A fixed seed per subject, artifact, modality, strength level and repetition."""
    key = '{}_{}_{}'.format(subject_id, artifact, modality)
    if (level, repetition) != ('high', 0):  # keeps the seeds of the first artifact run
        key += '_{}_{}'.format(level, repetition)
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


def apply_artifact(image: sitk.Image, artifact: str, seed: int, level: str = 'high',
                   mask: sitk.Image = None) -> sitk.Image:
    """Applies a TorchIO artifact to a SimpleITK image (geometry is kept).

    With a mask (used for noise_post), voxels outside the mask stay 0.
    """
    import torch
    import torchio as tio

    image_f = sitk.Cast(image, sitk.sitkFloat32)
    transform = _transform(artifact, image_f, level)
    torch.manual_seed(seed)
    out = transform(tio.ScalarImage.from_sitk(image_f)).as_sitk()
    out = sitk.Cast(out, sitk.sitkFloat32)
    out.CopyInformation(image_f)
    if artifact == 'noise':  # MR magnitude images are non-negative
        out = sitk.Clamp(out, sitk.sitkFloat32, lowerBound=0.0)
    if mask is not None:
        out = sitk.Mask(out, sitk.Cast(mask > 0, sitk.sitkUInt8))
    return out


def condition_name(artifact: str, level: str) -> str:
    """Column name of an artifact condition, e.g. noise_high."""
    return '{}_{}'.format(artifact, level)


def feature_correlations(clean: np.ndarray, corrupted: np.ndarray, feature_names: t.List[str],
                         max_voxels: int = 200000, seed: int = 0) -> pd.Series:
    """Pearson correlation per feature between clean and artifact feature values (same voxels)."""
    rng = np.random.default_rng(seed)
    n = clean.shape[0]
    idx = rng.choice(n, size=min(max_voxels, n), replace=False)
    a = clean[idx].astype(np.float64)
    b = corrupted[idx].astype(np.float64)
    a -= a.mean(axis=0)
    b -= b.mean(axis=0)
    denom = np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (a * b).sum(axis=0) / denom
    r[denom == 0] = np.nan
    return pd.Series(r, index=feature_names)


def feature_quality_table(stability: pd.DataFrame, selection: pd.DataFrame = None) -> pd.DataFrame:
    """Combines stability under artifacts with Boruta selection into one ranking.

    Args:
        stability (pd.DataFrame): mean correlation, rows = features, columns = artifacts.
        selection (pd.DataFrame): selection frequency, rows = structures, columns = features (optional).

    Returns:
        pd.DataFrame: one row per feature with its stability per artifact, the mean and worst stability,
        and how often Boruta selected it per structure, sorted by mean stability.
    """
    table = stability.copy()
    table['MEAN_STABILITY'] = stability.mean(axis=1)
    table['WORST_STABILITY'] = stability.min(axis=1)
    if selection is not None:
        for structure_name, row in selection.iterrows():
            table['SELECTED_' + structure_name] = row.reindex(table.index)
        table['SELECTED_MEAN'] = selection.mean(axis=0).reindex(table.index)
    return table.sort_values('MEAN_STABILITY', ascending=False)


def slice_with_most(label_array: np.ndarray, label: int) -> int:
    """Index (z, first array axis) of the slice with the most voxels of a label, from the ground truth only."""
    counts = (label_array == label).sum(axis=(1, 2))
    return int(np.argmax(counts))


def save_slice_figure(t1: np.ndarray, ground_truth: np.ndarray, predictions: dict, label: int, label_name: str,
                      z: int, title: str, path: str):
    """Saves one slice: T1 with the ground-truth outline (green) and each model's outline (magenta).

    Args:
        t1 (np.ndarray): T1w image array (z, y, x) as fed to the features (normalized).
        ground_truth (np.ndarray): skull-stripped ground truth (z, y, x).
        predictions (dict): model name -> predicted label array (z, y, x).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panels = [('Ground truth', None)] + list(predictions.items())
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.6))
    target = ground_truth[z] == label
    for ax, (name, pred) in zip(np.atleast_1d(axes), panels):
        ax.imshow(t1[z], cmap='gray', vmin=-2.5, vmax=2.5, origin='lower')
        if target.any():
            ax.contour(target, levels=[0.5], colors=['#4cdb3c'], linewidths=1.2)
        if pred is not None:
            predicted = pred[z] == label
            if predicted.any():
                ax.contour(predicted, levels=[0.5], colors=['#e83fd0'], linewidths=1.2)
            tp = np.count_nonzero(target & predicted)
            dice = 2 * tp / (target.sum() + predicted.sum()) if target.sum() + predicted.sum() else np.nan
            name = '{}\nslice Dice {:.2f}'.format(name, dice)
        ax.set_title(name, fontsize=11)
        ax.axis('off')
    fig.legend(handles=[Line2D([0], [0], color='#4cdb3c', label='Ground truth ' + label_name),
                        Line2D([0], [0], color='#e83fd0', label='Prediction')], loc='lower center', ncol=2)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0.06, 1, 0.92])
    fig.savefig(path, dpi=130)
    plt.close(fig)
