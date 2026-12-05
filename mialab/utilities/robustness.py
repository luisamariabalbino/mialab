"""Robustness analysis with TorchIO image artifacts.

Two questions are answered, both on the evaluation subjects only:

1. Feature stability: which features stay (almost) the same when the image gets an artifact?
   For every feature, the Pearson correlation between its values on the clean image and on the artifact image
   (over brain voxels) is computed. 1 = unchanged, 0 = unrelated.
2. Model robustness: how much do the three models (multiclass_all, ovr_all, ovr_selected) lose when they segment
   artifact images? Models are trained on clean images only.

Artifacts are applied to the raw (native) T1w and T2w images before registration, skull stripping and
normalization, i.e. where a scanner would introduce them. Every artifact has a fixed strength and a fixed seed
per subject, so all models see exactly the same corrupted images.
"""
import hashlib
import typing as t

import numpy as np
import pandas as pd
import SimpleITK as sitk

#: Artifact names accepted by --artifacts
ARTIFACTS = ['noise', 'biasfield', 'blur', 'motion', 'ghosting']

#: Strength of each artifact (kept fixed so results are comparable)
NOISE_STD_FRACTION = 0.05  # Gaussian noise std = 5 % of the 99th intensity percentile of the image
BIAS_FIELD_COEFFICIENT = 0.5  # TorchIO RandomBiasField coefficient
BLUR_STD_MM = 1.5  # Gaussian blur standard deviation in mm
MOTION_DEGREES = 5.0  # max rotation of the simulated head movements
MOTION_TRANSLATION_MM = 5.0  # max translation of the simulated head movements
GHOSTING_NUM = 4  # number of ghosts
GHOSTING_INTENSITY = 0.5  # ghost intensity (0-1)


def _transform(name: str, image: sitk.Image):
    """Builds the TorchIO transform for an artifact with fixed strength."""
    import torchio as tio

    if name == 'noise':
        arr = sitk.GetArrayViewFromImage(image)
        std = NOISE_STD_FRACTION * float(np.percentile(arr[arr > 0], 99)) if np.any(arr > 0) else 0.0
        return tio.RandomNoise(mean=0, std=(std, std))
    if name == 'biasfield':
        return tio.RandomBiasField(coefficients=BIAS_FIELD_COEFFICIENT)
    if name == 'blur':
        return tio.RandomBlur(std=(BLUR_STD_MM, BLUR_STD_MM))
    if name == 'motion':
        return tio.RandomMotion(degrees=MOTION_DEGREES, translation=MOTION_TRANSLATION_MM, num_transforms=2)
    if name == 'ghosting':
        return tio.RandomGhosting(num_ghosts=(GHOSTING_NUM, GHOSTING_NUM),
                                  intensity=(GHOSTING_INTENSITY, GHOSTING_INTENSITY))
    raise ValueError('Unknown artifact "{}". Choose from {}'.format(name, ARTIFACTS))


def artifact_seed(subject_id: str, artifact: str, modality: str) -> int:
    """A fixed seed per subject, artifact and modality."""
    return int(hashlib.md5('{}_{}_{}'.format(subject_id, artifact, modality).encode()).hexdigest()[:8], 16)


def apply_artifact(image: sitk.Image, artifact: str, seed: int) -> sitk.Image:
    """Applies a TorchIO artifact to a SimpleITK image (geometry is kept)."""
    import torch
    import torchio as tio

    image_f = sitk.Cast(image, sitk.sitkFloat32)
    transform = _transform(artifact, image_f)
    torch.manual_seed(seed)
    out = transform(tio.ScalarImage.from_sitk(image_f)).as_sitk()
    out = sitk.Cast(out, sitk.sitkFloat32)
    out.CopyInformation(image_f)
    if artifact == 'noise':  # MR magnitude images are non-negative
        out = sitk.Clamp(out, sitk.sitkFloat32, lowerBound=0.0)
    return out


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
