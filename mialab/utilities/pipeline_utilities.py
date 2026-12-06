"""This module contains utility classes and functions."""
import enum
import hashlib
import json
import os
import timeit
import typing as t

import numpy as np
import pymia.data.conversion as conversion
import pymia.filtering.filter as fltr
import pymia.evaluation.evaluator as eval_
import pymia.evaluation.metric as metric
import SimpleITK as sitk

import mialab.data.structure as structure
import mialab.filtering.feature_extraction as fltr_feat
import mialab.filtering.postprocessing as fltr_postp
import mialab.filtering.preprocessing as fltr_prep
import mialab.utilities.multi_processor as mproc

atlas_t1 = sitk.Image()
atlas_t2 = sitk.Image()


def load_atlas_images(directory: str):
    """Loads the T1 and T2 atlas images.

    Args:
        directory (str): The atlas data directory.
    """

    global atlas_t1
    global atlas_t2
    atlas_t1 = sitk.ReadImage(os.path.join(directory, 'mni_icbm152_t1_tal_nlin_sym_09a.nii.gz'))
    atlas_t2 = sitk.ReadImage(os.path.join(directory, 'mni_icbm152_t2_tal_nlin_sym_09a.nii.gz'))
    if not conversion.ImageProperties(atlas_t1) == conversion.ImageProperties(atlas_t2):
        raise ValueError('T1w and T2w atlas images have not the same image properties')


class FeatureImageTypes(enum.Enum):
    """Represents the feature image types."""

    ATLAS_COORD = 1
    T1w_INTENSITY = 2
    T1w_GRADIENT_INTENSITY = 3
    T2w_INTENSITY = 4
    T2w_GRADIENT_INTENSITY = 5
    T1w_RADIOMICS = 6
    T2w_RADIOMICS = 7
    T1w_FILTERS = 8
    T2w_FILTERS = 9


#: Scales (Gaussian sigma in mm) for the Gaussian and Laplacian-of-Gaussian filter features
FILTER_SIGMAS_MM = (1.0, 2.0, 4.0)
#: PyRadiomics feature classes that are texture classes (computed on a downsampled grid, see glcm_spacing)
TEXTURE_CLASSES = ('glcm', 'glrlm', 'glszm', 'gldm', 'ngtdm')


#: Labels of the ground truth: 0 background, 1 white matter, 2 grey matter, 3 hippocampus, 4 amygdala, 5 thalamus
LABELS = [0, 1, 2, 3, 4, 5]
#: Fraction of voxels per label sampled for training (sampling is restricted to the brain mask)
TRAINING_SAMPLING_PERCENTAGES = [0.0003, 0.004, 0.003, 0.04, 0.04, 0.02]


class FeatureExtractor:
    """Represents a feature extractor.

    Besides the feature matrix, it records ``img.feature_names`` (one name per column) and, for testing,
    ``img.feature_voxels`` (a boolean array in z, y, x order marking the voxels that were turned into rows).
    """

    def __init__(self, img: structure.BrainImage, **kwargs):
        """Initializes a new instance of the FeatureExtractor class.

        Args:
            img (structure.BrainImage): The image to extract features from.
        """
        self.img = img
        self.training = kwargs.get('training', True)
        self.coordinates_feature = kwargs.get('coordinates_feature', False)
        self.intensity_feature = kwargs.get('intensity_feature', False)
        self.gradient_intensity_feature = kwargs.get('gradient_intensity_feature', False)
        self.radiomics_feature = kwargs.get('radiomics_feature', False)
        self.radiomics_features = kwargs.get('radiomics_features', None)
        self.radiomics_settings = kwargs.get('radiomics_settings', None)
        self.filter_feature = kwargs.get('filter_feature', False)
        self.texture_spacing = kwargs.get('texture_spacing', 2.0)
        self.cache_dir = kwargs.get('feature_cache_dir', None)
        self.feature_names = []

    def execute(self) -> structure.BrainImage:
        """Extracts features from an image.

        Returns:
            structure.BrainImage: The image with extracted features.
        """
        t1 = self.img.images[structure.BrainImageTypes.T1w]
        t2 = self.img.images[structure.BrainImageTypes.T2w]

        if self.coordinates_feature:
            atlas_coordinates = fltr_feat.AtlasCoordinates()
            self._add(FeatureImageTypes.ATLAS_COORD, atlas_coordinates.execute(t1), ['Atlas_X', 'Atlas_Y', 'Atlas_Z'])

        if self.intensity_feature:
            self._add(FeatureImageTypes.T1w_INTENSITY, t1, ['T1w_Intensity'])
            self._add(FeatureImageTypes.T2w_INTENSITY, t2, ['T2w_Intensity'])

        if self.gradient_intensity_feature:
            self._add(FeatureImageTypes.T1w_GRADIENT_INTENSITY, sitk.GradientMagnitude(t1), ['T1w_Gradient'])
            self._add(FeatureImageTypes.T2w_GRADIENT_INTENSITY, sitk.GradientMagnitude(t2), ['T2w_Gradient'])

        if self.filter_feature:
            for key, modality, image in ((FeatureImageTypes.T1w_FILTERS, 'T1w', t1),
                                         (FeatureImageTypes.T2w_FILTERS, 'T2w', t2)):
                feature_image, names = filter_features(image)
                self._add(key, feature_image, [modality + '_' + n for n in names])

        if self.radiomics_feature:
            for key, modality, image in ((FeatureImageTypes.T1w_RADIOMICS, 'T1w', t1),
                                         (FeatureImageTypes.T2w_RADIOMICS, 'T2w', t2)):
                feature_image, names = self._radiomics(image, modality)
                self._add(key, feature_image, [modality + '_' + n for n in names])

        self.img.feature_names = list(self.feature_names)
        self._generate_feature_matrix()

        return self.img

    def _add(self, key: FeatureImageTypes, image: sitk.Image, names: t.List[str]):
        """Adds a feature image and its column names."""
        if image.GetNumberOfComponentsPerPixel() != len(names):
            raise ValueError('Number of feature names does not match the number of image components')
        self.img.feature_images[key] = image
        self.feature_names.extend(names)

    def _radiomics(self, image: sitk.Image, modality: str) -> t.Tuple[sitk.Image, t.List[str]]:
        """Computes voxel-based PyRadiomics features inside the brain mask (with an optional on-disk cache).

        First-order features are computed on the original grid. Texture features (e.g. GLCM) are computed on a
        coarser grid (``texture_spacing`` mm, default 2 mm = about 8x fewer voxels) and resampled back, because
        they are very slow at full resolution.
        """
        brain_mask = self.img.images[structure.BrainImageTypes.BrainMask]
        all_features = self.radiomics_features if self.radiomics_features is not None \
            else fltr_feat.DEFAULT_RADIOMICS_FEATURES
        settings = self.radiomics_settings if self.radiomics_settings is not None \
            else fltr_feat.DEFAULT_RADIOMICS_SETTINGS
        groups = [({k: v for k, v in all_features.items() if k not in TEXTURE_CLASSES}, None),
                  ({k: v for k, v in all_features.items() if k in TEXTURE_CLASSES}, self.texture_spacing)]

        images, names = [], []
        for features, spacing in groups:
            if not features:
                continue
            feature_image, feature_names = self._radiomics_group(image, brain_mask, modality, features, settings,
                                                                 spacing)
            images.append(feature_image)
            names.extend(feature_names)

        if len(images) == 1:
            return images[0], names
        return sitk.Compose([sitk.VectorIndexSelectionCast(im, i) for im in images
                              for i in range(im.GetNumberOfComponentsPerPixel())]), names

    def _radiomics_group(self, image, brain_mask, modality, features, settings, spacing):
        """Computes one group of radiomics features (cached), optionally on a coarser grid."""
        cache_file = None
        if self.cache_dir is not None:
            key_dict = {'features': features, 'settings': settings}
            if spacing is not None:  # keeps cache files of earlier (full-resolution) runs valid
                key_dict['spacing'] = spacing
            key = json.dumps(key_dict, sort_keys=True)
            digest = hashlib.md5(key.encode()).hexdigest()[:10]
            os.makedirs(self.cache_dir, exist_ok=True)
            cache_file = os.path.join(self.cache_dir, '{}_{}_radiomics_{}'.format(self.img.id_, modality, digest))
            if os.path.exists(cache_file + '.mha') and os.path.exists(cache_file + '.json'):
                with open(cache_file + '.json') as f:
                    names = json.load(f)
                return sitk.ReadImage(cache_file + '.mha'), names

        start = timeit.default_timer()
        work_image, work_mask = image, brain_mask
        if spacing is not None and spacing > min(image.GetSpacing()):
            work_image = resample_to_spacing(image, spacing, sitk.sitkLinear)
            work_mask = resample_to_spacing(brain_mask, spacing, sitk.sitkNearestNeighbor)

        radiomics_filter = fltr_feat.RadiomicsVoxelFeatures()
        params = fltr_feat.RadiomicsVoxelFeaturesParameters(work_mask, features, settings)
        feature_image = radiomics_filter.execute(work_image, params)
        names = list(radiomics_filter.feature_names)

        if work_image is not image:  # back to the original grid
            feature_image = sitk.Resample(feature_image, image, sitk.Transform(), sitk.sitkLinear, 0.0,
                                          feature_image.GetPixelID())
            feature_image = sitk.Mask(feature_image, sitk.Cast(brain_mask > 0, sitk.sitkUInt8))
            names = [n + '_{:g}mm'.format(spacing) for n in names]
        print('    radiomics {} {} for {} done in {:.0f} s'.format(
            modality, '+'.join(features), self.img.id_, timeit.default_timer() - start))

        if cache_file is not None:
            sitk.WriteImage(feature_image, cache_file + '.mha', True)
            with open(cache_file + '.json', 'w') as f:
                json.dump(names, f)
        return feature_image, names

    def _generate_feature_matrix(self):
        """Generates a feature matrix.

        Training: a random sample of voxels per label, restricted to the brain mask.
        Testing: all voxels inside the brain mask (voxels outside are background by definition).
        """
        brain_mask = self.img.images[structure.BrainImageTypes.BrainMask]

        if self.training:
            sample = fltr_feat.RandomizedTrainingMaskGenerator.get_mask(
                self.img.images[structure.BrainImageTypes.GroundTruth],
                LABELS,
                TRAINING_SAMPLING_PERCENTAGES,
                background_mask=brain_mask)
            selected = sitk.GetArrayFromImage(sample) > 0
        else:
            selected = sitk.GetArrayFromImage(brain_mask) > 0

        data = np.concatenate(
            [image_to_rows(image, selected) for image in self.img.feature_images.values()], axis=1)

        # labels (note that we assume to have a ground truth even for testing)
        labels = image_to_rows(self.img.images[structure.BrainImageTypes.GroundTruth], selected)

        self.img.feature_voxels = selected
        self.img.feature_matrix = (data.astype(np.float32), labels.astype(np.int16))


def filter_features(image: sitk.Image, sigmas_mm=FILTER_SIGMAS_MM) -> t.Tuple[sitk.Image, t.List[str]]:
    """Gaussian smoothing and Laplacian of Gaussian at several scales (fast, computed on the full grid)."""
    components, names = [], []
    image = sitk.Cast(image, sitk.sitkFloat32)
    for sigma in sigmas_mm:
        components.append(sitk.SmoothingRecursiveGaussian(image, sigma))
        names.append('Gaussian_{:g}mm'.format(sigma))
    for sigma in sigmas_mm:
        components.append(sitk.LaplacianRecursiveGaussian(image, sigma))
        names.append('LoG_{:g}mm'.format(sigma))
    return sitk.Compose([sitk.Cast(c, sitk.sitkFloat32) for c in components]), names


def resample_to_spacing(image: sitk.Image, spacing_mm: float, interpolator) -> sitk.Image:
    """Resamples an image to an isotropic spacing, covering the same physical extent."""
    old_spacing = np.array(image.GetSpacing())
    old_size = np.array(image.GetSize())
    new_size = [int(round(s)) for s in old_size * old_spacing / spacing_mm]
    return sitk.Resample(image, new_size, sitk.Transform(), interpolator, image.GetOrigin(),
                         [spacing_mm] * 3, image.GetDirection(), 0.0, image.GetPixelID())


def sample_training_rows(labels: np.ndarray, rng: np.random.Generator,
                         label_percentages=TRAINING_SAMPLING_PERCENTAGES, ground_truth_labels=LABELS) -> np.ndarray:
    """Picks training rows: for each label, int(count * percentage) random voxels (all rows are inside the brain).

    Same rule as RandomizedTrainingMaskGenerator with the brain mask as background mask, but seeded.
    """
    labels = labels.ravel()
    chosen = []
    for label, percentage in zip(ground_truth_labels, label_percentages):
        idx = np.flatnonzero(labels == label)
        n = int(idx.size * percentage)
        if n > 0:
            chosen.append(rng.choice(idx, size=n, replace=False))
    return np.sort(np.concatenate(chosen)) if chosen else np.array([], dtype=int)


def image_to_rows(image: sitk.Image, selected: np.ndarray) -> np.ndarray:
    """Gets the selected voxels of an image as rows (one column per image component).

    Args:
        image (sitk.Image): The (scalar or vector) image.
        selected (np.ndarray): Boolean array in z, y, x order; True marks voxels to return.

    Returns:
        np.ndarray: Array of shape (number of selected voxels, number of components).
    """
    arr = sitk.GetArrayFromImage(image)
    n_components = image.GetNumberOfComponentsPerPixel()
    if n_components == 1:
        return arr[selected].reshape(-1, 1)
    return arr[selected].reshape(-1, n_components)


def rows_to_image(values: np.ndarray, selected: np.ndarray, image_properties: conversion.ImageProperties,
                  background=0) -> sitk.Image:
    """Inverse of image_to_rows: scatters per-voxel values back into a full image.

    Args:
        values (np.ndarray): Values of shape (n_selected,) or (n_selected, n_components).
        selected (np.ndarray): Boolean array in z, y, x order that was used to select the voxels.
        image_properties (conversion.ImageProperties): Properties of the target image.
        background: Value for voxels that were not selected (a scalar or one value per component).

    Returns:
        sitk.Image: The full image.
    """
    if values.ndim == 1:
        arr = np.full(selected.shape, background, dtype=values.dtype)
    else:
        arr = np.zeros(selected.shape + (values.shape[1],), dtype=values.dtype)
        arr[...] = background
    arr[selected] = values
    image = sitk.GetImageFromArray(arr, isVector=values.ndim > 1)
    image.SetOrigin(image_properties.origin)
    image.SetSpacing(image_properties.spacing)
    image.SetDirection(image_properties.direction)
    return image


def mask_with_brain(image: sitk.Image, brain_mask: sitk.Image) -> sitk.Image:
    """Skull-strips a label image: every voxel outside the brain mask is set to background (0).

    Used on both the prediction and the ground truth before computing the metrics.
    """
    return sitk.Mask(image, sitk.Cast(brain_mask > 0, sitk.sitkUInt8))


def pre_process(id_: str, paths: dict, **kwargs) -> structure.BrainImage:
    """Loads and processes an image.

    The processing includes:

    - Registration
    - Pre-processing
    - Feature extraction

    Args:
        id_ (str): An image identifier.
        paths (dict): A dict, where the keys are an image identifier of type structure.BrainImageTypes
            and the values are paths to the images.

    Returns:
        (structure.BrainImage):
    """

    print('-' * 10, 'Processing', id_)

    # load image
    path = paths.pop(id_, '')  # the value with key id_ is the root directory of the image
    path_to_transform = paths.pop(structure.BrainImageTypes.RegistrationTransform, '')
    img = {img_key: sitk.ReadImage(path) for img_key, path in paths.items()}
    transform = sitk.ReadTransform(path_to_transform)

    # optional TorchIO artifact on the raw T1w/T2w images (robustness analysis), before any pre-processing
    artifact = kwargs.get('artifact', None)
    artifact_level = kwargs.get('artifact_level', 'high')
    artifact_repetition = kwargs.get('artifact_repetition', 0)
    if artifact:
        import mialab.utilities.robustness as robust
    if artifact and artifact not in robust.POST_NORMALIZATION_ARTIFACTS:
        for key, modality in ((structure.BrainImageTypes.T1w, 'T1w'), (structure.BrainImageTypes.T2w, 'T2w')):
            seed = robust.artifact_seed(id_, artifact, modality, artifact_level, artifact_repetition)
            img[key] = robust.apply_artifact(img[key], artifact, seed, artifact_level)
        print('    applied TorchIO artifact: {} ({}, repetition {})'.format(artifact, artifact_level,
                                                                          artifact_repetition))

    img = structure.BrainImage(id_, path, img, transform)

    # construct pipeline for brain mask registration
    # we need to perform this before the T1w and T2w pipeline because the registered mask is used for skull-stripping
    pipeline_brain_mask = fltr.FilterPipeline()
    if kwargs.get('registration_pre', False):
        pipeline_brain_mask.add_filter(fltr_prep.ImageRegistration())
        pipeline_brain_mask.set_param(fltr_prep.ImageRegistrationParameters(atlas_t1, img.transformation, True),
                                      len(pipeline_brain_mask.filters) - 1)

    # execute pipeline on the brain mask image
    img.images[structure.BrainImageTypes.BrainMask] = pipeline_brain_mask.execute(
        img.images[structure.BrainImageTypes.BrainMask])

    # construct pipeline for T1w image pre-processing
    pipeline_t1 = fltr.FilterPipeline()
    if kwargs.get('registration_pre', False):
        pipeline_t1.add_filter(fltr_prep.ImageRegistration())
        pipeline_t1.set_param(fltr_prep.ImageRegistrationParameters(atlas_t1, img.transformation),
                              len(pipeline_t1.filters) - 1)
    if kwargs.get('skullstrip_pre', False):
        pipeline_t1.add_filter(fltr_prep.SkullStripping())
        pipeline_t1.set_param(fltr_prep.SkullStrippingParameters(img.images[structure.BrainImageTypes.BrainMask]),
                              len(pipeline_t1.filters) - 1)
    if kwargs.get('normalization_pre', False):
        pipeline_t1.add_filter(fltr_prep.ImageNormalization())
        pipeline_t1.set_param(fltr_prep.ImageNormalizationParameters(
            img.images[structure.BrainImageTypes.BrainMask], kwargs.get('use_torchio', True)),
            len(pipeline_t1.filters) - 1)

    # execute pipeline on the T1w image
    img.images[structure.BrainImageTypes.T1w] = pipeline_t1.execute(img.images[structure.BrainImageTypes.T1w])

    # construct pipeline for T2w image pre-processing
    pipeline_t2 = fltr.FilterPipeline()
    if kwargs.get('registration_pre', False):
        pipeline_t2.add_filter(fltr_prep.ImageRegistration())
        pipeline_t2.set_param(fltr_prep.ImageRegistrationParameters(atlas_t2, img.transformation),
                              len(pipeline_t2.filters) - 1)
    if kwargs.get('skullstrip_pre', False):
        pipeline_t2.add_filter(fltr_prep.SkullStripping())
        pipeline_t2.set_param(fltr_prep.SkullStrippingParameters(img.images[structure.BrainImageTypes.BrainMask]),
                              len(pipeline_t2.filters) - 1)
    if kwargs.get('normalization_pre', False):
        pipeline_t2.add_filter(fltr_prep.ImageNormalization())
        pipeline_t2.set_param(fltr_prep.ImageNormalizationParameters(
            img.images[structure.BrainImageTypes.BrainMask], kwargs.get('use_torchio', True)),
            len(pipeline_t2.filters) - 1)

    # execute pipeline on the T2w image
    img.images[structure.BrainImageTypes.T2w] = pipeline_t2.execute(img.images[structure.BrainImageTypes.T2w])

    # optional post-normalization artifact (noise in z-score units inside the brain mask)
    if artifact and artifact in robust.POST_NORMALIZATION_ARTIFACTS:
        brain_mask = img.images[structure.BrainImageTypes.BrainMask]
        for key, modality in ((structure.BrainImageTypes.T1w, 'T1w'), (structure.BrainImageTypes.T2w, 'T2w')):
            seed = robust.artifact_seed(id_, artifact, modality, artifact_level, artifact_repetition)
            img.images[key] = robust.apply_artifact(img.images[key], artifact, seed, artifact_level, brain_mask)
        print('    applied TorchIO artifact after normalization: {} ({}, repetition {})'.format(
            artifact, artifact_level, artifact_repetition))

    # construct pipeline for ground truth image pre-processing
    pipeline_gt = fltr.FilterPipeline()
    if kwargs.get('registration_pre', False):
        pipeline_gt.add_filter(fltr_prep.ImageRegistration())
        pipeline_gt.set_param(fltr_prep.ImageRegistrationParameters(atlas_t1, img.transformation, True),
                              len(pipeline_gt.filters) - 1)

    # execute pipeline on the ground truth image
    img.images[structure.BrainImageTypes.GroundTruth] = pipeline_gt.execute(
        img.images[structure.BrainImageTypes.GroundTruth])

    # update image properties to atlas image properties after registration
    img.image_properties = conversion.ImageProperties(img.images[structure.BrainImageTypes.T1w])

    # extract the features
    feature_extractor = FeatureExtractor(img, **kwargs)
    img = feature_extractor.execute()

    img.feature_images = {}  # we free up memory because we only need the img.feature_matrix
    # for training of the classifier

    return img


def post_process(img: structure.BrainImage, segmentation: sitk.Image, probability: sitk.Image,
                 **kwargs) -> sitk.Image:
    """Post-processes a segmentation.

    Args:
        img (structure.BrainImage): The image.
        segmentation (sitk.Image): The segmentation (label image).
        probability (sitk.Image): The probabilities images (a vector image).

    Returns:
        sitk.Image: The post-processed image.
    """

    print('-' * 10, 'Post-processing', img.id_)

    # construct pipeline
    pipeline = fltr.FilterPipeline()
    if kwargs.get('simple_post', False):
        pipeline.add_filter(fltr_postp.ImagePostProcessing())
    if kwargs.get('crf_post', False):
        pipeline.add_filter(fltr_postp.DenseCRF())
        pipeline.set_param(fltr_postp.DenseCRFParams(img.images[structure.BrainImageTypes.T1w],
                                                     img.images[structure.BrainImageTypes.T2w],
                                                     probability), len(pipeline.filters) - 1)

    return pipeline.execute(segmentation)


def init_evaluator() -> eval_.Evaluator:
    """Initializes an evaluator.

    Returns:
        eval.Evaluator: An evaluator.
    """

    # initialize metrics: Dice, the 95th percentile Hausdorff distance (mm), precision, recall and volumes
    metrics = [metric.DiceCoefficient(), metric.HausdorffDistance(percentile=95, metric='HDRFDST95'),
               # precision/recall: does a model add false voxels or miss voxels; volumes in mm3
               metric.Precision(metric='PRECISION'), metric.Sensitivity(metric='RECALL'),
               metric.PredictionVolume(metric='VOL_PRED_MM3'), metric.ReferenceVolume(metric='VOL_GT_MM3')]

    # define the labels to evaluate
    labels = {1: 'WhiteMatter',
              2: 'GreyMatter',
              3: 'Hippocampus',
              4: 'Amygdala',
              5: 'Thalamus'
              }

    evaluator = eval_.SegmentationEvaluator(metrics, labels)
    return evaluator


def pre_process_batch(data_batch: t.Dict[structure.BrainImageTypes, structure.BrainImage],
                      pre_process_params: dict = None, multi_process: bool = True) -> t.List[structure.BrainImage]:
    """Loads and pre-processes a batch of images.

    The pre-processing includes:

    - Registration
    - Pre-processing
    - Feature extraction

    Args:
        data_batch (Dict[structure.BrainImageTypes, structure.BrainImage]): Batch of images to be processed.
        pre_process_params (dict): Pre-processing parameters.
        multi_process (bool): Whether to use the parallel processing on multiple cores or to run sequentially.

    Returns:
        List[structure.BrainImage]: A list of images.
    """
    if pre_process_params is None:
        pre_process_params = {}

    params_list = list(data_batch.items())
    if multi_process:
        images = mproc.MultiProcessor.run(pre_process, params_list, pre_process_params, mproc.PreProcessingPickleHelper)
    else:
        images = [pre_process(id_, path, **pre_process_params) for id_, path in params_list]
    return images


def post_process_batch(brain_images: t.List[structure.BrainImage], segmentations: t.List[sitk.Image],
                       probabilities: t.List[sitk.Image], post_process_params: dict = None,
                       multi_process: bool = True) -> t.List[sitk.Image]:
    """ Post-processes a batch of images.

    Args:
        brain_images (List[structure.BrainImageTypes]): Original images that were used for the prediction.
        segmentations (List[sitk.Image]): The predicted segmentation.
        probabilities (List[sitk.Image]): The prediction probabilities.
        post_process_params (dict): Post-processing parameters.
        multi_process (bool): Whether to use the parallel processing on multiple cores or to run sequentially.

    Returns:
        List[sitk.Image]: List of post-processed images
    """
    if post_process_params is None:
        post_process_params = {}

    param_list = zip(brain_images, segmentations, probabilities)
    if multi_process:
        pp_images = mproc.MultiProcessor.run(post_process, param_list, post_process_params,
                                             mproc.PostProcessingPickleHelper)
    else:
        pp_images = [post_process(img, seg, prob, **post_process_params) for img, seg, prob in param_list]
    return pp_images
