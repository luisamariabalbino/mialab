"""The pre-processing module contains classes for image pre-processing.

Image pre-processing aims to improve the image quality (image intensities) for subsequent pipeline steps.

Implemented steps (applied in this order by ``pipeline_utilities.pre_process``):

1. Registration: resample the native image into atlas space with the provided affine transform.
2. Skull stripping: set every voxel outside the (registered) brain mask to 0.
3. Normalization: z-score the intensities using the mean and standard deviation of the voxels
   *inside the brain mask only* (TorchIO ``ZNormalization``), so the background zeros left by
   skull stripping do not distort the statistics. The background is set back to 0 afterwards.
"""
import numpy as np
import pymia.filtering.filter as pymia_fltr
import SimpleITK as sitk

try:
    import torchio as tio
except ImportError:  # TorchIO is optional, a NumPy fallback is used if it is missing
    tio = None


class ImageNormalizationParameters(pymia_fltr.FilterParams):
    """Image normalization parameters."""

    def __init__(self, img_mask: sitk.Image = None, use_torchio: bool = True):
        """Initializes a new instance of the ImageNormalizationParameters class.

        Args:
            img_mask (sitk.Image): The brain mask. Mean and std are computed inside it only.
                If None, the whole image is used.
            use_torchio (bool): Use TorchIO's ZNormalization (True) or the NumPy implementation (False).
        """
        self.img_mask = img_mask
        self.use_torchio = use_torchio


class ImageNormalization(pymia_fltr.Filter):
    """Represents a z-score normalization filter computed inside the brain mask."""

    def __init__(self):
        """Initializes a new instance of the ImageNormalization class."""
        super().__init__()

    def execute(self, image: sitk.Image, params: ImageNormalizationParameters = None) -> sitk.Image:
        """Executes a z-score normalization on an image.

        Args:
            image (sitk.Image): The image.
            params (ImageNormalizationParameters): The parameters with the brain mask.

        Returns:
            sitk.Image: The normalized image (float32). Voxels outside the mask are 0.
        """
        mask = params.img_mask if params is not None else None
        use_torchio = params.use_torchio if params is not None else True
        image = sitk.Cast(image, sitk.sitkFloat32)

        if use_torchio and tio is not None and mask is not None:
            img_out = self._torchio_znorm(image, mask)
        else:
            img_out = self._numpy_znorm(image, mask)

        if mask is not None:
            # keep the background at exactly 0 after normalization
            img_out = sitk.Mask(img_out, sitk.Cast(mask > 0, sitk.sitkUInt8))
        return img_out

    @staticmethod
    def _torchio_znorm(image: sitk.Image, mask: sitk.Image) -> sitk.Image:
        """Z-score normalization with TorchIO, statistics computed inside the mask."""
        mask_bin = sitk.Cast(mask > 0, sitk.sitkUInt8)
        subject = tio.Subject(image=tio.ScalarImage.from_sitk(image),
                              brain=tio.LabelMap.from_sitk(mask_bin))
        transform = tio.ZNormalization(masking_method='brain')
        normalized = transform(subject)['image'].as_sitk()
        normalized = sitk.Cast(normalized, sitk.sitkFloat32)
        normalized.CopyInformation(image)
        return normalized

    @staticmethod
    def _numpy_znorm(image: sitk.Image, mask: sitk.Image = None) -> sitk.Image:
        """Z-score normalization with NumPy (fallback when TorchIO is not available)."""
        img_arr = sitk.GetArrayFromImage(image).astype(np.float32)
        if mask is not None:
            inside = sitk.GetArrayFromImage(mask) > 0
        else:
            inside = np.ones(img_arr.shape, dtype=bool)
        mean = img_arr[inside].mean()
        std = img_arr[inside].std()
        img_arr = (img_arr - mean) / (std if std > 0 else 1.0)
        img_out = sitk.GetImageFromArray(img_arr)
        img_out.CopyInformation(image)
        return img_out

    def __str__(self):
        """Gets a printable string representation.

        Returns:
            str: String representation.
        """
        return 'ImageNormalization (z-score inside brain mask):\n'


class SkullStrippingParameters(pymia_fltr.FilterParams):
    """Skull-stripping parameters."""

    def __init__(self, img_mask: sitk.Image):
        """Initializes a new instance of the SkullStrippingParameters

        Args:
            img_mask (sitk.Image): The brain mask image.
        """
        self.img_mask = img_mask


class SkullStripping(pymia_fltr.Filter):
    """Represents a skull-stripping filter."""

    def __init__(self):
        """Initializes a new instance of the SkullStripping class."""
        super().__init__()

    def execute(self, image: sitk.Image, params: SkullStrippingParameters = None) -> sitk.Image:
        """Executes a skull stripping on an image.

        Args:
            image (sitk.Image): The image.
            params (SkullStrippingParameters): The parameters with the brain mask.

        Returns:
            sitk.Image: The skull-stripped image (all voxels outside the brain mask are 0).
        """
        mask = sitk.Cast(params.img_mask > 0, sitk.sitkUInt8)
        return sitk.Mask(image, mask)

    def __str__(self):
        """Gets a printable string representation.

        Returns:
            str: String representation.
        """
        return 'SkullStripping:\n'


class ImageRegistrationParameters(pymia_fltr.FilterParams):
    """Image registration parameters."""

    def __init__(self, atlas: sitk.Image, transformation: sitk.Transform, is_ground_truth: bool = False):
        """Initializes a new instance of the ImageRegistrationParameters

        Args:
            atlas (sitk.Image): The atlas image.
            transformation (sitk.Transform): The transformation for registration.
            is_ground_truth (bool): Indicates whether the image is a label image (ground truth or brain mask),
                which needs nearest-neighbour interpolation.
        """
        self.atlas = atlas
        self.transformation = transformation
        self.is_ground_truth = is_ground_truth


class ImageRegistration(pymia_fltr.Filter):
    """Represents a registration filter that applies the provided transformation."""

    def __init__(self):
        """Initializes a new instance of the ImageRegistration class."""
        super().__init__()

    def execute(self, image: sitk.Image, params: ImageRegistrationParameters = None) -> sitk.Image:
        """Registers an image to the atlas with the provided transformation.

        Args:
            image (sitk.Image): The image.
            params (ImageRegistrationParameters): The registration parameters.

        Returns:
            sitk.Image: The registered image, on the atlas grid.
        """
        interpolator = sitk.sitkNearestNeighbor if params.is_ground_truth else sitk.sitkLinear
        return sitk.Resample(image, params.atlas, params.transformation, interpolator, 0.0,
                             image.GetPixelID())

    def __str__(self):
        """Gets a printable string representation.

        Returns:
            str: String representation.
        """
        return 'ImageRegistration:\n'
