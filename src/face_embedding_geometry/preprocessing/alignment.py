"""IJB-C five-point image alignment."""

import cv2
import numpy as np
from skimage import transform


def face_align_landmark(img, landmark, image_size=(112, 112), method="similar"):
    transform_class = transform.AffineTransform if method == "affine" else transform.SimilarityTransform
    src = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.729904, 92.2041]], dtype=np.float32)

    if image_size[0] != 112 or image_size[1] != 112:
        scale_x = image_size[0] / 112.0
        scale_y = image_size[1] / 112.0
        src = src * [scale_x, scale_y]

    if hasattr(transform_class, "from_estimate"):
        tform = transform_class.from_estimate(landmark, src)
        if not tform:
            raise ValueError(f"Failed to estimate {method} face alignment transform")
    else:  # Compatibility with scikit-image versions before from_estimate.
        tform = transform_class()
        if not tform.estimate(landmark, src):
            raise ValueError(f"Failed to estimate {method} face alignment transform")
    # ndimage = transform.warp(img, tform.inverse, output_shape=image_size)
    # ndimage = (ndimage * 255).astype(np.uint8)
    M = tform.params[0:2, :]
    ndimage = cv2.warpAffine(img, M, image_size, borderValue=0.0)
    if len(ndimage.shape) == 2:
        ndimage = np.stack([ndimage, ndimage, ndimage], -1)
    else:
        ndimage = cv2.cvtColor(ndimage, cv2.COLOR_BGR2RGB)
    return ndimage
