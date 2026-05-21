from skimage.filters import median, threshold_otsu, gaussian
from skimage.morphology import white_tophat,disk,black_tophat
import numpy as np


def cellprofiler_pipeline_single(img, sz=8, th=None):
    """
    Process an image using a pipeline inspired by CellProfiler.

    Parameters:
    - img: Input image (2D numpy array).
    - sz: Size of the structuring element for the top-hat transform (default: 8).
    - th: Threshold value for binarization. If None, Otsu's method is used (default: None).

    Returns:
    - tophat: Processed image after background subtraction and top-hat transform.
    """
    # 1. Normalize the image to the range [0, 255]
    img = (img - img.min()) / (img.max() - img.min()) * 255.

    # 2. Estimate the background using a median filter
    bg = median(img.astype(np.uint8), footprint=np.ones((100, 100))).astype(np.float32)  # Use `footprint` instead of `selem`

    # 3. Compute the difference between the image and the background
    diff = img - bg
    diff[diff < 0] = 0.  # Keep only positive differences

    # 4. Determine the threshold using Otsu's method if not provided
    if th is None:
        th = threshold_otsu(diff)

    # 5. Apply a white top-hat transform to enhance small bright features
    tophat = white_tophat(diff, footprint=disk(sz))  # Use `footprint` instead of `selem`

    return tophat

def cellprofiler_pipeline(pre, post, sz=8, th=None):
    """
    Process a set of pre- and post-images using the CellProfiler pipeline.

    Parameters:
    - pre: List of pre-images (2D numpy arrays).
    - post: List of post-images (2D numpy arrays).
    - sz: Size of the structuring element for the top-hat transform (default: 8).
    - th: Threshold value for binarization. If None, Otsu's method is used (default: None).

    Returns:
    - result: Processed image after combining pre- and post-processing.
    """
    pre_process = np.zeros_like(pre[0])
    post_process = np.zeros_like(post[0])

    # Process pre-images
    for p in pre:
        pre_process += cellprofiler_pipeline_single(p, sz, th)

    # Process post-images
    for p in post:
        post_process += cellprofiler_pipeline_single(p, sz, th)

    # Combine pre- and post-processing results
    result = pre_process + post_process
    return result
    


