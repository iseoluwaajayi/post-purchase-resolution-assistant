import numpy as np
from skimage.feature import hog

def image_to_hog(img):
    img = img.convert("L").resize((128, 128))
    return hog(
        np.asarray(img),
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )
