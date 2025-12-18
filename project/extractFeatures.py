from skimage.feature import hog
from skimage.feature import hog, local_binary_pattern
import cv2
import numpy as np

def extract_features(img):
    
    img = cv2.resize(img, (128, 128))

    #HOG features (HOG = Shape)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) # We did so as HOG works on single-channel images
    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=True,
        visualize=False
    )

    radius = 1
    n_points = 8 * radius
    METHOD = 'uniform'
    lbp = local_binary_pattern(gray, n_points, radius, METHOD)
    n_bins = int(lbp.max() + 1)
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    lbp_hist = lbp_hist.astype("float")
    lbp_hist /= lbp_hist.sum()

    #Color Histogram
    hist = cv2.calcHist(
        [img],
        [0, 1, 2], 
        None,
        [8, 8, 8],
        [0, 256, 0, 256, 0, 256]
    ).flatten()

    #Normalize
    hist = hist / np.sum(hist)
    return np.hstack([hog_features,lbp_hist ,hist])


