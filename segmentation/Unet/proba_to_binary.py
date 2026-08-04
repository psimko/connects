import tifffile as tiff
import numpy as np
import h5py

# Read probability map, threshold and save as a binary tif

with h5py.File('/bil/users/psimko/connects/segmentation/data/probabilities/CALB2_ROI3_probabilities.h5', 'r') as f:
    proba_map = f['exported_data'][:]  # shape will be (Z, Y, X, 2)

# take foreground channel (channel 1)
prob_foreground = proba_map[..., 0]
print(prob_foreground.dtype, prob_foreground.min(), prob_foreground.max())

binary = (prob_foreground > 0.5).astype(np.uint8) * 255

tiff.imwrite('/bil/users/psimko/connects/segmentation/data/masks/CALB2_ROI3.tif', binary)