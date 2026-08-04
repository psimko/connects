import tifffile as tiff

# Read and resave as regular TIFF
vol = tiff.imread('/bil/users/psimko/connects/segmentation/data/CALB2_ROI5.tif')
tiff.imwrite('/bil/users/psimko/connects/segmentation/data/CALB2_ROI5_regular.tif', vol, bigtiff=False)