"""
Cut one chunk out of a large (Z, Y, X) tif without loading the whole volume,
e.g. to test the segmentation net on a small piece.

    python extract_chunk.py /home/psimko/Documents/Connects/segmentation/out/CALB2_region1_x255.tif
    python extract_chunk.py in.tif out.tif --size 256 256 256 --start 0 3000 3500

--start defaults to the volume centre. A size larger than the volume along an
axis is cut to the volume (e.g. Z 151 -> the full 151 planes). Output defaults
to <in>_chunk_z<z>_y<y>_x<x>.tif.
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst", nargs="?")
p.add_argument("--size", type=int, nargs=3, default=(256, 256, 256), metavar=("Z", "Y", "X"))
p.add_argument("--start", type=int, nargs=3, default=None, metavar=("Z", "Y", "X"))
a = p.parse_args()

src = Path(a.src)
with tifffile.TiffFile(src) as tif:
    series = tif.series[0]
    shape = series.shape
    size = [min(s, n) for s, n in zip(a.size, shape)]
    start = a.start or [(n - s) // 2 for s, n in zip(size, shape)]
    start = [max(0, min(st, n - s)) for st, s, n in zip(start, size, shape)]
    z0, y0, x0 = start
    pages = list(series.pages)
    if len(pages) == shape[0]:  # one page per plane: read only the planes needed
        chunk = np.stack([pages[z].asarray()[y0:y0 + size[1], x0:x0 + size[2]]
                          for z in range(z0, z0 + size[0])])
    else:
        mm = tifffile.memmap(src, mode="r")
        chunk = np.array(mm[z0:z0 + size[0], y0:y0 + size[1], x0:x0 + size[2]])

dst = Path(a.dst or src.with_name(f"{src.stem}_chunk_z{z0}_y{y0}_x{x0}.tif"))
tifffile.imwrite(dst, chunk)
print(f"{src.name} {shape} -> {dst.name} {chunk.shape} {chunk.dtype} "
      f"start (z, y, x) {tuple(start)}, min {chunk.min()} max {chunk.max()}")
