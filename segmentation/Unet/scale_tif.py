"""
Multiply a tif volume by a factor (default 255) and save it, e.g. for a volume
whose intensities were saved in 0-1 (or 0-255 rescaled) range so it opens dark.

    python scale_tif.py /home/psimko/Documents/Connects/data/CALB2_region1.tif
    python scale_tif.py in.tif out.tif --factor 255 --dtype uint16

Output defaults to <in>_x<factor>.tif. The product is computed in float32 and
clipped to the output dtype's range (a warning says how many voxels clipped).
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst", nargs="?")
p.add_argument("--factor", type=float, default=255)
p.add_argument("--dtype", default="uint16", help="output dtype (default uint16)")
a = p.parse_args()

src = Path(a.src)
dst = Path(a.dst or src.with_name(f"{src.stem}_x{a.factor:g}{src.suffix}"))
vol = tifffile.imread(src)
print(f"{src.name}: {vol.shape} {vol.dtype} min {vol.min()} max {vol.max()}")

out = vol.astype(np.float32) * a.factor
dt = np.dtype(a.dtype)
if dt.kind in "ui":
    lo, hi = np.iinfo(dt).min, np.iinfo(dt).max
    n = int(np.count_nonzero((out < lo) | (out > hi)))
    if n:
        print(f"warning: {n} voxels outside {dt} range [{lo}, {hi}], clipped")
    out = np.clip(np.rint(out), lo, hi)
out = out.astype(dt)

tifffile.imwrite(dst, out, bigtiff=out.nbytes > 2**31)
print(f"-> {dst}: {out.dtype} min {out.min()} max {out.max()}")
