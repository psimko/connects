"""
Multiply a tif volume by a factor (default 255) and save it, e.g. for a volume
whose intensities were saved in 0-1 (or 0-255 rescaled) range so it opens dark.

    python scale_tif.py /home/psimko/Documents/Connects/data/CALB2_region1.tif
    python scale_tif.py in.tif out.tif --factor 255 --dtype uint16

Output defaults to <in>_x<factor>.tif. Works one z-plane at a time, so memory
stays at a few planes even for volumes larger than RAM. Each plane is computed
in float32 and clipped to the output dtype's range (a warning says how many
voxels clipped).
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
dt = np.dtype(a.dtype)
lo, hi = (np.iinfo(dt).min, np.iinfo(dt).max) if dt.kind in "ui" else (None, None)

with tifffile.TiffFile(src) as tif:
    series = tif.series[0]
    shape = series.shape
    pages = list(series.pages)
    if len(pages) == shape[0]:
        get = lambda i: pages[i].asarray()
    else:  # one page holding the whole volume: read it via a memory map
        mm = tifffile.memmap(src, mode="r")
        get = lambda i: mm[i]
    print(f"{src.name}: {shape} {series.dtype}, {shape[0]} planes")

    stats = dict(clipped=0, imin=np.inf, imax=-np.inf, omin=np.inf, omax=-np.inf)

    def planes():
        for i in range(shape[0]):
            v = get(i)
            stats["imin"], stats["imax"] = min(stats["imin"], v.min()), max(stats["imax"], v.max())
            out = v.astype(np.float32) * a.factor
            if lo is not None:
                stats["clipped"] += int(np.count_nonzero((out < lo) | (out > hi)))
                out = np.clip(np.rint(out), lo, hi)
            out = out.astype(dt)
            stats["omin"], stats["omax"] = min(stats["omin"], out.min()), max(stats["omax"], out.max())
            if i % 20 == 0:
                print(f"  plane {i}/{shape[0]}", flush=True)
            yield out

    nbytes = int(np.prod(shape)) * dt.itemsize
    tifffile.imwrite(dst, planes(), shape=shape, dtype=dt, bigtiff=nbytes > 2**31)

if stats["clipped"]:
    print(f"warning: {stats['clipped']} voxels outside {dt} range [{lo}, {hi}], clipped")
print(f"input min {stats['imin']} max {stats['imax']}")
print(f"-> {dst}: {dt} min {stats['omin']} max {stats['omax']}")
