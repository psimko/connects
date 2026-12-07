#!/usr/bin/env python3
"""
probe_chunks.py: run the UNet on N random chunks of a large volume and report,
per chunk, the intensities and whether it found ANY nuclei. A quick check of
whether "no nuclei" comes from an empty piece of the volume or from the model.

    python probe_chunks.py --model model.pth \
        --input /home/psimko/Documents/Connects/data/CALB2_region1_x255.tif

    # more chunks, keep the ones with detections to look at in napari:
    python probe_chunks.py --model model.pth --input vol.tif --n 20 --save-dir ./probe

Only the planes of each chunk are read, so the volume is never loaded whole.
Prediction is done as in predict_volume.py (128^3 patches, sigmoid > threshold,
linear_ramp padding). By default the input is prepared as main.py trained the
model: raw intensities (no normalisation) and the patch fed in (Z, X, Y) order
(ToTensor moves the file's last axis first, then train.py's permute(0,1,3,2,4)).
--norm zscore / --axes zyx give the HOLiS pipeline's way, for its models. Chunks that are all zero (padding
outside the tissue) are skipped and redrawn. Also reports the max sigmoid
probability, so a chunk with no detections shows how close the model came.
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile
import torch
from skimage import measure

from predict_volume import UNet3D, normalize

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--model", required=True)
p.add_argument("--input", required=True, help="(Z, Y, X) tif")
p.add_argument("--n", type=int, default=10, help="number of chunks (default 10)")
p.add_argument("--size", type=int, nargs=3, default=(128, 256, 256), metavar=("Z", "Y", "X"),
               help="chunk size, cut to the volume if larger (default 128 256 256)")
p.add_argument("--patch-size", type=int, default=128)
p.add_argument("--threshold", type=float, default=0.5)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--norm", default="none", choices=["none", "zscore"],
               help="none = raw intensities, as main.py trains (default); zscore = per patch")
p.add_argument("--axes", default="zxy", choices=["zxy", "zyx"],
               help="order the patch is fed in: zxy = as main.py/train.py train (default)")
p.add_argument("--save-dir", default=None, help="save each chunk with detections, and its mask, here")
a = p.parse_args()


def predict(model, chunk, ps, thr, device, norm="none", axes="zxy"):
    """Sliding window as predict_volume.predict_chunk; returns (binary mask, prob max)."""
    pad = [(ps - ((s - ps) % ps)) % ps for s in chunk.shape]
    padded = np.pad(chunk, [(0, q) for q in pad], mode="linear_ramp")
    mask = np.zeros(padded.shape, bool)
    pmax = 0.0
    for i in range(0, padded.shape[0], ps):
        for j in range(0, padded.shape[1], ps):
            for k in range(0, padded.shape[2], ps):
                patch = padded[i:i + ps, j:j + ps, k:k + ps]
                if norm == "zscore":
                    patch = normalize(patch)
                if axes == "zxy":
                    patch = patch.transpose(0, 2, 1)
                t = torch.from_numpy(np.ascontiguousarray(patch))[None, None].to(device, dtype=torch.float32)
                with torch.no_grad():
                    prob = torch.sigmoid(model(t)).squeeze().cpu().numpy()
                if axes == "zxy":
                    prob = prob.transpose(0, 2, 1)
                pmax = max(pmax, float(prob.max()))
                m = prob > thr
                if m.all():  # predict_volume.py drops patches that come out all foreground
                    m[:] = False
                mask[i:i + ps, j:j + ps, k:k + ps] = m
    return mask[:chunk.shape[0], :chunk.shape[1], :chunk.shape[2]], pmax


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet3D().to(device)
model.load_state_dict(torch.load(a.model, map_location=device))
model.eval()

src = Path(a.input)
tif = tifffile.TiffFile(src)
series = tif.series[0]
shape = series.shape
if len(shape) != 3:
    raise SystemExit(f"expected a (Z, Y, X) tif, got shape {shape}")
pages = list(series.pages)
mm = None if len(pages) == shape[0] else tifffile.memmap(src, mode="r")
size = [min(s, n) for s, n in zip(a.size, shape)]
print(f"{src.name} {shape} {series.dtype}, device {device}, chunk {tuple(size)}, threshold {a.threshold}, "
      f"norm {a.norm}, axes {a.axes}")


def read(z0, y0, x0):
    if mm is not None:
        return np.asarray(mm[z0:z0 + size[0], y0:y0 + size[1], x0:x0 + size[2]], dtype=np.float32)
    return np.stack([pages[z].asarray()[y0:y0 + size[1], x0:x0 + size[2]]
                     for z in range(z0, z0 + size[0])]).astype(np.float32)


if a.save_dir:
    Path(a.save_dir).mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)
print(f"{'#':>2} {'z0':>5} {'y0':>5} {'x0':>5} {'min':>7} {'mean':>8} {'p99':>8} {'max':>7} "
      f"{'zero%':>6} {'prob_max':>8} {'fg_vox':>8} {'nuclei':>6}")
done, tries, hits = 0, 0, 0
while done < a.n and tries < 50 * a.n:
    tries += 1
    z0, y0, x0 = (int(rng.integers(0, n - s + 1)) for s, n in zip(size, shape))
    chunk = read(z0, y0, x0)
    if not chunk.any():
        continue
    done += 1
    mask, pmax = predict(model, chunk, a.patch_size, a.threshold, device, a.norm, a.axes)
    n_obj = int(measure.label(mask).max())
    hits += n_obj > 0
    print(f"{done:>2} {z0:>5} {y0:>5} {x0:>5} {chunk.min():>7.0f} {chunk.mean():>8.1f} "
          f"{np.percentile(chunk, 99):>8.1f} {chunk.max():>7.0f} {100 * (chunk == 0).mean():>6.1f} "
          f"{pmax:>8.3f} {int(mask.sum()):>8} {n_obj:>6}", flush=True)
    if a.save_dir and n_obj:
        stem = Path(a.save_dir) / f"{src.stem}_z{z0}_y{y0}_x{x0}"
        tifffile.imwrite(f"{stem}.tif", chunk.astype(series.dtype))
        tifffile.imwrite(f"{stem}_mask.tif", mask.astype(np.uint8) * 255)
tif.close()

if done < a.n:
    print(f"only {done} non-empty chunks found in {tries} draws: most of the volume is zero")
print(f"{hits}/{done} chunks with at least one nucleus")
