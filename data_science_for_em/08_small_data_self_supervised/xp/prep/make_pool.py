"""Build the pool of unlabelled images of Week 8: ADF-STEM images of oxide films from STEM-Bank-26, on the grid of Week 7.

Usage (needs hyperspy, rosettasciio, scipy):
    uv run --no-project --with hyperspy --with rosettasciio --with scipy python xp/prep/make_pool.py RAW_DIR OUT.npz
RAW_DIR holds four folders with files from STEM-Bank-26 (Hollyer & Stach, arXiv:2610.36086, CC BY 4.0):
    hf buckets sync hf://buckets/ghollyer/STEM-Bank-26/data/SFO_LAO RAW_DIR/SFO_LAO --include "*ADF*.dm4" \
        --exclude "*Aligned*" --exclude "*Workspace*" --exclude "*STEM (*" --exclude "*SI data*"
    hf buckets sync hf://buckets/ghollyer/STEM-Bank-26/data/SFO_GdScO/072523 RAW_DIR/SFO_GdScO --include "SFO*ADF*.dm4" --exclude "*Workspace*"
    hf buckets sync hf://buckets/ghollyer/STEM-Bank-26/data/04292024-LSAT RAW_DIR/LSAT_0429 --include "SFO2.5@LSAT_ADF_*.dm4" --exclude "*SI data*"
    hf buckets sync "hf://buckets/ghollyer/STEM-Bank-26/data/SFO2.5@LSAT" RAW_DIR/SFO25_LSAT --include "ADF_*MX_*.dm3" --exclude "*Focus*"
The file names say: the same Sr-Fe oxide film (SFO) on three substrates: LaAlO3 (LAO, the specimen of Weeks 5 to 7),
GdScO3 and LSAT. Nobody labelled these images.

Steps for each image (the same as xp/prep/make_images.py of Week 7):
  1. load; stacks are aligned and summed
  2. keep the image when its pixel is PIX_MAX nm or smaller (atomic resolution) and its field of view is FOV_MIN nm or larger
  3. sample on the square grid of GRID nm (20 pm); standardise with its own mean and standard deviation; store as 8 bit over +-4 std
  4. candidates: the local maxima of the column finder of Week 5 (no fit, no labels)
The four labelled images A to D of Weeks 5 to 7 are left out; image E of Week 7 is in the pool.
"""
import sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import hyperspy.api as hs

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
GRID, PIX_MAX, FOV_MIN = 0.02, 0.026, 4.0
LABELLED = ["SFO LAO_JEOL ADF1_200kV_20MX_0006.dm4", "SFO LAO_JEOL ADF1_200kV_20MX_0019.dm4",
            "SFO LAO_JEOL ADF1_200kV_25MX_0002.dm4", "SFO LAO_JEOL ADF1_20M_01.dm4"]
GROUPS = {"SFO_LAO": "SFO / LaAlO3", "SFO_GdScO": "SFO / GdScO3", "LSAT_0429": "SFO / LSAT", "SFO25_LSAT": "SFO / LSAT"}


def shift_of(a, b, m=24):
    c = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real)
    cy, cx = c.shape[0] // 2, c.shape[1] // 2
    w = c[cy - m:cy + m + 1, cx - m:cx + m + 1]
    i = np.unravel_index(np.argmax(w), w.shape)
    return int(i[0] - m), int(i[1] - m)


def align(st):
    sh, prev = [(0, 0)], st[0].astype(float)
    for f in st[1:]:
        s0 = shift_of(ndi.gaussian_filter(prev, 2), ndi.gaussian_filter(f.astype(float), 2))
        sh.append((sh[-1][0] + s0[0], sh[-1][1] + s0[1])); prev = f.astype(float)
    m = max(max(abs(a), abs(b)) for a, b in sh) + 1
    return np.stack([np.roll(f.astype(float), s, (0, 1))[m:-m, m:-m] for f, s in zip(st, sh)])


def find(img, scale=GRID, sig_nm=0.04, dmin_nm=0.12, thr=0.04):
    """The column finder of Week 5 (step 3): local maxima of the smoothed image above a threshold."""
    sm = ndi.gaussian_filter(img, sig_nm / scale)
    d = sm - ndi.gaussian_filter(img, 0.8 / scale)
    w = int(round(dmin_nm / scale))
    pk = (d == ndi.maximum_filter(d, size=2 * w + 1)) & (d > thr * np.percentile(d, 99.5))
    y, x = np.nonzero(pk); b = 26                                      # 0.52 nm from the border: room for a rotated patch
    k = (y > b) & (y < img.shape[0] - b) & (x > b) & (x < img.shape[1] - b)
    return np.stack([y[k], x[k]], 1).astype(np.float32)


imgs, cands, meta = [], [], []
for folder, group in GROUPS.items():
    for fn in sorted((RAW / folder).rglob("*.dm[34]")):
        if fn.name in LABELLED:
            continue
        try:
            s = hs.load(str(fn)); a = np.asarray(s.data, dtype=np.float32)
            ax = s.axes_manager.signal_axes if s.axes_manager.signal_dimension == 2 else s.axes_manager.navigation_axes
            ax = s.axes_manager.signal_axes[0]; sc = float(ax.scale); un = str(ax.units)
        except Exception as e:
            print(f"skip (cannot read)   {folder}/{fn.name}: {e}"); continue
        if un in ("µm", "um", "µm"):
            sc *= 1000
        elif un != "nm":
            print(f"skip (units {un!r})   {folder}/{fn.name}"); continue
        if a.ndim == 3:
            a = align(a).sum(0)
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            print(f"skip (shape {a.shape}) {folder}/{fn.name}"); continue
        fov = a.shape[0] * sc
        if sc > PIX_MAX or fov < FOV_MIN:
            print(f"skip ({sc * 1000:6.1f} pm/px, {fov:6.1f} nm) {folder}/{fn.name}"); continue
        n = int(np.floor(fov / GRID))
        sm = ndi.gaussian_filter(a.astype(float), 0.5 * GRID / sc)
        c = (np.arange(n) + 0.5) * GRID / sc - 0.5
        yy, xx = np.meshgrid(c, c, indexing="ij")
        g = ndi.map_coordinates(sm, [yy, xx], order=1, mode="nearest")
        z = (g - g.mean()) / g.std()
        q = np.clip(np.round(z / 4 * 127.5 + 127.5), 0, 255).astype(np.uint8)
        p = find((q.astype(np.float32) - 127.5) / 127.5 * 4)
        print(f"keep {len(imgs):3d}  {sc * 1000:5.1f} pm/px  {n:4d} px ({fov:5.1f} nm)  {len(p):5d} candidates  {group:13s} {folder}/{fn.name}")
        imgs.append(q); cands.append(p); meta.append((folder, fn.name, group, sc * 1000, n, len(p)))
np.savez_compressed(OUT, **{f"img{i}": q for i, q in enumerate(imgs)}, **{f"pos{i}": p for i, p in enumerate(cands)},
                    meta=np.array(meta, dtype=object))
tot = sum(len(p) for p in cands)
print(f"pool: {len(imgs)} images, {tot} candidates, {sum(m[4] ** 2 for m in meta) * GRID ** 2 / 1e6:.4f} µm^2")
for g in sorted(set(m[2] for m in meta)):
    k = [m for m in meta if m[2] == g]
    print(f"  {g}: {len(k)} images, {sum(m[5] for m in k)} candidates")
