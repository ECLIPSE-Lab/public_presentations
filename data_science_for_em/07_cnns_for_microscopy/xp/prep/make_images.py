"""Build xp/data/images.json: the four HAADF-STEM images of Weeks 5 and 6 on one grid, with a label for every pixel.

Usage (needs hyperspy, rosettasciio, scipy):
    uv run --no-project --with hyperspy --with rosettasciio --with scipy python xp/prep/make_images.py RAW_DIR
RAW_DIR/haadf_SFO_LAO/ holds the files "SFO LAO_JEOL ADF1_*.dm4" from STEM-Bank-26
(Hollyer & Stach, arXiv:2610.36086, CC BY 4.0), the same files as in Weeks 5 and 6, and one more
image of the same specimen (..._20MX_0100.dm4) that has no labels: image E.

Steps for each image:
  1. load; stacks of 10 frames are aligned and summed as in Week 5 (same code)
  2. sample on a square grid of GRID nm (20 pm) for all images: smooth with a Gaussian of GRID / 2, then bilinear
  3. standardise the image with its own mean and standard deviation; store as 8 bit over +-4 std
  4. labels from the Week 5 column table (../05_features_trees/xp/data/columns.json):
       1 = substrate column, 2 = film column: a disc of radius R_COL nm around each fitted position
       0 = background: all other pixels (the noise maxima of the amorphous layer are background)
       255 = no label: closer than EDGE nm to the image border, or closer than R_IGN nm to a candidate without a label
All networks, figures, explainers and the notebook use the stored 8-bit images: value = (byte - 127.5) / 127.5 * 4.
"""
import base64, json, sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import hyperspy.api as hs

RAW = Path(sys.argv[1]) / "haadf_SFO_LAO"
XP = Path(__file__).resolve().parents[1]
W5 = XP.parents[1] / "05_features_trees" / "xp" / "data" / "columns.json"
FILES = ["SFO LAO_JEOL ADF1_200kV_20MX_0006.dm4", "SFO LAO_JEOL ADF1_200kV_20MX_0019.dm4",
         "SFO LAO_JEOL ADF1_200kV_25MX_0002.dm4", "SFO LAO_JEOL ADF1_20M_01.dm4"]
EXTRA = "SFO LAO_JEOL ADF1_200kV_20MX_0100.dm4"
GRID, R_COL, R_IGN, EDGE = 0.02, 0.07, 0.12, 0.45                       # nm
DT = {"f4": "<f4", "u1": "u1", "u2": "<u2", "i2": "<i2"}


def dec(v):
    return np.frombuffer(base64.b64decode(v["b64"]), DT[v["dtype"]]).reshape(v["shape"])


def arr(a, dtype="f4"):
    a = np.ascontiguousarray(np.asarray(a).astype(DT[dtype]))
    return {"shape": list(a.shape), "dtype": dtype, "b64": base64.b64encode(a.tobytes()).decode()}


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


def regrid(fn):
    s = hs.load(str(RAW / fn)); a = np.asarray(s.data, dtype=np.float32); sc = float(s.axes_manager.signal_axes[0].scale)
    if a.ndim == 3:
        a = align(a).sum(0)
    n = int(np.floor(a.shape[0] * sc / GRID))
    sm = ndi.gaussian_filter(a.astype(float), 0.5 * GRID / sc)
    c = (np.arange(n) + 0.5) * GRID / sc - 0.5                           # centre of grid pixel k is at (k + 0.5) GRID nm
    yy, xx = np.meshgrid(c, c, indexing="ij")
    g = ndi.map_coordinates(sm, [yy, xx], order=1, mode="nearest")
    z = (g - g.mean()) / g.std()
    return a.shape, sc, np.clip(np.round(z / 4 * 127.5 + 127.5), 0, 255).astype(np.uint8), float((np.abs(z) > 4).mean())


D = json.loads(W5.read_text())
pos, g, y = dec(D["pos"]).astype(float), dec(D["g"]).astype(int), dec(D["y"]).astype(int)
images = []
for i, fn in enumerate(FILES):
    shape, sc, q, clip = regrid(fn)
    assert abs(sc - D["images"][i]["scale_nm"]) < 1e-9 and abs(shape[0] * sc - D["images"][i]["size_nm"][0]) < 1e-6, fn
    n = q.shape[0]; rows = np.nonzero(g == i)[0]
    p = pos[rows] / GRID - 0.5                                           # fitted positions in grid pixels (row, column)
    yy, xx = np.mgrid[:n, :n]
    mask = np.zeros((n, n), np.uint8)
    for r, (py, px) in zip(rows, p):                                      # columns with a label
        if y[r] in (0, 1):
            mask[(yy - py) ** 2 + (xx - px) ** 2 <= (R_COL / GRID) ** 2] = y[r] + 1
    e = int(round(EDGE / GRID))
    ign = np.ones((n, n), bool); ign[e:n - e, e:n - e] = False
    for r, (py, px) in zip(rows, p):
        if y[r] < 0:
            ign |= (yy - py) ** 2 + (xx - px) ** 2 <= (R_IGN / GRID) ** 2
    mask[ign] = 255
    v = mask != 255
    frac = [float((mask[v] == c).mean()) for c in range(3)]
    print(f"image {'ABCD'[i]}: raw {shape}, {sc * 1000:.1f} pm/px -> {n} x {n} px of {GRID * 1000:.0f} pm ({n * GRID:.2f} nm); clipped {clip:.1e}; "
          f"labelled pixels {v.mean():.3f}; background / substrate / film: {frac[0]:.3f} / {frac[1]:.3f} / {frac[2]:.3f}; "
          f"columns substrate {int((y[rows] == 0).sum())}, film {int((y[rows] == 1).sum())}, no column {int((y[rows] == 2).sum())}, no label {int((y[rows] < 0).sum())}")
    images.append({"name": "ABCD"[i], "file": fn, "raw_pm": sc * 1000, "n": n, "zones": D["images"][i]["zones"],
                   "img": arr(q, "u1"), "mask": arr(mask, "u1"), "rows": arr(rows, "u2"), "pos": arr(p), "y": arr(y[rows], "i2")})
shape, sc, q, clip = regrid(EXTRA)
print(f"image E (no labels): raw {shape}, {sc * 1000:.1f} pm/px -> {q.shape[0]} px")
images.append({"name": "E", "file": EXTRA, "raw_pm": sc * 1000, "n": q.shape[0], "img": arr(q, "u1")})
tot = np.concatenate([dec(im["mask"]).ravel() for im in images[:4]]); tot = tot[tot != 255]
print(f"all four images: {len(tot)} labelled pixels; background {np.mean(tot == 0):.4f}, substrate column {np.mean(tot == 1):.4f}, film column {np.mean(tot == 2):.4f}")
out = {"grid_nm": GRID, "r_col_nm": R_COL, "classes": ["background", "substrate column", "film column"], "images": images,
       "source": "STEM-Bank-26 (Hollyer & Stach 2026), folder SFO_LAO, CC BY 4.0"}
(XP / "data" / "images.json").write_text(json.dumps(out))
print("images.json", (XP / "data" / "images.json").stat().st_size // 1024, "kB")
