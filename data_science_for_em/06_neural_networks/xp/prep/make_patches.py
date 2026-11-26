"""Build xp/data/patches.json: one small image patch for every candidate of the Week 5 column table.

Usage (needs hyperspy, rosettasciio, scipy):
    uv run --no-project --with hyperspy --with rosettasciio --with scipy python xp/prep/make_patches.py RAW_DIR
RAW_DIR/haadf_SFO_LAO/ holds the four files "SFO LAO_JEOL ADF1_*.dm4" from STEM-Bank-26
(Hollyer & Stach, arXiv:2610.36086, CC BY 4.0), the same files as in Week 5.

The candidates, their positions (in nm), labels and descriptors come from the Week 5 table
(../05_features_trees/xp/data/columns.json). This script only cuts the patches:
  1. load each image; stacks of 10 frames are aligned and summed as in Week 5 (same code)
  2. smooth with a Gaussian of 0.02 nm, so that every image has enough samples per patch pixel
  3. sample a square of +-HALF nm around each fitted position on a grid of STEP nm (bilinear): 16 x 16 samples
All patches have the same size in nm, so images with different pixel sizes share one input format.
Stored: the patch after standardisation (mean 0, std 1 over its own pixels), as 8 bit over +-4 std,
and the mean and the std of every patch in detector counts. Raw counts = z * std + mean.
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
HALF, STEP = 0.45, 0.06                                              # nm: 16 x 16 samples, 0.9 nm wide
NP = int(round(2 * HALF / STEP)) + 1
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


D = json.loads(W5.read_text())
pos, g, y = dec(D["pos"]).astype(float), dec(D["g"]).astype(int), dec(D["y"]).astype(int)
off = np.arange(NP) * STEP - HALF
Z = np.zeros((len(g), NP, NP), np.float32); MU = np.zeros(len(g), np.float32); SD = np.zeros(len(g), np.float32)
for i, fn in enumerate(FILES):
    s = hs.load(str(RAW / fn)); a = np.asarray(s.data, dtype=np.float32); sc = float(s.axes_manager.signal_axes[0].scale)
    if a.ndim == 3:
        a = align(a).sum(0)
    assert abs(sc - D["images"][i]["scale_nm"]) < 1e-9 and abs(a.shape[0] * sc - D["images"][i]["size_nm"][0]) < 1e-6, fn
    sm = ndi.gaussian_filter(a.astype(float), 0.02 / sc)
    rows = np.nonzero(g == i)[0]
    for r in rows:
        yy, xx = np.meshgrid((pos[r, 0] + off) / sc, (pos[r, 1] + off) / sc, indexing="ij")
        p = ndi.map_coordinates(sm, [yy, xx], order=1, mode="nearest")
        MU[r], SD[r] = p.mean(), p.std()
        Z[r] = (p - p.mean()) / p.std()
    print(f"image {'ABCD'[i]}: {a.shape}, {sc * 1000:.1f} pm/px, {len(rows)} patches; "
          f"median patch mean {np.median(MU[rows]):.3g}, median patch std {np.median(SD[rows]):.3g} counts")

q = np.clip(np.round(Z / 4 * 127.5 + 127.5), 0, 255)
print(f"patches: {Z.shape}, {NP} x {NP} samples of {STEP} nm; clipped at +-4 std: {(np.abs(Z) > 4).mean():.2e} of the pixels")
out = {"n": NP, "half_nm": HALF, "step_nm": STEP, "z": arr(q, "u1"), "mean": arr(MU), "std": arr(SD),
       "source": "STEM-Bank-26 (Hollyer & Stach 2026), folder SFO_LAO, CC BY 4.0"}
(XP / "data" / "patches.json").write_text(json.dumps(out))
print("patches.json", (XP / "data" / "patches.json").stat().st_size // 1024, "kB")
