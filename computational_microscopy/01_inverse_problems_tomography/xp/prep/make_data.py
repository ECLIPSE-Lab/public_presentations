"""Write the data files of the explainers from the open AET data set (particle MEA-1, NiPdPt).

Usage:
  git clone --depth 1 https://github.com/AET-MEA-HEA/Supplementary-Data-Codes /path/to/aet
  uv run --no-project --with numpy --with scipy --with pillow python xp/prep/make_data.py /path/to/aet

Output
  xp/data/tomo.json     : one slice of the particle for the 2D explainers
                          theta (deg), sino (measured row of every projection), pub (published reconstruction, same slice),
                          obj (the same slice built from the traced atom positions: the object with a known answer)
  xp/data/atoms.json    : the traced atom positions (Angstrom) and types (1 Ni, 2 Pd, 3 Pt)
  img/tilt_montage.png  : the measured tilt series, one tile for each tilt angle
  img/vol_xz.png        : slices of the published 3D reconstruction that contain the beam direction
  img/vol_xy.png        : slices of the published 3D reconstruction perpendicular to the beam
The script prints the numbers that the speaker notes quote.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aet  # noqa: E402

XP = Path(__file__).resolve().parents[1]
IMG = XP.parent / "img"
NAME = "MEA1"


def enc(a, dtype):
    a = np.ascontiguousarray(a, dtype={"f4": "<f4", "u2": "<u2", "u1": "u1"}[dtype])
    return {"shape": list(a.shape), "dtype": dtype, "b64": base64.b64encode(a.tobytes()).decode()}


def montage(tiles, cols, path):
    n = tiles[0].shape[0]
    rows = int(np.ceil(len(tiles) / cols))
    out = np.zeros((rows * n, cols * n), np.uint8)
    for i, t in enumerate(tiles):
        out[(i // cols) * n:(i // cols + 1) * n, (i % cols) * n:(i % cols + 1) * n] = t
    Image.fromarray(out).save(path, optimize=True)
    print(f"  {path.name}: {len(tiles)} tiles of {n} px, {cols} columns, {path.stat().st_size / 1e6:.2f} MB")
    return {"tile": n, "cols": cols, "count": len(tiles)}


def main(repo):
    d = aet.load(repo, NAME)
    n = d["rec"].shape[0]
    theta = d["theta"]
    # The first and the last two images repeat the 0 degree view (check for beam damage). Use each tilt once.
    use = np.arange(1, len(theta) - 2)
    use = use[np.argsort(theta[use])]
    th = theta[use]
    print(f"{NAME}: {len(theta)} projections of {n} x {n} px, pixel {aet.PX} A, field of view {n * aet.PX / 10:.2f} nm")
    print(f"  tilts used: {len(use)}, from {th.min():.1f} to {th.max():.1f} deg, mean step {np.diff(th).mean():.2f} deg")
    print(f"  repeats near 0 deg (not used): {np.round(theta[[0, -2, -1]], 1).tolist()}")
    print(f"  other Euler angles: max |phi| {np.abs(d['euler'][use, 0]).max():.1f}, max |psi| {np.abs(d['euler'][use, 2]).max():.1f} deg")

    # ---- the slice for the 2D explainers ----
    y0 = n // 2
    print(f"  slice y = {y0}: correlation of the re-projected published slice with the measured rows: {aet.check_conventions(d, y0):.4f}")
    pub = d["rec"][:, y0, :].T
    sino = d["proj"][:, y0, :].T[use]
    scale = float((aet.project(pub, np.deg2rad(th)) * sino).sum() / (sino ** 2).sum())   # measured counts -> units of the volume
    top = float(pub.max())
    sino = sino * scale / top
    pub = pub / top
    # the object with a known answer: Gaussian atoms at the traced positions; one height per element, fitted to the published slice
    basis = [aet.model_slice(d["xyz"], d["typ"], y0, n, np.eye(3)[k]) for k in range(3)]
    h, *_ = np.linalg.lstsq(np.stack([b.ravel() for b in basis], 1), pub.ravel(), rcond=None)
    obj = sum(hk * b for hk, b in zip(h, basis))
    obj /= obj.max()
    w = np.exp(-0.5 * (((y0 - n / 2) * aet.PX - d["xyz"][1]) / 0.5) ** 2)
    print(f"  model slice: {int((w > 0.3).sum())} atoms near the slice; fitted heights Ni : Pd : Pt = "
          f"{h[0] / h[0]:.2f} : {h[1] / h[0]:.2f} : {h[2] / h[0]:.2f}; correlation with the published slice {np.corrcoef(obj.ravel(), pub.ravel())[0, 1]:.3f}")
    fb = aet.fbp(sino, np.deg2rad(th), n)
    print(f"  filtered back-projection of the measured rows: correlation with the published slice {np.corrcoef(fb.ravel(), pub.ravel())[0, 1]:.3f}")
    tomo = {"name": "MEA-1 (NiPdPt)", "n": n, "px": aet.PX, "y0": y0, "theta": [round(float(t), 2) for t in th],
            "sino": enc(sino, "f4"), "pub": enc(pub, "f4"), "obj": enc(obj, "f4")}

    # ---- atoms ----
    xyz, typ = d["xyz"], d["typ"]
    dist, _ = cKDTree(xyz.T).query(xyz.T, k=2)
    cnt = {aet.ELEMENTS["MEA"][k - 1]: int((typ == k).sum()) for k in (1, 2, 3)}
    print(f"  atoms: {xyz.shape[1]} ({cnt}); extent {np.ptp(xyz, axis=1).round(1).tolist()} A; median nearest-neighbour distance {np.median(dist[:, 1]):.3f} A")
    atoms = {"xyz": enc(xyz.T, "f4"), "typ": enc(typ, "u1"), "elements": aet.ELEMENTS["MEA"], "count": cnt}

    # ---- pictures ----
    lo, hi = np.percentile(d["proj"][:, :, use], [0.5, 99.9])
    tiles = [np.clip((d["proj"][:, :, i].T - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8) for i in use]     # tile[y, x]
    tomo["tilt"] = montage(tiles, 8, IMG / "tilt_montage.png")
    vmax = np.percentile(d["rec"], 99.97)
    u8 = lambda a: np.clip(a / vmax * 255, 0, 255).astype(np.uint8)
    occ = np.nonzero(d["rec"].sum((0, 2)) > 0.05 * d["rec"].sum((0, 2)).max())[0]
    ys = np.arange(occ.min(), occ.max() + 1, 2)
    tomo["xz"] = {**montage([u8(d["rec"][:, y, :].T) for y in ys], 10, IMG / "vol_xz.png"), "first": int(ys[0]), "step": 2}      # tile[z, x]
    occ = np.nonzero(d["rec"].sum((0, 1)) > 0.05 * d["rec"].sum((0, 1)).max())[0]
    zs = np.arange(occ.min(), occ.max() + 1, 2)
    tomo["xy"] = {**montage([u8(d["rec"][:, :, z].T) for z in zs], 10, IMG / "vol_xy.png"), "first": int(zs[0]), "step": 2}      # tile[y, x]

    (XP / "data").mkdir(exist_ok=True)
    for name, obj_ in (("tomo", tomo), ("atoms", atoms)):
        p = XP / "data" / f"{name}.json"
        p.write_text(json.dumps(obj_))
        print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1])
