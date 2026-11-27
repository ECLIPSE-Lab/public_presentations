"""Shared code of the prep scripts: load one particle of the open AET data set, and the 2D projector of the explainers.

Data: S. Moniri, Y. Yang et al., "Three-dimensional atomic structure and local chemical order of medium- and
high-entropy nanoalloys", Nature 624, 564 (2023). Repository: https://github.com/AET-MEA-HEA/Supplementary-Data-Codes

Conventions (checked against the data, see `check_conventions`):
  - projections `exp_proj[x, y, i]`, tilt axis along y, tilt angle = second Euler angle (degrees)
  - volume `final_Rec[x, y, z]`, beam along z at 0 degrees, voxel 0.347 Angstrom, centre at index N / 2
  - atom model `model_refined[3, n]` in Angstrom, origin at the volume centre, same axis order as the volume
  - a slice at fixed y is stored as `f[z, x]`; the projector below maps it to the measured row `exp_proj[:, y, i]`
"""
from pathlib import Path

import numpy as np
import scipy.io as sio

PX = 0.347                                   # Angstrom per pixel and per voxel
ELEMENTS = {"MEA": ["Ni", "Pd", "Pt"]}       # atom types 1, 2, 3 of the medium-entropy particles
SUB = {"angle": "1_Measured_data/exp_angle", "proj": "1_Measured_data/exp_proj", "recon": "2_Final_reconstruction_volume",
       "model": "3_Final_coordinates/atom_model", "atoms": "3_Final_coordinates/atom_type"}


def load(repo, name="MEA1"):
    """Return the arrays of one particle as a dict: theta (deg), proj, rec, xyz (Angstrom), typ (1, 2, 3)."""
    def one(key):
        d = sio.loadmat(str(Path(repo) / SUB[key] / f"{key}_{name}.mat"))
        return [v for k, v in d.items() if not k.startswith("__")][0]
    ang = one("angle").astype(float)
    return {"euler": ang, "theta": ang[:, 1], "proj": one("proj").astype(float), "rec": one("recon").astype(float),
            "xyz": one("model").astype(float), "typ": one("atoms").ravel().astype(int)}


def project(f, theta_rad, c=None):
    """Parallel projection of the slice f[z, x] for each angle: p[k, j] = sum over the ray of detector pixel j.

    The JavaScript projector of the explainers (xp/tomo.js) uses the same formula and the same bilinear weights.
    """
    n = f.shape[0]
    c = n / 2 if c is None else c
    t, s = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing="ij")
    out = np.zeros((len(theta_rad), n))
    for k, a in enumerate(theta_rad):
        x = c + t * np.cos(a) + s * np.sin(a)
        z = c - t * np.sin(a) + s * np.cos(a)
        x0, z0 = np.floor(x).astype(int), np.floor(z).astype(int)
        fx, fz = x - x0, z - z0
        val = np.zeros_like(x)
        for dz, wz in ((0, 1 - fz), (1, fz)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                zi, xi = z0 + dz, x0 + dx
                ok = (zi >= 0) & (zi < n) & (xi >= 0) & (xi < n)
                val += np.where(ok, f[np.clip(zi, 0, n - 1), np.clip(xi, 0, n - 1)], 0) * wz * wx
        out[k] = val.sum(1)
    return out


def backproject(p, theta_rad, n, c=None):
    """Adjoint of `project` up to interpolation: smear each projection back along its rays. Returns b[z, x]."""
    c = n / 2 if c is None else c
    z, x = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing="ij")
    out = np.zeros((n, n))
    for k, a in enumerate(theta_rad):
        t = x * np.cos(a) - z * np.sin(a) + c
        t0 = np.floor(t).astype(int)
        ft = t - t0
        for d, w in ((0, 1 - ft), (1, ft)):
            ti = t0 + d
            ok = (ti >= 0) & (ti < n)
            out += np.where(ok, p[k][np.clip(ti, 0, n - 1)], 0) * w
    return out


def ramp(p):
    """Ramp filter of filtered back-projection, applied to each projection (rows of p)."""
    n = p.shape[1]
    m = 1 << int(np.ceil(np.log2(2 * n)))
    q = np.abs(np.fft.fftfreq(m))
    return np.real(np.fft.ifft(np.fft.fft(p, m, axis=1) * q, axis=1))[:, :n]


def fbp(p, theta_rad, n):
    """Filtered back-projection. The weight uses the angular spacing of the tilts (trapezoid rule)."""
    o = np.argsort(theta_rad)
    th = np.asarray(theta_rad)[o]
    w = np.gradient(th) if len(th) > 1 else np.array([np.pi])
    return backproject(ramp(p[o]) * w[:, None], th, n)


def model_slice(xyz, typ, y_index, n, heights, sigma=0.5):
    """Slice f[z, x] at the row y_index through a volume of Gaussian atoms (sigma in Angstrom, one height per type)."""
    c = n / 2
    ax = (np.arange(n) - c) * PX
    y = (y_index - c) * PX
    f = np.zeros((n, n))
    w = np.exp(-0.5 * ((xyz[1] - y) / sigma) ** 2)
    for i in np.nonzero(w > 1e-3)[0]:
        gx = np.exp(-0.5 * ((ax - xyz[0, i]) / sigma) ** 2)
        gz = np.exp(-0.5 * ((ax - xyz[2, i]) / sigma) ** 2)
        f += heights[typ[i] - 1] * w[i] * np.outer(gz, gx)
    return f


def check_conventions(d, y_index):
    """Correlation of the re-projected published slice with the measured sinogram row (expected: above 0.98)."""
    f = d["rec"][:, y_index, :].T
    p = project(f, np.deg2rad(d["theta"]))
    return float(np.corrcoef(p.ravel(), d["proj"][:, y_index, :].T.ravel())[0, 1])
