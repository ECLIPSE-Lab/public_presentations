"""Write the sample of the 4D-STEM explainers from the open AET data set (particle MEA-1, NiPdPt).

Usage:
  git clone --depth 1 https://github.com/AET-MEA-HEA/Supplementary-Data-Codes /path/to/aet
  uv run --no-project --with numpy --with scipy python xp/prep/make_data.py /path/to/aet

Output
  xp/data/sample.json : phase (rad) of a thin slab of the particle, as a square image `phase[y, x]`
                        px (Angstrom per pixel), slab (Angstrom), energy (keV), wavelength (Angstrom),
                        atoms: x, y (pixel) and type (1 Ni, 2 Pd, 3 Pt) of the atoms in the slab

The sample is a model: the atom positions are measured (Moniri, Yang et al., Nature 624, 564 (2023)), the phase is
computed. Each atom adds a Gaussian phase bump. The bump height is proportional to Z**0.7 (a rough rule for the
projected potential at this resolution), scaled so that one Pt atom gives PT_PHASE rad.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aet  # noqa: E402

XP = Path(__file__).resolve().parents[1]
N = 128            # pixels
PX = 0.25          # Angstrom per pixel
SLAB = 10.0        # Angstrom, thickness of the slab along the beam
SIGMA = 0.32       # Angstrom, width of one atom in the phase image
PT_PHASE = 0.45    # rad, phase of one Pt atom at its centre
Z = {1: 28, 2: 46, 3: 78}
CENTRE = (-14.0, 4.0)   # Angstrom, centre of the field of view in the particle frame (edge of the particle)


def enc(a, dtype):
    a = np.ascontiguousarray(a, dtype={"f4": "<f4", "u1": "u1"}[dtype])
    return {"shape": list(a.shape), "dtype": dtype, "b64": base64.b64encode(a.tobytes()).decode()}


def main(repo):
    d = aet.load(repo, "MEA1")
    xyz, typ = d["xyz"], d["typ"]
    half = N * PX / 2
    keep = (np.abs(xyz[2]) < SLAB / 2) & (np.abs(xyz[0] - CENTRE[0]) < half + 1) & (np.abs(xyz[1] - CENTRE[1]) < half + 1)
    x = (xyz[0, keep] - CENTRE[0] + half) / PX
    y = (xyz[1, keep] - CENTRE[1] + half) / PX
    t = typ[keep]
    ax = np.arange(N)
    phase = np.zeros((N, N))
    s = SIGMA / PX
    for xi, yi, ti in zip(x, y, t):
        h = PT_PHASE * (Z[ti] / 78) ** 0.7
        phase += h * np.outer(np.exp(-0.5 * ((ax - yi) / s) ** 2), np.exp(-0.5 * ((ax - xi) / s) ** 2))
    inside = (x >= 0) & (x < N) & (y >= 0) & (y < N)
    print(f"slab of {SLAB} A: {int(inside.sum())} atoms in the {N * PX:.0f} A field of view; "
          f"phase max {phase.max():.2f} rad, mean {phase.mean():.3f} rad; vacuum fraction {(phase < 0.02).mean():.2f}")
    out = {"n": N, "px": PX, "slab": SLAB, "energy": 300, "wavelength": 0.019687, "sigma": SIGMA,
           "phase": enc(phase, "f4"),
           "atoms": {"x": enc(x[inside], "f4"), "y": enc(y[inside], "f4"), "typ": enc(t[inside], "u1")}}
    p = XP / "data" / "sample.json"
    p.write_text(json.dumps(out))
    print(f"{p.name}: {p.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main(sys.argv[1])
