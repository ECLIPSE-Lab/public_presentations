"""Render the static figures of the deck (img/fig_*.png) from xp/data/sample.json.

Usage: uv run --no-project --with numpy --with matplotlib python xp/prep/make_figs.py [figure names]
Run xp/prep/make_data.py first. The script prints the numbers that the speaker notes quote.

The simulation is the same as in xp/sim.js: thin sample O = exp(i phase), exit wave P(r - r_p) O(r), detector |FFT|^2.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

XP = Path(__file__).resolve().parents[1]
OUT = XP.parent / "img"
INK, MUTED, FAINT, PANEL = "#e2e8f0", "#94a3b8", "#475569", "#141928"
RED, BLUE, ORANGE, GREEN, YELLOW = "#f43f5e", "#60a5fa", "#fb923c", "#34d399", "#fbbf24"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 21, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": FAINT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": PANEL, "axes.titlesize": 22, "axes.titlecolor": INK,
    "legend.frameon": False, "legend.fontsize": 19, "lines.linewidth": 3, "savefig.transparent": True,
})
S = json.loads((XP / "data" / "sample.json").read_text())
N, PX, LAM = S["n"], S["px"], S["wavelength"]
PHASE = np.frombuffer(base64.b64decode(S["phase"]["b64"]), "<f4").reshape(N, N).astype(float)
OBJ = np.exp(1j * PHASE)
n = 64                                   # probe window and detector size (pixels)
MRAD = 1000 * LAM / (n * PX)             # one detector pixel
NX, STEP, X0 = 32, 2, 32                 # scan: 32 x 32 positions, step 2 px = 0.5 A, over the central 16 A
corr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
rng = np.random.default_rng(1)


def probe(alpha, defocus=0.0):
    """Probe in real space, centred on (n / 2, n / 2), sum |P|^2 = 1. alpha in mrad, defocus in Angstrom."""
    k = np.fft.fftfreq(n, PX)
    kx, ky = np.meshgrid(k, k)
    kk = np.hypot(kx, ky)
    a = np.clip((alpha / 1000 / LAM - kk) * n * PX + 0.5, 0, 1)
    chi = 2 * np.pi / LAM * 0.5 * defocus * (LAM * kk) ** 2
    p = np.fft.fftshift(np.fft.ifft2(a * np.exp(-1j * chi)))
    return p / np.sqrt((np.abs(p) ** 2).sum()), np.fft.fftshift(a)


def window(x, y):
    """The n x n part of the object under a probe centred on object pixel (x, y); vacuum outside the object."""
    out = np.ones((n, n), complex)
    ys, xs = np.arange(y - n // 2, y + n // 2), np.arange(x - n // 2, x + n // 2)
    ok_y, ok_x = (ys >= 0) & (ys < N), (xs >= 0) & (xs < N)
    out[np.ix_(ok_y, ok_x)] = OBJ[np.ix_(ys[ok_y], xs[ok_x])]
    return out


def pattern(p, x, y):
    return np.abs(np.fft.fftshift(np.fft.fft2(p * window(x, y)))) ** 2 / n ** 2


def data4d(p, nx=NX, step=STEP):
    return np.array([[pattern(p, X0 + ix * step, X0 + iy * step) for ix in range(nx)] for iy in range(nx)])


def noisy(d, electrons):
    return d if electrons is None else rng.poisson(d * electrons) / electrons


def virtual(d, lo, hi):
    yy, xx = np.mgrid[:n, :n] - n // 2
    r = np.hypot(xx, yy) * MRAD
    return (d * ((r >= lo) & (r < hi))).sum((2, 3))


def icom(d):
    """Centre of mass of every pattern, then integration of the two gradient images in Fourier space.

    The gradient images are mirrored to twice the size first, so that the integration has no jump at the edges.
    """
    yy, xx = np.mgrid[:n, :n] - n // 2
    tot = d.sum((2, 3)) + 1e-12
    cx, cy = (d * xx).sum((2, 3)) / tot, (d * yy).sum((2, 3)) / tot
    m = d.shape[0]
    gx = np.block([[cx, -cx[:, ::-1]], [cx[::-1], -cx[::-1, ::-1]]])      # d/dx is odd under a mirror in x
    gy = np.block([[cy, cy[:, ::-1]], [-cy[::-1], -cy[::-1, ::-1]]])      # d/dy is odd under a mirror in y
    k = np.fft.fftfreq(2 * m)
    kx, ky = np.meshgrid(k, k)
    k2 = kx ** 2 + ky ** 2
    k2[0, 0] = 1
    f = (np.fft.fft2(gx) * kx + np.fft.fft2(gy) * ky) / (2j * np.pi * k2)
    f[0, 0] = 0
    return np.real(np.fft.ifft2(f))[:m, :m], cx, cy


def epie(d, p, iters=40, beta=0.9):
    """Ptychography with a known probe: for every pattern, replace the model amplitude by the measured amplitude,
    go back to the sample plane and correct the object where the probe is bright (ePIE object update)."""
    obj = np.ones((N, N), complex)
    amp = np.sqrt(np.fft.ifftshift(d, axes=(2, 3))) * n
    pmax = (np.abs(p) ** 2).max()
    pos = [(iy, ix) for iy in range(NX) for ix in range(NX)]
    r = np.random.default_rng(2)
    for _ in range(iters):
        for j in r.permutation(len(pos)):
            iy, ix = pos[j]
            y, x = X0 + iy * STEP - n // 2, X0 + ix * STEP - n // 2
            o = obj[y:y + n, x:x + n]
            psi = p * o
            f = np.fft.fft2(psi)
            psi2 = np.fft.ifft2(amp[iy, ix] * np.exp(1j * np.angle(f)))
            o += beta * np.conj(p) / pmax * (psi2 - psi)
    return np.angle(obj)


TRUE = PHASE[X0:X0 + NX * STEP:STEP, X0:X0 + NX * STEP:STEP]          # true phase at the scan positions
FOV = NX * STEP * PX                                                   # scan field of view (Angstrom)


def show(ax, im, title=None, cmap="gray", bar=None, px=PX, **kw):
    ax.imshow(im, cmap=cmap, interpolation="nearest", **kw)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)
    if bar:
        m = im.shape[0]
        ax.plot([0.06 * m, 0.06 * m + bar / px], [0.94 * m, 0.94 * m], color="#fff", lw=5)
        ax.text(0.06 * m + bar / px / 2, 0.915 * m, f"{bar:g} Å", color="#fff", ha="center", va="bottom", fontsize=17,
                bbox=dict(facecolor="#000", alpha=0.55, edgecolor="none", pad=2))


def save(fig, name):
    fig.savefig(OUT / f"fig_{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig_4dstem():
    """The sample, four probe positions, and the pattern at each position for a small and a large aperture."""
    pts = [(20, 64), (52, 60), (70, 52), (92, 76)]
    cols = [BLUE, GREEN, ORANGE, RED]
    fig = plt.figure(figsize=(22, 8.6))
    gs = fig.add_gridspec(2, 6, width_ratios=[2.15, 0.25, 1, 1, 1, 1], wspace=0.06, hspace=0.16)
    ax = fig.add_subplot(gs[:, 0])
    show(ax, PHASE, "sample: phase of a 1 nm slab (simulation)", bar=5)
    for (x, y), c in zip(pts, cols):
        ax.add_patch(plt.Circle((x, y), 3.5, fill=False, color=c, lw=4))
    for r, alpha in enumerate((4, 20)):
        p, _ = probe(alpha)
        for i, ((x, y), c) in enumerate(zip(pts, cols)):
            a = fig.add_subplot(gs[r, 2 + i])
            show(a, pattern(p, x, y) ** 0.3, None, cmap="inferno")
            for s in a.spines.values():
                s.set_visible(True); s.set_color(c); s.set_linewidth(5)
            if i == 0:
                a.set_ylabel(f"aperture {alpha} mrad", fontsize=21)
            if r == 0:
                a.set_title(["vacuum", "edge", "crystal", "crystal"][i])
    fig.text(0.72, 0.045, f"diffraction patterns (intensity to the power 0.3), full width {n * MRAD:.0f} mrad", ha="center", color=MUTED, fontsize=19)
    save(fig, "4dstem")


def fig_virtual():
    p, ap = probe(20)
    d = data4d(p, 64, 1)                 # a finer scan for this figure: 64 x 64 positions, step 0.25 A
    true = PHASE[X0:X0 + 64, X0:X0 + 64]
    bf, abf, adf = virtual(d, 0, 20), virtual(d, 10, 20), virtual(d, 22, 40)
    ic, cx, cy = icom(d)
    print(f"  electron fraction: BF {bf.mean():.3f}, ABF {abf.mean():.3f}, ADF {adf.mean():.4f} (max {adf.max():.3f})")
    print(f"  correlation with the true phase: BF {corr(bf, true):.2f}, ABF {corr(abf, true):.2f}, ADF {corr(adf, true):.2f}, iCoM {corr(ic, true):.2f}")
    fig, axs = plt.subplots(1, 5, figsize=(22, 5.2))
    for ax, im, t in zip(axs, (bf, abf, adf, ic, true),
                         ("bright field\n0–20 mrad", "annular bright field\n10–20 mrad", "annular dark field\n22–39 mrad",
                          "integrated centre of mass", "true phase")):
        show(ax, im, t, bar=5, px=PX)
    fig.subplots_adjust(wspace=0.05)
    save(fig, "virtual")


def fig_dose():
    """Annular dark field, integrated centre of mass and ptychography from the same electrons."""
    p0, _ = probe(20)
    p1, _ = probe(20, 150)
    d0, d1 = data4d(p0), data4d(p1)
    doses = (None, 2000, 200, 50)
    fig, axs = plt.subplots(3, 4, figsize=(15.5, 12.4))
    for c, e in enumerate(doses):
        a, b = noisy(d0, e), noisy(d1, e)
        # With noise, a small step averages over many patterns (the same role as eta in Part I).
        rec = epie(b, p1) if e is None else epie(b, p1, iters=60, beta=0.1)
        ims = (virtual(a, 22, 40), icom(a)[0], rec[X0:X0 + NX * STEP, X0:X0 + NX * STEP])
        refs = (TRUE, TRUE, PHASE[X0:X0 + NX * STEP, X0:X0 + NX * STEP])
        lab = "no noise" if e is None else f"{e} e⁻ per pattern\n{e / (STEP * PX) ** 2:,.0f} e⁻/Å²".replace(",", " ")
        print(f"  {lab!r}: " + ", ".join(f"{k} {corr(i, r):.2f}" for k, i, r in zip(("ADF", "iCoM", "ptychography"), ims, refs)))
        for r, (im, ref) in enumerate(zip(ims, refs)):
            show(axs[r, c], im)
            if r == 0:
                axs[r, c].set_title(lab, fontsize=18)
            axs[r, c].text(0.03, 0.03, f"r = {corr(im, ref):.2f}", transform=axs[r, c].transAxes, color=YELLOW, fontsize=20,
                           bbox=dict(facecolor="#000", alpha=0.6, edgecolor="none"))
    for r, t in enumerate(("annular\ndark field", "integrated\ncentre of mass", "ptychography")):
        axs[r, 0].set_ylabel(t, fontsize=22)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save(fig, "dose")


if __name__ == "__main__":
    figs = {"4dstem": fig_4dstem, "virtual": fig_virtual, "dose": fig_dose}
    print(f"detector pixel {MRAD:.2f} mrad, scan {NX} x {NX} positions, step {STEP * PX} A, field of view {FOV:.0f} A")
    for name in (sys.argv[1:] or figs):
        figs[name]()
