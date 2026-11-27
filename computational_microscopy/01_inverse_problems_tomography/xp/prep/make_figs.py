"""Render the static figures of the deck (img/fig_*.png) from xp/data/tomo.json, xp/data/atoms.json and the montages.

Usage: uv run --no-project --with numpy --with scipy --with matplotlib --with pillow python xp/prep/make_figs.py
Run xp/prep/make_data.py first. The script prints the numbers that the speaker notes quote.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aet  # noqa: E402

XP = Path(__file__).resolve().parents[1]
OUT = XP.parent / "img"
INK, MUTED, FAINT, PANEL = "#e2e8f0", "#94a3b8", "#475569", "#141928"
RED, BLUE, ORANGE, GREEN, YELLOW = "#f43f5e", "#60a5fa", "#fb923c", "#34d399", "#fbbf24"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 21, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": FAINT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": PANEL, "axes.titlesize": 22, "axes.titlecolor": INK,
    "legend.frameon": False, "legend.fontsize": 19, "lines.linewidth": 3, "savefig.transparent": True,
})
dec = lambda v: np.frombuffer(base64.b64decode(v["b64"]), {"f4": "<f4", "u1": "u1"}[v["dtype"]]).reshape(v["shape"]).astype(float)
T = json.loads((XP / "data" / "tomo.json").read_text())
A = json.loads((XP / "data" / "atoms.json").read_text())
n, th_deg = T["n"], np.array(T["theta"])
th = np.deg2rad(th_deg)
obj, pub, sino = dec(T["obj"]), dec(T["pub"]), dec(T["sino"])
K = len(th)
EXT = n * T["px"] / 10                                              # field of view in nm
corr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def show(ax, im, title=None, vmax=None, cmap="gray", bar=True):
    ax.imshow(im, cmap=cmap, vmin=0 if vmax else None, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)
    if bar:
        m = im.shape[0]
        ax.plot([0.06 * m, 0.06 * m + 10 / T["px"]], [0.94 * m, 0.94 * m], color="#fff", lw=5)
        ax.text(0.06 * m + 5 / T["px"], 0.915 * m, "1 nm", color="#fff", ha="center", va="bottom", fontsize=17)


def save(fig, name):
    fig.savefig(OUT / f"fig_{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def tile(key, i, fname):
    m = T[key]
    im = np.asarray(Image.open(OUT / fname))
    t = m["tile"]
    return im[(i // m["cols"]) * t:(i // m["cols"] + 1) * t, (i % m["cols"]) * t:(i % m["cols"] + 1) * t]


def tvgrad(x, eps=0.02):
    gx = np.diff(x, axis=1, append=x[:, -1:]); gz = np.diff(x, axis=0, append=x[-1:, :])
    m = np.sqrt(gx ** 2 + gz ** 2 + eps ** 2)
    px, pz = gx / m, gz / m
    return -(px - np.roll(px, 1, 1) + pz - np.roll(pz, 1, 0))


def sirt(y, its, eta=1.5, pos=False, lam=0.0, keep=()):
    x = np.zeros((n, n)); snaps, res = {}, []
    for it in range(1, its + 1):
        r = y - aet.project(x, th)
        res.append(float(np.sqrt((r ** 2).sum() / (y ** 2).sum())))
        x = x + eta * (aet.backproject(r, th, n) / (n * K) - lam * tvgrad(x))
        if pos:
            x = np.maximum(x, 0)
        if it in keep:
            snaps[it] = x.copy()
    return x, snaps, res


def fig_tilt():
    idx = [0, 10, int(np.argmin(np.abs(th_deg))), 33, K - 1]
    fig, ax = plt.subplots(1, 5, figsize=(22, 4.9))
    for a, i in zip(ax, idx):
        show(a, tile("tilt", i, "tilt_montage.png"), f"tilt {th_deg[i]:+.1f}°")
    save(fig, "tilt")


def fig_project():
    fig, ax = plt.subplots(1, 3, figsize=(22, 7.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    k = 36
    show(ax[0], obj, "one slice of the particle (model)", vmax=1)
    c = n / 2
    for t in np.linspace(-70, 70, 9):
        ax[0].plot([c + t * np.cos(th[k]) - 110 * np.sin(th[k]), c + t * np.cos(th[k]) + 110 * np.sin(th[k])],
                   [c - t * np.sin(th[k]) - 110 * np.cos(th[k]), c - t * np.sin(th[k]) + 110 * np.cos(th[k])], color=RED, lw=1.6, alpha=0.8)
    ax[0].set_xlim(0, n - 1); ax[0].set_ylim(n - 1, 0)
    y = aet.project(obj, th)
    x_nm = (np.arange(n) - c) * T["px"] / 10
    ax[1].plot(x_nm, y[k], color=RED); ax[1].set_title(f"projection at {th_deg[k]:+.1f}°")
    ax[1].set_xlabel("detector position (nm)"); ax[1].set_ylabel("sum along the ray"); ax[1].grid(alpha=0.16)
    ax[2].imshow(sino, cmap="gray", aspect="auto", extent=[-EXT / 2, EXT / 2, K - 0.5, -0.5])
    ax[2].axhline(k, color=RED, lw=2); ax[2].set_title("measured sinogram: 44 tilts")
    ax[2].set_xlabel("detector position (nm)"); ax[2].set_ylabel("tilt number")
    fig.tight_layout(); save(fig, "project")


def fig_backproject():
    y = aet.project(obj, th)
    o = np.argsort(np.abs(th_deg))
    fig, ax = plt.subplots(1, 5, figsize=(22, 4.9))
    for a, m in zip(ax[:4], [1, 4, 12, K]):
        b = aet.backproject(y[o[:m]], th[o[:m]], n)
        show(a, b, f"{m} projection{'s' if m > 1 else ''}")
    f = aet.fbp(y, th, n)
    show(ax[4], np.maximum(f, 0), "44, filtered")
    print(f"  back-projection without filter: correlation with the object {corr(aet.backproject(y, th, n), obj):.2f}; filtered {corr(f, obj):.2f}")
    save(fig, "backproject")


def fig_sampling():
    cases = [("5 tilts, ±90°", np.linspace(-90, 90, 5, endpoint=False)), ("20 tilts, ±90°", np.linspace(-90, 90, 20, endpoint=False)),
             ("90 tilts, ±90°", np.linspace(-90, 90, 90, endpoint=False)), ("44 tilts, ±30°", np.linspace(-30, 30, 44)),
             (f"44 measured tilts, {th_deg.min():.0f}° to +{th_deg.max():.0f}°", th_deg)]
    fig, ax = plt.subplots(1, 6, figsize=(26, 4.9))
    show(ax[0], obj, "object", vmax=1)
    for a, (name, t) in zip(ax[1:], cases):
        t = np.deg2rad(t)
        f = aet.fbp(aet.project(obj, t), t, n)
        show(a, np.maximum(f, 0), f"{name}\ncorrelation {corr(f, obj):.2f}", vmax=1.1)
        a.title.set_fontsize(18)
        print(f"  FBP {name}: correlation {corr(f, obj):.3f}")
    ax[0].title.set_fontsize(18)
    save(fig, "sampling")


def fig_wedge():
    w = np.outer(np.hanning(n), np.hanning(n))
    ft = lambda a: np.log10(np.abs(np.fft.fftshift(np.fft.fft2(a * w))) + 1e-3)
    t90 = np.deg2rad(np.linspace(-90, 90, 90, endpoint=False))
    full = aet.fbp(aet.project(obj, t90), t90, n)
    lim = aet.fbp(aet.project(obj, th), th, n)
    fig, ax = plt.subplots(1, 4, figsize=(22, 6))
    show(ax[0], np.maximum(full, 0), "all directions (±90°)", vmax=1.1)
    show(ax[1], ft(full), "its Fourier transform", cmap="magma", bar=False)
    show(ax[2], np.maximum(lim, 0), "measured tilt range", vmax=1.1)
    show(ax[3], ft(lim), "its Fourier transform: the missing wedge", cmap="magma", bar=False)
    for a in (ax[1], ax[3]):
        a.set_xlim(n * 0.2, n * 0.8); a.set_ylim(n * 0.8, n * 0.2)
    save(fig, "wedge")


def fig_iterate():
    y = aet.project(obj, th)
    x, snaps, res = sirt(y, 60, keep=(1, 5, 20, 60))
    fig, ax = plt.subplots(1, 5, figsize=(26, 5.2), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.35]})
    for a, (it, s) in zip(ax, snaps.items()):
        show(a, np.maximum(s, 0), f"iteration {it}: correlation {corr(s, obj):.2f}", vmax=1.0)
        a.title.set_fontsize(19)
        print(f"  SIRT iteration {it}: residual {res[it - 1]:.3f}, correlation {corr(s, obj):.3f}")
    ax[4].semilogy(np.arange(1, 61), res, color=RED); ax[4].set_xlabel("iteration"); ax[4].set_ylabel("relative misfit ‖y − Ax‖ / ‖y‖")
    ax[4].grid(alpha=0.16, which="both"); ax[4].set_title("the misfit falls")
    fig.tight_layout(); save(fig, "iterate")
    return x


def fig_prior(x_sirt):
    y = aet.project(obj, th)
    xp, _, _ = sirt(y, 200, pos=True)
    f = aet.fbp(y, th, n)
    fig, ax = plt.subplots(1, 4, figsize=(22, 6))
    show(ax[0], obj, "object", vmax=1)
    for a, (name, im) in zip(ax[1:], [("filtered back-projection", f), ("iterative, 60 steps", x_sirt), ("iterative + positivity, 200 steps", xp)]):
        show(a, np.maximum(im, 0), f"{name}\ncorrelation {corr(im, obj):.2f}", vmax=1)
        print(f"  {name}: correlation {corr(im, obj):.3f}")
    save(fig, "prior")
    rng = np.random.default_rng(0)
    for cnt in (1000, 100, 20):
        s = cnt / y.max(); yn = rng.poisson(np.maximum(y, 0) * s) / s
    fn = aet.fbp(yn, th, n)
    x0, _, _ = sirt(yn, 150, pos=True)
    x1, _, _ = sirt(yn, 150, pos=True, lam=0.003)
    fig, ax = plt.subplots(1, 4, figsize=(22, 6))
    show(ax[0], obj, "object", vmax=1)
    for a, (name, im) in zip(ax[1:], [("filtered back-projection", fn), ("iterative + positivity", x0), ("+ total variation, λ = 0.003", x1)]):
        show(a, np.maximum(im, 0), f"{name}\ncorrelation {corr(im, obj):.2f}", vmax=1)
        print(f"  low dose (20 counts in the brightest pixel), {name}: correlation {corr(im, obj):.3f}")
    save(fig, "lowdose")


def fig_measured():
    f = aet.fbp(sino, th, n)
    x, _, _ = sirt(sino, 200, pos=True)
    fig, ax = plt.subplots(1, 3, figsize=(18, 6.4))
    show(ax[0], np.maximum(f, 0), f"filtered back-projection\ncorrelation {corr(f, pub):.2f}", vmax=1)
    show(ax[1], x, f"iterative + positivity\ncorrelation {corr(x, pub):.2f}", vmax=1)
    show(ax[2], pub, "published 3D reconstruction,\nsame slice", vmax=1)
    print(f"  measured rows: FBP {corr(f, pub):.3f}, iterative + positivity {corr(x, pub):.3f} (correlation with the published slice)")
    save(fig, "measured")


def fig_volume():
    xyz, typ = dec(A["xyz"]), dec(A["typ"]).astype(int)
    fig = plt.figure(figsize=(24, 7.6))
    a0, a1 = fig.add_subplot(1, 3, 1), fig.add_subplot(1, 3, 2)
    show(a0, tile("xy", T["xy"]["count"] // 2, "vol_xy.png"), "slice perpendicular to the beam")
    show(a1, tile("xz", T["xz"]["count"] // 2, "vol_xz.png"), "slice that contains the beam direction (vertical)")
    a2 = fig.add_subplot(1, 3, 3, projection="3d")
    a2.set_facecolor("none")
    for k, (el, c) in enumerate(zip(A["elements"], [GREEN, BLUE, ORANGE]), start=1):
        m = typ == k
        a2.scatter(xyz[m, 0] / 10, xyz[m, 1] / 10, xyz[m, 2] / 10, s=16, color=c, label=f"{el}: {m.sum()}", depthshade=True)
    a2.set_axis_off(); a2.view_init(18, 35); a2.set_box_aspect((1, 1, 1))
    a2.legend(loc="upper left", markerscale=2.5); a2.set_title(f"{len(typ)} traced atoms")
    fig.tight_layout(); save(fig, "volume")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            globals()[f"fig_{name}"]()
        sys.exit()
    fig_tilt(); fig_project(); fig_backproject(); fig_sampling(); fig_wedge(); fig_measured(); fig_volume()
    fig_prior(fig_iterate())
