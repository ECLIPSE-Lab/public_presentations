"""Render the static real-data figures of the Week 7 deck (img/fig_*.png, img/kpi_*.png) and print their numbers.

Usage (needs torch, numpy, scipy, matplotlib): python xp/prep/make_figs.py [name ...]   (run from the deck folder)
Reads xp/data/images.json, nets.json, seg.json (written by make_images.py and make_nets.py). The script trains nothing:
it rebuilds the trained networks from the stored weights when it needs a forward or a backward pass (CPU is enough).
Without arguments the script makes all figures. The speaker notes quote the printed numbers (one line per figure).

Figures
  kpi        : the three small pictures of the opening slide (shift, pixels, ramp)
  task       : image B: the patch of Week 6, the pixel labels of today, a zoom on the labels (opening)
  kernels    : four hand-made kernels and four learned kernels of the U-Net with their responses (Act 1)
  robust     : accuracy against rotation and shift of the test patches: dense network against CNNs (Act 1)
  pool       : 2 x 2 max pooling with real numbers from the patch CNN (Act 1)
  depth      : training loss and accuracy against depth, without and with residual connections (Act 2)
  unet       : our U-Net as a drawing, with the parameters of each block (Act 3)
  result     : image, labels, prediction and errors of the plain U-Net on a window of image B (Act 3)
  imageE     : the prediction on image E, which has no labels (Act 3)
  training   : loss and scores of the plain U-Net against the training step (Act 3)
  losses     : IoU of the two column classes for four losses (Act 4)
  skip       : film IoU and position error against the number of levels, with and without skip connections (Act 4)
  split      : random tiles against a new image (Act 4)
  ladder     : the baseline ladder of Weeks 5-7 on a new image (Act 4)
  seg_robust : mean IoU of three U-Nets against rotation, intensity ramp, mirror and half-pixel shift (Act 5)
  shortcut   : the prediction with and without an intensity ramp, plain and augmented U-Net (Act 5)
  saliency   : gradient saliency and occlusion for three targets, trained and random U-Net (Act 6)
  gradcam    : Grad-CAM and gradient saliency of the patch CNN for one patch of each class (Act 6)
"""
import base64, json, sys, warnings
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.ticker import NullFormatter
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
XP = Path(__file__).resolve().parents[1]
OUT = XP.parent / "img"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cnn7 as C                                                                   # noqa: E402

C.DEV = "cpu"                                                                     # figures only: the CPU is enough
torch.set_grad_enabled(True)
INK, MUTED, FAINT, PANEL = "#e2e8f0", "#94a3b8", "#475569", "#141928"
RED, BLUE, ORANGE, GREEN, YELLOW, PINK, VIOLET, DATA = "#f43f5e", "#60a5fa", "#fb923c", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#cbd5e1"
CLS_COL = ["#60a5fa", "#fb923c", "#c084fc"]                       # substrate, film, no column (candidate classes of Weeks 5, 6)
CLS = ["substrate", "film", "no column"]
PIX_COL = {1: BLUE, 2: ORANGE}                                    # pixel classes: 0 background, 1 substrate column, 2 film column
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 21, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": FAINT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": PANEL, "axes.grid": True, "grid.color": "#94a3b8",
    "grid.alpha": 0.16, "axes.titlesize": 23, "axes.titlecolor": INK, "legend.frameon": False, "legend.fontsize": 19,
    "axes.titlepad": 12, "lines.linewidth": 3, "savefig.transparent": True, "axes.axisbelow": True,
})
DIV = LinearSegmentedColormap.from_list("div", ["#3b82f6", "#0f172a", "#f43f5e"])
HEAT = LinearSegmentedColormap.from_list("heat", [(0.98, 0.75, 0.14, 0.0), (0.98, 0.75, 0.14, 0.35), (1.0, 0.95, 0.6, 0.85)])
DPI = 138                                                                         # 17.4 in -> 2400 px


def load(name):
    def dec(v):
        if isinstance(v, dict) and "b64" in v:
            dt = {"f4": "<f4", "u2": "<u2", "u1": "u1", "i2": "<i2"}[v["dtype"]]
            a = np.frombuffer(base64.b64decode(v["b64"]), dt).reshape(v["shape"])
            return a.astype(float if v["dtype"] == "f4" else int)
        if isinstance(v, dict):
            return {k: dec(w) for k, w in v.items()}
        if isinstance(v, list):
            return [dec(w) for w in v]
        return v
    return dec(json.loads((XP / "data" / f"{name}.json").read_text()))


def new(w=17.4, h=7.2):
    f = plt.figure(figsize=(w, h), dpi=DPI)
    f.patch.set_alpha(0)
    return f


def done(f, name, **kw):
    p = OUT / f"{name}.png"
    f.savefig(p, transparent=True, **kw); plt.close(f); print(f"-> img/{p.name}")


IJ, NJ, SJ = load("images"), load("nets"), load("seg")
GRID_PM = IJ["grid_nm"] * 1000
IMB = IJ["images"][1]; BYTE_B = IMB["img"]; MASK_B = IMB["mask"]; POS_B = IMB["pos"]; Y_B = IMB["y"]
LAD = NJ["ladder"]; ROB = NJ["robust"]; UN = NJ["unet"]; KEYS = UN["keys"]
PROB = {k: SJ["prob_" + k] / 255 for k in ("plain", "geo", "aug")}; PROB_E = SJ["prob_E"] / 255
pct = lambda v: f"{100 * v:.1f} %"
_J, IMS = C.load_images()
XB = torch.tensor(IMS[1]["x"])                                                  # image B, standardised (the network input)


# ---------------------------------------------------------------------------------------------- helpers
def image(ax, byte, r0, r1, c0, c1, vmin=0, vmax=255):
    """A crop (rows r0:r1, columns c0:c1, in pixels of the 20 pm grid) of an 8-bit image."""
    ax.imshow(byte[r0:r1, c0:c1], cmap="gray", vmin=vmin, vmax=vmax, interpolation="bilinear", extent=[c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5])
    ax.set_xlim(c0 - 0.5, c1 - 0.5); ax.set_ylim(r1 - 0.5, r0 - 0.5); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_color(FAINT)


def overlay(ax, cls, r0, r1, c0, c1, alpha=0.6, dim=None):
    """Pixel classes as colour (1 substrate blue, 2 film orange, 0 transparent); dim: boolean map of pixels to darken."""
    q = np.zeros((r1 - r0, c1 - c0, 4)); sub = cls[r0:r1, c0:c1]
    for k, c in PIX_COL.items():
        q[sub == k] = (*matplotlib.colors.to_rgb(c), alpha)
    if dim is not None:
        q[dim[r0:r1, c0:c1]] = (0.04, 0.06, 0.1, 0.72)
    ax.imshow(q, interpolation="nearest", extent=[c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5])


def scalebar(ax, x1, y, nm, label=None, color="w", fs=17):
    """A scale bar of `nm` nanometres ending at pixel column x1, at pixel row y."""
    L = nm / IJ["grid_nm"]; ax.plot([x1 - L, x1], [y, y], color=color, lw=5, solid_capstyle="butt")
    ax.text(x1 - L / 2, y - 4, label or f"{nm:g} nm", color=color, ha="center", va="bottom", fontsize=fs, fontweight="bold",
            bbox=dict(fc="#0b0f19", ec="none", alpha=0.55, pad=1.5))


def unet(key, ch=(16, 32, 64)):
    """The trained U-Net `key` of the explainers (trained on A, C, D), rebuilt from the weights in nets.json."""
    w = UN["w"][key]; m = C.UNet(ch); sd = {}
    names = {"e1": "enc.0", "e2": "enc.1", "b": "mid", "d2": "dec.0", "d1": "dec.1"}
    for k, n in names.items():
        for j, sub in enumerate((".0", ".2")):
            sd[n + sub + ".weight"] = w[k][j]["W"]; sd[n + sub + ".bias"] = w[k][j]["b"]
    for k, n in (("u2", "up.0"), ("u1", "up.1"), ("out", "out")):
        sd[n + ".weight"] = w[k]["W"]; sd[n + ".bias"] = w[k]["b"]
    m.load_state_dict({k: torch.tensor(np.asarray(v), dtype=torch.float32) for k, v in sd.items()}); return m.eval()


def patch_cnn(key):
    w = NJ["cnn"][key]; m = C.PatchCNN(w["head"])
    m.load_state_dict({f"{n}.{p}": torch.tensor(np.asarray(w[n][q]), dtype=torch.float32) for n in ("c1", "c2", "c3", "fc") for p, q in (("weight", "W"), ("bias", "b"))})
    return m.eval()


def restd(v):
    return (v - v.mean()) / v.std()


_PC = {}
def patches_B():
    """The 16 x 16 patches of image B, cut from the image by PatchCutter (as in make_nets.py): patches, classes, positions."""
    if not _PC:
        Zs, y, g, idx = C.load_patches(); cut = C.PatchCutter(_J, IMS, idx, g); rows = np.nonzero(g == 1)[0]
        _PC.update(Z=cut.cut(rows), y=y[rows], pos=cut.pos[rows], y_all=y, g_all=g)
    return _PC


MAJ_B = None
def maj_B():
    P = patches_B(); return float(np.mean(P["y"] == np.bincount(P["y"]).argmax()))


# ---------------------------------------------------------------------------------------------- KPI pictures
def fig_kpi():
    plt.rcParams.update({"font.size": 15})
    def small(w=4.6, h=3.0):
        f = plt.figure(figsize=(w, h), dpi=200); f.patch.set_alpha(0); return f
    # shift: dense network against CNN with global pooling, shift of 2 samples
    k2 = ROB["shifts"].index(2); v = [ROB["mlp"]["shift"][k2], ROB["gap"]["shift"][k2]]
    f = small(); ax = f.add_axes([0.14, 0.2, 0.84, 0.74]); b = ax.bar([0, 1], [100 * q for q in v], 0.62, color=[RED, GREEN])
    for r, q in zip(b, v):
        ax.text(r.get_x() + r.get_width() / 2, 100 * q + 2, f"{100 * q:.0f} %", ha="center", fontsize=15, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["dense network\n(Week 6)", "CNN with\nglobal pooling"], fontsize=12.5); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel("accuracy (%)", fontsize=13); ax.tick_params(labelsize=12); ax.grid(axis="x", visible=False)
    ax.text(0.5, 0.97, f"test patches shifted by {GRID_PM * 3 * 2:.0f} pm", transform=ax.transAxes, ha="center", va="top", fontsize=12.5, color=MUTED)
    f.savefig(OUT / "kpi_shift.png", transparent=True); plt.close(f); print("-> img/kpi_shift.png")
    # pixels: a window of image B with the predicted classes
    r0, c0, n = 200, 220, 120; cls = PROB["plain"].argmax(0)
    f = small(); ax = f.add_axes([0.2, 0.02, 0.6, 0.96 * 0.92]); image(ax, BYTE_B, r0, r0 + n, c0, c0 + n); overlay(ax, cls, r0, r0 + n, c0, c0 + n, alpha=0.7)
    ax.set_aspect("equal"); scalebar(ax, c0 + n - 6, r0 + n - 7, 0.5, fs=12)
    f.text(0.2, 0.62, "substrate", color=BLUE, fontsize=12, fontweight="bold", ha="right"); f.text(0.8, 0.62, "film", color=ORANGE, fontsize=12, fontweight="bold")
    f.text(0.2, 0.5, "column", color=BLUE, fontsize=12, ha="right"); f.text(0.8, 0.5, "column", color=ORANGE, fontsize=12)
    f.savefig(OUT / "kpi_pixels.png", transparent=True); plt.close(f); print("-> img/kpi_pixels.png")
    # ramp: mean IoU of the plain U-Net against the ramp amplitude
    R = UN["rob"]; a = np.array(R["ramps"]); m = np.array([q[0] for q in R["plain"]["ramp_x"]])
    f = small(); ax = f.add_axes([0.17, 0.22, 0.8, 0.72]); ax.plot(a, m, color=RED, lw=3); ax.plot(a, m, "o", color=RED, ms=6)
    k0 = list(a).index(0); ax.plot([0], [m[k0]], "o", color="w", mec=RED, mew=2.5, ms=10)
    ax.set_xlabel("intensity ramp, amplitude (std)", fontsize=13); ax.set_ylabel("mean IoU", fontsize=13); ax.set_ylim(0, 1); ax.set_xticks([-2, -1, 0, 1, 2]); ax.tick_params(labelsize=12)
    f.savefig(OUT / "kpi_ramp.png", transparent=True); plt.close(f); print("-> img/kpi_ramp.png")
    plt.rcParams.update({"font.size": 21})
    n_cls = np.bincount(cls[r0:r0 + n, c0:c0 + n].ravel(), minlength=3)
    print(f"  kpi: shift by 2 samples ({GRID_PM * 6:.0f} pm): dense network {pct(v[0])}, CNN global pooling {pct(v[1])} | pixel window {n} x {n} px at ({r0}, {c0}): predicted "
          f"background/substrate/film {n_cls.tolist()} px | plain U-Net mean IoU vs ramp {a.tolist()}: {np.round(m, 3).tolist()}")


# ---------------------------------------------------------------------------------------------- task
def fig_task():
    f = new(17.4, 6.4); n = BYTE_B.shape[0]
    axs = [f.add_axes([0.005 + 0.335 * i, 0.02, 0.32, 0.86]) for i in range(3)]
    film = np.nonzero(Y_B == 1)[0]; pr = POS_B[film]; j = film[np.argmin(np.hypot(pr[:, 0] - 250, pr[:, 1] - 340))]   # a film candidate near the middle
    image(axs[0], BYTE_B, 0, n, 0, n); h = 0.9 / IJ["grid_nm"] / 2
    axs[0].add_patch(Rectangle((POS_B[j, 1] - h, POS_B[j, 0] - h), 2 * h, 2 * h, fill=False, ec=ORANGE, lw=3.5))
    axs[0].set_title("Week 6: one class per 0.9 nm patch", loc="left", fontsize=21); scalebar(axs[0], n - 25, n - 25, 2)
    image(axs[1], BYTE_B, 0, n, 0, n); overlay(axs[1], MASK_B, 0, n, 0, n, alpha=0.85, dim=MASK_B == 255)
    axs[1].set_title("today: one class per pixel", loc="left", fontsize=21)
    for xt, t, c in ((30, "substrate column", BLUE), (300, "film column", ORANGE)):
        axs[1].text(xt, n - 8, t, color=c, fontsize=18, fontweight="bold", va="bottom", bbox=dict(fc="#0b0f19", ec="none", alpha=0.85, pad=2))
    # zoom across the boundary
    zc, zr, zh = 276, 250, 30                                                   # centre column, row, half size (1.2 nm)
    image(axs[2], BYTE_B, zr - zh, zr + zh, zc - zh, zc + zh)
    for k in (1, 2):
        axs[2].contour(np.arange(zc - zh, zc + zh), np.arange(zr - zh, zr + zh), (MASK_B[zr - zh:zr + zh, zc - zh:zc + zh] == k).astype(float), [0.5], colors=PIX_COL[k], linewidths=3)
    for s in axs[2].spines.values():
        s.set_color(YELLOW); s.set_linewidth(3)
    axs[1].add_patch(Rectangle((zc - zh, zr - zh), 2 * zh, 2 * zh, fill=False, ec=YELLOW, lw=2.5))
    scalebar(axs[2], zc + zh - 3, zr + zh - 4, 0.5)
    axs[2].set_title(f"zoom: label discs of radius {IJ['r_col_nm'] * 1000:.0f} pm", loc="left", fontsize=21)
    for a in axs:
        a.set_aspect("equal")
    done(f, "fig_task")
    v = MASK_B != 255; sh = np.bincount(MASK_B[v], minlength=3) / v.sum()
    print(f"  task: image B {n} x {n} px of {GRID_PM:.0f} pm ({n * IJ['grid_nm']:.2f} nm); patch 0.9 nm around candidate {j} (film); labelled pixels {v.sum()} ({pct(v.mean())}): "
          f"background {pct(sh[0])}, substrate {pct(sh[1])}, film {pct(sh[2])}; disc radius {IJ['r_col_nm'] * 1000:.0f} pm")


# ---------------------------------------------------------------------------------------------- kernels
def fig_kernels():
    r0, c0, n = 200, 220, 120; pad = 8
    win = IMS[1]["x"][r0 - pad:r0 + n + pad, c0 - pad:c0 + n + pad].astype(float)
    g = np.exp(-np.add.outer(np.arange(-4, 5) ** 2, np.arange(-4, 5) ** 2) / (2 * 3.5 ** 2)); g -= g.mean()
    hand = [("mean 3 × 3", np.full((3, 3), 1 / 9)), ("Sobel, left-right", np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)),
            ("Laplacian 3 × 3", np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)), ("column template 9 × 9", g)]
    W1 = np.asarray(UN["w"]["plain"]["e1"][0]["W"])[:, 0]; b1 = np.asarray(UN["w"]["plain"]["e1"][0]["b"])
    Kn = W1.reshape(16, -1); Kn = (Kn - Kn.mean(1, keepdims=True)); Kn /= np.linalg.norm(Kn, axis=1, keepdims=True) + 1e-12
    pick = [int(np.argmax(np.abs(W1).reshape(16, -1).sum(1)))]
    while len(pick) < 4:                                                        # greedy: the kernel least similar to the chosen ones
        sim = np.abs(Kn @ Kn[pick].T).max(1); sim[pick] = 9; pick.append(int(np.argmin(sim)))
    f = new(17.4, 7.6); gs = f.add_gridspec(2, 8, width_ratios=[0.55, 1] * 4, left=0.04, right=0.995, top=0.9, bottom=0.02, wspace=0.08, hspace=0.25)
    resp = []
    for row in range(2):
        for i in range(4):
            if row == 0:
                name, k = hand[i]; out = ndi.correlate(win, k, mode="nearest")
            else:
                k = W1[pick[i]]; name = f"learned kernel {pick[i] + 1}"; out = np.maximum(ndi.correlate(win, k, mode="nearest") + b1[pick[i]], 0)
            out = out[pad:-pad, pad:-pad]; resp.append((name, float(out.std())))
            ak = f.add_subplot(gs[row, 2 * i]); lim = np.abs(k).max(); ak.imshow(k, cmap=DIV, vmin=-lim, vmax=lim, interpolation="nearest")
            ak.set_xticks([]); ak.set_yticks([]); ak.grid(False)
            if k.shape[0] == 3:
                for (yy, xx), val in np.ndenumerate(k):
                    ak.text(xx, yy, f"{val:.2f}" if abs(val) < 1 and val != 0 else f"{val:.0f}", ha="center", va="center", fontsize=12.5 if row == 0 else 11.5, color=INK)
            else:
                ak.text(4, 9.3, f"σ = 3.5 px\nminus mean", ha="center", va="top", fontsize=14, color=MUTED)
            bb = ak.get_position(); f.text(bb.x0, 0.93 if row == 0 else 0.455, name, fontsize=18, color=INK if row == 0 else GREEN)
            ar = f.add_subplot(gs[row, 2 * i + 1]); ar.imshow(out, cmap="gray", interpolation="bilinear"); ar.set_xticks([]); ar.set_yticks([]); ar.grid(False)
            if i == 0:
                scalebar(ar, n - 6, n - 8, 0.5, fs=14)
    f.text(0.005, 0.69, "made by hand", rotation=90, va="center", fontsize=20, color=MUTED); f.text(0.005, 0.24, "learned (U-Net, layer 1)", rotation=90, va="center", fontsize=20, color=GREEN)
    done(f, "fig_kernels")
    print(f"  kernels: window {n} x {n} px at ({r0}, {c0}); learned kernels shown {[p + 1 for p in pick]} of 16 (first convolution of the plain U-Net); response std:",
          [(nm, round(s, 2)) for nm, s in resp])


# ---------------------------------------------------------------------------------------------- robust
def fig_robust():
    f = new(17.4, 7.4); maj = maj_B(); A = ROB["angles"]
    ax = f.add_axes([0.07, 0.13, 0.5, 0.68])
    lines = [("mlp", RED, "dense network (Week 6)"), ("flat", YELLOW, "CNN + flatten"), ("gap", GREEN, "CNN + global pooling"), ("aug", BLUE, "... trained with rotations")]
    for k, c, lab in lines:
        ax.plot(A, 100 * np.array(ROB[k]["rot"]), "o-", color=c, ms=6, label=lab)
    ax.plot(A, 100 * np.array(ROB["gap_tta"]["rot"]), "--", color=GREEN, lw=1.8, label="... mean over 8 symmetries")
    ax.axhline(100 * maj, color=FAINT, ls="--", lw=2); ax.text(90, 100 * maj + 2, "largest class", ha="right", color=MUTED, fontsize=18)
    ax.set_xlabel("rotation of the test patches (degrees)"); ax.set_ylabel("accuracy on image B (%)"); ax.set_ylim(0, 104); ax.set_xticks(range(0, 91, 15))
    ax.legend(loc="lower left", fontsize=17, bbox_to_anchor=(0.0, 1.01), ncol=3, handlelength=1.3, columnspacing=1.5, borderaxespad=0)
    a2 = f.add_axes([0.64, 0.13, 0.35, 0.68]); s = np.array(ROB["shifts"]) * GRID_PM * 3
    for k, c, lab in lines:
        a2.plot(s, 100 * np.array(ROB[k]["shift"]), "o-", color=c, ms=6)
    a2.axhline(100 * maj, color=FAINT, ls="--", lw=2); a2.set_xlabel("shift of the test patches (pm)"); a2.set_ylim(0, 104); a2.set_xticks(range(0, 181, 30))
    done(f, "fig_robust")
    g = lambda k, key, v, ax_: round(ROB[k][key][ROB[ax_].index(v)], 3)
    print("  robust (image B, accuracy): rotation 0/10/20/45/90 deg:", {k: [g(k, "rot", a, "angles") for a in (0, 10, 20, 45, 90)] for k in ("mlp", "flat", "gap", "aug", "gap_tta")},
          "| shift 0/1/2/3 samples (0/60/120/180 pm):", {k: [g(k, "shift", q, "shifts") for q in (0, 1, 2, 3)] for k in ("mlp", "flat", "gap", "aug")}, f"| largest class {maj:.3f}")


# ---------------------------------------------------------------------------------------------- pool
def fig_pool():
    P = patches_B(); m = patch_cnn("gap")
    with torch.no_grad():
        pr = F.softmax(m(torch.tensor(P["Z"][:, None])), 1).numpy()
    ok = np.nonzero((P["y"] == 1) & (pr.argmax(1) == 1))[0]; j = ok[np.argmin(np.abs(pr[ok, 1] - np.median(pr[ok, 1])))]
    with torch.no_grad():
        a2 = m.features(torch.tensor(P["Z"][j:j + 1, None]))[1][0].numpy()        # (16, 8, 8)
    ch = int(np.argmax(a2.reshape(16, -1).std(1))); A = np.round(a2[ch], 1); Pm = A.reshape(4, 2, 4, 2).max((1, 3))
    f = new(8.7, 5.0); vmax = max(A.max(), 1e-6); cm = LinearSegmentedColormap.from_list("b", ["#0f172a", "#1e3a8a", "#60a5fa"])
    ax = f.add_axes([0.02, 0.05, 0.5, 0.82]); ax.imshow(A, cmap=cm, vmin=0, vmax=vmax); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for (r, c), v in np.ndenumerate(A):
        ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=13, color=INK)
    for r in range(4):
        for c in range(4):
            blk = A[2 * r:2 * r + 2, 2 * c:2 * c + 2]; rr, cc = np.unravel_index(np.argmax(blk), (2, 2))
            ax.add_patch(Rectangle((2 * c + cc - 0.45, 2 * r + rr - 0.45), 0.9, 0.9, fill=False, ec=GREEN, lw=2.5))
            ax.add_patch(Rectangle((2 * c - 0.5, 2 * r - 0.5), 2, 2, fill=False, ec=MUTED, lw=1.5))
    ax.set_title("8 × 8 feature map", loc="left", fontsize=19)
    a2x = f.add_axes([0.655, 0.26, 0.3, 0.4]); a2x.imshow(Pm, cmap=cm, vmin=0, vmax=vmax); a2x.set_xticks([]); a2x.set_yticks([]); a2x.grid(False)
    for (r, c), v in np.ndenumerate(Pm):
        a2x.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=13, color=GREEN)
    a2x.set_title("4 × 4 after pooling", loc="left", fontsize=19)
    f.patches.append(FancyArrowPatch((0.53, 0.46), (0.645, 0.46), transform=f.transFigure, arrowstyle="-|>", mutation_scale=26, color=MUTED, lw=3))
    f.text(0.588, 0.5, "max of\neach 2 × 2", ha="center", va="bottom", fontsize=15, color=MUTED)
    done(f, "fig_pool")
    print(f"  pool: patch CNN 'gap', layer-2 output (after ReLU), channel {ch + 1} of 16, film patch {j} of image B (p film {pr[j, 1]:.3f}); 8 x 8 map max {A.max():.1f}, "
          f"zeros {int((A == 0).sum())} of 64; pooled 4 x 4: {np.round(Pm.astype(float), 1).tolist()}")


# ---------------------------------------------------------------------------------------------- depth
def fig_depth():
    P = patches_B(); ytr = P["y_all"][P["g_all"] != 1]; sh = np.bincount(ytr) / len(ytr); H = float(-(sh * np.log(sh)).sum()); maj = maj_B()
    D = NJ["depth"]; ns = sorted({d["n"] for d in D}); f = new(17.4, 6.4)
    axs = [f.add_axes([0.07, 0.15, 0.42, 0.78]), f.add_axes([0.575, 0.15, 0.42, 0.78])]
    for d in D:
        x = ns.index(d["n"]) + (0.13 if d["residual"] else -0.13); c = GREEN if d["residual"] else RED; k = len(d["train_loss"])
        jit = np.linspace(-0.06, 0.06, k)
        axs[0].plot(x + jit, d["train_loss"], "o", color=c, ms=10, mec="none", alpha=0.9)
        axs[1].plot(x + jit, 100 * np.array(d["test_acc"]), "o", color=c, ms=10, mec="none", alpha=0.9)
    axs[0].set_yscale("log"); axs[0].axhline(H, color=FAINT, ls="--", lw=2); axs[0].text(-0.4, H * 1.15, "always the largest class", color=MUTED, fontsize=17)
    axs[0].set_ylabel("training loss after 40 epochs"); axs[0].set_ylim(0.007, 3); axs[0].set_yticks([0.01, 0.1, 1]); axs[0].set_yticklabels(["0.01", "0.1", "1"]); axs[0].yaxis.set_minor_formatter(NullFormatter())
    axs[1].axhline(100 * maj, color=FAINT, ls="--", lw=2); axs[1].text(-0.4, 100 * maj + 2, "largest class", color=MUTED, fontsize=17)
    axs[1].set_ylabel("accuracy on image B (%)"); axs[1].set_ylim(40, 104)
    for a in axs:
        a.set_xticks(range(len(ns))); a.set_xticklabels([str(q) for q in ns]); a.set_xlabel("number of convolutions"); a.set_xlim(-0.5, len(ns) - 0.5); a.grid(axis="x", visible=False)
    axs[1].legend(handles=[Line2D([], [], marker="o", ls="", color=RED, ms=11, label="plain stack"), Line2D([], [], marker="o", ls="", color=GREEN, ms=11, label="with residual connections")],
                  loc="lower left", fontsize=18)
    done(f, "fig_depth")
    print(f"  depth (5 seeds each): always-largest-class loss {H:.3f}, largest class on B {maj:.3f};",
          [(d["n"], "res" if d["residual"] else "plain", np.round(d["train_loss"], 3).tolist(), np.round(d["test_acc"], 3).tolist()) for d in D])


# ---------------------------------------------------------------------------------------------- unet drawing
def fig_unet():
    m = unet("plain"); w = UN["w"]["plain"]
    npar = lambda *ks: int(sum(np.asarray(w[k][j]["W"]).size + np.asarray(w[k][j]["b"]).size for k in ks for j in range(2)) if ks[0] not in ("u1", "u2", "out") else
                          sum(np.asarray(w[k]["W"]).size + np.asarray(w[k]["b"]).size for k in ks))
    P = {"e1": npar("e1"), "e2": npar("e2"), "b": npar("b"), "u2": npar("u2"), "d2": npar("d2"), "u1": npar("u1"), "d1": npar("d1"), "out": npar("out")}
    total = sum(P.values()); assert total == C.n_params(m)
    r0, c0, n = 190, 210, 128; win = XB[r0:r0 + n, c0:c0 + n]
    with torch.no_grad():
        cls = m(win[None, None])[0].argmax(0).numpy()
    f = new(17.4, 7.4); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 17.4); ax.set_ylim(0, 7.4); ax.axis("off"); ax.grid(False)
    Y = {1: 5.5, 2: 3.55, 3: 1.75}; Hh = {1: 2.3, 2: 1.45, 3: 0.95}; Wd = {16: 0.42, 32: 0.62, 64: 0.85, 3: 0.22}
    def blk(x, lev, ch, col, top, bottom):
        h, wd = Hh[lev], Wd[ch]; ax.add_patch(Rectangle((x - wd / 2, Y[lev] - h / 2), wd, h, fc=PANEL, ec=col, lw=3))
        ax.text(x, Y[lev] + h / 2 + 0.1, top, ha="center", va="bottom", fontsize=17, color=INK)
        ax.text(x, Y[lev] - h / 2 - 0.08, bottom, ha="center", va="top", fontsize=15, color=MUTED)
        return x, wd
    def arrow(p, q, col, ls="-", lw=3):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=22, color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
    sz = {1: 128, 2: 64, 3: 32}
    # input picture
    ax.imshow(BYTE_B[r0:r0 + n, c0:c0 + n], cmap="gray", vmin=0, vmax=255, extent=[0.25, 2.25, Y[1] - 1.0, Y[1] + 1.0], zorder=2)
    ax.text(1.25, Y[1] + 1.12, "input 1 @ 128²", ha="center", va="bottom", fontsize=17)
    X = {"e1": 3.5, "e2": 5.4, "b": 8.0, "d2": 10.6, "d1": 12.5, "out": 13.8}
    blk(X["e1"], 1, 16, BLUE, "16 @ 128²", f"{P['e1']:,}".replace(",", " "))
    blk(X["e2"], 2, 32, BLUE, "32 @ 64²", f"{P['e2']:,}".replace(",", " "))
    blk(X["b"], 3, 64, BLUE, "64 @ 32²", f"{P['b']:,}".replace(",", " "))
    blk(X["d2"], 2, 32, GREEN, "32 @ 64²", f"{P['u2'] + P['d2']:,}".replace(",", " "))
    blk(X["d1"], 1, 16, GREEN, "16 @ 128²", f"{P['u1'] + P['d1']:,}".replace(",", " "))
    blk(X["out"], 1, 3, YELLOW, "3 @ 128²", f"{P['out']}")
    # output picture
    q = np.zeros((n, n, 4)); q[..., :3] = matplotlib.colors.to_rgb("#0f172a"); q[..., 3] = 1
    for k, c in PIX_COL.items():
        q[cls == k] = (*matplotlib.colors.to_rgb(c), 1)
    ax.imshow(q, extent=[14.75, 16.75, Y[1] - 1.0, Y[1] + 1.0], interpolation="nearest", zorder=2); ax.text(15.75, Y[1] + 1.12, "class map", ha="center", va="bottom", fontsize=17)
    # arrows
    arrow((2.3, Y[1]), (X["e1"] - 0.25, Y[1]), INK)
    arrow((X["e1"] + 0.1, Y[1] - Hh[1] / 2 - 0.45), (X["e2"] - 0.35, Y[2] + 0.1), RED)
    arrow((X["e2"] + 0.1, Y[2] - Hh[2] / 2 - 0.45), (X["b"] - 0.5, Y[3] + 0.05), RED)
    arrow((X["b"] + 0.5, Y[3] + 0.05), (X["d2"] - 0.1, Y[2] - Hh[2] / 2 - 0.45), GREEN)
    arrow((X["d2"] + 0.35, Y[2] + 0.1), (X["d1"] - 0.1, Y[1] - Hh[1] / 2 - 0.45), GREEN)
    arrow((X["e1"] + 0.25, Y[1]), (X["d1"] - 0.25, Y[1]), MUTED, ls=(0, (5, 4)), lw=2.5)
    arrow((X["e2"] + 0.35, Y[2]), (X["d2"] - 0.35, Y[2]), MUTED, ls=(0, (5, 4)), lw=2.5)
    arrow((X["d1"] + 0.25, Y[1]), (X["out"] - 0.13, Y[1]), YELLOW)
    arrow((X["out"] + 0.13, Y[1]), (14.7, Y[1]), INK)
    for lev in (1, 2):
        ax.text((X[f"e{lev}"] + X[f"d{lev}"]) / 2, Y[lev] - 0.12, f"pixel {GRID_PM * 2 ** (lev - 1):.0f} pm", ha="center", va="top", fontsize=17, color=MUTED)
    ax.text(X["b"], Y[3] - Hh[3] / 2 - 0.5, f"pixel {GRID_PM * 4:.0f} pm", ha="center", va="top", fontsize=17, color=MUTED)
    # legend
    L = [(INK, "-", "conv 3 × 3 + ReLU (× 2) in each block"), (RED, "-", "max pool 2 × 2"), (GREEN, "-", "transposed conv 2 × 2 (up)"),
         (MUTED, (0, (5, 4)), "copy (skip connection)"), (YELLOW, "-", "conv 1 × 1: 3 scores per pixel")]
    for i, (c, ls, t) in enumerate(L):
        y = 2.1 - 0.42 * i; ax.add_patch(FancyArrowPatch((11.2, y), (11.9, y), arrowstyle="-|>", mutation_scale=20, color=c, lw=3, ls=ls)); ax.text(12.05, y, t, va="center", fontsize=16)
    ax.text(0.25, 0.35, f"{total:,} parameters".replace(",", " "), ha="left", va="bottom", fontsize=22, color=YELLOW, fontweight="bold")
    ax.text(0.25, 0.95, "numbers under the blocks: parameters", ha="left", va="bottom", fontsize=15, color=MUTED)
    done(f, "fig_unet")
    print(f"  unet: parameters per block {P}; total {total}; input window {n} x {n} px at ({r0}, {c0}) of image B; output classes {np.bincount(cls.ravel(), minlength=3).tolist()} px")


# ---------------------------------------------------------------------------------------------- result
def errors_rgba(pred, true, r0, r1, c0, c1):
    p, t = pred[r0:r1, c0:c1], true[r0:r1, c0:c1]; q = np.zeros(p.shape + (4,)); v = t != 255
    tp = v & (p > 0) & (t > 0) & (p == t); wc = v & (p > 0) & (t > 0) & (p != t); fp = v & (p > 0) & (t == 0); fn = v & (p == 0) & (t > 0)
    for sel, c in ((tp, GREEN), (fp, RED), (fn, YELLOW), (wc, "#ffffff")):
        q[sel] = (*matplotlib.colors.to_rgb(c), 0.9)
    q[~v] = (0.04, 0.06, 0.1, 0.72)
    return q, {k: int(s.sum()) for k, s in (("tp", tp), ("fp", fp), ("fn", fn), ("wrong class", wc))}


def fig_result():
    r0, r1, c0, c1 = 150, 350, 228, 488; pred = PROB["plain"].argmax(0); S = UN["w"]["plain"]["scores"]
    f = new(17.4, 5.3); axs = [f.add_axes([0.003 + 0.25 * i, 0.12, 0.244, 0.74]) for i in range(4)]
    for a in axs:
        image(a, BYTE_B, r0, r1, c0, c1); a.set_aspect("equal")
    overlay(axs[1], MASK_B, r0, r1, c0, c1, alpha=0.85, dim=MASK_B == 255); overlay(axs[2], pred, r0, r1, c0, c1, alpha=0.85)
    q, cnt = errors_rgba(pred, MASK_B, r0, r1, c0, c1); axs[3].imshow(q, interpolation="nearest", extent=[c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5])
    for a, t in zip(axs, ("image B", "true labels", "U-Net prediction", "errors")):
        a.set_title(t, loc="left", fontsize=21)
    scalebar(axs[0], c1 - 8, r1 - 10, 1)
    axs[3].text(c0 + 4, r1 - 4, f"whole image B: IoU substrate {S['iou_sub']:.2f}, film {S['iou_film']:.2f}\npixel accuracy {pct(S['acc'])}", fontsize=13, color=INK, va="bottom",
                bbox=dict(fc="#0b0f19", ec="none", alpha=0.8, pad=3))
    for k, (c, t) in enumerate(((GREEN, "column found"), (RED, "false column"), (YELLOW, "missed column"), ("#ffffff", "wrong class"), (FAINT, "no label (dark)"))):
        f.text(0.36 + 0.13 * k, 0.025, "●", color=c, fontsize=17); f.text(0.375 + 0.13 * k, 0.025, t, fontsize=16, color=MUTED)
    done(f, "fig_result")
    print(f"  result: window rows {r0}-{r1}, columns {c0}-{c1} of image B; error pixels in the window {cnt}; whole image B: IoU substrate {S['iou_sub']:.3f}, film {S['iou_film']:.3f}, "
          f"mean {S['miou']:.3f}, pixel accuracy {S['acc']:.4f} (all background {S['acc_bg']:.4f})")


# ---------------------------------------------------------------------------------------------- image E
def fig_imageE():
    E = IJ["images"][4]; byte = E["img"]; n = byte.shape[0]; cls = PROB_E.argmax(0)
    f = new(11.6, 5.9); a0 = f.add_axes([0.005, 0.02, 0.49, 0.86]); a1 = f.add_axes([0.505, 0.02, 0.49, 0.86])
    image(a0, byte, 0, n, 0, n); image(a1, byte, 0, n, 0, n); overlay(a1, cls, 0, n, 0, n, alpha=0.8)
    a0.set_title("image E: no labels, never used", loc="left", fontsize=20); a1.set_title("prediction of the U-Net", loc="left", fontsize=20)
    scalebar(a0, n - 25, n - 25, 2)
    fc, cc = C.find_columns(PROB_E)
    done(f, "fig_imageE")
    print(f"  imageE: {n} x {n} px; predicted pixels background/substrate/film {np.bincount(cls.ravel(), minlength=3).tolist()}; columns found (find_columns): {len(fc)}, "
          f"substrate {int((cc == 0).sum())}, film {int((cc == 1).sum())}")


# ---------------------------------------------------------------------------------------------- training
def fig_training():
    h = np.array(UN["w"]["plain"]["hist"]); bg = UN["w"]["plain"]["scores"]["acc_bg"]
    f = new(11.6, 5.6); a0 = f.add_axes([0.1, 0.16, 0.36, 0.76]); a1 = f.add_axes([0.6, 0.16, 0.38, 0.76])
    a0.plot(h[:, 0], h[:, 1], color=DATA, lw=3); a0.set_yscale("log"); a0.set_xlabel("training step"); a0.set_ylabel("training loss (cross-entropy)")
    a0.set_yticks([0.01, 0.1, 1]); a0.set_yticklabels(["0.01", "0.1", "1"]); a0.yaxis.set_minor_formatter(NullFormatter())
    a1.plot(h[:, 0], h[:, 5], color=INK, lw=3, label="pixel accuracy"); a1.plot(h[:, 0], h[:, 3], color=BLUE, lw=3, label="IoU substrate"); a1.plot(h[:, 0], h[:, 4], color=ORANGE, lw=3, label="IoU film")
    a1.axhline(bg, color=FAINT, ls="--", lw=2); a1.text(h[-1, 0], bg - 0.03, "all background", ha="right", va="top", color=MUTED, fontsize=16)
    a1.set_ylim(0, 1.02); a1.set_xlabel("training step"); a1.set_ylabel("score on image B"); a1.legend(loc="lower right", fontsize=16, bbox_to_anchor=(1, 0.08))
    for a in (a0, a1):
        a.set_xticks([0, 500, 1000, 1500])
    done(f, "fig_training")
    k = [list(h[:, 0]).index(s) for s in (1, 100, 500, 1500)]
    print("  training (plain U-Net, A, C, D -> B): step, loss, IoU sub, IoU film, accuracy:", [(int(h[i, 0]), *[float(q) for q in h[i, [1, 3, 4, 5]]]) for i in k], f"| all background {bg:.4f}")


# ---------------------------------------------------------------------------------------------- losses
def fig_losses():
    L = [("ce", "cross-entropy"), ("ce+dice", "cross-entropy\n+ Dice"), ("dice", "Dice only"), ("wce", "weighted\ncross-entropy")]
    f = new(11.6, 5.6); ax = f.add_axes([0.1, 0.17, 0.88, 0.75]); w = 0.36; x = np.arange(len(L))
    for j, (key, col, lab) in enumerate((("iou_sub", BLUE, "substrate columns"), ("iou_film", ORANGE, "film columns"))):
        v = [UN[k]["mean"][key] for k, _ in L]; b = ax.bar(x + (j - 0.5) * w, v, w, color=col, label=lab)
        for r, q in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, q + 0.015, f"{q:.2f}", ha="center", fontsize=17, color=col)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab in L], fontsize=18); ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_ylabel("IoU, new image")
    ax.grid(axis="x", visible=False); ax.legend(loc="upper left", ncol=2, fontsize=18)
    ax.text(0.99, 0.84, "cross-entropy: mean of 3 seeds\nother losses: 1 seed", transform=ax.transAxes, ha="right", fontsize=14, color=MUTED)
    done(f, "fig_losses")
    print("  losses (leave one image out, IoU substrate, film, pixel accuracy):", {k: (UN[k]["mean"]["iou_sub"], UN[k]["mean"]["iou_film"], UN[k]["mean"]["acc"]) for k, _ in L})


# ---------------------------------------------------------------------------------------------- skip
def fig_skip():
    lv = [2, 3, 4]; f = new(11.6, 5.6); a0 = f.add_axes([0.1, 0.17, 0.38, 0.75]); a1 = f.add_axes([0.6, 0.17, 0.38, 0.75]); res = {}
    for s, c, lab, dx in (("skip", GREEN, "with skip connections", -0.06), ("noskip", RED, "without", 0.06)):
        iou = [UN[f"depth{l}_{s}"]["mean"]["iou_film"] for l in lv]; pos = [np.nan if UN[f"depth{l}_{s}"]["mean"]["pos_pm"] is None else UN[f"depth{l}_{s}"]["mean"]["pos_pm"] for l in lv]; res[s] = (iou, pos)
        a0.plot(np.array(lv) + dx, iou, "o-", color=c, ms=11, label=lab)
        ok = [i for i, p in enumerate(pos) if p == p]
        a1.plot(np.array(lv)[ok] + dx, np.array(pos)[ok], "o-", color=c, ms=11)
    for i, l in enumerate(lv):
        if res["noskip"][0][i] == 0:
            a0.text(l - 0.75, 0.02, "did not train\n(1 seed)", ha="center", va="bottom", fontsize=15, color=RED)
        if res["noskip"][1][i] != res["noskip"][1][i]:
            a1.text(4.35, 5.25, "4 levels without:\nno columns found", ha="right", fontsize=15, color=RED)
    a0.set_ylim(-0.04, 1); a0.set_ylabel("IoU film, new image"); a0.legend(loc="lower left", fontsize=16, bbox_to_anchor=(0, 0.3))
    a1.set_ylabel("position error (pm)"); a1.set_ylim(5, 10.5)
    for a in (a0, a1):
        a.set_xticks(lv); a.set_xlabel("number of levels"); a.set_xlim(1.6, 4.4)
    done(f, "fig_skip")
    print("  skip (leave one image out, 1 seed; film IoU, position error pm) for 2/3/4 levels:", {k: (np.round(v[0], 3).tolist(), np.round(v[1], 2).tolist()) for k, v in res.items()},
          "| parameters:", {f"depth{l}_{s}": UN[f"depth{l}_{s}"]["params"] for l in lv for s in ("skip", "noskip")})


# ---------------------------------------------------------------------------------------------- split
def fig_split():
    t = UN["tiles"]["miou"]; ce = UN["ce"]["mean"]["miou"]; per = [r[KEYS.index("miou")] for r in UN["ce"]["per_image"]]
    f = new(8.7, 5.4); ax = f.add_axes([0.14, 0.2, 0.84, 0.74]); b = ax.bar([0, 1], [t, ce], 0.55, color=[YELLOW, RED])
    for k, v in enumerate([t, ce]):
        ax.text(k + 0.3, v, f"{v:.2f}", va="center", fontsize=19, color=INK, fontweight="bold")
    ax.plot(np.ones(4) + np.linspace(-0.12, 0.12, 4), per, "o", color=INK, ms=9, mec="#0b0f19")
    for k, v in enumerate(per):
        ax.text(1 + np.linspace(-0.12, 0.12, 4)[k], v - 0.035, "ABCD"[k], ha="center", va="top", fontsize=14, color=MUTED)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["random tiles\nof all four images", "a new image"], fontsize=18); ax.set_ylim(0, 1); ax.set_ylabel("mean IoU"); ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.5, 1.6)
    done(f, "fig_split")
    print(f"  split: random tiles ({UN['tiles']['n_train']} train / {UN['tiles']['n_test']} test tiles of 96 px) mean IoU {t:.3f}; new image (3 seeds) {ce:.3f}; per image A-D {np.round(per, 3).tolist()}")


# ---------------------------------------------------------------------------------------------- ladder
def fig_ladder():
    R = [r for r in LAD if r["input"] != "256 pixels, raw counts"]; n = len(R); y = np.arange(n)[::-1]
    f = new(17.4, 7.4); ax = f.add_axes([0.36, 0.11, 0.6, 0.86])
    new_ = lambda r: r["model"].startswith("CNN") or r["model"].startswith("U-Net")
    cols = [GREEN if new_(r) else FAINT for r in R]
    ax.barh(y, [100 * r["image"] for r in R], 0.62, color=cols, xerr=[100 * r["sd"] for r in R], error_kw=dict(ecolor=INK, lw=2, capsize=4))
    for yy, r in zip(y, R):
        ax.text(100 * (r["image"] + r["sd"]) + 0.8, yy, f"{100 * r['image']:.1f}", va="center", fontsize=19, color=INK, fontweight="bold" if new_(r) else "normal")
    ax.set_yticks(y); ax.set_yticklabels([f"{r['model']}\n{r['input']}" if r["input"] != "–" else r["model"] for r in R], fontsize=16, linespacing=1.15)
    for t, r in zip(ax.get_yticklabels(), R):
        t.set_color(GREEN if new_(r) else INK)
    ax.set_xlim(40, 105); ax.set_xticks(range(40, 101, 10)); ax.set_xlabel("accuracy on the candidates of a new image (%)"); ax.grid(axis="y", visible=False)
    done(f, "fig_ladder")
    print("  ladder (leave one image out):", [(r["model"], r["input"], round(r["image"], 4), round(r["sd"], 4)) for r in R])


# ---------------------------------------------------------------------------------------------- segmentation robustness
def fig_seg_robust():
    R = UN["rob"]; f = new(17.4, 6.2); K = [("plain", RED, "no augmentation"), ("geo", YELLOW, "rotations, mirrors"), ("aug", GREEN, "+ intensity changes")]
    a0 = f.add_axes([0.065, 0.16, 0.3, 0.72]); a1 = f.add_axes([0.42, 0.16, 0.27, 0.72]); a2 = f.add_axes([0.745, 0.16, 0.25, 0.72])
    for k, c, lab in K:
        a0.plot(R["angles"], [q[0] for q in R[k]["rot"]], "o-", color=c, ms=6, label=lab)
        a1.plot(R["ramps"], [q[0] for q in R[k]["ramp_x"]], "o-", color=c, ms=6)
    a0.set_xlabel("rotation of the image (degrees)"); a0.set_ylabel("mean IoU on image B"); a0.set_xticks(range(0, 91, 30)); a0.set_ylim(0, 1)
    a0.legend(loc="lower left", fontsize=15.5, title="trained with", title_fontsize=15.5)
    a0.get_legend().get_title().set_color(MUTED)
    a1.set_xlabel("ramp along x, amplitude (std)"); a1.set_ylim(0, 1); a1.set_xticks([-2, -1, 0, 1, 2])
    labs = ["unchanged", "mirror\nleft-right", "mirror\nup-down", "half-pixel\nshift"]; w = 0.26; vals = {}
    for j, (k, c, _) in enumerate(K):
        v = [R[k]["rot"][0][0], R[k]["flip_lr"][0], R[k]["flip_ud"][0], R[k]["half_pixel"][0]]; vals[k] = v
        a2.bar(np.arange(4) + (j - 1) * w, v, w, color=c)
    a2.set_xticks(range(4)); a2.set_xticklabels(labs, fontsize=15); a2.set_ylim(0, 1); a2.grid(axis="x", visible=False)
    for a, t in zip((a0, a1, a2), ("(a)", "(b)", "(c)")):
        a.set_title(t, loc="left", fontsize=20, color=MUTED)
    done(f, "fig_seg_robust")
    g = lambda k, v: round(R[k]["rot"][R["angles"].index(v)][0], 3)
    print("  seg_robust (mean IoU on B): rotation 0/10/45/90:", {k: [g(k, a) for a in (0, 10, 45, 90)] for k, _, _ in K}, "| ramp", R["ramps"], ":",
          {k: [round(q[0], 3) for q in R[k]["ramp_x"]] for k, _, _ in K}, "| unchanged, mirror lr, mirror ud, half pixel:", {k: np.round(v, 3).tolist() for k, v in vals.items()})


# ---------------------------------------------------------------------------------------------- shortcut
def fig_shortcut(key="plain", name="fig_shortcut", amp=1.5):
    m = unet(key); r0, r1, c0, c1 = 180, 340, 170, 390
    xx = torch.linspace(-1, 1, XB.shape[1])[None, :]; xr = restd(XB + amp * xx)
    p0 = C.predict_image(m, XB).numpy(); p1 = C.predict_image(m, xr).numpy(); c_0, c_1 = p0.argmax(0), p1.argmax(0)
    agree = float((c_0 == PROB[key].argmax(0)).mean())
    toB = lambda t: np.clip(t.numpy() / 4 * 127.5 + 127.5, 0, 255)
    f = new(17.4, 4.9); axs = [f.add_axes([0.003 + 0.25 * i, 0.02, 0.244, 0.8]) for i in range(4)]
    for a, img_, cl, t in ((axs[0], toB(XB), None, "image B"), (axs[1], toB(XB), c_0, "prediction"), (axs[2], toB(xr), None, f"with ramp {amp:+g}"), (axs[3], toB(xr), c_1, "prediction with ramp")):
        image(a, img_, r0, r1, c0, c1); a.set_aspect("equal"); a.set_title(t, loc="left", fontsize=21)
        if cl is not None:
            overlay(a, cl, r0, r1, c0, c1, alpha=0.85)
    names = ["background", "substrate", "film"]
    M = np.array([[int(((c_0 == a) & (c_1 == b)).sum()) for b in range(3)] for a in range(3)])
    W = np.array([[int(((c_0[r0:r1, c0:c1] == a) & (c_1[r0:r1, c0:c1] == b)).sum()) for b in range(3)] for a in range(3)])
    off = sorted([(M[a, b], a, b) for a in range(3) for b in range(3) if a != b], reverse=True)
    big = off[0]; axs[3].text(c0 + 4, r1 - 4, f"{names[big[1]]} → {names[big[2]]}: {big[0]} px (whole image)", fontsize=13, color=INK, va="bottom", bbox=dict(fc="#0b0f19", ec="none", alpha=0.8, pad=3))
    scalebar(axs[0], c1 - 8, r1 - 10, 1)
    sc0 = C.seg_scores(c_0, MASK_B); sc1 = C.seg_scores(c_1, MASK_B)
    done(f, name)
    print(f"  {name[4:]} ({key} U-Net, ramp {amp:+g} along x): agreement of the recomputed prediction with seg.prob_{key}: {agree:.4f}; whole image class changes (from -> to, px): "
          + ", ".join(f"{names[a]}->{names[b]} {v}" for v, a, b in off if v > 0) + f"; in the window: {W.tolist()} (rows: before, columns: after); "
          f"film pixels before {int((c_0 == 2).sum())}, after {int((c_1 == 2).sum())}; substrate before {int((c_0 == 1).sum())}, after {int((c_1 == 1).sum())}; IoU film {sc0['iou_film']:.3f} -> {sc1['iou_film']:.3f}, mean IoU {sc0['miou']:.3f} -> {sc1['miou']:.3f}")


def fig_shortcut_aug():
    fig_shortcut("aug", "fig_shortcut_aug")


# ---------------------------------------------------------------------------------------------- saliency
def fig_saliency():
    T = SJ["targets"]; cl = np.array(T["cls"]); pp = np.array(T["p"]["plain"]); H = T["half"]; occ_h, st = T["occ_half"], T["occ_stride"]
    # The substrate target is typical (p = 1, as for all 12). Most film and noise targets are saturated too (p = 1 or 0), and their
    # occlusion maps are empty; target 15 (a film column, p = 1) and 25 (a noise maximum, p = 0.18) show what occlusion can show.
    pick = [0, 15, 25]
    xbyte = BYTE_B; f = new(13.2, 7.6)
    heads = ["image window", "gradient saliency", "occlusion", "random weights"]
    gs = f.add_gridspec(3, 4, left=0.215, right=0.995, top=0.93, bottom=0.07, wspace=0.04, hspace=0.06); vmax_o = 1.0                      # change of p, -1 ... +1
    rowlab = ["substrate column", "film column", "noise maximum"]
    for i, j in enumerate(pick):
        r, c = T["rc"][j]; win = xbyte[r - H:r + H, c - H:c + H]
        for col in range(4):
            a = f.add_subplot(gs[i, col]); a.imshow(win, cmap="gray", vmin=0, vmax=255, extent=[-H - 0.5, H - 0.5, H - 0.5, -H - 0.5]); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            if col == 1:
                a.imshow(SJ["sal_plain"][j] / 255, cmap=HEAT, vmin=0, vmax=1, extent=[-H - 0.5, H - 0.5, H - 0.5, -H - 0.5])
            elif col == 2:
                O = SJ["occ_plain"][j]; e = occ_h + st / 2
                q = DIV((O / vmax_o + 1) / 2); q[..., 3] = np.clip(np.abs(O) / 0.2, 0, 1) * 0.9
                a.imshow(q, extent=[-e, e, e, -e], interpolation="nearest"); a.add_patch(Rectangle((-e, -e), 2 * e, 2 * e, fill=False, ec=MUTED, lw=1, ls=":"))
            elif col == 3:
                a.imshow(SJ["sal_random"][j] / 255, cmap=HEAT, vmin=0, vmax=1, extent=[-H - 0.5, H - 0.5, H - 0.5, -H - 0.5])
            a.add_patch(Circle((0, 0), 19, fill=False, ec=INK, ls=(0, (4, 3)), lw=1.6)); a.plot([0], [0], "+", color=INK, ms=10, mew=2)
            a.set_xlim(-H - 0.5, H - 0.5); a.set_ylim(H - 0.5, -H - 0.5)
            if i == 0:
                a.set_title(heads[col], fontsize=17)
        f.text(0.205, 0.93 - (i + 0.5) * 0.287, rowlab[i], ha="right", va="center", fontsize=18, color=CLS_COL[i], fontweight="bold")
        f.text(0.205, 0.93 - (i + 0.5) * 0.287 - 0.06, f"p({['substrate', 'film', 'film'][i]}) = {pp[j]:.2f}", ha="right", va="center", fontsize=15, color=MUTED)
    f.text(0.005, 0.012, "dashed circle: radius 0.38 nm (nearest columns).  Occlusion: change of p when a 5 × 5 px square is covered (red: p falls, blue: p rises).", fontsize=13.5, color=MUTED, va="bottom")
    done(f, "fig_saliency")
    print(f"  saliency: targets {pick} (classes {cl[pick].tolist()}, pixel (row, col) {[T['rc'][j] for j in pick]}), scored class {[T['score_cls'][j] for j in pick]}, p {pp[pick].round(3).tolist()}; "
          f"occlusion largest drop {[round(float(SJ['occ_plain'][j].max()), 3) for j in pick]}, colour range +-{vmax_o:.3f}")


# ---------------------------------------------------------------------------------------------- Grad-CAM
def fig_gradcam():
    P = patches_B(); m = patch_cnn("gap"); Z = torch.tensor(P["Z"][:, None])
    with torch.no_grad():
        pr = F.softmax(m(Z), 1).numpy()
    pick = []
    for k in range(3):
        ok = np.nonzero((P["y"] == k) & (pr.argmax(1) == k))[0]; pick.append(int(ok[np.argmin(np.abs(pr[ok, k] - np.median(pr[ok, k])))]))
    f = new(11.6, 6.6); gs = f.add_gridspec(3, 3, left=0.25, right=0.8, top=0.92, bottom=0.01, wspace=0.06, hspace=0.06); info = []
    for i, j in enumerate(pick):
        x = Z[j:j + 1].clone().requires_grad_(True); a1, a2, a3 = m.features(x); a3.retain_grad(); s = m.fc(a3.mean((2, 3)))[0, i]; s.backward()
        wts = a3.grad[0].mean((1, 2)); cam = F.relu((wts[:, None, None] * a3[0]).sum(0)).detach()
        up = F.interpolate(cam[None, None], size=(16, 16), mode="bilinear", align_corners=False)[0, 0].numpy(); up = up / (up.max() + 1e-12)
        sal = x.grad[0, 0].abs().numpy(); sal = sal / sal.max()
        for col, (ov, t) in enumerate(((None, "patch"), (up, "Grad-CAM"), (sal, "gradient saliency"))):
            a = f.add_subplot(gs[i, col]); a.imshow(P["Z"][j], cmap="gray", vmin=-2.5, vmax=2.5, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            if ov is not None:
                a.imshow(ov, cmap=HEAT, vmin=0, vmax=1, interpolation="bilinear" if col == 1 else "nearest")
            for sp in a.spines.values():
                sp.set_color(CLS_COL[i]); sp.set_linewidth(2.5)
            if i == 0:
                a.set_title(t, fontsize=17)
        f.text(0.24, 0.92 - (i + 0.5) * 0.303, CLS[i] + (" column" if i < 2 else ""), ha="right", va="center", fontsize=18, color=CLS_COL[i], fontweight="bold")
        f.text(0.24, 0.92 - (i + 0.5) * 0.303 - 0.065, f"p = {pr[j, i]:.2f}", ha="right", va="center", fontsize=15, color=MUTED)
        info.append((j, round(float(pr[j, i]), 3), np.round(cam.numpy().astype(float), 2).tolist()))
    f.text(0.815, 0.62, "Grad-CAM:\n4 × 4 map of the\nlast convolution,\nupsampled", fontsize=14, color=MUTED, va="center")
    f.text(0.815, 0.3, "saliency:\none value per\ninput pixel", fontsize=14, color=MUTED, va="center")
    done(f, "fig_gradcam")
    print("  gradcam (patch CNN 'gap', image B; patch, p of its class, 4 x 4 Grad-CAM before upsampling):", info)


FIGS = {"kpi": fig_kpi, "task": fig_task, "kernels": fig_kernels, "robust": fig_robust, "pool": fig_pool, "depth": fig_depth, "unet": fig_unet, "result": fig_result,
        "imageE": fig_imageE, "training": fig_training, "losses": fig_losses, "skip": fig_skip, "split": fig_split, "ladder": fig_ladder, "seg_robust": fig_seg_robust,
        "shortcut": fig_shortcut, "shortcut_aug": fig_shortcut_aug, "saliency": fig_saliency, "gradcam": fig_gradcam}
if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
