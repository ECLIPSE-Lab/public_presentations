"""Make the static figures of the Week 8 deck (img/fig_*.png, img/kpi_*.png) and the data of the explainers (xp/data/*.json).

Usage (needs torch, numpy, scipy, scikit-learn, matplotlib; run from the deck folder):
    python xp/prep/make_figs.py WORK_DIR POOL.npz [name ...]
Reads WORK_DIR/part?.json and the arrays that make_nets.py wrote there. Without names the script makes everything.
The speaker notes quote the printed numbers.

Figures
  kpi       : the three small pictures of the opening slide
  pool      : the four labelled images and the 86 images of the unlabelled pool (opening)
  scratch   : accuracy against the number of labels for a CNN from scratch: test, training, the spread of the draws (Act 1)
  blind     : what more labels do not buy: the CNN from scratch on rotated, ramped and noisy test patches (Act 1)
  augmented : the same four tests without and with augmentation (Act 2)
  augs      : one patch under every transformation: five that the physics allows, three that it does not (Act 2)
  ablation  : every augmentation alone, at 48 labels and with all labels (Act 2)
  leak      : "augment, then split" against "split, then augment" (Act 2)
  unet      : the U-Net of Week 7 trained on one labelled crop, without and with augmentation (Act 2)
  stages    : a linear probe on each stage of a ResNet-18, ImageNet weights against random weights (Act 3)
  finetune  : test accuracy against the step for four ways to train the whole ResNet-18 (Act 3)
  sim       : the real image B next to simulated images (Act 4)
  simgap    : accuracy on the real image for five simulators (Act 4)
  views     : two views of six unlabelled candidates (Act 5)
  simclr    : the SimCLR loss, the probe accuracy and the collapse (Act 5)
  invariance: what the views contain decides what the embedding ignores (Act 5)
  mae       : a window of an unlabelled image with 75 % of its patches hidden (Act 5)
  dino      : image B through DINOv2: the tokens as colours, and three clusters (Act 6)
  ladder    : accuracy against the number of labels for all methods (Act 6)
  map       : a 2-D map of the SimCLR embedding, coloured by class and by specimen (Act 6)
  data      : xp/data/small.json, nets.json, pool.json, retrieve.json, images.json for the explainers
"""
import json, shutil, sys, warnings
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import small8 as S                                                                # noqa: E402
from small8 import NS, arr, san                                                   # noqa: E402

XP = Path(__file__).resolve().parents[1]
OUT = XP.parent / "img"
WORK, POOL = Path(sys.argv[1]), Path(sys.argv[2])
WANT = sys.argv[3:]
INK, MUTED, FAINT, PANEL = "#e2e8f0", "#94a3b8", "#475569", "#141928"
RED, BLUE, ORANGE, GREEN, YELLOW, PINK, VIOLET, DATA = "#f43f5e", "#60a5fa", "#fb923c", "#34d399", "#fbbf24", "#f472b6", "#a78bfa", "#cbd5e1"
CLS_COL = ["#60a5fa", "#fb923c", "#c084fc"]                       # substrate, film, no column
CLS = ["substrate", "film", "no column"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 21, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": FAINT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": PANEL, "axes.grid": True, "grid.color": "#94a3b8",
    "grid.alpha": 0.16, "axes.titlesize": 23, "axes.titlecolor": INK, "legend.frameon": False, "legend.fontsize": 19,
    "axes.titlepad": 12, "lines.linewidth": 3, "savefig.transparent": True, "axes.axisbelow": True,
})
DPI = 138                                                                         # 17.4 in -> 2400 px
NSA = NS + ["all"]; NALL = 1354
XN = np.array(NS + [NALL], float)                                                 # x positions of the label counts

P = {}
for k in "ABCDEF":
    f = WORK / f"part{k}.json"
    if f.exists():
        P.update(json.loads(f.read_text()))
ims, masks, g, pos, y, J = S.load_labelled()
tr, te = np.nonzero(g != 1)[0], np.nonzero(g == 1)[0]
gtr, ptr, ytr, gte, pte, yte = g[tr], pos[tr], y[tr], g[te], pos[te], y[te]
BYTE = [np.clip(np.round(x / 4 * 127.5 + 127.5), 0, 255).astype(np.uint8) for x in ims]
pct = lambda v, d=1: f"{100 * v:.{d}f} %"
M = lambda rows: np.array([np.mean(r) for r in rows]); SD = lambda rows: np.array([np.std(r) for r in rows])


def new(w=17.4, h=7.2):
    f = plt.figure(figsize=(w, h), dpi=DPI); f.patch.set_alpha(0); return f


def done(f, name, **kw):
    p = OUT / f"{name}.png"; f.savefig(p, transparent=True, **kw); plt.close(f); print(f"-> img/{p.name}")


def show(ax, a, lim=3.0, cmap="gray", interp="bilinear"):
    ax.imshow(a, cmap=cmap, vmin=-lim, vmax=lim, interpolation=interp); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_color(FAINT)


def scalebar(ax, x1, yb, nm, px_nm=S.GRID, fs=17, color="w"):
    L = nm / px_nm; ax.plot([x1 - L, x1], [yb, yb], color=color, lw=5, solid_capstyle="butt")
    ax.text(x1 - L / 2, yb - 4, f"{nm:g} nm", color=color, ha="center", va="bottom", fontsize=fs, fontweight="bold", bbox=dict(fc="#0b0f19", ec="none", alpha=0.55, pad=1.5))


def nlabels_axis(ax, label="labelled columns in the training images"):
    ax.set_xscale("log"); ax.set_xticks(XN); ax.set_xticklabels([str(n) for n in NS] + ["all\n(1 354)"]); ax.minorticks_off()
    ax.set_xlabel(label); ax.set_xlim(4.6, 1900)


def band(ax, rows, color, label, ls="-", marker="o", lw=3, alpha=0.16, z=3):
    m, s = 100 * M(rows), 100 * SD(rows)
    ax.fill_between(XN, m - s, m + s, color=color, alpha=alpha, lw=0, zorder=z - 1)
    ax.plot(XN, m, ls, color=color, marker=marker, ms=8, lw=lw, label=label, zorder=z)
    return m, s


def eff_all():
    """Accuracy on image B against the number of labels, for every method: a dict name -> list (one list of draws for each N)."""
    E = {"scratch": P["eff"]["scratch"]["acc"], "aug": P["eff"]["aug"]["acc"], "pixels": P["eff"]["pixels"]["acc"]}
    if "transfer" in P:
        T = P["transfer"]; E["imagenet"] = T["imagenet_eff"][T["imagenet_best"]]; E["random_resnet"] = T["random_eff"][T["random_best"]]
        E["imagenet_l4"] = T["imagenet_eff"][4]
    if "sim" in P:
        E["sim_ft"] = P["sim"]["mix"]["ft"]; E["sim_probe"] = P["sim"]["mix"]["probe"]
    if "simclr" in P:
        for k in ("simclr", "random", "simclr_ft", "int", "int_long", "zoom", "collapse"):
            if k in P["simclr"]["eff"]:
                E[k] = P["simclr"]["eff"][k]
    if "dino" in P:
        E["dino"] = P["dino"]["mean"]
    return E


# ---------------------------------------------------------------------------------------------- kpi
def fig_kpi():
    plt.rcParams.update({"font.size": 15})
    E = eff_all(); maj = 100 * np.bincount(yte).max() / len(yte)

    def bars(name, vals, sds, labels, cols, note):
        f = plt.figure(figsize=(4.6, 3.0), dpi=200); f.patch.set_alpha(0); ax = f.add_axes([0.15, 0.24, 0.83, 0.70])
        b = ax.bar(range(len(vals)), vals, 0.62, color=cols, yerr=sds, error_kw=dict(ecolor=INK, lw=1.5, capsize=3))
        for r, q, e in zip(b, vals, sds):
            ax.text(r.get_x() + r.get_width() / 2, q + e + 2.5, f"{q:.0f} %", ha="center", fontsize=15, color=INK)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=12); ax.set_ylim(0, 132); ax.set_yticks(range(0, 101, 25))
        ax.set_ylabel("accuracy (%)", fontsize=13); ax.tick_params(labelsize=12); ax.grid(axis="x", visible=False)
        ax.text(0.5, 0.975, note, transform=ax.transAxes, ha="center", va="top", fontsize=12.5, color=MUTED)
        f.savefig(OUT / f"{name}.png", transparent=True); plt.close(f); print(f"-> img/{name}.png")

    # 1: rotated test patches: all labels without augmentation against six labels with augmentation
    a, b = P["eff"]["scratch"]["rot45"][-1], P["eff"]["aug"]["rot45"][0]
    bars("kpi_rot", [100 * np.mean(a), 100 * np.mean(b)], [100 * np.std(a), 100 * np.std(b)], ["1 354 labels,\nno augmentation", "6 labels,\nwith augmentation"], [RED, GREEN], "test patches rotated by 45°")
    # 2: simulation only, on the real image
    sm = P["sim"]["acc"]; k = [0, 2, 3]
    bars("kpi_sim", [100 * np.mean(sm[i]) for i in k], [100 * np.std(sm[i]) for i in k], ["clean", "with the right\nvariation", "one feature\nleft out"], [YELLOW, GREEN, RED], "0 real labels, tested on the real image")
    # 3: twelve labels, from scratch against SimCLR on the pool + fine-tuning
    a, b = E["scratch"][1], E["simclr_ft"][1]
    bars("kpi_ssl", [100 * np.mean(a), 100 * np.mean(b)], [100 * np.std(a), 100 * np.std(b)], ["from scratch", "after SimCLR on\n296 955 unlabelled"], [RED, GREEN], "12 labelled columns")
    plt.rcParams.update({"font.size": 21})
    print(f"  kpi: rotated 45 deg: scratch, all labels {pct(np.mean(P['eff']['scratch']['rot45'][-1]))}; aug, 6 labels {pct(np.mean(P['eff']['aug']['rot45'][0]))} | simulation only: "
          f"{[(n, pct(np.mean(v))) for n, v in zip(P['sim']['names'], sm)]} | 12 labels: scratch {pct(np.mean(E['scratch'][1]))}, SimCLR + fine-tune {pct(np.mean(E['simclr_ft'][1]))}")


# ---------------------------------------------------------------------------------------------- pool
def fig_pool():
    pims, ppos, meta = S.load_pool(POOL)
    HF = 6.6; f = new(17.4, HF)
    # left: the four labelled images with their labelled candidates
    for i in range(4):
        ax = f.add_axes([0.005 + 0.127 * (i % 2), 0.585 - 0.335 * (i // 2), 0.122, 0.122 * 17.4 / HF])
        show(ax, ims[i]); k = g == i
        ax.scatter(pos[k, 1], pos[k, 0], s=3.2, c=[CLS_COL[c] for c in y[k]], lw=0)
        ax.text(0.04, 0.95, "ABCD"[i] + ("  test" if i == 1 else ""), transform=ax.transAxes, va="top", fontsize=17, fontweight="bold", color="w", bbox=dict(fc="#0b0f19", ec="none", alpha=0.6, pad=2))
        ax.set_xlim(0, ims[i].shape[1]); ax.set_ylim(ims[i].shape[0], 0)
    f.text(0.005, 0.985, f"4 images with labels · {len(y):,} candidates".replace(",", " "), ha="left", va="top", fontsize=19, color=INK, fontweight="bold")
    # right: every pool image as a thumbnail (a central crop of 6 nm), grouped by specimen
    order = sorted(range(len(meta)), key=lambda i: (["SFO / LaAlO3", "SFO / GdScO3", "SFO / LSAT"].index(meta[i][2]), i))
    ncol, x0, w = 16, 0.268, 0.0445; hgt = w * 17.4 / HF; colr = {"SFO / LaAlO3": BLUE, "SFO / GdScO3": GREEN, "SFO / LSAT": ORANGE}
    for q, i in enumerate(order):
        r, c = divmod(q, ncol); ax = f.add_axes([x0 + c * (w + 0.0008), 0.79 - r * (hgt + 0.004), w, hgt])
        im = pims[i]; n = im.shape[0]; h = min(n, 300) // 2; show(ax, im[n // 2 - h:n // 2 + h, n // 2 - h:n // 2 + h])
        for sp in ax.spines.values():
            sp.set_color(colr[meta[i][2]]); sp.set_linewidth(2.2)
    tot = sum(len(p) for p in ppos); cnt = {k: sum(1 for m in meta if m[2] == k) for k in colr}
    f.text(0.63, 0.985, f"{len(meta)} images without labels · {tot:,} candidates".replace(",", " "), ha="center", va="top", fontsize=20, color=INK, fontweight="bold")
    for j, (k, c) in enumerate(colr.items()):
        f.text(0.30 + 0.24 * j, 0.09, f"■ {k.replace('O3', 'O₃')}: {cnt[k]} images", color=c, fontsize=18, va="center")
    done(f, "fig_pool")
    print(f"  pool: {len(meta)} images {cnt}; {tot} candidates; labelled candidates {len(y)} (ratio {tot / len(y):.0f}); area {sum(im.size for im in pims) * S.GRID ** 2:.0f} nm^2, labelled images {sum(im.size for im in ims[:4]) * S.GRID ** 2:.0f} nm^2")


# ---------------------------------------------------------------------------------------------- Act 1
def fig_scratch():
    E = P["eff"]["scratch"]
    f = new(17.4, 7.0); ax = f.add_axes([0.07, 0.17, 0.52, 0.78])
    for k, rows in enumerate(E["acc"]):
        ax.plot(np.full(len(rows), XN[k]) * np.exp(np.linspace(-0.045, 0.045, len(rows))), 100 * np.array(rows), "o", color=RED, ms=6, alpha=0.45, mew=0, zorder=2)
    m, s = band(ax, E["acc"], RED, "image B (never seen)"); mt = 100 * M(E["train"])
    ax.plot(XN, mt, "--", color=DATA, marker="s", ms=7, lw=2.5, label="the labelled columns themselves")
    ax.axhline(100 * np.bincount(yte).max() / len(yte), color=MUTED, ls=":", lw=2); ax.text(1700, 100 * np.bincount(yte).max() / len(yte) + 1.2, "always the largest class", ha="right", fontsize=16, color=MUTED)
    nlabels_axis(ax); ax.set_ylabel("accuracy (%)"); ax.set_ylim(40, 102); ax.legend(loc="lower right", fontsize=18)
    ax2 = f.add_axes([0.67, 0.17, 0.31, 0.78]); k6 = 0
    r6 = np.sort(100 * np.array(E["acc"][k6])); ax2.bar(np.arange(len(r6)), r6, 0.7, color=RED)
    for i, v in enumerate(r6):
        ax2.text(i, v + 1.2, f"{v:.0f}", ha="center", fontsize=15, color=INK)
    ax2.set_xticks([]); ax2.set_ylim(0, 108); ax2.set_xlabel("10 draws of 6 labelled columns (sorted)", labelpad=14); ax2.set_ylabel("accuracy on image B (%)"); ax2.grid(axis="x", visible=False)
    done(f, "fig_scratch")
    print("  scratch: test", [f"{a:.1f}+-{b:.1f}" for a, b in zip(m, s)], "| training", np.round(mt, 1).tolist(), f"| 6 labels: min {r6.min():.1f}, max {r6.max():.1f}")


# ---------------------------------------------------------------------------------------------- Act 2
def fig_augs():
    cut = S.Cutter(ims[:4]); rng = np.random.default_rng(4); k0 = np.nonzero(yte == 1)[0][40]; gi, pi = gte[[k0]], pte[[k0]]
    z0 = cut.cut(gi, pi)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 16, device=S.DEV), torch.linspace(-1, 1, 16, device=S.DEV), indexing="ij")
    items = [("as recorded", z0, None), ("rotation 30°", cut.cut(gi, pi, angle=30.0), True), ("mirror", cut.cut(gi, pi, flip=True), True),
             ("shift 60 pm", cut.cut(gi, pi, sx=1.0), True), ("intensity ramp", S.restd(z0 + 1.0 * xx[None]), True),
             ("noise", S.restd(z0 + 0.3 * torch.randn(z0.shape, device=S.DEV, generator=S._gen(rng))), True),
             ("zoom × 1.5", cut.cut(gi, pi, zoom=1.5), False), ("inverted", -z0, False), ("blur 180 pm", S.restd(S.blur(z0, 3.0)), False)]
    f = new(17.4, 3.25)
    for i, (t, z, ok) in enumerate(items):
        ax = f.add_axes([0.004 + 0.1095 * i + (0.012 if i >= 6 else 0.006 if i >= 1 else 0), 0.03, 0.099, 0.099 * 17.4 / 3.25]); show(ax, z[0].cpu().numpy(), 2.6, interp="nearest")
        c = INK if ok is None else GREEN if ok else RED
        ax.set_title(t, fontsize=17.5, color=c, pad=7)
        for sp in ax.spines.values():
            sp.set_color(c); sp.set_linewidth(3)
    f.text(0.385, 0.985, "the physics allows it", color=GREEN, ha="center", va="top", fontsize=20, fontweight="bold")
    f.text(0.836, 0.985, "not allowed by the physics here", color=RED, ha="center", va="top", fontsize=20, fontweight="bold")
    done(f, "fig_augs")


def fig_ablation():
    A = P["ablation"]; names = A["names"]; legal = A["legal"]; n = len(names); yv = np.arange(n)[::-1]; j = 0          # N = 48
    f = new(17.4, 7.2)
    cols = [FAINT if i == 0 else GREEN if legal[i] else RED for i in range(n)]
    for q, (key, title, x0, lo) in enumerate((("acc", "test patches as recorded", 0.215, 80), ("rot45", "rotated by 45°", 0.485, 0), ("ramp", "with an intensity ramp", 0.755, 0))):
        ax = f.add_axes([x0, 0.12, 0.235, 0.8]); rows = A[key][j]; m, sd = 100 * M(rows), 100 * SD(rows)
        ax.barh(yv, m - lo, 0.66, left=lo, color=cols, xerr=sd, error_kw=dict(ecolor=INK, lw=1.6, capsize=3)); ax.axvline(m[0], color=DATA, ls="--", lw=2)
        for k, (mm, ss) in enumerate(zip(m, sd)):
            ax.text(min(mm + ss, 100) + (0.5 if lo else 2), yv[k], f"{mm:.0f}", va="center", fontsize=17, color=INK)
        ax.set_yticks(yv); ax.set_yticklabels([nm.replace("+-", "± ").replace("x 0.67", "× 0.67") for nm in names] if q == 0 else [], fontsize=17)
        if q == 0:
            for t, i in zip(ax.get_yticklabels(), range(n)):
                t.set_color(INK if i == 0 else GREEN if legal[i] else RED)
        ax.set_xlim(lo, 107 if lo else 112); ax.set_xlabel("accuracy on image B (%)"); ax.grid(axis="y", visible=False); ax.set_title(title, fontsize=20)
        ax.set_xticks(range(lo, 101, 5 if lo else 25))
    done(f, "fig_ablation")
    for j, nl in enumerate(A["n"]):
        print(f"  ablation N = {nl}:", [(nm, f"{100 * np.mean(r):.1f}+-{100 * np.std(r):.1f}", f"rot45 {100 * np.mean(q):.1f}", f"ramp {100 * np.mean(u):.1f}") for nm, r, q, u in zip(names, A["acc"][j], A["rot45"][j], A["ramp"][j])])


TESTS = [("acc", "as recorded", DATA, "o"), ("rot45", "rotated by 45°", RED, "s"), ("ramp", "with an intensity ramp", ORANGE, "^"), ("noise", "with more noise", BLUE, "v")]


def _tests(ax, key, legend=True):
    out = {}
    for k, lab, col, mk in TESTS:
        out[k] = band(ax, P["eff"][key][k], col, lab, marker=mk, alpha=0.12)[0]
    ax.axhline(100 * np.bincount(yte).max() / len(yte), color=MUTED, ls=":", lw=2)
    nlabels_axis(ax); ax.set_ylim(0, 103)
    if legend:
        ax.legend(loc="lower right", fontsize=17, title="the test patches of image B are …", title_fontsize=16)
    return out


def fig_blind():
    f = new(13.0, 6.8); ax = f.add_axes([0.1, 0.18, 0.88, 0.78]); o = _tests(ax, "scratch"); ax.set_ylabel("accuracy (%)")
    ax.text(1700, 100 * np.bincount(yte).max() / len(yte) + 1.5, "always the largest class", ha="right", fontsize=15, color=MUTED)
    done(f, "fig_blind"); print("  blind (scratch):", {k: np.round(v, 1).tolist() for k, v in o.items()})


def fig_augmented():
    f = new(17.4, 6.8)
    ax = f.add_axes([0.065, 0.18, 0.43, 0.74]); _tests(ax, "scratch", legend=False); ax.set_ylabel("accuracy (%)"); ax.set_title("no augmentation", fontsize=21, color=RED)
    ax = f.add_axes([0.56, 0.18, 0.43, 0.74]); o = _tests(ax, "aug"); ax.set_title("rotation, mirror, shift, intensity ramp, noise", fontsize=21, color=GREEN)
    done(f, "fig_augmented"); print("  augmented (aug):", {k: np.round(v, 1).tolist() for k, v in o.items()}, "| training", np.round(100 * M(P["eff"]["aug"]["train"]), 1).tolist())


def fig_leak():
    L = P["leak"]; f = new(11.5, 6.2); ax = f.add_axes([0.13, 0.25, 0.84, 0.71])
    v = [L["leaky_val"], L["leaky_test"], L["honest_val"], L["honest_test"]]; m = [100 * np.mean(q) for q in v]; s = [100 * np.std(q) for q in v]
    xs = [0, 0.8, 2.2, 3.0]; b = ax.bar(xs, m, 0.7, color=[RED, FAINT, GREEN, FAINT], yerr=s, error_kw=dict(ecolor=INK, lw=2, capsize=5))
    for x, mm, ss in zip(xs, m, s):
        ax.text(x, mm + ss + 1.2, f"{mm:.1f}", ha="center", fontsize=20, color=INK, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(["validation", "image B", "validation", "image B"], fontsize=18); ax.set_ylim(50, 108); ax.set_ylabel("accuracy (%)"); ax.grid(axis="x", visible=False)
    tr_ = ax.get_xaxis_transform()
    ax.text(0.4, -0.24, "augment, then split", ha="center", color=RED, fontsize=21, fontweight="bold", transform=tr_); ax.text(2.6, -0.24, "split, then augment", ha="center", color=GREEN, fontsize=21, fontweight="bold", transform=tr_)
    done(f, "fig_leak"); print("  leak:", {k: f"{100 * np.mean(q):.1f}+-{100 * np.std(q):.1f}" for k, q in L.items()})


def fig_unet():
    U = P["unet"]; r0, c0, cs = U["crop_box"]
    f = new(17.4, 6.6)
    ax = f.add_axes([0.005, 0.12, 0.27, 0.27 * 17.4 / 6.6]); show(ax, ims[0]); ax.add_patch(Rectangle((c0, r0), cs, cs, fill=False, ec=YELLOW, lw=4))
    ax.text(0.03, 0.97, "image A: the one labelled crop", transform=ax.transAxes, va="top", fontsize=18, color="w", fontweight="bold", bbox=dict(fc="#0b0f19", ec="none", alpha=0.6, pad=2))
    scalebar(ax, ims[0].shape[1] - 20, ims[0].shape[0] - 22, 2)
    wr, wc, wn = 150, 190, 220; colr = np.array([[0, 0, 0, 0], [0.376, 0.647, 0.98, 0.75], [0.984, 0.573, 0.235, 0.75]])
    for j, (key, t, c) in enumerate((("crop", "one crop, no augmentation", RED), ("crop_aug", "one crop + augmentation", GREEN))):
        ax = f.add_axes([0.29 + 0.215 * j, 0.12, 0.205, 0.205 * 17.4 / 6.6]); show(ax, ims[1][wr:wr + wn, wc:wc + wn])
        pr = np.load(WORK / f"unet_{key}_pred.npy")[wr:wr + wn, wc:wc + wn]; ax.imshow(colr[pr], interpolation="nearest")
        ax.set_title(t, fontsize=19, color=c, pad=8)
    ax = f.add_axes([0.775, 0.2, 0.22, 0.72]); keys = ["crop", "crop_aug", "three", "three_aug"]
    m = [np.mean(U[k]["miou"]) for k in keys]; s = [np.std(U[k]["miou"]) for k in keys]
    ax.bar(range(4), m, 0.66, color=[RED, GREEN, FAINT, FAINT], yerr=s, error_kw=dict(ecolor=INK, lw=2, capsize=4))
    for i, (mm, ss) in enumerate(zip(m, s)):
        ax.text(i, mm + ss + 0.02, f"{mm:.2f}", ha="center", fontsize=17, color=INK, fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(["1 crop", "1 crop\n+ aug.", "3 images", "3 images\n+ aug."], fontsize=13.5); ax.set_ylim(0, 1.05); ax.set_ylabel("mean IoU on image B"); ax.grid(axis="x", visible=False)
    done(f, "fig_unet_crop")
    print("  unet:", {k: (round(float(np.mean(U[k]["miou"])), 3), round(float(np.std(U[k]["miou"])), 3), "film", round(float(np.mean(U[k]["iou_film"])), 3), "sub", round(float(np.mean(U[k]["iou_sub"])), 3)) for k in keys})


# ---------------------------------------------------------------------------------------------- Act 3
def fig_stages():
    T = P["transfer"]; st = ["stem\n(1 conv)", "stage 1\n(5 conv)", "stage 2\n(9 conv)", "stage 3\n(13 conv)", "stage 4\n(17 conv)"]
    f = new(17.4, 6.6)
    for j, (kn, title) in enumerate(((1, "12 labelled columns"), (3, "48 labelled columns"), (7, "all 1 354 labelled columns"))):
        ax = f.add_axes([0.065 + 0.32 * j, 0.2, 0.285, 0.7]); x = np.arange(5)
        for key, col, lab, dx in (("imagenet", GREEN, "trained on ImageNet", -0.19), ("random", FAINT, "random weights", 0.19)):
            rows = [T[key + "_eff"][k][kn] for k in range(5)]; m, s = 100 * M(rows), 100 * SD(rows)
            ax.bar(x + dx, m, 0.36, color=col, yerr=s, error_kw=dict(ecolor=INK, lw=1.5, capsize=3), label=lab)
            for xx_, mm in zip(x + dx, m):
                ax.text(xx_, 71.5, f"{mm:.0f}", ha="center", fontsize=14.5, color="#0b0f19" if col == GREEN else INK, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(st, fontsize=13.5); ax.set_ylim(70, 101); ax.set_title(title, fontsize=20); ax.grid(axis="x", visible=False)
        if j == 0:
            ax.set_ylabel("linear probe: accuracy on image B (%)", fontsize=18); ax.legend(loc="upper right", fontsize=15)
    done(f, "fig_stages")
    print("  stages: validation-chosen stage imagenet", T["stages"][T["imagenet_best"]], "random", T["stages"][T["random_best"]], "| params", T["params"])
    for key in ("imagenet", "random"):
        for k in range(5):
            print(f"    {key} {T['stages'][k]}:", [round(100 * float(np.mean(v)), 1) for v in T[key + "_eff"][k]])


def fig_finetune():
    T = P["transfer"]["finetune"]; f = new(17.4, 7.2)
    modes = [("scratch", "random weights, lr 10⁻³", FAINT), ("one-lr", "pretrained, one lr 10⁻² for all", RED), ("two-lr", "pretrained, backbone 10⁻⁴, head 10⁻²", GREEN), ("lp-ft", "pretrained, probe → fine-tune", BLUE)]
    for j, n in enumerate((48, "all")):
        ax = f.add_axes([0.07 + 0.47 * j, 0.25, 0.42, 0.68])
        for key, lab, col in modes:
            R = T[f"{key}_{n}"]; st = np.array(R["steps"]); C = 100 * np.array(R["curves"])
            for c in C:
                ax.plot(st, c, color=col, lw=1.2, alpha=0.35)
            ax.plot(st, C.mean(0), color=col, lw=3.5, label=lab)
        ax.set_xlabel("training step"); ax.set_ylim(0, 102); ax.set_title(f"{n} labelled columns" if n != "all" else "all 1 354 labelled columns", fontsize=20)
        if j == 0:
            ax.set_ylabel("accuracy on image B (%)"); hl = ax.get_legend_handles_labels()
    f.legend(*hl, loc="lower center", ncol=4, fontsize=15, bbox_to_anchor=(0.52, 0.0), columnspacing=1.4, handlelength=1.5)
    done(f, "fig_finetune")
    for n in (48, "all"):
        print(f"  finetune N = {n}:", {k: (f"end {100 * np.mean([c[-1] for c in T[f'{k}_{n}']['curves']]):.1f}+-{100 * np.std([c[-1] for c in T[f'{k}_{n}']['curves']]):.1f}",
                                         f"start {100 * np.mean([c[0] for c in T[f'{k}_{n}']['curves']]):.1f}", f"min {100 * np.mean([min(c) for c in T[f'{k}_{n}']['curves']]):.1f}") for k, _, _ in modes})


# ---------------------------------------------------------------------------------------------- Act 4
def fig_sim():
    ex = np.load(WORK / "sim_examples.npz"); ex = [(ex[k].astype(np.float32) - 127.5) / 127.5 * 4 for k in ex.files]
    f = new(17.4, 5.6); n = 384; r0, c0 = 60, 60
    panels = [(ims[1][r0:r0 + n, c0:c0 + n], "real: image B", INK), (ex[0], "simulated: clean", RED), (ex[1], "simulated: with variation", GREEN), (ex[2], "simulated: with variation", GREEN)]
    for i, (im, t, c) in enumerate(panels):
        ax = f.add_axes([0.004 + 0.249 * i, 0.02, 0.243, 0.243 * 17.4 / 5.6]); show(ax, im); ax.set_title(t, fontsize=20, color=c, pad=8)
        if i == 0:
            scalebar(ax, n - 16, n - 18, 2)
    done(f, "fig_sim")


def fig_simgap():
    Sm = P["sim"]; names = ["clean", "+ noise", "+ variation", "variation,\nno film\nsublattice", "variation,\nno amorphous\nlayer"]
    f = new(17.4, 6.6); ax = f.add_axes([0.07, 0.25, 0.42, 0.64]); m = [100 * np.mean(a) for a in Sm["acc"]]; s = [100 * np.std(a) for a in Sm["acc"]]
    ax.bar(range(5), m, 0.66, color=[RED, YELLOW, GREEN, VIOLET, VIOLET], yerr=s, error_kw=dict(ecolor=INK, lw=2, capsize=4))
    for i, (mm, ss) in enumerate(zip(m, s)):
        ax.text(i, mm + ss + 1.5, f"{mm:.1f}", ha="center", fontsize=19, color=INK, fontweight="bold")
    ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=16); ax.set_ylim(0, 108); ax.set_ylabel("accuracy on the real image B (%)"); ax.grid(axis="x", visible=False)
    ax.axhline(100 * np.bincount(yte).max() / len(yte), color=MUTED, ls=":", lw=2)
    ax.set_title("trained on simulated images only", fontsize=20)
    ax = f.add_axes([0.57, 0.25, 0.42, 0.64]); x = np.arange(5); pc = 100 * np.array(Sm["per_class"])
    for c in range(3):
        ax.bar(x + 0.26 * (c - 1), pc[:, c], 0.25, color=CLS_COL[c], label=CLS[c])
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=16); ax.set_ylim(0, 126); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("share found, per class (%)"); ax.grid(axis="x", visible=False)
    ax.set_title("which class does it find?", fontsize=20); ax.legend(loc="upper center", ncol=3, fontsize=15)
    done(f, "fig_simgap")
    print("  simgap:", [(nm.replace("\n", " "), f"{a:.1f}+-{b:.1f}", np.round(p, 1).tolist()) for nm, a, b, p in zip(names, m, s, pc)], "| n simulated candidates per class:", Sm["n"])
    print("    confusion (rows true substrate/film/none):", Sm["conf"])
    print("    sim + N real labels, fine-tuned:", [f"{100 * np.mean(v):.1f}" for v in Sm["mix"]["ft"]], "| probe:", [f"{100 * np.mean(v):.1f}" for v in Sm["mix"]["probe"]])


# ---------------------------------------------------------------------------------------------- Act 5
def fig_views():
    pims, ppos, meta = S.load_pool(POOL); pc = S.Cutter(pims); rng = np.random.default_rng(11)
    sel = [(20, None), (7, None), (38, None), (54, None), (61, None), (76, None)]; aug = dict(S.LEGAL, blur_s=1.0)
    ii = np.array([s[0] for s in sel]); pp = np.stack([ppos[i][rng.integers(len(ppos[i]))] for i in ii])
    z0 = pc.cut(ii, pp).cpu().numpy(); v1 = S.views(pc, ii, pp, rng, aug).cpu().numpy(); v2 = S.views(pc, ii, pp, rng, aug).cpu().numpy()
    f = new(17.4, 6.3); w = 0.105; hh = w * 17.4 / 6.3
    for i in range(6):
        for r, (z, lab) in enumerate(((z0, "candidate"), (v1, "view 1"), (v2, "view 2"))):
            ax = f.add_axes([0.09 + i * (w + 0.047), 0.675 - r * (hh + 0.03), w, hh]); show(ax, z[i], 2.6, interp="nearest")
            col = FAINT if r == 0 else [BLUE, ORANGE, GREEN, PINK, YELLOW, VIOLET][i]
            for sp in ax.spines.values():
                sp.set_color(col); sp.set_linewidth(3)
            if i == 0:
                ax.set_ylabel(lab, fontsize=19, color=INK)
            if r == 0:
                ax.set_title(str(meta[ii[i]][2]).replace("O3", "O₃"), fontsize=15, color=MUTED, pad=6)
    done(f, "fig_views")


def fig_simclr():
    H = P["simclr"]["hist"]; f = new(17.4, 6.4)
    h = np.array(H["simclr"], float); c = np.array(H["collapse"], float)
    ax = f.add_axes([0.065, 0.18, 0.27, 0.74]); ax.plot(h[:, 0], h[:, 1], color=GREEN); ax.axhline(np.log(1023), color=MUTED, ls=":", lw=2)
    ax.text(h[-1, 0], np.log(1023) - 0.12, "chance: ln(2N − 1) = 6.93", ha="right", va="top", fontsize=16, color=MUTED)
    ax.set_xlabel("training step"); ax.set_ylabel("NT-Xent loss"); ax.set_title("the loss falls", fontsize=20); ax.set_ylim(0, 7.4)
    ax = f.add_axes([0.4, 0.18, 0.27, 0.74]); ax.plot(h[:, 0], 100 * h[:, 3], color=GREEN, label="with negatives"); ax.plot(c[:, 0], 100 * c[:, 3], color=RED, label="no negatives")
    ax.set_xlabel("training step"); ax.set_ylabel("linear probe, all labels (%)"); ax.set_title("the embedding gets better", fontsize=20); ax.set_ylim(75, 100.5); ax.legend(loc="lower right", fontsize=16)
    ax = f.add_axes([0.735, 0.18, 0.255, 0.74]); ax.plot(h[:, 0], h[:, 2], color=GREEN, label="with negatives"); ax.plot(c[:, 0], c[:, 2], color=RED, label="no negatives")
    ax.set_xlabel("training step"); ax.set_ylabel("spread of the embedding"); ax.set_title("without negatives: collapse", fontsize=20); ax.set_xlim(0, 1050); ax.set_ylim(0, 1.05)
    done(f, "fig_simclr")
    print(f"  simclr: loss {h[0, 1]:.3f} -> {h[-1, 1]:.3f}; probe {100 * h[0, 3]:.1f} -> {100 * h[-1, 3]:.1f} (max {100 * h[:, 3].max():.1f}); spread {h[0, 2]:.3f} -> {h[-1, 2]:.3f} | "
          f"collapse: loss {c[0, 1]:.3f} -> {c[-1, 1]:.4f}; spread {c[0, 2]:.3f} -> {c[-1, 2]:.5f}; probe {100 * c[0, 3]:.1f} -> {100 * c[-1, 3]:.1f}")


def fig_invariance():
    R = P["simclr"]["robust"]; f = new(13.5, 6.4); ax = f.add_axes([0.11, 0.21, 0.87, 0.75])
    tests = [("plain", "as recorded"), ("rot45", "rotated 45°"), ("ramp", "intensity ramp"), ("noise", "noise")]
    runs = [("simclr", "views: rotation, mirror, shift", GREEN), ("int_long", "views: + intensity ramp, noise, blur", YELLOW), ("random", "random weights", FAINT)]
    x = np.arange(len(tests))
    for j, (key, lab, col) in enumerate(runs):
        m = [100 * np.mean(R[key][f"{t}_48"]) for t, _ in tests]; s = [100 * np.std(R[key][f"{t}_48"]) for t, _ in tests]
        ax.bar(x + 0.27 * (j - 1), m, 0.26, color=col, yerr=s, error_kw=dict(ecolor=INK, lw=1.5, capsize=3), label=lab)
        for xx_, mm in zip(x + 0.27 * (j - 1), m):
            ax.text(xx_, 3, f"{mm:.0f}", ha="center", fontsize=15, color="#0b0f19" if col != FAINT else INK, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([t[1] for t in tests], fontsize=18); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("linear probe, 48 labels (%)"); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=3, fontsize=15, bbox_to_anchor=(0.5, 1.0)); ax.set_xlabel("the test patches of image B are …")
    done(f, "fig_invariance")
    for key in R:
        print(f"  invariance '{key}':", {k: f"{100 * np.mean(v):.1f}+-{100 * np.std(v):.1f}" for k, v in R[key].items()}, "| cosine h(x), h(Tx):", {k: round(v, 3) for k, v in P["simclr"].get("invar", {}).get(key, {}).items()})
    for key, hh in P["simclr"]["hist"].items():
        print(f"  simclr run '{key}': {int(hh[-1][0])} steps, loss {hh[0][1]:.3f} -> {hh[-1][1]:.3f}, spread {hh[0][2]:.3f} -> {hh[-1][2]:.4f}, probe (all labels) {100 * hh[0][3]:.1f} -> {100 * hh[-1][3]:.1f}")


def fig_mae():
    pims, ppos, meta = S.load_pool(POOL); rng = np.random.default_rng(5); im = pims[38]; n = 224; r0 = c0 = im.shape[0] // 2 - n // 2; x = im[r0:r0 + n, c0:c0 + n].copy()
    p = 16; k = n // p; hide = rng.random((k, k)) < 0.75
    f = new(12.0, 5.6)
    ax = f.add_axes([0.01, 0.03, 0.47, 0.47 * 12 / 5.6]); show(ax, x); ax.set_title("an unlabelled image, in 14 × 14 patches", fontsize=18, pad=8)
    for q in range(1, k):
        ax.axhline(q * p - 0.5, color="w", lw=0.6, alpha=0.35); ax.axvline(q * p - 0.5, color="w", lw=0.6, alpha=0.35)
    xm = x.copy(); msk = np.kron(hide, np.ones((p, p))).astype(bool)
    ax = f.add_axes([0.52, 0.03, 0.47, 0.47 * 12 / 5.6]); show(ax, np.where(msk, np.nan, xm)); ax.set_facecolor("#1e293b")
    ax.set_title(f"the input: {100 * (1 - hide.mean()):.0f} % of the patches", fontsize=18, pad=8)
    done(f, "fig_mae"); print(f"  mae: {k} x {k} patches of {p * S.GRID * 1000:.0f} pm; hidden {100 * hide.mean():.0f} %")


# ---------------------------------------------------------------------------------------------- Act 6
def fig_dino():
    D = np.load(WORK / "dino_map.npz"); pc, km, zone = D["pc"], D["km"], D["zone"]; k = pc.shape[0]
    f = new(17.4, 6.3); w = 0.31; hh = w * 17.4 / 6.3
    n = ims[1].shape[0]; ax = f.add_axes([0.005, 0.02, w, hh]); show(ax, ims[1]); ax.set_title("image B", fontsize=20, pad=8); scalebar(ax, n - 20, n - 24, 2)
    q = (pc - np.percentile(pc, 1, (0, 1))) / (np.percentile(pc, 99, (0, 1)) - np.percentile(pc, 1, (0, 1))); q = np.clip(q, 0, 1)
    ax = f.add_axes([0.345, 0.02, w, hh]); ax.imshow(q, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(f"DINOv2 tokens: 3 principal components", fontsize=20, pad=8)
    # order the clusters by their mean column so that the colours are stable
    order = np.argsort([np.mean(np.nonzero(km == c)[1]) for c in range(3)]); lut = np.zeros(3, int); lut[order] = np.arange(3)
    cm = np.array([matplotlib.colors.to_rgb(c) for c in (BLUE, ORANGE, VIOLET)])[lut[km]]
    ax = f.add_axes([0.685, 0.02, w, hh]); ax.imshow(cm, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title("k-means on the tokens: 3 clusters", fontsize=20, pad=8)
    zb = J["images"][1]["zones"]; tok = 14 / 3 * S.GRID
    for xb in zb:
        ax.axvline(xb / tok - 0.5, color="w", lw=1.5, ls="--", alpha=0.8)
    done(f, "fig_dino"); print(f"  dino: {k} x {k} tokens of {tok * 1000:.0f} pm; k-means agrees with the three zones for {pct(P['dino']['map_acc'])}; parameters {P['dino']['params']}")


def fig_ladder():
    E = eff_all(); f = new(17.4, 7.4); ax = f.add_axes([0.07, 0.16, 0.55, 0.8])
    lines = [("scratch", "CNN from scratch", RED, "-", "o"), ("aug", "CNN from scratch + augmentation", ORANGE, "-", "o"),
             ("random", "random CNN, frozen + linear probe", FAINT, "--", "o"), ("simclr", "SimCLR on the pool, frozen + linear probe", GREEN, "--", "s"),
             ("simclr_ft", "SimCLR on the pool, then fine-tuned", GREEN, "-", "s"), ("dino", "DINOv2, frozen + linear probe", VIOLET, "--", "v"),
             ("imagenet", "ImageNet ResNet-18 stem, frozen + probe *", BLUE, "--", "^"), ("sim_ft", "simulation, then fine-tuned", YELLOW, "-", "D")]
    out = {}
    for key, lab, col, ls, mk in lines:
        if key in E:
            m, sd = 100 * M(E[key]), 100 * SD(E[key]); out[key] = (m, sd)
            if key == "scratch":
                ax.fill_between(XN, m - sd, m + sd, color=col, alpha=0.13, lw=0)
            ax.plot(XN, m, ls, color=col, marker=mk, ms=8, lw=3, label=lab, zorder=4 if ls == "-" else 3)
    if "sim" in P:
        s0 = 100 * np.mean(P["sim"]["acc"][2]); ax.plot([4.9], [s0], marker="*", ms=24, color=YELLOW, ls="none", label="simulation only: 0 real labels", clip_on=False, zorder=6)
        out["sim0"] = (np.array([s0]), np.array([100 * np.std(P["sim"]["acc"][2])]))
    nlabels_axis(ax); ax.set_ylabel("accuracy on image B (%)"); ax.set_ylim(76, 100.5)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=17, handlelength=1.9, labelspacing=0.85)
    done(f, "fig_ladder")
    for key, (m, sd) in out.items():
        print(f"  ladder {key:9s}:", " ".join(f"{a:5.1f}±{b:4.1f}" for a, b in zip(m, sd)))
    for key in ("pixels", "sim_probe", "random_resnet", "imagenet_l4", "int", "int_long", "zoom", "collapse"):
        if key in E:
            print(f"  (also) {key:13s}:", " ".join(f"{100 * np.mean(v):5.1f}±{100 * np.std(v):4.1f}" for v in E[key]))


def embeddings():
    """All embeddings of the labelled candidates: name -> (training rows, test rows)."""
    D = np.load(WORK / "emb_d.npz"); cut = S.Cutter(ims[:4]); Ztr, Zte = cut.cut(gtr, ptr), cut.cut(gte, pte)
    E = {"pixels": (Ztr.flatten(1).cpu().numpy(), Zte.flatten(1).cpu().numpy())}
    for k in ("random", "simclr", "supervised"):
        if k + "_tr" in D.files:
            E[k] = (D[k + "_tr"], D[k + "_te"])
    for k, fn in (("imagenet", "emb_imagenet.npz"), ("dino", "emb_dino.npz"), ("sim", "emb_sim.npz")):
        if (WORK / fn).exists():
            q = np.load(WORK / fn); E[k] = (q["tr"], q["te"])
    return E


def fig_map():
    from sklearn.decomposition import PCA
    D = np.load(WORK / "emb_d.npz"); Pq = np.load(WORK / "emb_pool.npz", allow_pickle=True)
    Hl = np.concatenate([D["simclr_tr"], D["simclr_te"]]); yl = np.concatenate([ytr, yte]); gl = np.concatenate([gtr, gte]); Hp = Pq["h"]; spec = Pq["spec"]
    nrm = lambda H: H / np.linalg.norm(H, axis=1, keepdims=True)
    pca = PCA(2).fit(nrm(np.concatenate([Hl, Hp]))); A, B = pca.transform(nrm(Hl)), pca.transform(nrm(Hp))
    f = new(17.4, 6.6)
    ax = f.add_axes([0.065, 0.14, 0.285, 0.76])
    for c in range(3):
        ax.scatter(A[yl == c, 0], A[yl == c, 1], s=14, color=CLS_COL[c], alpha=0.7, lw=0, label=CLS[c])
    ax.set_title("labelled candidates, by class", fontsize=20); ax.legend(loc="best", fontsize=15, markerscale=2.2); ax.set_xlabel("principal component 1"); ax.set_ylabel("principal component 2")
    ax2 = f.add_axes([0.385, 0.14, 0.285, 0.76])
    for i, c in enumerate((BLUE, RED, GREEN, YELLOW)):
        ax2.scatter(A[gl == i, 0], A[gl == i, 1], s=14, color=c, alpha=0.7, lw=0, label="image " + "ABCD"[i])
    ax2.set_title("the same points, by image", fontsize=20); ax2.legend(loc="best", fontsize=15, markerscale=2.2); ax2.set_xlabel("principal component 1"); ax2.set_yticklabels([])
    ax3 = f.add_axes([0.705, 0.14, 0.285, 0.76])
    for sname, c in (("SFO / LaAlO3", BLUE), ("SFO / LSAT", ORANGE), ("SFO / GdScO3", GREEN)):
        k = spec == sname; ax3.scatter(B[k, 0], B[k, 1], s=7, color=c, alpha=0.45, lw=0, label=sname.replace("O3", "O₃"))
    ax3.set_title("the unlabelled pool, by specimen", fontsize=20); ax3.legend(loc="best", fontsize=15, markerscale=3); ax3.set_xlabel("principal component 1"); ax3.set_yticklabels([])
    for a in (ax2, ax3):
        a.set_xlim(ax.get_xlim()); a.set_ylim(ax.get_ylim())
    done(f, "fig_map")
    # a probe that predicts the nuisance: which image does a candidate come from? (training candidates, 3 images, split at random)
    rng = np.random.default_rng(0); perm = rng.permutation(len(ytr)); a, b = perm[:900], perm[900:]
    for name, (Htr, Hte) in embeddings().items():
        pr, _ = S.probe(Htr[a], gtr[a], Htr[b]); print(f"  map: probe for the image (A, C or D) on '{name}': {pct(float((pr == gtr[b]).mean()))} (largest image {pct(np.bincount(gtr[b]).max() / len(b))})")
    print(f"  map: explained variance of the two components {np.round(pca.explained_variance_ratio_, 3).tolist()}")


# ---------------------------------------------------------------------------------------------- data for the explainers
def make_data():
    DATA_ = XP / "data"; DATA_.mkdir(exist_ok=True)
    shutil.copy(S.W7 / "data" / "images.json", DATA_ / "images.json")
    E = eff_all(); cut = S.Cutter(ims[:4]); Ztr, Zte = cut.cut(gtr, ptr), cut.cut(gte, pte)
    small = {"ns": NSA, "n_all": NALL, "majority": float(np.bincount(yte).max() / len(yte)),
             "eff": {k: {"mean": M(v).tolist(), "sd": SD(v).tolist(), "draws": v} for k, v in E.items()},
             "train_acc": {k: M(P["eff"][k]["train"]).tolist() for k in ("scratch", "aug")},
             "posB": arr(pte), "yB": arr(yte, "u1"),
             "draw0": [[[int(gtr[r]), float(ptr[r, 0]), float(ptr[r, 1]), int(ytr[r])] for r in S.draw(ytr, n, 0)] for n in NS],
             "predsB": {"scratch": P["preds"]["scratch"], "aug": P["preds"]["aug"]},
             "ablation": P["ablation"], "leak": {k: [float(np.mean(v)), float(np.std(v))] for k, v in P["leak"].items()}}
    if "simclr" in P:
        small["predsB"].update(P["simclr"]["preds"])
    if "sim" in P:
        small["sim"] = {k: P["sim"][k] for k in ("names", "acc", "per_class", "conf")}
    if "unet" in P:
        small["unet"] = P["unet"]
    (DATA_ / "small.json").write_text(json.dumps(san(small), allow_nan=False)); print("-> xp/data/small.json", (DATA_ / "small.json").stat().st_size // 1024, "kB")

    # nets.json: weights of the networks that run in the browser
    def L(sd, n):
        return {"W": arr(sd[n + ".weight"].cpu().numpy()), "b": arr(sd[n + ".bias"].cpu().numpy())}

    def export_cls(m):
        sd = m.state_dict(); return {"head": "gap", "c1": L(sd, "enc.c1"), "c2": L(sd, "enc.c2"), "c3": L(sd, "enc.c3"), "fc": L(sd, "fc")}

    nets = {"cls": {}}
    ytr_t = torch.tensor(ytr, device=S.DEV); rows = S.draw(ytr, 48, 0); gi, pi, yi, Zr = gtr[rows], ptr[rows], ytr_t[rows], Ztr[rows]
    acc = lambda m, X=Zte: float((S.predict(m, X) == yte).mean())
    for key, aug in (("plain", None), ("legal", S.LEGAL), ("zoom", dict(zoom=0.5)), ("invert", dict(invert=0.5))):
        def batch(rng):
            k = rng.integers(0, len(rows), 64); return (S.views(cut, gi[k], pi[k], rng, aug) if aug else Zr[k]), yi[k]
        torch.manual_seed(0); m = S.Classifier(); S.fit(m, batch, 600, seed=0); nets["cls"][key] = export_cls(m); nets["cls"][key]["acc"] = acc(m)
        nets["cls"][key]["ref"] = {"rot45": acc(m, cut.cut(gte, pte, angle=45.0)), "zoom14": acc(m, cut.cut(gte, pte, zoom=1.4))}     # reference values for the browser
        print(f"   nets.json: classifier '{key}' (48 labels, draw 0): image B {pct(acc(m))}; rotated 45 deg {pct(acc(m, cut.cut(gte, pte, angle=45.0)))}; zoom 1.4 {pct(acc(m, cut.cut(gte, pte, zoom=1.4)))}")
    ck = torch.load(WORK / "enc_simclr.pt", map_location="cpu"); torch.manual_seed(0); rnd = S.Encoder(); rp = S.Projector()
    ex = lambda sd, names, pre="": {n: {"W": arr(sd[pre + n + ".weight"].cpu().numpy()), "b": arr(sd[pre + n + ".bias"].cpu().numpy())} for n in names}
    nets["simclr"] = {**ex(ck["enc"], ("c1", "c2", "c3")), **ex(ck["proj"], ("l1", "l2"))}
    nets["random"] = {**ex(rnd.state_dict(), ("c1", "c2", "c3")), **ex(rp.state_dict(), ("l1", "l2"))}
    (DATA_ / "nets.json").write_text(json.dumps(san(nets), allow_nan=False)); print("-> xp/data/nets.json", (DATA_ / "nets.json").stat().st_size // 1024, "kB")

    # pool.json: crops of six unlabelled images (300 x 300 pixels = 6 nm) with their candidates, for the SimCLR explainer
    pims, ppos, meta = S.load_pool(POOL); crops = []
    for i in (20, 7, 38, 54, 61, 76):
        im = pims[i]; n = im.shape[0]; c = n // 2 - 150; q = np.clip(np.round(im[c:c + 300, c:c + 300] / 4 * 127.5 + 127.5), 0, 255).astype(np.uint8)
        p = ppos[i] - c; k = (p[:, 0] > 30) & (p[:, 0] < 270) & (p[:, 1] > 30) & (p[:, 1] < 270)
        crops.append({"specimen": str(meta[i][2]), "file": str(meta[i][1]), "n": 300, "img": arr(q, "u1"), "pos": arr(p[k])})
    (DATA_ / "pool.json").write_text(json.dumps({"grid_nm": S.GRID, "n_images": len(meta), "n_candidates": int(sum(len(p) for p in ppos)), "crops": crops}))
    print("-> xp/data/pool.json", (DATA_ / "pool.json").stat().st_size // 1024, "kB")

    # retrieve.json: for every candidate of image B, its 10 nearest training candidates in each embedding
    EM = embeddings(); R = {"patches": arr(np.clip(np.round(Ztr.cpu().numpy() / 4 * 127.5 + 127.5), 0, 255), "u1"), "y": arr(ytr, "u1"), "g": arr(gtr, "u1"),
                            "patchesB": arr(np.clip(np.round(Zte.cpu().numpy() / 4 * 127.5 + 127.5), 0, 255), "u1"), "yB": arr(yte, "u1"), "posB": arr(pte), "emb": {}}
    for name, (Htr, Hte) in EM.items():
        mu, sd = Htr.mean(0), Htr.std(0) + 1e-8
        p10, nn_ = S.precision_at_k((Hte - mu) / sd, yte, (Htr - mu) / sd, ytr, 10)
        pc = [float((ytr[nn_[yte == c]] == c).mean()) for c in range(3)]
        R["emb"][name] = {"nn": arr(nn_, "u2"), "p10": p10, "per_class": pc, "dim": int(Htr.shape[1])}
        print(f"   retrieval, precision@10 on '{name}' ({Htr.shape[1]} numbers): {pct(p10)}; per class {np.round(pc, 3).tolist()}")
    (DATA_ / "retrieve.json").write_text(json.dumps(san(R), allow_nan=False)); print("-> xp/data/retrieve.json", (DATA_ / "retrieve.json").stat().st_size // 1024, "kB")


FIGS = {"kpi": fig_kpi, "pool": fig_pool, "scratch": fig_scratch, "blind": fig_blind, "augs": fig_augs, "augmented": fig_augmented, "ablation": fig_ablation, "leak": fig_leak, "unet": fig_unet,
        "stages": fig_stages, "finetune": fig_finetune, "sim": fig_sim, "simgap": fig_simgap, "views": fig_views, "simclr": fig_simclr,
        "invariance": fig_invariance, "mae": fig_mae, "dino": fig_dino, "ladder": fig_ladder, "map": fig_map, "data": make_data}
for name in (WANT or FIGS):
    FIGS[name]()
