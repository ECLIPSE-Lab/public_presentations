"""Render the static real-data figures of the Week 6 deck (img/fig_*.png, img/kpi_*.png) and print their numbers.

Usage: uv run --no-project --with scikit-learn==1.7.0 --with matplotlib python xp/prep/make_figs.py [name ...]
(reads xp/data/*.json). Without arguments the script makes all figures. The speaker notes quote the printed numbers.

Figures
  inputs      : three candidates of image B: the six descriptors and the 16 x 16 patch of each (opening)
  neuron      : one artificial neuron as a diagram (Act 1)
  onevsrest   : what one neuron reaches for each class against the rest (Act 1)
  activations : ReLU, tanh, sigmoid and their derivatives (Act 2)
  width       : accuracy against the number of hidden units (Act 2)
  lr          : real loss curves for four learning rates, and for inputs that are not standardised (Act 4)
  weights     : first-layer weights without and with weight decay (Act 5)
  ladder      : the baseline ladder, random folds against a new image (Act 5)
  templates   : the mean patch of each class and the weights of a linear model (Act 6)
  robust      : accuracy against rotation and shift of the test patches (Act 6)
  kpi         : the three small pictures of the opening slide
"""
import base64, json, sys, warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullFormatter
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
XP = Path(__file__).resolve().parents[1]
OUT = XP.parent / "img"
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
DIV = LinearSegmentedColormap.from_list("div", ["#3b82f6", "#0f172a", "#f43f5e"])
GEOM = ["I_rel", "d1", "d4", "d_spread", "n_near", "psi4"]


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
    f = plt.figure(figsize=(w, h), dpi=110)
    f.patch.set_alpha(0)
    return f


def done(f, name, **kw):
    p = OUT / f"{name}.png"
    f.savefig(p, transparent=True, **kw); plt.close(f); print(f"-> img/{p.name}")


D, PJ, NJ = load("columns"), load("patches"), load("nets")
NAMES = D["names"]; Xall, Yall, Gall, POS = D["X"], D["y"], D["g"], D["pos"]
Zall = (PJ["z"].astype(float) - 127.5) / 127.5 * 4
IDX = NJ["idx"]; X, Y, G, Z = Xall[IDX], Yall[IDX], Gall[IDX], Zall[IDX]
N = len(Y); FD = X[:, [NAMES.index(q) for q in GEOM]]; FP = Z.reshape(N, -1)
LAD = NJ["ladder"]
pct = lambda v: f"{100 * v:.1f} %"


def image(ax, k, x0, x1, y0, y1):
    """A crop (in nm) of display image k."""
    I = D["images"][k]; n = I["img"].shape[0]; H, W = I["size_nm"]
    ax.imshow(I["img"], cmap="gray", extent=[0, W, H, 0], vmin=0, vmax=255, interpolation="bilinear")
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_color(FAINT)


# ---------------------------------------------------------------------------------------------- inputs
def typical(k, img=1):
    """A typical candidate of class k in image `img`: the row closest to the class median of the six descriptors."""
    r = np.nonzero((Gall == img) & (Yall == k))[0]; F = Xall[r][:, [NAMES.index(q) for q in GEOM]]
    return r[np.argmin((((F - np.median(F, 0)) / F.std(0)) ** 2).sum(1))]


def fig_inputs():
    f = new(17.4, 7.6); gs = f.add_gridspec(3, 3, width_ratios=[1.45, 0.5, 1.7], wspace=0.08, hspace=0.22, left=0.01, right=0.99, top=0.93, bottom=0.03)
    rows = [typical(k) for k in range(3)]
    ax = f.add_subplot(gs[:, 0]); z = D["images"][1]["zones"]; image(ax, 1, 1.9, 9.6, 1.4, 8.6)
    for x in ((z[0] + z[1]) / 2, (z[2] + z[3]) / 2):
        ax.axvline(x, color="w", ls=(0, (4, 4)), lw=1.5, alpha=0.6)
    for k, r in enumerate(rows):
        ax.add_patch(Rectangle((POS[r, 1] - 0.45, POS[r, 0] - 0.45), 0.9, 0.9, fill=False, ec=CLS_COL[k], lw=3.5))
    ax.set_title("image B: three candidates, 0.9 nm windows", loc="left", fontsize=20)
    for k, r in enumerate(rows):
        a = f.add_subplot(gs[k, 1]); a.imshow(Zall[r], cmap="gray", vmin=-2.5, vmax=2.5, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_color(CLS_COL[k]); s.set_linewidth(3.5)
        if k == 0:
            a.set_title("16 × 16 pixels", fontsize=20)
        a = f.add_subplot(gs[k, 2]); a.axis("off")
        if k == 0:
            a.set_title("six descriptors (Week 5)", fontsize=20)
        a.text(0.02, 0.8, CLS[k] + (" column" if k < 2 else " (noise maximum)"), color=CLS_COL[k], fontsize=22, fontweight="bold", transform=a.transAxes)
        vals = [Xall[r, NAMES.index(q)] for q in GEOM]
        a.text(0.02, 0.43, "   ".join(f"{q} = {v:.2f}" for q, v in zip(GEOM[:3], vals[:3])), fontsize=16.5, color=INK, transform=a.transAxes, family="DejaVu Sans Mono")
        a.text(0.02, 0.1, "   ".join(f"{q} = {v:.2f}" for q, v in zip(GEOM[3:], vals[3:])), fontsize=16.5, color=INK, transform=a.transAxes, family="DejaVu Sans Mono")
    done(f, "fig_inputs")
    print(f"  inputs: {N} labelled candidates; a patch has {Zall.shape[1]} x {Zall.shape[2]} = {Zall.shape[1] * Zall.shape[2]} numbers, the descriptor row has {len(GEOM)}")


# ---------------------------------------------------------------------------------------------- neuron (diagram)
def fig_neuron():
    f = new(17.4, 5.6); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 17.4); ax.set_ylim(0, 5.6); ax.axis("off")
    ys = [4.6, 3.4, 2.2, 1.0]; labs = ["$x_1$ = I_rel", "$x_2$ = d1", "…", "$x_D$ = psi4"]
    for y, l, w in zip(ys, labs, ["$w_1$", "$w_2$", "", "$w_D$"]):
        ax.add_patch(Circle((2.6, y), 0.42, fc=PANEL, ec=BLUE, lw=3)); ax.text(2.0, y, l, ha="right", va="center", fontsize=21)
        ax.add_patch(FancyArrowPatch((3.05, y), (6.55, 2.8 + 0.12 * (y - 2.8)), arrowstyle="-|>", mutation_scale=22, color=MUTED, lw=2.5))
        ax.text(4.6, y - 0.36 * (y - 2.8) + 0.26, w, color=YELLOW, fontsize=22, ha="center")
    ax.add_patch(Circle((7.4, 2.8), 0.9, fc=PANEL, ec=RED, lw=4)); ax.text(7.4, 2.8, "Σ", fontsize=40, ha="center", va="center")
    ax.text(7.4, 1.35, "+ bias $b$", color=YELLOW, fontsize=21, ha="center")
    ax.add_patch(FancyArrowPatch((8.35, 2.8), (10.2, 2.8), arrowstyle="-|>", mutation_scale=24, color=MUTED, lw=3)); ax.text(9.25, 3.1, "$z$", fontsize=24, ha="center")
    ax.add_patch(Rectangle((10.25, 1.9), 2.0, 1.8, fc=PANEL, ec=RED, lw=4)); t = np.linspace(-5, 5, 80)
    ax.plot(11.25 + t * 0.17, 2.1 + 1.4 / (1 + np.exp(-t)), color=INK, lw=3.5); ax.text(11.25, 4.0, "activation σ", fontsize=21, ha="center")
    ax.add_patch(FancyArrowPatch((12.3, 2.8), (14.1, 2.8), arrowstyle="-|>", mutation_scale=24, color=MUTED, lw=3))
    ax.text(14.25, 2.8, r"$\hat y=\sigma(\mathbf{w}^\top\mathbf{x}+b)$", fontsize=25, va="center")
    ax.text(7.4, 4.6, "weighted sum", fontsize=21, ha="center", color=MUTED); ax.text(9.7, 0.95, "a number between 0 and 1: “how much film column?”", fontsize=19, color=MUTED, va="top")
    done(f, "fig_neuron")


# ---------------------------------------------------------------------------------------------- one neuron against the rest
def fig_onevsrest():
    F2 = X[:, [NAMES.index("d4"), NAMES.index("d_spread")]]; res = {}
    for name, F in (("2 descriptors (d4, d_spread)", F2), ("6 descriptors", FD), ("256 pixels", FP)):
        S = (F - F.mean(0)) / (F.std(0) + 1e-9) if F.shape[1] < 100 else F
        res[name] = [LogisticRegression(C=100 if F.shape[1] < 100 else 1, max_iter=5000).fit(S, Y == k).score(S, Y == k) for k in range(3)]
    base = [max((Y == k).mean(), 1 - (Y == k).mean()) for k in range(3)]
    f = new(17.4, 6.4); ax = f.add_axes([0.07, 0.14, 0.91, 0.76]); w = 0.2
    ax.bar(np.arange(3) - 1.5 * w, 100 * np.array(base), w, color=FAINT, label="always “no”")
    for q, ((name, v), c) in enumerate(zip(res.items(), (DATA, YELLOW, RED))):
        b = ax.bar(np.arange(3) + (q - 0.5) * w, 100 * np.array(v), w, color=c, label=f"one neuron, {name}")
        for r, val in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, 100 * val + 1, f"{100 * val:.0f}", ha="center", fontsize=18, color=c)
    for k, v in enumerate(base):
        ax.text(k - 1.5 * w, 100 * v + 1, f"{100 * v:.0f}", ha="center", fontsize=18, color=MUTED)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{c} against the rest" for c in CLS], fontsize=21)
    for t, c in zip(ax.get_xticklabels(), CLS_COL):
        t.set_color(c)
    ax.set_ylim(40, 124); ax.set_yticks(range(40, 101, 10)); ax.set_ylabel("accuracy on the training rows (%)"); ax.legend(ncol=2, loc="upper center", fontsize=18, columnspacing=2, handlelength=1.2)
    done(f, "fig_onevsrest")
    print("  one neuron (training accuracy):", {k: [round(q, 3) for q in v] for k, v in res.items()}, "| always no:", np.round(base, 3))


# ---------------------------------------------------------------------------------------------- activations
def fig_activations():
    f = new(17.4, 6.0); t = np.linspace(-5, 5, 400)
    F = [("ReLU:  max(0, z)", np.maximum(t, 0), (t > 0).astype(float), ORANGE), ("tanh", np.tanh(t), 1 - np.tanh(t) ** 2, BLUE),
         ("sigmoid:  1 / (1 + e$^{-z}$)", 1 / (1 + np.exp(-t)), np.exp(-t) / (1 + np.exp(-t)) ** 2, GREEN)]
    for i, (name, a, d, c) in enumerate(F):
        ax = f.add_axes([0.05 + 0.325 * i, 0.15, 0.28, 0.72]); ax.plot(t, a, color=c, lw=4, label="σ(z)"); ax.plot(t, d, color=INK, lw=2.5, ls="--", label="σ′(z)")
        ax.set_title(name, loc="left"); ax.set_xlabel("z"); ax.set_ylim(-1.2, 2.2 if i == 0 else 1.2); ax.axhline(0, color=FAINT, lw=1)
        ax.text(0.97, 0.06, ["σ′ = 0 or 1", "σ′ ≤ 1", "σ′ ≤ 0.25"][i], transform=ax.transAxes, ha="right", fontsize=20, color=YELLOW)
        if i == 0:
            ax.legend(loc="upper left")
    done(f, "fig_activations")


# ---------------------------------------------------------------------------------------------- width
def fig_width():
    W = np.array(NJ["width"]); x = np.arange(len(W)); f = new(17.4, 6.6); ax = f.add_axes([0.07, 0.15, 0.6, 0.78])
    ax.plot(x, 100 * W[:, 1], "o-", color=DATA, ms=9, label="training rows"); ax.plot(x, 100 * W[:, 2], "o-", color=GREEN, ms=9, label="random 5-fold")
    ax.plot(x, 100 * W[:, 3], "o-", color=RED, ms=9, label="new image"); ax.fill_between(x, 100 * (W[:, 3] - W[:, 4]), 100 * (W[:, 3] + W[:, 4]), color=RED, alpha=0.2, lw=0)
    forest = LAD[2]["image"]; ax.axhline(100 * forest, color=YELLOW, ls="--", lw=2.5); ax.text(-0.3, 100 * forest + 0.5, f"random forest, new image: {pct(forest)}", color=YELLOW, ha="left", fontsize=19)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(h)}" for h in W[:, 0]]); ax.set_xlabel("hidden units H in the network 6 → H → 3   (0 = no hidden layer)"); ax.set_ylabel("accuracy (%)"); ax.set_ylim(68, 93)
    ax.legend(loc="lower right", fontsize=19)
    a2 = f.add_axes([0.72, 0.15, 0.27, 0.78]); a2.axis("off")
    k0, k32 = 0, list(W[:, 0]).index(32)
    a2.text(0, 0.9, "new image", fontsize=22, color=MUTED); a2.text(0, 0.72, f"H = 0:   {pct(W[k0, 3])}", fontsize=27); a2.text(0, 0.57, f"H = 32:  {pct(W[k32, 3])}", fontsize=27, color=RED, fontweight="bold")
    a2.text(0, 0.36, f"+{100 * (W[k32, 3] - W[k0, 3]):.0f} points from one\nhidden layer", fontsize=23, color=INK, va="top")
    a2.text(0, 0.1, f"{int(W[k32, 5])} parameters at H = 32", fontsize=20, color=MUTED)
    done(f, "fig_width")
    print("  width: H, train, random, new image:", [(int(r[0]), round(r[1], 3), round(r[2], 3), round(r[3], 3)) for r in W])


# ---------------------------------------------------------------------------------------------- learning rate
def fig_lr():
    L = NJ["lr"]; f = new(17.4, 6.6); ax = f.add_axes([0.07, 0.15, 0.56, 0.78])
    cols = {"0.003": BLUE, "0.03": GREEN, "0.3": YELLOW, "3": RED}
    for k, c in cols.items():
        ax.plot(np.arange(1, len(L[k]) + 1), L[k], color=c, lw=3.5, label=f"η = {k}")
    ax.axhline(np.log(3), color=FAINT, ls="--", lw=2); ax.text(100, np.log(3) * 1.03, "ln 3: uniform guess", ha="right", color=MUTED, fontsize=18)
    ax.set_yscale("log"); ax.set_xscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("training loss (cross-entropy)"); ax.set_title("plain SGD, batch 64, network 6 → 32 → 3", loc="left")
    ax.set_yticks([0.3, 0.5, 1, 2]); ax.set_yticklabels(["0.3", "0.5", "1", "2"]); ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_ylim(0.25, 6); ax.set_xticks([1, 3, 10, 30, 100]); ax.set_xticklabels(["1", "3", "10", "30", "100"]); ax.legend(ncol=2, loc="upper right", fontsize=19)
    a2 = f.add_axes([0.7, 0.15, 0.29, 0.78]); k = "0.3, not standardised"
    a2.plot(np.arange(1, 101), L["0.3"], color=YELLOW, lw=3.5, label="standardised"); a2.plot(np.arange(1, len(L[k]) + 1), L[k], color=PINK, lw=3.5, label="as measured")
    a2.set_yscale("log"); a2.set_xscale("log"); a2.set_xlabel("epoch"); a2.set_title("η = 0.3: the inputs", loc="left"); a2.set_yticks([0.3, 0.5, 1, 2]); a2.set_yticklabels(["0.3", "0.5", "1", "2"]); a2.yaxis.set_minor_formatter(NullFormatter())
    a2.set_xticks([1, 10, 100]); a2.set_xticklabels(["1", "10", "100"]); a2.set_ylim(*ax.get_ylim()); a2.legend(loc="upper right", fontsize=19)
    done(f, "fig_lr")
    print("  lr: training loss after 100 epochs:", {k: round(v[-1], 3) for k, v in L.items()})


# ---------------------------------------------------------------------------------------------- weights
def tiles(ax, W, n=24, per_row=12):
    k = np.argsort(-(W ** 2).sum(0))[:n]; rows = []
    for r in range(n // per_row):
        rows.append(np.hstack([np.pad(W[:, u].reshape(16, 16) / (np.abs(W[:, u]).max() + 1e-12), 1, constant_values=np.nan) for u in k[r * per_row:(r + 1) * per_row]]))
    cm = DIV.copy(); cm.set_bad(alpha=0)
    ax.imshow(np.vstack(rows), cmap=cm, vmin=-1, vmax=1, interpolation="nearest"); ax.axis("off")


def fig_weights():
    net = NJ["net"]; f = new(17.4, 7.4)
    h0, h1 = np.array(net["hist_nodecay"]), np.array(net["hist"])
    for i, (W, h, name) in enumerate(((net["W_nodecay"], h0, "no weight decay"), (net["W"][0], h1, f"weight decay λ = {net['wd']:g}"))):
        ax = f.add_axes([0.01, 0.52 - 0.49 * i, 0.98, 0.4]); tiles(ax, W)
        ax.set_title(f"{name}:  new image B {pct(h[-1, 2])},  loss {h[-1, 1]:.2f},  training loss {h[-1, 0]:.3f},  Σw² = {(W ** 2).sum():.0f}", loc="left", fontsize=21)
    done(f, "fig_weights")
    nz = (np.abs(net["W"][0]).sum(0) < 1e-3 * np.abs(net["W"][0]).sum(0).max()).sum()
    print(f"  weights: no decay B {pct(h0[-1, 2])} loss {h0[-1, 1]:.3f} train {h0[-1, 0]:.4f}; decay B {pct(h1[-1, 2])} loss {h1[-1, 1]:.3f} train {h1[-1, 0]:.3f}; units with zero weights {nz}")


# ---------------------------------------------------------------------------------------------- ladder
def fig_ladder(name="fig_ladder", w=17.4, h=7.0):
    f = new(w, h); ax = f.add_axes([0.33, 0.12, 0.62, 0.84]); n = len(LAD); y = np.arange(n)[::-1]
    ax.barh(y + 0.2, [100 * r["random"] for r in LAD], 0.36, color=DATA, alpha=0.55, label="random 5-fold")
    ax.barh(y - 0.2, [100 * r["image"] for r in LAD], 0.36, color=RED, label="new image")
    for yy, r in zip(y, LAD):
        ax.text(100 * r["random"] + 0.8, yy + 0.2, f"{100 * r['random']:.1f}", va="center", fontsize=17, color=MUTED)
        ax.text(100 * r["image"] + 0.8, yy - 0.2, f"{100 * r['image']:.1f}", va="center", fontsize=19, color=INK, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([f"{r['model']}\n{r['input']}" for r in LAD], fontsize=17, linespacing=1.15)
    for t, r in zip(ax.get_yticklabels(), LAD):
        t.set_color(YELLOW if "network" in r["model"] else INK)
    ax.set_xlim(40, 122); ax.set_xticks(range(40, 101, 10)); ax.set_xlabel("accuracy (%)"); ax.grid(axis="y", visible=False); ax.legend(loc="center right", fontsize=18)
    done(f, name)
    print("  ladder:", [(r["model"], r["input"], round(r["random"], 3), round(r["image"], 3)) for r in LAD])


# ---------------------------------------------------------------------------------------------- templates
def fig_templates():
    m = LogisticRegression(C=0.003, max_iter=3000).fit(FP[G != 1], Y[G != 1]); acc = m.score(FP[G == 1], Y[G == 1])   # strong L2 penalty: readable weights
    f = new(17.4, 6.9); gs = f.add_gridspec(2, 4, width_ratios=[0.7, 1, 1, 1], left=0.0, right=0.99, top=0.9, bottom=0.02, wspace=0.06, hspace=0.12)
    for r, lab in enumerate(("mean patch\nof the class", "weights of the\nlinear model\nfor the class")):
        a = f.add_subplot(gs[r, 0]); a.axis("off"); a.text(0.95, 0.5, lab, ha="right", va="center", fontsize=21, color=MUTED, transform=a.transAxes)
    for k in range(3):
        a = f.add_subplot(gs[0, k + 1]); a.imshow(Z[(Y == k) & (G != 1)].mean(0), cmap="gray", interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        a.set_title(CLS[k] + (" column" if k < 2 else ""), color=CLS_COL[k], fontsize=23)
        w = m.coef_[k].reshape(16, 16); a = f.add_subplot(gs[1, k + 1]); a.imshow(w, cmap=DIV, vmin=-np.abs(w).max(), vmax=np.abs(w).max(), interpolation="nearest")
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    done(f, "fig_templates")
    print(f"  templates: linear model on the pixels (L2 penalty, C = 0.003), trained on A, C, D: image B {pct(acc)}")


# ---------------------------------------------------------------------------------------------- robust
def fig_robust():
    R = NJ["robust"]; f = new(17.4, 6.6); maj = LAD[0]["per_image"][1]
    ax = f.add_axes([0.07, 0.15, 0.5, 0.78]); ax.plot(R["angles"], 100 * np.array(R["rot"]), "o-", color=RED, ms=7, label="plain network")
    ax.plot(R["angles"], 100 * np.array(R["rot_aug"]), "o-", color=GREEN, ms=7, label="trained with rotations, flips, shifts of ±1 px")
    ax.axhline(100 * maj, color=FAINT, ls="--", lw=2); ax.text(90, 100 * maj + 2, "majority class", ha="right", color=MUTED, fontsize=18)
    ax.set_xlabel("rotation of the test patches (degrees)"); ax.set_ylabel("accuracy on image B (%)"); ax.set_ylim(0, 104); ax.set_xticks(range(0, 91, 15)); ax.legend(loc="center", bbox_to_anchor=(0.5, 0.36), fontsize=17)
    a2 = f.add_axes([0.64, 0.15, 0.35, 0.78]); s = np.array(R["shifts"]) * 60
    a2.plot(s, 100 * np.array(R["shift"]), "o-", color=RED, ms=7); a2.plot(s, 100 * np.array(R["shift_aug"]), "o-", color=GREEN, ms=7)
    a2.axvspan(0, 60, color=GREEN, alpha=0.1, lw=0); a2.text(30, 6, "range of the\naugmentation", ha="center", color=GREEN, fontsize=17)
    a2.axhline(100 * maj, color=FAINT, ls="--", lw=2); a2.set_xlabel("shift of the test patches (pm)"); a2.set_ylim(0, 104); a2.set_xticks(range(0, 181, 30))
    done(f, "fig_robust")
    g = lambda key, v, ax_: round(R[key][R[ax_].index(v)], 3)
    print("  robust (image B): rotation 0/10/20/45/90 plain", [g("rot", a, "angles") for a in (0, 10, 20, 45, 90)], "aug", [g("rot_aug", a, "angles") for a in (0, 10, 20, 45, 90)],
          "| shift 0/1/2 px plain", [g("shift", a, "shifts") for a in (0, 1, 2)], "aug", [g("shift_aug", a, "shifts") for a in (0, 1, 2)], "| mirror", round(R["flip"], 3), round(R["flip_aug"], 3))


# ---------------------------------------------------------------------------------------------- KPI pictures
def fig_kpi():
    plt.rcParams.update({"font.size": 15})
    def small(w=4.6, h=3.0):
        f = plt.figure(figsize=(w, h), dpi=200); f.patch.set_alpha(0); return f
    def bars(name, labels, vals, cols, ylim=(40, 100)):
        f = small(); ax = f.add_axes([0.14, 0.2, 0.84, 0.74]); b = ax.bar(range(len(vals)), [100 * v for v in vals], 0.62, color=cols)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, 100 * v + 1.2, f"{100 * v:.0f} %", ha="center", fontsize=15, color=INK)
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=12.5); ax.set_ylim(*ylim); ax.set_ylabel("new image (%)", fontsize=13); ax.tick_params(labelsize=12)
        ax.grid(axis="x", visible=False); f.savefig(OUT / f"kpi_{name}.png", transparent=True); plt.close(f); print(f"-> img/kpi_{name}.png")
    bars("table", ["logistic\nregression", "random\nforest", "network\n6-32-3"], [LAD[1]["image"], LAD[2]["image"], LAD[3]["image"]], [FAINT, YELLOW, RED], (40, 96))
    # pixels: one patch and the two scores
    f = small(); r = typical(1); ax = f.add_axes([0.02, 0.08, 0.42, 0.84]); ax.imshow(Zall[r], cmap="gray", vmin=-2.5, vmax=2.5, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_color(ORANGE); s.set_linewidth(2.5)
    ax = f.add_axes([0.6, 0.2, 0.38, 0.74]); v = [LAD[3]["image"], LAD[5]["image"]]; b = ax.bar([0, 1], [100 * q for q in v], 0.62, color=[FAINT, RED])
    for q, val in zip(b, v):
        ax.text(q.get_x() + q.get_width() / 2, 100 * val + 1.2, f"{100 * val:.0f} %", ha="center", fontsize=15, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["6 descr.", "256 pixels"], fontsize=12.5); ax.set_ylim(40, 104); ax.tick_params(labelsize=12); ax.grid(axis="x", visible=False)
    f.savefig(OUT / "kpi_pixels.png", transparent=True); plt.close(f); print("-> img/kpi_pixels.png")
    R = NJ["robust"]; f = small(); ax = f.add_axes([0.16, 0.22, 0.82, 0.72]); ax.plot(R["angles"], 100 * np.array(R["rot"]), color=RED, lw=3)
    ax.plot([20], [100 * R["rot"][R["angles"].index(20)]], "o", color="w", mec=RED, mew=2.5, ms=10)
    ax.set_xlabel("rotation of the test image (°)", fontsize=13); ax.set_ylabel("accuracy (%)", fontsize=13); ax.set_ylim(0, 104); ax.set_xticks([0, 20, 45, 90]); ax.tick_params(labelsize=12)
    f.savefig(OUT / "kpi_rotation.png", transparent=True); plt.close(f); print("-> img/kpi_rotation.png")
    plt.rcParams.update({"font.size": 21})
    print(f"  kpi: network on descriptors {pct(LAD[3]['image'])}, forest {pct(LAD[2]['image'])}, logistic {pct(LAD[1]['image'])}; network on pixels {pct(LAD[5]['image'])}; "
          f"image B plain network 0 deg {pct(R['rot'][0])}, 20 deg {pct(R['rot'][R['angles'].index(20)])}")


FIGS = {"inputs": fig_inputs, "neuron": fig_neuron, "onevsrest": fig_onevsrest, "activations": fig_activations, "width": fig_width, "lr": fig_lr,
        "weights": fig_weights, "ladder": fig_ladder, "templates": fig_templates, "robust": fig_robust, "kpi": fig_kpi}
if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
