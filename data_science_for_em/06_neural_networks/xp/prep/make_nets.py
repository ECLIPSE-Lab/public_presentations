"""Build xp/data/nets.json: every network result of the Week 6 deck, from the Week 5 column table
(xp/data/columns.json, a copy) and the patches (xp/data/patches.json).

Usage (needs numpy, scipy, scikit-learn):
    uv run --no-project --with scikit-learn==1.7.0 --with scipy python xp/prep/make_nets.py
The script prints the numbers that the slides and the speaker notes quote. All networks are the NumPy MLP of nn_np.py.

Task (Week 5): classify each candidate of the column finder as substrate column / film column / no column.
Rows: 1 934 labelled candidates. Groups: the four images (A-D). Two validation schemes:
  random : 5-fold over candidates;   image : leave one image out (the claim "works on a new image")
Inputs
  descriptors : the six invariant descriptors of Week 5 (standardised with the training rows)
  patches     : 16 x 16 samples (0.9 nm) around the candidate, each patch standardised by its own mean and std
  raw patches : the same patches in detector counts (standardised with one mean and one std of the training rows)
Parts of the output
  ladder  : accuracy of every model, both schemes, per image; the test predictions of the image scheme
  width   : descriptors, one hidden layer: accuracy against the number of hidden units
  curves  : loss against the epoch for several widths and weight decays (training images A, C, D; image B held out)
  lr      : training loss against the epoch for plain SGD with several learning rates
  net     : weights of the patch network trained on A, C, D (weight decay 0.1), without and with augmentation
  robust  : accuracy on image B when the test patches are rotated or shifted
"""
import base64, json, sys, time, warnings
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nn_np as nn

warnings.filterwarnings("ignore")
XP = Path(__file__).resolve().parents[1]
DT = {"f4": "<f4", "u1": "u1", "u2": "<u2", "i2": "<i2"}
dec = lambda v: np.frombuffer(base64.b64decode(v["b64"]), DT[v["dtype"]]).reshape(v["shape"])


def arr(a, dtype="f4"):
    a = np.ascontiguousarray(np.asarray(a).astype(DT[dtype]))
    return {"shape": list(a.shape), "dtype": dtype, "b64": base64.b64encode(a.tobytes()).decode()}


D = json.loads((XP / "data" / "columns.json").read_text()); PJ = json.loads((XP / "data" / "patches.json").read_text())
names = D["names"]
Xall, yall, gall = dec(D["X"]).astype(float), dec(D["y"]).astype(int), dec(D["g"]).astype(int)
Zall = (dec(PJ["z"]).astype(float) - 127.5) / 127.5 * 4
MU, SD = dec(PJ["mean"]).astype(float), dec(PJ["std"]).astype(float)
idx = np.nonzero(yall >= 0)[0]
X, y, g, Z = Xall[idx], yall[idx], gall[idx], Zall[idx]
N, NPX = len(y), Z.shape[1]
GEOM = ["I_rel", "d1", "d4", "d_spread", "n_near", "psi4"]
Fd = X[:, [names.index(q) for q in GEOM]]
Fp = Z.reshape(N, -1)
Fraw = (Z * SD[idx][:, None, None] + MU[idx][:, None, None]).reshape(N, -1)
SEEDS = 3
PATCH = dict(sizes=[NPX * NPX, 64, 32, 3], lr=1e-3, epochs=60)
DESC = dict(sizes=[6, 32, 3], lr=3e-3, epochs=200)
rfold = np.random.default_rng(0).permutation(N) % 5
FOLDS = {"image": [(g != i, g == i) for i in range(4)], "random": [(rfold != i, rfold == i) for i in range(5)]}
t0 = time.time()
out = {"idx": arr(idx, "u2"), "n": N, "geom": GEOM, "classes": D["classes"]}
print(f"{N} labelled candidates; classes {np.bincount(y)}; per image {np.bincount(g)}; patches {NPX} x {NPX}")
count = lambda s: sum(a * b + b for a, b in zip(s[:-1], s[1:]))
print(f"parameters: descriptor network {DESC['sizes']} = {count(DESC['sizes'])}; patch network {PATCH['sizes']} = {count(PATCH['sizes'])}")


def scale(F, tr, how):
    if how == "column":
        return F[tr].mean(0), F[tr].std(0) + 1e-9
    if how == "global":
        return F[tr].mean(), F[tr].std()
    return 0.0, 1.0


def cv(kind, F, how, scheme, seeds=SEEDS, **kw):
    """Cross-validated predictions. kind: 'mlp' (kw for nn.fit), 'forest', 'logistic'. Returns mean accuracy, sd over the
    seeds, accuracy per image, and the predictions of seed 0."""
    accs, per, first = [], np.zeros(4), None
    for sd in range(seeds if kind == "mlp" else 1):
        pred = np.zeros(N, int)
        for tr, te in FOLDS[scheme]:
            mu, s = scale(F, tr, how); A, B = (F[tr] - mu) / s, (F[te] - mu) / s
            if kind == "mlp":
                W, b, _ = nn.fit(A, y[tr], seed=sd, **kw); pred[te] = nn.predict(W, b, B, kw.get("act", "relu")).argmax(1)
            elif kind == "forest":
                pred[te] = RandomForestClassifier(300, random_state=0, n_jobs=8).fit(A, y[tr]).predict(B)
            else:
                pred[te] = LogisticRegression(max_iter=3000).fit(A, y[tr]).predict(B)
        accs.append((pred == y).mean()); per += [(pred[g == i] == y[g == i]).mean() for i in range(4)]
        first = pred if first is None else first
    return float(np.mean(accs)), float(np.std(accs)), (per / len(accs)).tolist(), first


# ---------------------------------------------------------------------------------------------- ladder
ROWS = [
    ("majority class", "–", None, None, None, {}),
    ("logistic regression", "6 descriptors", "logistic", Fd, "column", {}),
    ("random forest", "6 descriptors", "forest", Fd, "column", {}),
    ("network 6-32-3", "6 descriptors", "mlp", Fd, "column", DESC),
    ("logistic regression", "256 pixels", "logistic", Fp, "none", {}),
    ("network 256-64-32-3", "256 pixels", "mlp", Fp, "none", PATCH),
    ("random forest", "256 pixels", "forest", Fp, "none", {}),
    ("network 256-64-32-3", "256 pixels, raw counts", "mlp", Fraw, "global", PATCH),
]
ladder = []
for name, inp, kind, F, how, kw in ROWS:
    if kind is None:
        maj = np.bincount(y).argmax(); r = {"random": float((y == maj).mean()), "image": float((y == maj).mean()), "sd": 0.0,
                                            "per_image": [float((y[g == i] == maj).mean()) for i in range(4)]}
        pred = np.full(N, maj)
    else:
        ar, _, _, _ = cv(kind, F, how, "random", seeds=1, **kw); ai, sd, per, pred = cv(kind, F, how, "image", **kw)
        r = {"random": ar, "image": ai, "sd": sd, "per_image": per}
    C = np.zeros((3, 3), int); np.add.at(C, (y, pred), 1)
    ladder.append({"model": name, "input": inp, **r, "pred": arr(pred, "u1"), "confusion": C.tolist()})
    print(f"  {name:22s} {inp:24s} random {r['random']:.3f} | new image {r['image']:.3f} +- {r['sd']:.3f} per image {np.round(r['per_image'], 3)}  [{time.time() - t0:.0f} s]", flush=True)
    if inp == "256 pixels" and kind == "mlp":
        print("    confusion (rows = truth: substrate, film, no column):", C.tolist())
out["ladder"] = ladder

# an input that is not standardised: the raw Week 5 features amp, bg, sigma (counts of 10^6) into the same network
Fr3 = X[:, [names.index(q) for q in ("amp", "bg", "sigma")]]
for how in ("none", "column"):
    a, _, _, _ = cv("mlp", Fr3, how, "random", seeds=1, sizes=[3, 32, 3], lr=3e-3, epochs=200)
    print(f"  raw features amp, bg, sigma; standardisation '{how}': random folds {a:.3f}")

# ---------------------------------------------------------------------------------------------- width
width = []
for H in (0, 1, 2, 3, 4, 8, 16, 32, 64, 128):
    sizes = [6, 3] if H == 0 else [6, H, 3]; kw = dict(sizes=sizes, lr=3e-3, epochs=200)
    mu, s = scale(Fd, np.ones(N, bool), "column"); tr_acc = []
    for sd in range(SEEDS):
        W, b, _ = nn.fit((Fd - mu) / s, y, seed=sd, **kw); tr_acc.append((nn.predict(W, b, (Fd - mu) / s).argmax(1) == y).mean())
    ar, _, _, _ = cv("mlp", Fd, "column", "random", seeds=1, **kw); ai, sd_, _, _ = cv("mlp", Fd, "column", "image", **kw)
    width.append([H, float(np.mean(tr_acc)), ar, ai, sd_, count(sizes)])
print("width (descriptors): hidden units, training, random folds, new image, sd, parameters\n", np.round(width, 3))
out["width"] = width

# ---------------------------------------------------------------------------------------------- curves (image B held out)
tr, te = g != 1, g == 1
mu, s = scale(Fd, tr, "column"); Dtr, Dte = (Fd[tr] - mu) / s, (Fd[te] - mu) / s
curves = {}
for inp, A, B, grid, lr, ep in (("descriptors", Dtr, Dte, [[6, 8, 3], [6, 32, 3], [6, 256, 256, 3]], 3e-3, 600),
                                ("patches", Fp[tr], Fp[te], [[256, 8, 3], [256, 64, 32, 3], [256, 256, 256, 3]], 1e-3, 300)):
    for sizes in grid:
        for wd in (0.0, 1e-3, 1e-2):
            W, b, h = nn.fit(A, y[tr], sizes=sizes, lr=lr, epochs=ep, wd=wd, val=(B, y[te]))
            k = int(np.argmin(h[:, 1])); key = f"{inp}|{'-'.join(map(str, sizes))}|{wd:g}"
            curves[key] = {"train": h[:, 0].tolist(), "val": h[:, 1].tolist(), "acc": h[:, 2].tolist(), "best": k, "params": count(sizes)}
            print(f"  curves {key:34s} {count(sizes):6d} parameters: best epoch {k + 1:3d} (new-image loss {h[k, 1]:.3f}, accuracy {h[k, 2]:.3f}); "
                  f"last epoch: training loss {h[-1, 0]:.4f}, new-image loss {h[-1, 1]:.3f}, accuracy {h[-1, 2]:.3f}", flush=True)
out["curves"] = curves

# plain SGD with several learning rates, with and without standardised inputs (descriptors, 6-32-3)
lrs = {}
for eta in (0.003, 0.03, 0.3, 3.0):
    _, _, h = nn.fit(Dtr, y[tr], sizes=[6, 32, 3], lr=eta, epochs=100, opt="sgd", val=(Dte, y[te])); lrs[f"{eta:g}"] = h[:, 0].tolist()
    print(f"  SGD eta = {eta:g}: training loss after 1, 10, 100 epochs: {h[0, 0]:.3f}, {h[min(9, len(h) - 1), 0]:.3f}, {h[-1, 0]:.3f} ({len(h)} epochs run)")
_, _, h = nn.fit(Fd[tr], y[tr], sizes=[6, 32, 3], lr=0.3, epochs=100, opt="sgd", val=(Fd[te], y[te])); lrs["0.3, not standardised"] = h[:, 0].tolist()
print(f"  SGD eta = 0.3, inputs not standardised: training loss after 100 epochs {h[-1, 0]:.3f}")
out["lr"] = lrs

# ---------------------------------------------------------------------------------------------- the patch network of the explainers
restd = lambda Q: (Q - Q.mean((1, 2), keepdims=True)) / Q.std((1, 2), keepdims=True)


def transform(Q, angle=0.0, shift=(0.0, 0.0), flip=False):
    """Rotate (degrees), shift (patch pixels) and flip a stack of patches; bilinear, edge values repeated; standardise again."""
    if flip:
        Q = Q[:, :, ::-1]
    if angle == 0 and shift == (0.0, 0.0):
        return Q
    c = (NPX - 1) / 2; a = np.deg2rad(angle); yy, xx = np.mgrid[:NPX, :NPX] - c
    ys = np.cos(a) * yy + np.sin(a) * xx + c - shift[0]; xs = -np.sin(a) * yy + np.cos(a) * xx + c - shift[1]
    return restd(np.stack([ndi.map_coordinates(q, [ys, xs], order=1, mode="nearest") for q in Q]))


# The network of the explainers has a weight decay of 0.1: equal accuracy, and first-layer weights that one can read.
Ptr, Pte = Z[tr], Z[te]
EXPL = {**PATCH, "epochs": 150, "wd": 0.1}
Wn, bn, hn = nn.fit(Ptr.reshape(len(Ptr), -1), y[tr], **PATCH, val=(Fp[te], y[te]))
W0, b0, h0 = nn.fit(Ptr.reshape(len(Ptr), -1), y[tr], **EXPL, val=(Fp[te], y[te]))
norm = np.abs(W0[0]).sum(0)
print(f"patch network on A, C, D -> image B, no weight decay, 60 epochs: accuracy {hn[-1, 2]:.3f}, loss {hn[-1, 1]:.3f}, training loss {hn[-1, 0]:.4f}, sum of w^2 in layer 1: {(Wn[0] ** 2).sum():.1f}")
print(f"  weight decay 0.1, 150 epochs: accuracy {h0[-1, 2]:.3f}, loss {h0[-1, 1]:.3f}, training loss {h0[-1, 0]:.4f}, sum of w^2 in layer 1: {(W0[0] ** 2).sum():.1f}; "
      f"hidden units of layer 1 with weights of zero: {(norm < 1e-3 * norm.max()).sum()} of {len(norm)}")
arng = np.random.default_rng(1)
def augmented(ep, rng):
    Q = np.concatenate([transform(Ptr[i:i + 1], float(arng.uniform(0, 360)), (float(arng.uniform(-1, 1)), float(arng.uniform(-1, 1))),
                                  bool(arng.integers(2))) for i in range(len(Ptr))])
    return Q.reshape(len(Q), -1), y[tr]
W1, b1, h1 = nn.fit(Ptr.reshape(len(Ptr), -1), y[tr], **{**EXPL, "wd": 0.01}, val=(Fp[te], y[te]), batches=augmented)   # a harder task: less decay
print(f"  the network of the explainers: accuracy {h0[-1, 2]:.3f}; trained with rotations, flips and shifts of +-1 pixel (weight decay 0.01): {h1[-1, 2]:.3f}  [{time.time() - t0:.0f} s]")
acc = lambda W, b, Q: float((nn.predict(W, b, Q.reshape(len(Q), -1)).argmax(1) == y[te]).mean())
angles = list(range(0, 95, 5)); shifts = [0, 0.5, 1, 1.5, 2, 2.5, 3]
robust = {"angles": angles, "shifts": shifts,
          "rot": [acc(W0, b0, transform(Pte, a)) for a in angles], "rot_aug": [acc(W1, b1, transform(Pte, a)) for a in angles],
          "shift": [acc(W0, b0, transform(Pte, 0, (0.0, float(q)))) for q in shifts], "shift_aug": [acc(W1, b1, transform(Pte, 0, (0.0, float(q)))) for q in shifts],
          "flip": acc(W0, b0, transform(Pte, flip=True)), "flip_aug": acc(W1, b1, transform(Pte, flip=True))}
print("  rotation (deg) 0, 5, 10, 20, 45, 90: plain", [round(robust["rot"][angles.index(a)], 3) for a in (0, 5, 10, 20, 45, 90)],
      "| augmented", [round(robust["rot_aug"][angles.index(a)], 3) for a in (0, 5, 10, 20, 45, 90)])
print("  shift (pixels of 0.06 nm) 0, 0.5, 1, 2, 3: plain", [round(robust["shift"][shifts.index(q)], 3) for q in (0, 0.5, 1, 2, 3)],
      "| augmented", [round(robust["shift_aug"][shifts.index(q)], 3) for q in (0, 0.5, 1, 2, 3)])
print(f"  mirror left-right: plain {robust['flip']:.3f} | augmented {robust['flip_aug']:.3f}")
pf = nn.predict(W0, b0, transform(Pte, flip=True).reshape(len(Pte), -1)).argmax(1)
print("  mirror left-right, accuracy per class (substrate, film, no column):", [round(float((pf[y[te] == k] == k).mean()), 3) for k in range(3)])
# random forest on the same pixels: is it more robust?
rf = RandomForestClassifier(300, random_state=0, n_jobs=8).fit(Fp[tr], y[tr])
print("  random forest on the pixels, image B: same", round(rf.score(Fp[te], y[te]), 3), "| rotated 10 deg",
      round(rf.score(transform(Pte, 10).reshape(len(Pte), -1), y[te]), 3), "| shifted 1 pixel", round(rf.score(transform(Pte, 0, (0.0, 1.0)).reshape(len(Pte), -1), y[te]), 3))
out["robust"] = robust
out["net"] = {"sizes": PATCH["sizes"], "W": [arr(w) for w in W0], "b": [arr(q) for q in b0], "W_aug": [arr(w) for w in W1], "b_aug": [arr(q) for q in b1],
              "W_nodecay": arr(Wn[0]), "wd": EXPL["wd"], "wd_aug": 0.01, "hist": h0.tolist(), "hist_aug": h1.tolist(), "hist_nodecay": hn.tolist(), "test_image": 1}

# ---------------------------------------------------------------------------------------------- gradient check
rng = np.random.default_rng(0); Xc, yc = Dtr[:32], y[tr][:32]; W, b = nn.init([6, 5, 4, 3], rng, "tanh")
A, p = nn.forward(W, b, Xc, "tanh"); gW, gb = nn.backward(W, A, p, yc, "tanh"); num = [np.zeros_like(w) for w in W]; eps = 1e-5
for l in range(3):
    for i in np.ndindex(W[l].shape):
        W[l][i] += eps; lp = nn.nll(nn.forward(W, b, Xc, "tanh")[1], yc); W[l][i] -= 2 * eps; lm = nn.nll(nn.forward(W, b, Xc, "tanh")[1], yc); W[l][i] += eps
        num[l][i] = (lp - lm) / (2 * eps)
ga, gn = np.concatenate([q.ravel() for q in gW]), np.concatenate([q.ravel() for q in num])
print(f"gradient check (6-5-4-3, tanh, {len(ga)} weights): relative error {np.linalg.norm(ga - gn) / (np.linalg.norm(ga) + np.linalg.norm(gn)):.1e}")

(XP / "data" / "nets.json").write_text(json.dumps(out))
print("nets.json", (XP / "data" / "nets.json").stat().st_size // 1024, "kB")
