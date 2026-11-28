"""Train every network of Week 7 and store the results for the explainers, the figures and the speaker notes.

Usage (needs torch, numpy, scipy; the complete run takes about 30 minutes on one GPU):
    python xp/prep/make_nets.py            (all parts)
    python xp/prep/make_nets.py A          (part A alone -> xp/data/partA.json), then: python xp/prep/make_nets.py merge
Input : xp/data/images.json (make_images.py), the patches and the column table of Weeks 5 and 6.
Output: xp/data/nets.json (weights, tables, curves) and xp/data/seg.json (maps for image B, the test image of the explainers).
The script prints every number that the speaker notes quote.

Part A, the patch task of Week 6 (one class for each candidate, input 16 x 16 samples, leave one image out):
  cnn gap  : conv 3x3 (1 -> 8), pool, conv 3x3 (8 -> 16), pool, conv 3x3 (16 -> 32), global average pooling, linear
  cnn flat : the same convolutions, then flatten + linear (no global pooling)
  robust   : accuracy on image B when the test patches are rotated, shifted or mirrored (same code as Week 6)
  depth    : a stack of n convolutions with and without residual connections
Part B, segmentation (one class for each pixel of an image, leave one image out):
  unet     : a small U-Net, cross-entropy; other losses; with and without skip connections; training with augmentation
  tiles    : a random split of 96-pixel tiles of all four images (the leak) against the split by image
  robust   : mean IoU on image B when the test image is rotated, mirrored, or gets an intensity ramp
Part C, explanations for image B: gradient saliency and occlusion maps for selected pixels.
"""
import json, sys, time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

import cnn7 as C
from cnn7 import arr, dec

XP = Path(__file__).resolve().parents[1]
t0 = time.time()


def san(o):
    """NaN and inf are not valid JSON: write them as null."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: san(v) for k, v in o.items()}
    if isinstance(o, list):
        return [san(v) for v in o]
    return o

tick = lambda: f"[{time.time() - t0:.0f} s]"
out, seg = {}, {}
SEEDS = 3

# =============================================================================================== A. patches
PART = sys.argv[1] if len(sys.argv) > 1 else "all"                              # "A": only part A -> partA.json; "merge": put partA.json into nets.json
if PART == "merge":
    old = json.loads((XP / "data" / "nets.json").read_text()); pa = json.loads((XP / "data" / "partA.json").read_text())
    pa["ladder"] = pa["ladder"] + [r for r in old["ladder"] if r["model"].startswith("U-Net")]
    pa["check"] = {**old["check"], **pa["check"]}; old.update(pa)
    (XP / "data" / "nets.json").write_text(json.dumps(san(old), allow_nan=False)); (XP / "data" / "partA.json").unlink()
    print("nets.json: part A replaced;", (XP / "data" / "nets.json").stat().st_size // 1024, "kB"); sys.exit()
J, ims = C.load_images()
Zs, y, g, idx = C.load_patches()                                                # Zs: the stored patches of Week 6
W6 = json.loads((XP.parents[1] / "06_neural_networks" / "xp" / "data" / "nets.json").read_text())
N = len(y); tr, te = g != 1, g == 1                                           # the explainers: train on A, C, D; test on B
rows_tr, rows_te, rows_all = np.nonzero(tr)[0], np.nonzero(te)[0], np.arange(N)
cutter = C.PatchCutter(J, ims, idx, g)
Z = cutter.cut(rows_all)                                                        # the same patches, cut from the images on the 20 pm grid
print(f"A. {N} labelled candidates, classes {np.bincount(y)}, per image {np.bincount(g)}; patches {Z.shape[1]} x {Z.shape[2]}; "
      f"correlation of the cut patches with the stored patches of Week 6: {np.mean([np.corrcoef(Z[k].ravel(), Zs[k].ravel())[0, 1] for k in range(N)]):.4f}")
for head in ("gap", "flat"):
    m = C.PatchCNN(head); print(f"  cnn {head}: {C.n_params(m)} parameters:", {k: v.numel() for k, v in m.state_dict().items()})
print("  dense network of Week 6 (256-64-32-3): 18627 parameters")
Wm = [dec(w).astype(np.float64) for w in W6["net"]["W"]]; bm = [dec(q).astype(np.float64) for q in W6["net"]["b"]]


def mlp_predict(Q):                                                             # the dense network of Week 6 (trained there on A, C, D with weight decay 0.1)
    a_ = Q.reshape(len(Q), -1).astype(np.float64)
    for l in range(3):
        a_ = a_ @ Wm[l] + bm[l]
        if l < 2:
            a_ = np.maximum(a_, 0)
    return a_.argmax(1)


ladder = [{k: r[k] for k in ("model", "input", "image", "sd", "per_image")} for r in W6["ladder"]]
for head, name in (("gap", "CNN, global pooling"), ("flat", "CNN, flatten")):
    accs = []; conf = None
    for sd in range(SEEDS):
        pred = np.zeros(N, int)
        for i in range(4):
            m = C.PatchCNN(head); C.fit_patches(m, Z[g != i], y[g != i], epochs=60, seed=sd)
            pred[g == i] = C.predict_patches(m, Z[g == i]).argmax(1)
        accs.append([float((pred[g == i] == y[g == i]).mean()) for i in range(4)] + [float((pred == y).mean())])
        if sd == 0:
            conf = [[int(((y == a) & (pred == b)).sum()) for b in range(3)] for a in range(3)]
    a = np.array(accs)
    ladder.append({"model": name, "input": "256 pixels", "image": float(a[:, -1].mean()), "sd": float(a[:, -1].std()), "per_image": a[:, :4].mean(0).tolist(),
                   "params": C.n_params(m), "confusion": conf})
    print(f"  {name}: leave one image out {a[:, -1].mean():.4f} +- {a[:, -1].std():.4f}; per image {a[:, :4].mean(0).round(3)}; confusion (seed 0) {conf} {tick()}")


def augment(_, rng):                                                            # any rotation, mirror, shift of +-1 sample: cut again from the image
    K = len(rows_tr)
    return cutter.cut(rows_tr, rng.uniform(0, 360, K), rng.uniform(-1, 1, K), rng.uniform(-1, 1, K), rng.integers(0, 2, K).astype(bool))


angles = list(range(0, 95, 5)); shifts = [0, 0.5, 1, 1.5, 2, 2.5, 3]


def curves(predict):
    acc = lambda Q: float((predict(Q) == y[te]).mean())
    return {"rot": [acc(cutter.cut(rows_te, a)) for a in angles], "shift": [acc(cutter.cut(rows_te, 0, 0, q)) for q in shifts],
            "shift_y": [acc(cutter.cut(rows_te, 0, q, 0)) for q in shifts], "flip": acc(cutter.cut(rows_te, flip=True))}


def show(name, r):
    print(f"  {name}: rotation 0, 5, 10, 20, 30, 45, 90 deg:", [round(r["rot"][angles.index(a)], 3) for a in (0, 5, 10, 20, 30, 45, 90)])
    print("      shift 0.5, 1, 2, 3 samples (of 60 pm) along x:", [round(r["shift"][shifts.index(q)], 3) for q in (0.5, 1, 2, 3)],
          "| along y:", [round(r["shift_y"][shifts.index(q)], 3) for q in (1, 2, 3)], "| mirror", round(r["flip"], 3), tick())


robust = {"angles": angles, "shifts": shifts, "mlp": curves(mlp_predict)}
print(f"  dense network of Week 6 on the cut patches of B: {robust['mlp']['rot'][0]:.4f} (on the stored patches: {float((mlp_predict(Zs[te]) == y[te]).mean()):.4f})")
show("dense network of Week 6", robust["mlp"])
nets_cnn = {}; cnn_models = {}
for key, head, aug, ep in (("gap", "gap", None, 60), ("flat", "flat", None, 60), ("aug", "gap", augment, 300)):
    m = C.PatchCNN(head); hist = C.fit_patches(m, Z[tr], y[tr], Z[te], y[te], epochs=ep, seed=0, augment=aug)
    robust[key] = curves(lambda Q: C.predict_patches(m, Q).argmax(1))
    sd_ = m.state_dict()
    nets_cnn[key] = {"head": head, **{n: {"W": arr(sd_[n + ".weight"].cpu().numpy()), "b": arr(sd_[n + ".bias"].cpu().numpy())} for n in ("c1", "c2", "c3", "fc")},
                     "hist": hist.tolist(), "params": C.n_params(m)}
    cnn_models[key] = m
    print(f"  cnn '{key}' on A, C, D -> B: accuracy {hist[-1, 2]:.3f}, training loss {hist[-1, 0]:.4f}")
    show(f"cnn '{key}'", robust[key])


def tta(m, a):                                                                  # test-time averaging over the eight symmetries of the square
    p = 0
    for k in range(4):
        for f in (False, True):
            p = p + C.predict_patches(m, cutter.cut(rows_te, a + 90 * k, flip=f))
    return (p / 8).argmax(1)


robust["gap_tta"] = {"rot": [float((tta(cnn_models["gap"], a) == y[te]).mean()) for a in angles]}
print("  cnn 'gap' with test-time averaging over 8 symmetries: rotation 0, 10, 20, 30, 45, 90:", [round(robust["gap_tta"]["rot"][angles.index(a)], 3) for a in (0, 10, 20, 30, 45, 90)])

# The trap of Week 6's augmentation for a CNN: rotate the stored 16 x 16 patch (an interpolation that makes it smoother).
def augment_interp(Q, rng):
    return np.concatenate([C.transform(Q[i:i + 1], float(rng.uniform(0, 360)), (float(rng.uniform(-1, 1)), float(rng.uniform(-1, 1))), bool(rng.integers(2)))
                           for i in range(len(Q))])


m = C.PatchCNN("gap"); C.fit_patches(m, Zs[tr], y[tr], epochs=150, seed=0, augment=augment_interp)
acc = lambda Q: float((C.predict_patches(m, Q).argmax(1) == y[te]).mean())
trap = {"plain": acc(Zs[te]), "rot5": acc(C.transform(Zs[te], 5)), "rot90": acc(np.ascontiguousarray(np.rot90(Zs[te], 1, (1, 2)))), "shift_half": acc(C.transform(Zs[te], 0, (0.0, 0.5)))}
print(f"  the interpolation trap: a CNN trained with rotated copies of the STORED patches: untouched test patches {trap['plain']:.3f}, rotated by 5 deg {trap['rot5']:.3f}, "
      f"rotated by exactly 90 deg (no interpolation) {trap['rot90']:.3f}, shifted by half a sample {trap['shift_half']:.3f} {tick()}")
robust["trap"] = trap

depth = []
for n in (4, 8, 16, 32):
    for res in (False, True):
        r = []
        for sd in range(5):
            m = C.DeepCNN(n, 16, res); h = C.fit_patches(m, Z[tr], y[tr], Z[te], y[te], epochs=40, lr=1e-3, seed=sd); r.append((h[-1, 0], h[-1, 2], h[4, 0]))
        r = np.array(r); depth.append({"n": n, "residual": res, "train_loss": r[:, 0].tolist(), "test_acc": r[:, 1].tolist(), "loss_ep5": r[:, 2].tolist(), "params": C.n_params(m)})
        print(f"  {n} convolutions, residual {res}: training loss {r[:, 0].round(3)}, after 5 epochs {r[:, 2].round(3)}, accuracy on B {r[:, 1].round(3)} {tick()}")
print(f"      a network that always says 'substrate': loss {-np.sum(np.bincount(y[tr]) / tr.sum() * np.log(np.bincount(y[tr]) / tr.sum())):.3f} (the entropy of the class shares), accuracy on B {np.mean(y[te] == 0):.3f}")

torch.backends.cudnn.allow_tf32 = False                                         # exact float32 for the check values of the JavaScript forward passes
qB = np.clip(np.round(Z[te] / 4 * 127.5 + 127.5), 0, 255); ZqB = ((qB - 127.5) / 127.5 * 4).astype(np.float32)
with torch.no_grad():
    zc = cnn_models["gap"].eval()(torch.tensor(ZqB[:1, None], device=C.DEV))[0].cpu().numpy()
    zf = cnn_models["flat"].eval()(torch.tensor(ZqB[:1, None], device=C.DEV))[0].cpu().numpy()
out.update(ladder=ladder, robust=robust, depth=depth, cnn=nets_cnn,
           mlp={"sizes": W6["net"]["sizes"], "W": W6["net"]["W"], "b": W6["net"]["b"]},
           patchesB={"n": 16, "z": arr(qB, "u1"), "y": arr(y[te], "u1"), "pos": arr(cutter.pos[te]), "smooth_px": C.PatchCutter.SMOOTH, "step_px": C.PatchCutter.STEP})
check = {"cnn_gap_patch0": zc.tolist(), "cnn_flat_patch0": zf.tolist()}
if PART == "A":                                                                 # store part A alone; "merge" puts it into nets.json
    (XP / "data" / "partA.json").write_text(json.dumps(san({**out, "check": check}), allow_nan=False)); print("partA.json written", tick())
    sys.exit()

# =============================================================================================== B. segmentation
D = C.DEV
T = [(torch.tensor(im["x"], device=D), torch.tensor(im["mask"], device=D)) for im in ims[:4]]
allm = np.concatenate([im["mask"].ravel() for im in ims[:4]]); allm = allm[allm != 255]
print(f"B. U-Net (16, 32, 64): {C.n_params(C.UNet())} parameters; labelled pixels {len(allm)}: background {np.mean(allm == 0):.4f}, substrate {np.mean(allm == 1):.4f}, film {np.mean(allm == 2):.4f}")
KEYS = ("acc", "acc_bg", "iou_sub", "iou_film", "dice_sub", "dice_film", "miou", "col_acc", "det_precision", "det_recall", "det_f1", "det_cls", "pos_pm")


def position_error(p, im):
    """RMS distance (pm) between the centre of mass of each predicted foreground blob and the fitted column position of Week 5."""
    from scipy.spatial import cKDTree
    fg = 1 - p[0]; lab, n = ndi.label(fg > 0.5)
    if n == 0:
        return float("nan")
    cm = np.array(ndi.center_of_mass(fg, lab, np.arange(1, n + 1))); P = im["pos"][(im["y"] == 0) | (im["y"] == 1)]
    d, _ = cKDTree(cm).query(P); d = d[d < 5]
    return float(np.sqrt(np.mean(d ** 2)) * J["grid_nm"] * 1000)


def scores(m, i, x=None, mask=None):
    """All scores of a model on image i (or on a changed copy x, mask of it). Returns the dict, the probabilities and the column classes."""
    x = T[i][0] if x is None else x; mk = ims[i]["mask"] if mask is None else mask
    p = C.predict_image(m, x).cpu().numpy(); s = C.seg_scores(p.argmax(0), mk); im = ims[i]; lab = im["y"] >= 0; cp = None
    if mask is None:
        cp = C.column_scores(p, im["pos"][lab], im["y"][lab]); s["col_acc"] = float((cp == im["y"][lab]).mean())
        f, c = C.find_columns(p); s.update({"det_" + k: v for k, v in C.match_columns(f, c, im["pos"][lab], im["y"][lab], im["mask"]).items()})
        s["pos_pm"] = position_error(p, im)
    return s, p, cp


def loio(make, seeds=1, **kw):
    """Leave one image out. Returns rows [seed][image][key], and the column classes of seed 0 for all labelled candidates."""
    R, colpred = [], {}
    for sd in range(seeds):
        row = []
        for i in range(4):
            m = make(); C.fit_unet(m, [T[j] for j in range(4) if j != i], seed=sd, **kw)
            s, p, cp = scores(m, i); row.append([s[k] for k in KEYS])
            if sd == 0:
                colpred[i] = cp
        R.append(row)
    return np.array(R), colpred


def report(name, R, colpred=None):
    mu = R.mean((0, 1)); d = dict(zip(KEYS, mu.round(4).tolist())); sd = R.mean(1).std(0)
    print(f"  {name}: pixel accuracy {d['acc']:.4f} (all background: {d['acc_bg']:.4f}); IoU substrate {d['iou_sub']:.3f}, film {d['iou_film']:.3f}; Dice {d['dice_sub']:.3f}, {d['dice_film']:.3f}; "
          f"mean IoU {d['miou']:.3f} +- {sd[KEYS.index('miou')]:.3f} (seeds); per image {R.mean(0)[:, KEYS.index('miou')].round(3)}")
    print(f"      candidates of Week 5: accuracy {d['col_acc']:.4f} per image {R.mean(0)[:, KEYS.index('col_acc')].round(3)}; columns found without a column finder: "
          f"precision {d['det_precision']:.3f}, recall {d['det_recall']:.3f}, same class {d['det_cls']:.3f}; position RMS {d['pos_pm']:.1f} pm {tick()}")
    return {"mean": d, "sd": dict(zip(KEYS, sd.round(4).tolist())), "per_image": R.mean(0).round(4).tolist()}


unet = {"keys": list(KEYS)}
R, colpred = loio(C.UNet, seeds=SEEDS); unet["ce"] = report("U-Net, cross-entropy", R)
lab_all = np.concatenate([ims[i]["y"][ims[i]["y"] >= 0] for i in range(4)]); cp_all = np.concatenate([colpred[i] for i in range(4)])
pooled = [float(np.mean(np.concatenate([(lambda cp: cp)(colpred[i]) for i in range(4)]) == lab_all))]
conf = [[int(((lab_all == a) & (cp_all == b)).sum()) for b in range(3)] for a in range(3)]
col_seed = []
for sd in range(SEEDS):                                                         # pooled over the 1 934 candidates, as in the ladder of Weeks 5 and 6
    nlab = np.array([(ims[i]["y"] >= 0).sum() for i in range(4)]); col_seed.append(float((R[sd, :, KEYS.index("col_acc")] * nlab).sum() / nlab.sum()))
print(f"      pooled over all candidates: {np.mean(col_seed):.4f} +- {np.std(col_seed):.4f}; confusion (seed 0; rows true substrate, film, no column) {conf}")
ladder.append({"model": "U-Net (no column finder for the input)", "input": "the image", "image": float(np.mean(col_seed)), "sd": float(np.std(col_seed)),
               "per_image": R.mean(0)[:, KEYS.index("col_acc")].tolist(), "params": C.n_params(C.UNet()), "confusion": conf})
for name, key, kw in (("cross-entropy + Dice", "ce+dice", dict(loss="ce+dice")), ("Dice only", "dice", dict(loss="dice")),
                      ("weighted cross-entropy (1, 5, 5)", "wce", dict(weights=[1, 5, 5]))):
    R2, _ = loio(C.UNet, **kw); unet[key] = report("U-Net, " + name, R2)
for skip in (True, False):
    for ch in ((16, 32, 64), (16, 32, 64, 128), (16, 32, 64, 128, 256)):
        R2, _ = loio(lambda: C.UNet(ch, skip=skip)); key = f"depth{len(ch) - 1}_{'skip' if skip else 'noskip'}"
        unet[key] = report(f"{len(ch) - 1} levels, skip connections {skip}, {C.n_params(C.UNet(ch, skip=skip))} parameters", R2)
        unet[key]["params"] = C.n_params(C.UNet(ch, skip=skip))

# the leak: a random split of tiles of all four images
rng = np.random.default_rng(0)
tiles = [(i, r, c) for i in range(4) for r in range(0, T[i][0].shape[0] - 95, 96) for c in range(0, T[i][0].shape[1] - 95, 96)]
perm = rng.permutation(len(tiles)); nte = len(tiles) // 4; tte = [tiles[k] for k in perm[:nte]]; ttr = [tiles[k] for k in perm[nte:]]
m = C.UNet(); C.fit_unet(m, T, seed=0, tiles=ttr)
P = [C.predict_image(m, T[i][0]).argmax(0).cpu().numpy() for i in range(4)]
pp = np.concatenate([P[i][r:r + 96, c:c + 96].ravel() for i, r, c in tte]); mm = np.concatenate([ims[i]["mask"][r:r + 96, c:c + 96].ravel() for i, r, c in tte])
s = C.seg_scores(pp, mm); unet["tiles"] = {**s, "n_train": len(ttr), "n_test": len(tte)}
print(f"  random split of {len(tiles)} tiles (96 px) of all four images, {len(ttr)} for training: IoU substrate {s['iou_sub']:.3f}, film {s['iou_film']:.3f}, mean {s['miou']:.3f} {tick()}")

# the networks of the explainers: train on A, C, D; test on B
x, mk = T[1]; maskB = ims[1]["mask"]
ramps = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]


def restd(v):
    return (v - v.mean()) / v.std()


def robust_seg(m):
    r = {"rot": [], "ramp_x": [], "ramp_y": []}
    for a in angles:
        xr, mr = C.rotate_pair(x, mk, a); s_, _, _ = scores(m, 1, xr, mr.cpu().numpy()); r["rot"].append([s_["miou"], s_["iou_sub"], s_["iou_film"]])
    for key, flip in (("flip_lr", (1,)), ("flip_ud", (0,))):
        s_, _, _ = scores(m, 1, x.flip(*flip), np.ascontiguousarray(np.flip(maskB, flip[0]))); r[key] = [s_["miou"], s_["iou_sub"], s_["iou_film"]]
    xx = torch.linspace(-1, 1, x.shape[1], device=D)[None, :]; yy = torch.linspace(-1, 1, x.shape[0], device=D)[:, None]
    for a in ramps:
        s_, _, _ = scores(m, 1, restd(x + a * xx), maskB); r["ramp_x"].append([s_["miou"], s_["iou_sub"], s_["iou_film"]])
        s_, _, _ = scores(m, 1, restd(x + a * yy), maskB); r["ramp_y"].append([s_["miou"], s_["iou_sub"], s_["iou_film"]])
    # control: a shift by half a pixel is an interpolation only (the image gets a little smoother, nothing else changes)
    Hh, Wh = x.shape; th = torch.tensor([[1.0, 0.0, 1.0 / Wh], [0.0, 1.0, 0.0]], device=D)[None]
    xh = F.grid_sample(x[None, None], F.affine_grid(th, (1, 1, Hh, Wh), align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)[0, 0]
    ph = C.predict_image(m, xh).argmax(0).cpu().numpy(); s_ = C.seg_scores(ph, maskB); r["half_pixel"] = [s_["miou"], s_["iou_sub"], s_["iou_film"]]
    eq = []
    p0 = C.predict_image(m, x).argmax(0)
    for k in range(9):                                                          # shift the image by k pixels: does the prediction shift with it?
        pk = C.predict_image(m, x[:, k:]).argmax(0); a_, b_ = p0[16:-16, k + 16:-16], pk[16:-16, 16:-16]
        fg = (a_ > 0) | (b_ > 0); eq.append([float((a_ == b_).float().mean()), float(((a_ == b_) & fg).sum() / fg.sum())])
    r["shift_same"] = eq
    return r


def export_unet(m):
    sd_ = m.state_dict(); L = lambda n: {"W": arr(sd_[n + ".weight"].cpu().numpy()), "b": arr(sd_[n + ".bias"].cpu().numpy())}
    B = lambda n: [L(n + ".0"), L(n + ".2")]
    return {"e1": B("enc.0"), "e2": B("enc.1"), "b": B("mid"), "u2": L("up.0"), "d2": B("dec.0"), "u1": L("up.1"), "d1": B("dec.1"), "out": L("out")}


models = {}; unet_w = {}; seg_rob = {"angles": angles, "ramps": ramps}
logB = lambda m: (lambda s_: (s_["miou"], s_["iou_sub"], s_["iou_film"], s_["acc"]))(C.seg_scores(C.predict_image(m, x).argmax(0).cpu().numpy(), maskB))
for key, kw in (("plain", dict(steps=1500)), ("geo", dict(steps=6000, aug="geo")), ("aug", dict(steps=6000, aug="geo+int"))):
    m = C.UNet(); hist = C.fit_unet(m, [T[j] for j in (0, 2, 3)], seed=0, log=logB, **kw); models[key] = m
    s, p, cp = scores(m, 1); r = robust_seg(m); seg_rob[key] = r
    unet_w[key] = {**export_unet(m), "hist": hist.round(4).tolist(), "scores": {k: s[k] for k in KEYS}}
    seg["prob_" + key] = arr(np.round(p * 255), "u1")
    print(f"  explainer U-Net '{key}' ({kw}) on A, C, D -> B: accuracy {s['acc']:.4f}, IoU substrate {s['iou_sub']:.3f}, film {s['iou_film']:.3f}, mean {s['miou']:.3f}; "
          f"candidates {s['col_acc']:.3f}; found columns precision {s['det_precision']:.3f}, recall {s['det_recall']:.3f} {tick()}")
    print("      mean IoU, rotation 0, 10, 20, 45, 90 deg:", [round(r["rot"][angles.index(a)][0], 3) for a in (0, 10, 20, 45, 90)], "| mirror left-right", round(r["flip_lr"][0], 3),
          "| mirror up-down", round(r["flip_ud"][0], 3))
    print("      intensity ramp along x, amplitude", ramps, ":", [round(v[0], 3) for v in r["ramp_x"]])
    print("      film IoU for the same ramps:", [round(v[2], 3) for v in r["ramp_x"]], "| ramp along y:", [round(v[0], 3) for v in r["ramp_y"]])
    print("      control, shift by half a pixel (interpolation only): mean IoU", round(r["half_pixel"][0], 3))
    print("      shift by 0..8 pixels, same label (all pixels | pixels with a column):", [f"{a_:.4f}|{b_:.3f}" for a_, b_ in r["shift_same"]])
torch.manual_seed(5); models["random"] = C.UNet().to(D)
unet["rob"] = seg_rob
out["unet"] = {**unet, "w": unet_w}
pE = C.predict_image(models["plain"], torch.tensor(ims[4]["x"], device=D)).cpu().numpy(); seg["prob_E"] = arr(np.round(pE * 255), "u1")
fE, cE = C.find_columns(pE); print(f"  image E (no labels): {len(fE)} columns found: substrate {int((cE == 0).sum())}, film {int((cE == 1).sum())}")

# =============================================================================================== C. explanations
# Targets: labelled candidates of image B, away from the border. For a substrate or film column the class score of its own class,
# for a noise maximum the score of the class "film column".
im = ims[1]; n = im["x"].shape[0]; HALF, OCC, OS, OST = 32, 24, 5, 2
rng = np.random.default_rng(3); targets = []
for cls, k in ((0, 12), (1, 12), (2, 8)):
    cand = [j for j in range(len(im["y"])) if im["y"][j] == cls and HALF + 4 < im["pos"][j][0] < n - HALF - 4 and HALF + 4 < im["pos"][j][1] < n - HALF - 4]
    targets += [int(j) for j in rng.choice(cand, k, replace=False)]
T_out = {"half": HALF, "occ_half": OCC, "occ_size": OS, "occ_stride": OST, "rc": [], "cls": [], "score_cls": [], "p": {}}
sal = {k: [] for k in ("plain", "aug", "random")}; occ = {k: [] for k in ("plain", "aug")}
for j in targets:
    r0, c0 = int(round(im["pos"][j][0])), int(round(im["pos"][j][1])); cls = int(im["y"][j]); sc = 2 if cls == 2 else cls + 1
    T_out["rc"].append([r0, c0]); T_out["cls"].append(cls); T_out["score_cls"].append(sc)
    win = x[r0 - HALF:r0 + HALF, c0 - HALF:c0 + HALF]                             # 64 x 64, target at (HALF, HALF)
    for key in sal:
        xi = win.clone()[None, None].requires_grad_(True); models[key].eval(); z = models[key](xi)[0, sc, HALF, HALF]; z.backward()
        sal[key].append(xi.grad[0, 0].abs().cpu().numpy())
    for key in occ:
        with torch.no_grad():
            p0 = F.softmax(models[key](win[None, None]), 1)[0, sc, HALF, HALF].item(); T_out["p"].setdefault(key, []).append(p0)
            offs = list(range(-OCC, OCC + 1, OST)); batch = []
            for dy in offs:
                for dx in offs:
                    w = win.clone(); yy0, xx0 = HALF + dy - OS // 2, HALF + dx - OS // 2
                    w[max(0, yy0):yy0 + OS, max(0, xx0):xx0 + OS] = win.mean(); batch.append(w)
            pb = F.softmax(models[key](torch.stack(batch)[:, None]), 1)[:, sc, HALF, HALF].cpu().numpy()
            occ[key].append((p0 - pb).reshape(len(offs), len(offs)))
for key in sal:
    S = np.stack(sal[key]); S = S / S.max((1, 2), keepdims=True); seg["sal_" + key] = arr(np.round(S * 255), "u1")
    yy, xx = np.mgrid[-HALF:HALF, -HALF:HALF]; rr = np.hypot(yy, xx)
    frac = [float(np.mean([(s_[rr <= rad] ** 2).sum() / (s_ ** 2).sum() for s_ in S])) for rad in (4, 10, 22)]
    print(f"C. saliency '{key}': share of the squared gradient within 4 / 10 / 22 pixels (80 / 200 / 440 pm) of the target: {np.round(frac, 3)}")
for key in occ:
    O = np.stack(occ[key]); seg["occ_" + key] = arr(O)
    c = O.shape[1] // 2; centre = O[:, c - 1:c + 2, c - 1:c + 2].max((1, 2)); ring = np.stack([O[k][(np.hypot(*np.mgrid[-c:c + 1, -c:c + 1]) * OST > 14)].max() for k in range(len(O))])
    cl = np.array(T_out["cls"])
    for q, nm in ((0, "substrate"), (1, "film"), (2, "no column")):
        print(f"   occlusion '{key}', {nm} targets: p of the scored class {np.mean(np.array(T_out['p'][key])[cl == q]):.3f}; largest drop when the target itself is covered {centre[cl == q].mean():.3f}, "
              f"when a place farther than 280 pm is covered {ring[cl == q].mean():.3f}")
seg["targets"] = T_out

# a check for the JavaScript forward passes: logits of the first patch of image B (above), and of a 32 x 32 window of image B
with torch.no_grad():
    zu = models["plain"].eval()(x[200:232, 200:232][None, None])[0].cpu().numpy()
out["check"] = {**check, "unet_window": [200, 200, 32], "unet_logits": arr(zu)}

(XP / "data" / "nets.json").write_text(json.dumps(san(out), allow_nan=False)); (XP / "data" / "seg.json").write_text(json.dumps(san(seg), allow_nan=False))
print("nets.json", (XP / "data" / "nets.json").stat().st_size // 1024, "kB; seg.json", (XP / "data" / "seg.json").stat().st_size // 1024, "kB", tick())
