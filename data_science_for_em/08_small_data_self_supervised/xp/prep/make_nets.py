"""Run every experiment of Week 8 and store the results for the explainers, the figures and the speaker notes.

Usage (needs torch, torchvision, transformers, scikit-learn, scipy; about 40 minutes on one GPU for all parts):
    python xp/prep/make_nets.py PART POOL.npz WORK_DIR        PART = A, B, C, D, E or F  -> WORK_DIR/partX.json (+ .npz, .pt)
Input : the images, labels and candidates of Weeks 5 to 7 (../07_cnns_for_microscopy/xp/data/images.json, ...), and the
        pool of unlabelled images POOL.npz (make_pool.py).
The script prints every number that the speaker notes quote. make_figs.py reads WORK_DIR and writes img/ and xp/data/.

The task is the one of Weeks 6 and 7: the class of a candidate of the column finder (substrate column, film column, no
column) from its patch of 16 x 16 samples (0.96 nm). Training candidates: images A, C, D (1 354). Test: image B (580).
"N labels" means: N of the 1 354 training candidates have a label, N / 3 of each class; 10 random draws for each N.

A  few labels : a CNN from scratch against N, without and with augmentation; every augmentation alone (also three that the
                physics does not allow); "augment, then split" against "split, then augment"
B  transfer   : a ResNet-18 trained on ImageNet: a linear probe on each of its stages; fine-tuning with one large learning
                rate, with two learning rates, and after a linear probe; the same network from random weights
C  simulation : a simulator (label -> image); a CNN trained on simulated images only, tested on the real image; what
                happens when the simulator omits a feature; simulation + a few real labels
D  SimCLR     : self-supervised training on the unlabelled pool; linear probes against N; a run without negatives
                (collapse); views without intensity changes; retrieval
E  foundation : DINOv2 (ViT-S/14) as a frozen feature extractor: a linear probe, and a map of image B without any label
F  U-Net      : the U-Net of Week 7 trained on one labelled crop, without and with augmentation
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import small8 as S
from small8 import DEV, NS, DRAWS, LEGAL, arr, san

PART, POOL, WORK = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
WORK.mkdir(parents=True, exist_ok=True)
t0 = time.time(); tick = lambda: f"[{time.time() - t0:.0f} s]"
out = {}

ims, masks, g, pos, y, J = S.load_labelled()
cut = S.Cutter(ims[:4])
tr, te = np.nonzero(g != 1)[0], np.nonzero(g == 1)[0]                            # train on A, C, D; test on B
gtr, ptr, ytr, gte, pte, yte = g[tr], pos[tr], y[tr], g[te], pos[te], y[te]
Ztr, Zte = cut.cut(gtr, ptr), cut.cut(gte, pte)                                  # plain patches (tensors on DEV)
ytr_t = torch.tensor(ytr, device=DEV)
acc = lambda pred, t=yte: float((np.asarray(pred) == t).mean())
ms = lambda v: f"{100 * np.mean(v):.1f} +- {100 * np.std(v):.1f} %"
print(f"{len(y)} labelled candidates; training (A, C, D) {len(tr)}: classes {np.bincount(ytr)}; test (B) {len(te)}: classes {np.bincount(yte)}; "
      f"majority class on B: {100 * np.bincount(yte).max() / len(te):.1f} %")


def test_sets():
    """Image B as recorded, and with changes that must not matter: rotated by 45 degrees, with an intensity ramp over the
    patch (amplitude 1 patch standard deviation, left to right), with added noise (0.3 patch standard deviations)."""
    rng = np.random.default_rng(7)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 16, device=DEV), torch.linspace(-1, 1, 16, device=DEV), indexing="ij")
    return {"plain": Zte, "rot45": cut.cut(gte, pte, angle=45.0), "ramp": S.restd(Zte + 1.0 * xx[None]),
            "noise": S.restd(Zte + 0.3 * torch.randn(Zte.shape, device=DEV, generator=S._gen(rng)))}


TEST = test_sets()


def train_scratch(rows, aug, seed, steps=600, enc=None, lr=3e-3, groups=None, model=None, log=None):
    """A Classifier trained on the labelled training rows `rows` (indices into the training set)."""
    gi, pi, yi, Zr = gtr[rows], ptr[rows], ytr_t[rows], Ztr[rows]

    def batch(rng):
        k = rng.integers(0, len(rows), 64)
        return (S.views(cut, gi[k], pi[k], rng, aug) if aug else Zr[k]), yi[k]
    m = model or S.Classifier(enc)
    hist = S.fit(m, batch, steps, lr=lr, seed=seed, groups=groups(m) if groups else None, log=log)
    return m, hist


ALL = np.arange(len(tr))
rows_of = lambda n, d: ALL if n == "all" else S.draw(ytr, n, d)
NSA = NS + ["all"]

# =============================================================================================== A. few labels
if PART == "A":
    print(f"A. encoder + head: {S.n_params(S.Classifier())} parameters")
    eff = {k: {"acc": [], "train": [], "rot45": [], "ramp": [], "noise": []} for k in ("scratch", "aug")}
    preds = {"scratch": [], "aug": []}
    for n in NSA:
        for key, aug in (("scratch", None), ("aug", LEGAL)):
            a = {k: [] for k in eff[key]}
            for d in range(DRAWS if n != "all" else 5):
                rows = rows_of(n, d); m, _ = train_scratch(rows, aug, d)
                a["acc"].append(acc(S.predict(m, Zte))); a["train"].append(acc(S.predict(m, Ztr[rows]), ytr[rows]))
                for k in ("rot45", "ramp", "noise"):
                    a[k].append(acc(S.predict(m, TEST[k])))
                if d == 0:
                    preds[key].append(S.predict(m, Zte))
            for k in a:
                eff[key][k].append(a[k])
            print(f"  N = {n!s:>4}  {key:7s}: test {ms(a['acc'])}  training {ms(a['train'])}  | rotated 45 deg {ms(a['rot45'])}  ramp {ms(a['ramp'])}  noise {ms(a['noise'])}  {tick()}")
    out["eff"] = eff; out["preds"] = {k: arr(np.array(v), "u1") for k, v in preds.items()}
    # pixels: logistic regression on the 256 pixel values (the rung "256 pixels, linear" of Week 6)
    px = []
    Xtr, Xte = Ztr.flatten(1).cpu().numpy(), Zte.flatten(1).cpu().numpy()
    for n in NSA:
        px.append([acc(S.probe(Xtr[rows_of(n, d)], ytr[rows_of(n, d)], Xte, C=0.1, mu=0, sd=1)[0]) for d in range(DRAWS if n != "all" else 1)])
        print(f"  N = {n!s:>4}  logistic regression on 256 pixels: {ms(px[-1])}")
    out["eff"]["pixels"] = {"acc": px}

    # every augmentation alone, at N = 48 and with all labels
    VAR = [("none", {}), ("rotation (any angle)", dict(rot=360.0)), ("mirror", dict(flip=True)), ("shift (+-60 pm)", dict(shift=1.0)),
           ("intensity ramp", dict(ramp=0.5)), ("noise", dict(noise=0.3)), ("all five", LEGAL),
           ("zoom (x 0.67 to 1.5)", dict(zoom=0.5)), ("contrast inversion", dict(invert=0.5)), ("strong blur (to 180 pm)", dict(blur_s=3.0))]
    abl = {"names": [v[0] for v in VAR], "legal": [True] * 7 + [False] * 3, "n": [48, "all"], "acc": [], "rot45": [], "ramp": []}
    for n in abl["n"]:
        A_, R_, P_ = [], [], []
        for name, aug in VAR:
            a, r, p = [], [], []
            for d in range(DRAWS if n != "all" else 5):
                m, _ = train_scratch(rows_of(n, d), aug or None, d)
                a.append(acc(S.predict(m, Zte))); r.append(acc(S.predict(m, TEST["rot45"]))); p.append(acc(S.predict(m, TEST["ramp"])))
            A_.append(a); R_.append(r); P_.append(p)
            print(f"  N = {n!s:>4}  augmentation '{name}': test {ms(a)}  | rotated 45 deg {ms(r)}  ramp {ms(p)}  {tick()}")
        abl["acc"].append(A_); abl["rot45"].append(R_); abl["ramp"].append(P_)
    out["ablation"] = abl

    # augment first, split second (the leak) against split first, augment second; N = 48 labelled columns, 20 copies of each
    leak = {"leaky_val": [], "honest_val": [], "leaky_test": [], "honest_test": []}
    for d in range(DRAWS):
        rng = np.random.default_rng(50 + d); rows = S.draw(ytr, 48, d); rep = np.repeat(rows, 20)
        X = S.views(cut, gtr[rep], ptr[rep], rng, LEGAL); Y = ytr_t[rep]

        def run(itr, iva):
            xt, yt = X[itr], Y[itr]
            m = S.Classifier(); S.fit(m, lambda r: (lambda k: (xt[k], yt[k]))(r.integers(0, len(itr), 64)), 600, seed=d)
            return acc(S.predict(m, X[iva]), Y[iva].cpu().numpy()), acc(S.predict(m, Zte))
        perm = rng.permutation(len(rep)); nv = len(rep) // 5
        lv, lt = run(perm[nv:], perm[:nv])                                         # copies of one column on both sides
        cols = rng.permutation(48); val_cols = np.isin(np.repeat(np.arange(48), 20), cols[:10])
        hv, ht = run(np.nonzero(~val_cols)[0], np.nonzero(val_cols)[0])            # 38 columns for training, 10 for validation
        for k, v in zip(leak, (lv, hv, lt, ht)):
            leak[k].append(v)
    print(f"  augment, then split : validation {ms(leak['leaky_val'])}; image B {ms(leak['leaky_test'])}")
    print(f"  split, then augment : validation {ms(leak['honest_val'])}; image B {ms(leak['honest_test'])} {tick()}")
    out["leak"] = leak

# =============================================================================================== B. transfer from ImageNet
if PART == "B":
    import torchvision
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV)[None, :, None, None]; STD = torch.tensor([0.229, 0.224, 0.225], device=DEV)[None, :, None, None]
    GEO = dict(rot=360.0, flip=True, shift=2.0)                                    # shift in samples of 30 pm here

    def to_rgb(x):
        """Patches of 32 x 32 samples (30 pm; the same 0.96 nm) -> 96 x 96, values +-3 std -> [0, 1], three equal channels, ImageNet normalisation."""
        x = F.interpolate(x[:, None], size=96, mode="bilinear", align_corners=False)
        return (((x.clamp(-3, 3) + 3) / 6).repeat(1, 3, 1, 1) - MEAN) / STD

    cutB = lambda gi, pi, **geo: to_rgb(cut.cut(gi, pi, n=32, step=1.5, **geo))
    Xtr, Xte = cutB(gtr, ptr), cutB(gte, pte)
    STAGES = ["stem", "layer1", "layer2", "layer3", "layer4"]

    class Trunk(nn.Module):
        """ResNet-18 up to a stage, then global average pooling."""

        def __init__(self, upto="layer4", pretrained=True):
            super().__init__()
            r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool); self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4][:STAGES.index(upto)])
            self.dim = [64, 64, 128, 256, 512][STAGES.index(upto)]

        def forward(self, x, every=False):
            x = self.stem(x); feats = [x.mean((2, 3))]
            for l in self.layers:
                x = l(x); feats.append(x.mean((2, 3)))
            return feats if every else feats[-1]

    @torch.no_grad()
    def feats(trunk, X):
        trunk.eval().to(DEV); o = [trunk(X[i:i + 512], every=True) for i in range(0, len(X), 512)]
        return [torch.cat([b[k] for b in o]).cpu().numpy() for k in range(len(o[0]))]

    res = {"stages": STAGES, "dims": [64, 64, 128, 256, 512]}
    for name, pre in (("imagenet", True), ("random", False)):
        torch.manual_seed(0); t = Trunk("layer4", pre); Ftr, Fte = feats(t, Xtr), feats(t, Xte)
        res[name + "_all"] = [acc(S.probe(Ftr[k], ytr, Fte[k])[0]) for k in range(5)]
        # choose the stage without the test image: leave one training image out (A, C, D)
        val = []
        for k in range(5):
            v = [acc(S.probe(Ftr[k][gtr != i], ytr[gtr != i], Ftr[k][gtr == i])[0], ytr[gtr == i]) for i in (0, 2, 3)]
            val.append(float(np.mean(v)))
        res[name + "_val"] = val; best = int(np.argmax(val)); res[name + "_best"] = best
        print(f"B. ResNet-18 ({name}): linear probe with all labels, per stage {STAGES}: test {np.round(res[name + '_all'], 3)}; "
              f"validation (leave one training image out) {np.round(val, 3)} -> stage '{STAGES[best]}' {tick()}")
        tab = [[[acc(S.probe(Ftr[k][rows_of(n, d)], ytr[rows_of(n, d)], Fte[k])[0]) for d in range(DRAWS if n != "all" else 1)] for n in NSA] for k in range(5)]
        for k in range(5):
            print(f"   probe on '{STAGES[k]}' against N {NSA}: {[round(100 * float(np.mean(v)), 1) for v in tab[k]]}")
        res[name + "_eff"] = tab
        if pre:
            np.savez(WORK / "emb_imagenet.npz", tr=Ftr[best], te=Fte[best])
    best = "layer4"                                                             # fine-tuning: the whole ResNet-18, as the usual recipe does

    def finetune(rows, mode, seed, steps=400):
        """The whole ResNet-18 with a new linear head (512 -> 3), Adam. mode:
          'scratch': random weights, learning rate 1e-3 for all        'one-lr': pretrained, 1e-2 for all (one large learning rate)
          'two-lr' : pretrained, backbone 1e-4, head 1e-2              'lp-ft' : the head of a linear probe first, then backbone 1e-4, head 1e-3
        The batch-norm layers of a pretrained backbone keep their stored statistics. Returns the curve of the test accuracy."""
        torch.manual_seed(seed); t = Trunk(best, mode != "scratch").to(DEV); head = nn.Linear(t.dim, 3).to(DEV)
        model = nn.Sequential(t, head); gi, pi, yi = gtr[rows], ptr[rows], ytr_t[rows]
        if mode == "lp-ft":
            with torch.no_grad():
                t.eval(); H = torch.cat([t(cutB(gi[i:i + 512], pi[i:i + 512])) for i in range(0, len(rows), 512)])
            mu, sd = H.mean(0), H.std(0) + 1e-6
            from sklearn.linear_model import LogisticRegression
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(((H - mu) / sd).cpu().numpy(), ytr[rows])
            W = torch.tensor(clf.coef_, dtype=torch.float32, device=DEV) / sd[None]
            with torch.no_grad():
                head.weight.copy_(W); head.bias.copy_(torch.tensor(clf.intercept_, dtype=torch.float32, device=DEV) - (W * mu[None]).sum(1))
        lrs = {"scratch": (1e-3, 1e-3), "one-lr": (1e-2, 1e-2), "two-lr": (1e-4, 1e-2), "lp-ft": (1e-4, 1e-3)}[mode]
        opt = torch.optim.Adam([{"params": t.parameters(), "lr": lrs[0]}, {"params": head.parameters(), "lr": lrs[1]}], weight_decay=1e-4)
        rng = np.random.default_rng(seed); hist = []

        @torch.no_grad()
        def test():
            model.eval(); return acc(torch.cat([model(Xte[i:i + 512]).argmax(1) for i in range(0, len(Xte), 512)]).cpu().numpy())
        hist.append((0, test()))
        for s in range(steps):
            model.train()
            if mode != "scratch":
                t.eval()                                                        # keep the batch-norm statistics of the pretrained network
            k = rng.integers(0, len(rows), 32); loss = F.cross_entropy(model(cutB(gi[k], pi[k], **S.geo_params(32, rng, **GEO))), yi[k])
            opt.zero_grad(); loss.backward(); opt.step()
            if s % 10 == 9:
                hist.append((s + 1, test()))
        return hist

    ft = {}
    for n in (48, "all"):
        for mode in ("scratch", "one-lr", "two-lr", "lp-ft"):
            H = [finetune(rows_of(n, d), mode, d) for d in range(5 if n == 48 else 3)]
            ft[f"{mode}_{n}"] = {"steps": [h[0] for h in H[0]], "curves": [[h[1] for h in hh] for hh in H]}
            fin = [hh[-1][1] for hh in H]; low = [min(h[1] for h in hh[1:]) for hh in H]
            print(f"   fine-tune '{mode}', N = {n}: start {ms([hh[0][1] for hh in H])} -> end {ms(fin)}; lowest on the way {ms(low)} {tick()}")
    res["finetune"] = ft; res["ft_stage"] = best
    res["params"] = {s: int(S.n_params(Trunk(s, False))) for s in STAGES}
    print("   parameters up to each stage:", res["params"])
    out["transfer"] = res

# =============================================================================================== C. simulation
if PART == "C":
    def make_set(n_img, seed, **kw):
        rng = np.random.default_rng(seed); I, P, Y, G = [], [], [], []
        for i in range(n_img):
            im, p, c, info = S.simulate(rng, **kw); cc, yy = S.sim_candidates(im, p, c, info); k = yy >= 0
            I.append(im); P.append(cc[k]); Y.append(yy[k]); G.append(np.full(int(k.sum()), i))
        return I, np.concatenate(P), np.concatenate(Y), np.concatenate(G)

    SETS = [("clean", dict(vary=False, noise=False)), ("+ noise", dict(vary=False, noise=True)), ("+ variation", dict(vary=True, noise=True)),
            ("variation, no film sublattice", dict(vary=True, noise=True, sublattice=False)), ("variation, no amorphous layer", dict(vary=True, noise=True, amorphous=False))]
    sim = {"names": [s[0] for s in SETS], "acc": [], "per_class": [], "conf": [], "n": []}
    keep = {}
    for name, kw in SETS:
        I, P, Y, G = make_set(40, 1, **kw); cs = S.Cutter(I); Yt = torch.tensor(Y, device=DEV)
        w = 1.0 / np.maximum(np.bincount(Y, minlength=3), 1)[Y]; w = w / w.sum()        # the classes with equal weight
        accs, pcs, confs = [], [], []
        for sd in range(5):
            def batch(rng):
                k = rng.choice(len(Y), 64, p=w)
                return S.views(cs, G[k], P[k], rng, LEGAL), Yt[k]
            m = S.Classifier(); S.fit(m, batch, 1500, seed=sd); pr = S.predict(m, Zte)
            accs.append(acc(pr)); pcs.append([float((pr[yte == c] == c).mean()) for c in range(3)])
            confs.append([[int(((yte == a) & (pr == b)).sum()) for b in range(3)] for a in range(3)])
            if name == "+ variation" and sd == 0:
                keep["model"] = m; torch.save(m.state_dict(), WORK / "sim_model.pt")
        sim["acc"].append(accs); sim["per_class"].append(np.mean(pcs, 0).tolist()); sim["conf"].append(confs[0]); sim["n"].append(np.bincount(Y, minlength=3).tolist())
        print(f"C. simulation '{name}': {len(Y)} labelled candidates {np.bincount(Y, minlength=3)}; real image B: {ms(accs)}; "
              f"per class (substrate, film, no column) {np.round(np.mean(pcs, 0), 3)}; confusion (start 0) {confs[0]} {tick()}")
    # simulation + a few real labels: fine-tune the '+ variation' network; and a linear probe on its frozen encoder
    base = keep["model"]; Htr, Hte = S.embed(base.enc, Ztr), S.embed(base.enc, Zte)
    np.savez(WORK / "emb_sim.npz", tr=Htr, te=Hte)
    mix = {"ft": [], "probe": []}
    for n in NSA:
        a, b = [], []
        for d in range(DRAWS if n != "all" else 3):
            rows = rows_of(n, d); m = S.Classifier(); m.load_state_dict(base.state_dict())
            train_scratch(rows, LEGAL, d, steps=300, lr=3e-4, model=m); a.append(acc(S.predict(m, Zte)))
            b.append(acc(S.probe(Htr[rows], ytr[rows], Hte)[0]))
        mix["ft"].append(a); mix["probe"].append(b)
        print(f"   simulation + N = {n!s:>4} real labels: fine-tuned {ms(a)}; linear probe on the frozen encoder {ms(b)} {tick()}")
    sim["mix"] = mix
    # three example images for the figure
    rng = np.random.default_rng(3); ex = []
    for name, kw in (SETS[0], SETS[2], SETS[2]):
        im, p, c, info = S.simulate(rng, n=384, **kw); ex.append(np.clip(np.round(im / 4 * 127.5 + 127.5), 0, 255).astype(np.uint8))
    np.savez(WORK / "sim_examples.npz", *ex)
    out["sim"] = sim

# =============================================================================================== D. SimCLR
if PART == "D":
    pims, ppos, meta = S.load_pool(POOL)
    pcut = S.Cutter(pims); sample = S.pool_sampler(ppos)
    print(f"D. pool: {len(pims)} images, {sum(len(p) for p in ppos)} candidates; {S.n_params(S.Encoder())} encoder parameters; chance level of the loss ln(2 * 512 - 1) = {np.log(1023):.3f}")
    GEO = dict(rot=360.0, flip=True, shift=1.0)                                    # the views of the main run: the symmetries of the task
    INT = dict(LEGAL, blur_s=1.0)                                                  # geometry + intensity ramp, noise and blur
    full_probe = lambda enc: acc(S.probe(S.embed(enc, Ztr), ytr, S.embed(enc, Zte))[0])
    runs = {}
    for key, aug, neg, steps in (("simclr", GEO, True, 4000), ("int", INT, True, 4000), ("int_long", INT, True, 12000),
                                 ("zoom", dict(GEO, zoom=0.5), True, 4000), ("collapse", GEO, False, 1000)):
        enc, proj, hist = S.simclr(pcut, sample, aug, steps=steps, negatives=neg, log=full_probe)
        runs[key] = {"hist": hist, "enc": enc}; torch.save({"enc": enc.state_dict(), "proj": proj.state_dict()}, WORK / f"enc_{key}.pt")
        print(f"   SimCLR '{key}': loss {hist[0][1]:.3f} -> {hist[-1][1]:.3f}; spread of the embedding (1 = isotropic) {hist[0][2]:.3f} -> {hist[-1][2]:.4f}; "
              f"linear probe with all labels {100 * hist[0][3]:.1f} -> {100 * hist[-1][3]:.1f} % {tick()}")
    torch.manual_seed(0); rnd = S.Encoder().to(DEV)
    sup, _ = train_scratch(ALL, LEGAL, 0, steps=1500)                              # supervised on all labels: its encoder is the 'supervised' embedding
    encs = {"simclr": runs["simclr"]["enc"], "random": rnd, "int": runs["int"]["enc"], "int_long": runs["int_long"]["enc"], "zoom": runs["zoom"]["enc"],
            "collapse": runs["collapse"]["enc"], "supervised": sup.enc}
    H = {k: (S.embed(e, Ztr), S.embed(e, Zte)) for k, e in encs.items()}
    np.savez(WORK / "emb_d.npz", **{k + "_tr": v[0] for k, v in H.items()}, **{k + "_te": v[1] for k, v in H.items()})
    res = {"hist": {k: [list(h) for h in r["hist"]] for k, r in runs.items()}, "eff": {}, "robust": {}, "invar": {}}
    cosm = lambda A, B: float(np.mean(np.sum(A * B, 1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)))
    for key in ("simclr", "random", "int", "int_long", "zoom", "collapse", "supervised"):
        Htr, Hte = H[key]
        res["eff"][key] = [[acc(S.probe(Htr[rows_of(n, d)], ytr[rows_of(n, d)], Hte)[0]) for d in range(DRAWS if n != "all" else 1)] for n in NSA]
        print(f"   linear probe on '{key}' against N {NSA}: {[round(100 * float(np.mean(v)), 1) for v in res['eff'][key]]}")
        rb = {}
        for n in (48, "all"):
            for tname, X in TEST.items():
                Hx = S.embed(encs[key], X)
                rb[f"{tname}_{n}"] = [acc(S.probe(Htr[rows_of(n, d)], ytr[rows_of(n, d)], Hx)[0]) for d in range(DRAWS if n != "all" else 1)]
        res["robust"][key] = rb
        print(f"      N = 48: plain {ms(rb['plain_48'])}, rotated 45 deg {ms(rb['rot45_48'])}, ramp {ms(rb['ramp_48'])}, noise {ms(rb['noise_48'])}")
        # how much does the embedding of a test candidate move under each change? cosine between h(x) and h(T x), after standardising h
        mu, sd = Htr.mean(0), Htr.std(0) + 1e-6
        res["invar"][key] = {t: cosm((Hte - mu) / sd, (S.embed(encs[key], X) - mu) / sd) for t, X in TEST.items() if t != "plain"}
        print(f"      cosine between the embedding of a patch and of the changed patch: {({t: round(v, 3) for t, v in res['invar'][key].items()})}")
    # fine-tune the SimCLR encoder after a linear probe (LP -> FT)
    ftc, preds = [], []
    for n in NSA:
        a = []
        for d in range(DRAWS if n != "all" else 3):
            rows = rows_of(n, d); Htr, Hte = H["simclr"]; mu, sd = Htr[rows].mean(0), Htr[rows].std(0) + 1e-6
            _, clf = S.probe(Htr[rows], ytr[rows], Hte)
            m = S.Classifier(S.Encoder()); m.enc.load_state_dict(encs["simclr"].state_dict()); m.to(DEV)
            W = torch.tensor(clf.coef_ / sd[None], dtype=torch.float32, device=DEV)
            with torch.no_grad():
                m.fc.weight.copy_(W); m.fc.bias.copy_(torch.tensor(clf.intercept_ - (clf.coef_ / sd[None] * mu[None]).sum(1), dtype=torch.float32, device=DEV))
            train_scratch(rows, LEGAL, d, steps=300, model=m, groups=lambda mm: [{"params": mm.enc.parameters(), "lr": 3e-4}, {"params": mm.fc.parameters(), "lr": 1e-3}])
            a.append(acc(S.predict(m, Zte)))
        ftc.append(a); print(f"   SimCLR, linear probe then fine-tune, N = {n!s:>4}: {ms(a)} {tick()}")
    res["eff"]["simclr_ft"] = ftc
    # per-candidate predictions of the probe for draw 0 (for the explainer)
    res["preds"] = {k: arr(np.array([S.probe(H[k][0][rows_of(n, 0)], ytr[rows_of(n, 0)], H[k][1])[0] for n in NSA]), "u1") for k in ("simclr", "random")}
    # the embedding of pool candidates (a sample), for the map: which specimen, which image
    rng = np.random.default_rng(0); ii, pp = [], []
    for i, p in enumerate(ppos):
        k = rng.choice(len(p), min(60, len(p)), replace=False); ii.append(np.full(len(k), i)); pp.append(p[k])
    ii, pp = np.concatenate(ii), np.concatenate(pp)
    Hp = np.concatenate([S.embed(encs["simclr"], pcut.cut(ii[i:i + 2048], pp[i:i + 2048])) for i in range(0, len(ii), 2048)])
    np.savez(WORK / "emb_pool.npz", h=Hp, img=ii, pos=pp, spec=np.array([str(meta[i][2]) for i in ii]))
    out["simclr"] = res

# =============================================================================================== E. a foundation model
if PART == "E":
    from transformers import AutoModel
    dino = AutoModel.from_pretrained("facebook/dinov2-small").to(DEV).eval()
    MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV)[None, :, None, None]; STD = torch.tensor([0.229, 0.224, 0.225], device=DEV)[None, :, None, None]
    rgb = lambda x: (((x.clamp(-3, 3) + 3) / 6).repeat(1, 3, 1, 1) - MEAN) / STD

    @torch.no_grad()
    def dfeat(gi, pi):
        """Patches of 32 x 32 samples (0.96 nm) -> 224 x 224 -> DINOv2: the class token and the mean of the 256 patch tokens."""
        o = []
        for i in range(0, len(gi), 128):
            x = F.interpolate(cut.cut(gi[i:i + 128], pi[i:i + 128], n=32, step=1.5)[:, None], size=224, mode="bilinear", align_corners=False)
            t = dino(pixel_values=rgb(x)).last_hidden_state; o.append(torch.cat([t[:, 0], t[:, 1:].mean(1)], 1))
        return torch.cat(o).cpu().numpy()
    Ftr, Fte = dfeat(gtr, ptr), dfeat(gte, pte)
    res = {"params": int(S.n_params(dino))}
    for tag, sl in (("cls", slice(0, 384)), ("mean", slice(384, 768))):
        res[tag] = [[acc(S.probe(Ftr[rows_of(n, d)][:, sl], ytr[rows_of(n, d)], Fte[:, sl])[0]) for d in range(DRAWS if n != "all" else 1)] for n in NSA]
        print(f"E. DINOv2 ViT-S/14 ({res['params']} parameters), linear probe on the {tag} token against N {NSA}: {[round(100 * float(np.mean(v)), 1) for v in res[tag]]} {tick()}")
    np.savez(WORK / "emb_dino.npz", tr=Ftr[:, 384:], te=Fte[:, 384:])
    # image B as a whole, 3 x larger: one token every 14 / 3 pixels = 93 pm. PCA of the patch tokens; k-means with 3 clusters.
    with torch.no_grad():
        x = torch.tensor(ims[1], device=DEV)[None, None]; n = (x.shape[-1] * 3) // 14 * 14
        x = F.interpolate(x, size=n, mode="bilinear", align_corners=False)
        T = dino(pixel_values=rgb(x)).last_hidden_state[0, 1:].cpu().numpy(); k = n // 14
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    pc = PCA(3).fit_transform(T - T.mean(0)).reshape(k, k, 3)
    km = KMeans(3, n_init=10, random_state=0).fit_predict(T).reshape(k, k)
    # compare the clusters with the three zones of image B (boundaries of Week 5, in nm): substrate | film | amorphous
    z = J["images"][1]["zones"]; xc = (np.arange(k) + 0.5) * 14 / 3 * S.GRID
    zone = np.where(xc < z[0], 0, np.where((xc > z[1]) & (xc < z[2]), 1, np.where(xc > z[3], 2, -1)))
    Zm = np.broadcast_to(zone[None], (k, k)); v = Zm >= 0
    from itertools import permutations
    best = max(float((np.array(p)[km][v] == Zm[v]).mean()) for p in permutations(range(3)))
    print(f"   image B, {k} x {k} tokens of {14 / 3 * S.GRID * 1000:.0f} pm: k-means (3 clusters) on the frozen tokens agrees with the three zones for {100 * best:.1f} % of the tokens (no label used); zone shares {np.bincount(Zm[v])}")
    np.savez(WORK / "dino_map.npz", pc=pc, km=km, zone=zone)
    res["map_acc"] = best; res["tokens"] = k
    out["dino"] = res

# =============================================================================================== F. U-Net with one labelled crop
if PART == "F":
    C7 = S.C7
    X = [torch.tensor(x, device=DEV) for x in ims[:4]]; M = [torch.tensor(m, device=DEV) for m in masks]

    def score(model):
        p = C7.predict_image(model, X[1]).argmax(0).cpu().numpy(); return C7.seg_scores(p, masks[1])
    # one crop of 160 x 160 pixels (3.2 nm) of image A that contains substrate, film and amorphous layer
    z = J["images"][0]["zones"]; CS = 192; c0 = int((z[1] + z[2]) / 2 / S.GRID) - CS // 2; r0 = 145
    crop = (X[0][r0:r0 + CS, c0:c0 + CS], M[0][r0:r0 + CS, c0:c0 + CS])
    mc = crop[1].cpu().numpy(); nlab = int((mc != 255).sum()); pa, ya = pos[g == 0], y[g == 0]
    inb = (pa[:, 0] > r0) & (pa[:, 0] < r0 + CS) & (pa[:, 1] > c0) & (pa[:, 1] < c0 + CS)
    print(f"F. one crop of image A ({CS} x {CS} pixels = {CS * S.GRID:.2f} nm): rows {r0}..{r0 + CS}, columns {c0}..{c0 + CS}; labelled pixels {nlab}; "
          f"classes {np.bincount(mc[mc != 255], minlength=3)}; labelled columns in the crop: substrate {int((inb & (ya == 0)).sum())}, film {int((inb & (ya == 1)).sum())}; "
          f"all labelled pixels of A, C, D: {sum(int((masks[i] != 255).sum()) for i in (0, 2, 3))}")
    res = {}
    for key, train, aug in (("crop", [crop], "none"), ("crop_aug", [crop], "geo+int"), ("three", [(X[i], M[i]) for i in (0, 2, 3)], "none"),
                            ("three_aug", [(X[i], M[i]) for i in (0, 2, 3)], "geo+int")):
        sc = []
        for sd in range(3):
            m = C7.UNet(); C7.fit_unet(m, train, steps=1500 if aug == "none" else 6000, seed=sd, aug=aug, crop=128); sc.append(score(m))   # steps as in Week 7
            if sd == 0 and key.startswith("crop"):
                np.save(WORK / f"unet_{key}_pred.npy", C7.predict_image(m, X[1]).argmax(0).cpu().numpy().astype(np.uint8))
        res[key] = {k: [s[k] for s in sc] for k in ("miou", "iou_sub", "iou_film", "acc")}
        print(f"   U-Net '{key}': mean IoU on image B {np.mean(res[key]['miou']):.3f} +- {np.std(res[key]['miou']):.3f}; substrate {np.mean(res[key]['iou_sub']):.3f}, film {np.mean(res[key]['iou_film']):.3f} {tick()}")
    res["crop_box"] = [r0, c0, CS]; out["unet"] = res

(WORK / f"part{PART}.json").write_text(json.dumps(san(out), allow_nan=False))
print(f"part{PART}.json written {tick()}")
