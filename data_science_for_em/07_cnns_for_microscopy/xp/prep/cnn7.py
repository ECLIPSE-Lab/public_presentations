"""Models and helpers of Week 7 (PyTorch): the patch CNN, the small U-Net, training, metrics, test transformations.
Used by make_nets.py and make_figs.py. The notebook (notebooks/unit07_cnns_unets.py) has the same code as exercises."""
import base64, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

XP = Path(__file__).resolve().parents[1]
DT = {"f4": "<f4", "u1": "u1", "u2": "<u2", "i2": "<i2"}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def dec(v):
    return np.frombuffer(base64.b64decode(v["b64"]), DT[v["dtype"]]).reshape(v["shape"])


def arr(a, dtype="f4"):
    a = np.ascontiguousarray(np.asarray(a).astype(DT[dtype]))
    return {"shape": list(a.shape), "dtype": dtype, "b64": base64.b64encode(a.tobytes()).decode()}


def load_images():
    """The four labelled images (A-D) and image E: lists of float images (standardised), masks, column tables."""
    J = json.loads((XP / "data" / "images.json").read_text())
    ims = []
    for im in J["images"]:
        d = {"name": im["name"], "x": (dec(im["img"]).astype(np.float32) - 127.5) / 127.5 * 4}
        if "mask" in im:
            d.update(mask=dec(im["mask"]).astype(np.int64), pos=dec(im["pos"]).astype(float), y=dec(im["y"]).astype(int), zones=im["zones"])
        ims.append(d)
    return J, ims


def load_patches():
    """The 16 x 16 patches of Week 6 for the 1 934 labelled candidates: Z (N, 16, 16), class y, image g."""
    W6 = XP.parents[1] / "06_neural_networks" / "xp" / "data"; W5 = XP.parents[1] / "05_features_trees" / "xp" / "data"
    D = json.loads((W5 / "columns.json").read_text()); P = json.loads((W6 / "patches.json").read_text())
    y, g = dec(D["y"]).astype(int), dec(D["g"]).astype(int); idx = np.nonzero(y >= 0)[0]
    Z = (dec(P["z"]).astype(np.float32) - 127.5) / 127.5 * 4
    return Z[idx], y[idx], g[idx], idx


# ------------------------------------------------------------------------------------------------ models
class PatchCNN(nn.Module):
    """conv 3x3 (1 -> 8), pool, conv 3x3 (8 -> 16), pool, conv 3x3 (16 -> 32), then a head.
    head 'gap': global average pooling + linear (32 -> 3). head 'flat': flatten (32 x 4 x 4) + linear."""

    def __init__(self, head="gap", ch=(8, 16, 32)):
        super().__init__()
        self.c1 = nn.Conv2d(1, ch[0], 3, padding=1); self.c2 = nn.Conv2d(ch[0], ch[1], 3, padding=1); self.c3 = nn.Conv2d(ch[1], ch[2], 3, padding=1)
        self.head = head
        self.fc = nn.Linear(ch[2] if head == "gap" else ch[2] * 16, 3)

    def features(self, x):
        a1 = F.relu(self.c1(x)); a2 = F.relu(self.c2(F.max_pool2d(a1, 2))); a3 = F.relu(self.c3(F.max_pool2d(a2, 2)))
        return a1, a2, a3

    def forward(self, x):
        a3 = self.features(x)[-1]
        return self.fc(a3.mean((2, 3)) if self.head == "gap" else a3.flatten(1))


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    """A small U-Net: len(ch) - 1 levels down and up, 3 x 3 convolutions, ReLU, no normalisation layers.
    skip=False removes the skip connections (an encoder-decoder without them)."""

    def __init__(self, ch=(16, 32, 64), n_out=3, skip=True):
        super().__init__()
        self.skip, self.depth = skip, len(ch) - 1
        self.enc = nn.ModuleList([block(1 if i == 0 else ch[i - 1], ch[i]) for i in range(self.depth)])
        self.mid = block(ch[-2], ch[-1])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(self.depth))])
        self.dec = nn.ModuleList([block(2 * ch[i] if skip else ch[i], ch[i]) for i in reversed(range(self.depth))])
        self.out = nn.Conv2d(ch[0], n_out, 1)

    def forward(self, x, all_maps=False):
        maps, skips = {}, []
        for i, e in enumerate(self.enc):
            x = e(x); skips.append(x); maps[f"e{i + 1}"] = x; x = F.max_pool2d(x, 2)
        x = self.mid(x); maps["b"] = x
        for k, (u, d) in enumerate(zip(self.up, self.dec)):
            i = self.depth - 1 - k; x = u(x)
            x = d(torch.cat([skips[i], x], 1) if self.skip else x); maps[f"d{i + 1}"] = x
        z = self.out(x)
        return (z, maps) if all_maps else z


class DeepCNN(nn.Module):
    """A stack of n 3 x 3 convolutions with c channels at full resolution, then global average pooling and a linear layer.
    residual=True adds the input of every pair of convolutions to its output (a ResNet block without normalisation)."""

    def __init__(self, n=8, c=16, residual=False):
        super().__init__()
        self.first = nn.Conv2d(1, c, 3, padding=1); self.convs = nn.ModuleList([nn.Conv2d(c, c, 3, padding=1) for _ in range(n - 1)])
        self.residual = residual; self.fc = nn.Linear(c, 3)

    def forward(self, x):
        x = F.relu(self.first(x)); i = 0
        while i < len(self.convs):
            if self.residual and i + 1 < len(self.convs):
                x = F.relu(x + self.convs[i + 1](F.relu(self.convs[i](x)))); i += 2
            else:
                x = F.relu(self.convs[i](x)); i += 1
        return self.fc(x.mean((2, 3)))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------------------------------------ patches
def restd(Q):
    return (Q - Q.mean((1, 2), keepdims=True)) / Q.std((1, 2), keepdims=True)


def transform(Q, angle=0.0, shift=(0.0, 0.0), flip=False):
    """Week 6: rotate (degrees), shift (patch samples) and flip a stack of STORED patches; bilinear, edge values repeated;
    standardise again. This interpolates the 16 x 16 patch and makes it smoother (used only for the 'interpolation trap')."""
    import scipy.ndimage as ndi
    n = Q.shape[1]
    if flip:
        Q = Q[:, :, ::-1]
    if angle == 0 and shift == (0.0, 0.0):
        return np.ascontiguousarray(Q)
    c = (n - 1) / 2; a = np.deg2rad(angle); yy, xx = np.mgrid[:n, :n] - c
    ys = np.cos(a) * yy + np.sin(a) * xx + c - shift[0]; xs = -np.sin(a) * yy + np.cos(a) * xx + c - shift[1]
    return restd(np.stack([ndi.map_coordinates(q, [ys, xs], order=1, mode="nearest") for q in Q])).astype(np.float32)


class PatchCutter:
    """Cuts the 16 x 16 patches of Week 6 (0.9 nm wide, one sample every 60 pm) from the images on the 20 pm grid.
    A rotated, shifted or mirrored patch is cut directly from the image, as a rotated or shifted scan would record it. So a
    transformed patch is as sharp as a plain one. (Week 6 rotated the stored 16 x 16 patch; that interpolation makes the
    patch smoother, and a CNN can learn to detect this.) The images are smoothed with a Gaussian of SMOOTH pixels first;
    with it, the plain patches agree with the stored patches of Week 6 (correlation 0.993)."""
    SMOOTH, STEP, N = 0.7, 3.0, 16

    def __init__(self, J, ims, idx, g):
        import scipy.ndimage as ndi
        self.im = [torch.tensor(ndi.gaussian_filter(im["x"], self.SMOOTH), device=DEV) for im in ims[:4]]
        self.g = np.asarray(g); self.pos = np.zeros((len(idx), 2), np.float32)
        for i in range(4):
            lk = {int(r): k for k, r in enumerate(dec(J["images"][i]["rows"]))}
            for n in np.nonzero(self.g == i)[0]:
                self.pos[n] = ims[i]["pos"][lk[int(idx[n])]]

    def cut(self, rows, angle=0.0, shift_y=0.0, shift_x=0.0, flip=False):
        """rows: indices of candidates. angle (degrees), shifts (patch samples) and flip can be numbers or one value per row.
        Returns the standardised patches, a float32 array (len(rows), 16, 16)."""
        rows = np.asarray(rows); K = len(rows); n = self.N; c = (n - 1) / 2
        bc = lambda v: torch.tensor(np.broadcast_to(np.asarray(v, np.float32), (K,)).copy(), device=DEV)[:, None, None]
        a = bc(np.deg2rad(angle)); sy, sx = bc(shift_y), bc(shift_x); fl = bc(np.where(np.broadcast_to(flip, (K,)), -1.0, 1.0))
        yy, xx = torch.meshgrid(torch.arange(n, device=DEV) - c, torch.arange(n, device=DEV) - c, indexing="ij")
        u = torch.cos(a) * yy + torch.sin(a) * xx - sy; v = (-torch.sin(a) * yy + torch.cos(a) * xx - sx) * fl
        out = torch.zeros((K, n, n), device=DEV)
        for i in range(4):
            sel = np.nonzero(self.g[rows] == i)[0]
            if len(sel) == 0:
                continue
            im = self.im[i]; H, W = im.shape; p = torch.tensor(self.pos[rows[sel]], device=DEV); st = torch.tensor(sel, device=DEV)
            r = p[:, 0, None, None] + self.STEP * u[st]; q = p[:, 1, None, None] + self.STEP * v[st]
            grid = torch.stack([2 * q / (W - 1) - 1, 2 * r / (H - 1) - 1], -1)
            out[st] = F.grid_sample(im[None, None].expand(len(sel), 1, H, W), grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
        out = (out - out.mean((1, 2), keepdim=True)) / out.std((1, 2), keepdim=True, unbiased=False)
        return out.cpu().numpy()


def fit_patches(model, Xtr, ytr, Xva=None, yva=None, epochs=60, lr=3e-3, wd=1e-4, batch=64, seed=0, augment=None):
    """Adam on the cross-entropy. Returns the history: rows (training loss, validation loss, validation accuracy)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model.to(DEV); opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    yt = torch.tensor(ytr, device=DEV); hist = []
    for ep in range(epochs):
        Xe = augment(Xtr, rng) if augment else Xtr
        xt = torch.tensor(Xe[:, None], device=DEV); perm = torch.tensor(rng.permutation(len(ytr)), device=DEV); tot = 0.0
        model.train()
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]; loss = F.cross_entropy(model(xt[j]), yt[j])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(j)
        if Xva is not None:
            p = predict_patches(model, Xva)
            hist.append((tot / len(perm), float(-np.log(p[np.arange(len(yva)), yva] + 1e-12).mean()), float((p.argmax(1) == yva).mean())))
    return np.array(hist)


@torch.no_grad()
def predict_patches(model, X):
    model.eval()
    return F.softmax(model(torch.tensor(np.ascontiguousarray(X)[:, None], device=DEV)), 1).cpu().numpy()


# ------------------------------------------------------------------------------------------------ segmentation
def rotate_pair(x, m, angle, flip=False):
    """Rotate an image (bilinear, mirrored at the border) and its mask (nearest, 255 outside) about the centre; torch tensors (H, W)."""
    H, W = x.shape; a = np.deg2rad(angle)
    th = torch.tensor([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0]], dtype=torch.float32, device=x.device)[None]
    if flip:
        th[0, :, 0] *= -1
    grid = F.affine_grid(th, (1, 1, H, W), align_corners=False)
    xr = F.grid_sample(x[None, None], grid, mode="bilinear", padding_mode="reflection", align_corners=False)[0, 0]
    if m is None:
        return xr, None
    mr = F.grid_sample(m[None, None].float() + 1, grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0].long() - 1
    mr[mr < 0] = 255; mr[mr == 254] = 255
    return xr, mr


def soft_dice(logits, target, eps=1.0):
    """1 - mean Dice of the classes 1 and 2, from the soft-max probabilities; pixels with target 255 are left out."""
    p = F.softmax(logits, 1); v = (target != 255)[:, None].float()
    oh = F.one_hot(target.clamp(max=2), 3).permute(0, 3, 1, 2).float()
    inter = (p * oh * v).sum((0, 2, 3)); den = ((p + oh) * v).sum((0, 2, 3))
    return 1 - ((2 * inter + eps) / (den + eps))[1:].mean()


def fit_unet(model, train, steps=1500, lr=2e-3, batch=16, crop=128, seed=0, loss="ce", weights=None, aug="none", log=None, tiles=None):
    """train: list of (image, mask) tensors on DEV. aug: 'none', 'geo' (any rotation, mirror; 30 % of the crops get an exact
    rotation by a multiple of 90 degrees without interpolation), 'geo+int' (and a random gain, offset and intensity ramp). tiles: optional list of (image index, row, column) of allowed 96-pixel tiles.
    log: optional function(step) -> value, called every 50 steps; the values are returned."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model.to(DEV).train(); opt = torch.optim.Adam(model.parameters(), lr=lr)
    w = None if weights is None else torch.tensor(weights, dtype=torch.float32, device=DEV)
    hist = []
    for step in range(steps):
        xs, ms = [], []
        while len(xs) < batch:
            if tiles is not None:
                i, r, c = tiles[rng.integers(len(tiles))]; x, m = train[i]; cs = 96
            else:
                i = rng.integers(len(train)); x, m = train[i]; cs = crop
                r, c = rng.integers(0, x.shape[0] - cs + 1), rng.integers(0, x.shape[1] - cs + 1)
            if aug != "none" and rng.random() < 0.3:                          # an exact symmetry: no interpolation
                xc, mc = x[r:r + cs, c:c + cs], m[r:r + cs, c:c + cs]; k = int(rng.integers(4))
                xc, mc = torch.rot90(xc, k, (0, 1)), torch.rot90(mc, k, (0, 1))
                if rng.integers(2):
                    xc, mc = xc.flip(1), mc.flip(1)
            elif aug != "none":
                big = int(np.ceil(cs * 1.42 / 2)) * 2; r0 = int(np.clip(r - (big - cs) // 2, 0, x.shape[0] - big)); c0 = int(np.clip(c - (big - cs) // 2, 0, x.shape[1] - big))
                xr, mr = rotate_pair(x[r0:r0 + big, c0:c0 + big], m[r0:r0 + big, c0:c0 + big], rng.uniform(0, 360), bool(rng.integers(2)))
                o = (big - cs) // 2; xc, mc = xr[o:o + cs, o:o + cs], mr[o:o + cs, o:o + cs]
            else:
                xc, mc = x[r:r + cs, c:c + cs], m[r:r + cs, c:c + cs]
            if (mc != 255).float().mean() < 0.3:
                continue
            if aug == "geo+int":
                yy, xx = torch.meshgrid(torch.linspace(-1, 1, cs, device=DEV), torch.linspace(-1, 1, cs, device=DEV), indexing="ij")
                t = rng.uniform(0, 2 * np.pi)
                xc = xc * float(np.exp(rng.normal(0, 0.25))) + float(rng.normal(0, 0.5)) + float(rng.normal(0, 0.5)) * (np.cos(t) * xx + np.sin(t) * yy)
            xs.append(xc); ms.append(mc)
        xb, mb = torch.stack(xs)[:, None], torch.stack(ms)
        z = model(xb)
        L = F.cross_entropy(z, mb, weight=w, ignore_index=255)
        if loss == "ce+dice":
            L = L + soft_dice(z, mb)
        elif loss == "dice":
            L = soft_dice(z, mb)
        opt.zero_grad(); L.backward(); opt.step()
        if log is not None and (step % 50 == 49 or step == 0):
            hist.append((step + 1, float(L), *log(model))); model.train()
    return np.array(hist)


@torch.no_grad()
def predict_image(model, x):
    """Class probabilities (3, H, W) for a whole image (H, W) tensor; the image is mirrored at the border to a multiple of 2^depth."""
    model.eval(); H, W = x.shape; q = 2 ** model.depth; ph, pw = (-H) % q, (-W) % q
    xp = F.pad(x[None, None], (0, pw, 0, ph), mode="reflect")
    return F.softmax(model(xp), 1)[0, :, :H, :W]


def seg_scores(pred, mask):
    """pred, mask: integer arrays; 255 in mask = no label. Returns accuracy, IoU and Dice of the classes 1 and 2."""
    v = mask != 255; p, t = pred[v], mask[v]; out = {"acc": float((p == t).mean()), "acc_bg": float((t == 0).mean())}
    for c, nm in ((1, "sub"), (2, "film")):
        i = float(((p == c) & (t == c)).sum()); u = float(((p == c) | (t == c)).sum()); s = float((p == c).sum() + (t == c).sum())
        out["iou_" + nm] = i / u if u else 1.0; out["dice_" + nm] = 2 * i / s if s else 1.0
    out["miou"] = (out["iou_sub"] + out["iou_film"]) / 2
    return out


def column_scores(prob, pos, y, r=3.5):
    """Class of every candidate of the Week 5 column finder from the probability map (3, H, W): the mean probability in a
    disc of radius r pixels. Classes as in Weeks 5 and 6: 0 substrate, 1 film, 2 no column. Returns the predicted classes."""
    H, W = prob.shape[1:]; k = int(np.ceil(r)); dy, dx = np.mgrid[-k:k + 1, -k:k + 1]; out = np.zeros(len(y), int)
    for n, (py, px) in enumerate(pos):
        iy, ix = int(round(py)), int(round(px)); sel = (dy + iy - py) ** 2 + (dx + ix - px) ** 2 <= r * r
        yy, xx = np.clip(dy[sel] + iy, 0, H - 1), np.clip(dx[sel] + ix, 0, W - 1)
        out[n] = (2, 0, 1)[int(prob[:, yy, xx].mean(1).argmax())]            # background -> no column
    return out


def find_columns(prob, thr=0.5, dmin=4):
    """Columns without a column finder: local maxima of the smoothed foreground probability 1 - p(background)."""
    import scipy.ndimage as ndi
    fg = ndi.gaussian_filter(1 - prob[0], 1.0)
    pk = (fg == ndi.maximum_filter(fg, size=2 * dmin + 1)) & (fg > thr)
    yy, xx = np.nonzero(pk)
    return np.stack([yy, xx], 1).astype(float), prob[1:, yy, xx].argmax(0)


def match_columns(found, cls, pos, y, mask, tol=5.0):
    """Compare found columns with the labelled columns (classes 0, 1) inside the labelled area. Returns precision, recall, class agreement."""
    from scipy.spatial import cKDTree
    H, W = mask.shape; fi = np.clip(found.round().astype(int), 0, [H - 1, W - 1])
    keep = mask[fi[:, 0], fi[:, 1]] != 255; found, cls = found[keep], cls[keep]
    col = y < 2; P, Y = pos[col], y[col]
    if len(found) == 0:
        return dict(precision=0.0, recall=0.0, f1=0.0, cls=0.0, n_found=0, n_true=int(len(P)))
    d, j = cKDTree(found).query(P); hit = d <= tol
    d2, _ = cKDTree(P).query(found); ok = d2 <= tol
    pr, rc = float(ok.mean()), float(hit.mean())
    return dict(precision=pr, recall=rc, f1=2 * pr * rc / (pr + rc + 1e-12), cls=float((cls[j[hit]] == Y[hit]).mean()) if hit.any() else 0.0,
                n_found=int(len(found)), n_true=int(len(P)))
