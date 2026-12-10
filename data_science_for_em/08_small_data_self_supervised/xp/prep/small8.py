"""Models and helpers of Week 8 (PyTorch): patches from any image, augmentations, label draws, probes, SimCLR, a simulator.
Used by make_nets.py and make_figs.py. The data, the patch geometry and the test image are those of Weeks 6 and 7:
a patch has 16 x 16 samples, one every 60 pm (0.96 nm wide), and is standardised with its own mean and standard deviation."""
import base64, json, sys
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F

XP = Path(__file__).resolve().parents[1]
W7 = XP.parents[1] / "07_cnns_for_microscopy" / "xp"
sys.path.insert(0, str(W7 / "prep"))
import cnn7 as C7                                                               # noqa: E402  (models and U-Net training of Week 7)

DEV = C7.DEV
DT = {"f4": "<f4", "u1": "u1", "u2": "<u2", "i2": "<i2"}
GRID = 0.02                                                                     # nm per pixel of every image
CLASSES = ["substrate column", "film column", "no column"]


def dec(v):
    return np.frombuffer(base64.b64decode(v["b64"]), DT[v["dtype"]]).reshape(v["shape"])


def arr(a, dtype="f4"):
    a = np.ascontiguousarray(np.asarray(a).astype(DT[dtype]))
    return {"shape": list(a.shape), "dtype": dtype, "b64": base64.b64encode(a.tobytes()).decode()}


def san(o):
    """NaN and inf are not valid JSON: write them as null. NumPy numbers become Python numbers."""
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [san(v) for v in o]
    if isinstance(o, np.ndarray):
        return san(o.tolist())
    return o


# ------------------------------------------------------------------------------------------------ data
def load_labelled():
    """The four labelled images A-D of Weeks 5 to 7: images (float, standardised), and for the 1 934 labelled candidates
    the image index g, the position pos (grid pixels: row, column) and the class y (0 substrate, 1 film, 2 no column)."""
    J = json.loads((W7 / "data" / "images.json").read_text())
    W5 = json.loads((XP.parents[1] / "05_features_trees" / "xp" / "data" / "columns.json").read_text())
    y_all, g_all = dec(W5["y"]).astype(int), dec(W5["g"]).astype(int)
    idx = np.nonzero(y_all >= 0)[0]
    ims = [(dec(im["img"]).astype(np.float32) - 127.5) / 127.5 * 4 for im in J["images"]]       # A, B, C, D, E
    masks = [dec(im["mask"]).astype(np.int64) for im in J["images"][:4]]
    pos = np.zeros((len(idx), 2), np.float32)
    for i in range(4):
        lk = {int(r): k for k, r in enumerate(dec(J["images"][i]["rows"]))}
        p = dec(J["images"][i]["pos"])
        for n in np.nonzero(g_all[idx] == i)[0]:
            pos[n] = p[lk[int(idx[n])]]
    return ims, masks, g_all[idx], pos, y_all[idx], J


def load_pool(path):
    """The unlabelled pool (make_pool.py): images, candidate positions, and a table (folder, file, specimen, raw pm, n, candidates)."""
    P = np.load(path, allow_pickle=True); meta = P["meta"]
    ims = [(P[f"img{i}"].astype(np.float32) - 127.5) / 127.5 * 4 for i in range(len(meta))]
    return ims, [P[f"pos{i}"] for i in range(len(meta))], meta


class Cutter:
    """Cuts patches of n x n samples (one every `step` grid pixels) around positions of a list of images.
    A rotated, shifted, mirrored or scaled patch is cut directly from the image (one interpolation for every patch), as in
    Week 7. The images are smoothed with a Gaussian of SMOOTH pixels first. zoom > 1 makes the lattice look larger."""
    SMOOTH, STEP, N = 0.7, 3.0, 16

    def __init__(self, images):
        self.im = [torch.tensor(ndi.gaussian_filter(x, self.SMOOTH), device=DEV) for x in images]

    def cut(self, ii, pos, angle=0.0, sy=0.0, sx=0.0, flip=False, zoom=1.0, n=None, step=None, std=True):
        ii = np.asarray(ii); K = len(ii); n = n or self.N; step = step or self.STEP; c = (n - 1) / 2
        bc = lambda v: torch.as_tensor(np.broadcast_to(np.asarray(v, np.float32), (K,)).copy(), device=DEV)[:, None, None]
        a = bc(np.deg2rad(angle)); fl = bc(np.where(np.broadcast_to(flip, (K,)), -1.0, 1.0)); zm = bc(zoom)
        yy, xx = torch.meshgrid(torch.arange(n, device=DEV) - c, torch.arange(n, device=DEV) - c, indexing="ij")
        u = (torch.cos(a) * yy + torch.sin(a) * xx - bc(sy)) / zm
        v = (-torch.sin(a) * yy + torch.cos(a) * xx - bc(sx)) * fl / zm
        out = torch.zeros((K, n, n), device=DEV); pos = np.asarray(pos, np.float32)
        for i in np.unique(ii):
            sel = np.nonzero(ii == i)[0]; im = self.im[i]; H, W = im.shape
            p = torch.as_tensor(pos[sel], device=DEV); st = torch.as_tensor(sel, device=DEV)
            r = p[:, 0, None, None] + step * u[st]; q = p[:, 1, None, None] + step * v[st]
            grid = torch.stack([2 * q / (W - 1) - 1, 2 * r / (H - 1) - 1], -1)
            out[st] = F.grid_sample(im[None, None].expand(len(sel), 1, H, W), grid, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
        return restd(out) if std else out


def restd(x):
    return (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True, unbiased=False) + 1e-6)


# ------------------------------------------------------------------------------------------------ augmentation
# Every entry is one transformation with its range. GEO entries change how the patch is cut; INT entries change its values.
LEGAL = dict(rot=360.0, flip=True, shift=1.0, ramp=0.5, noise=0.3)              # the set "legal" of the lecture
NONE = dict()


def geo_params(K, rng, rot=0.0, flip=False, shift=0.0, zoom=0.0, **_):
    """Random cut parameters for K patches. rot: range of the angle (degrees); shift: +- samples; zoom: factor in [1/(1+zoom), 1+zoom]."""
    return dict(angle=rng.uniform(0, rot, K) if rot else 0.0, sy=rng.uniform(-shift, shift, K) if shift else 0.0,
                sx=rng.uniform(-shift, shift, K) if shift else 0.0, flip=rng.integers(0, 2, K).astype(bool) if flip else False,
                zoom=np.exp(rng.uniform(-np.log1p(zoom), np.log1p(zoom), K)) if zoom else 1.0)


def blur(x, sigma):
    """Gaussian blur of a stack of patches (K, n, n); sigma in samples (one value for the stack)."""
    if sigma <= 0:
        return x
    r = int(np.ceil(3 * sigma)); t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype); k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    x = F.conv2d(F.pad(x[:, None], (r, r, 0, 0), mode="replicate"), k[None, None, None, :])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k[None, None, :, None])[:, 0]


def intensity(x, rng, ramp=0.0, noise=0.0, blur_s=0.0, invert=0.0, **_):
    """Value transformations of standardised patches (K, n, n), then standardise again.
    ramp : add a linear ramp in a random direction; its amplitude (edge to centre) is normal with this standard deviation
    noise: add white noise; its standard deviation is uniform in [0, noise] (in units of the patch standard deviation)
    blur_s: Gaussian blur; sigma uniform in [0, blur_s] samples (one value per batch)
    invert: probability to flip the sign of the contrast (bright columns become dark)"""
    K, n, _ = x.shape
    if blur_s:
        x = blur(x, float(rng.uniform(0, blur_s)))
    if ramp:
        t = torch.as_tensor(rng.uniform(0, 2 * np.pi, K), device=x.device, dtype=x.dtype)[:, None, None]
        r = torch.as_tensor(rng.normal(0, ramp, K), device=x.device, dtype=x.dtype)[:, None, None]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, n, device=x.device), torch.linspace(-1, 1, n, device=x.device), indexing="ij")
        x = x + r * (torch.cos(t) * xx + torch.sin(t) * yy)
    if noise:
        s = torch.as_tensor(rng.uniform(0, noise, K), device=x.device, dtype=x.dtype)[:, None, None]
        x = x + s * torch.randn(x.shape, device=x.device, generator=_gen(rng))
    if invert:
        sg = torch.as_tensor(np.where(rng.random(K) < invert, -1.0, 1.0), device=x.device, dtype=x.dtype)[:, None, None]
        x = x * sg
    return restd(x)


def _gen(rng):
    g = torch.Generator(device=DEV); g.manual_seed(int(rng.integers(2 ** 31))); return g


def views(cutter, ii, pos, rng, aug):
    """One augmented view of each candidate: cut with random geometry, then change the values."""
    return intensity(cutter.cut(ii, pos, **geo_params(len(ii), rng, **aug)), rng, **aug)


# ------------------------------------------------------------------------------------------------ models
class Encoder(nn.Module):
    """The patch CNN of Week 7 with twice the channels: conv 3x3 (1 -> 16), pool, conv 3x3 (16 -> 32), pool, conv 3x3 (32 -> 64),
    global average pooling. The output h has 64 numbers: the embedding. 23 296 parameters."""

    def __init__(self, ch=(16, 32, 64)):
        super().__init__()
        self.c1 = nn.Conv2d(1, ch[0], 3, padding=1); self.c2 = nn.Conv2d(ch[0], ch[1], 3, padding=1); self.c3 = nn.Conv2d(ch[1], ch[2], 3, padding=1)
        self.dim = ch[2]

    def forward(self, x):
        if x.ndim == 3:
            x = x[:, None]
        a = F.relu(self.c1(x)); a = F.relu(self.c2(F.max_pool2d(a, 2))); a = F.relu(self.c3(F.max_pool2d(a, 2)))
        return a.mean((2, 3))


class Classifier(nn.Module):
    """Encoder + linear head (64 -> 3)."""

    def __init__(self, enc=None):
        super().__init__()
        self.enc = enc or Encoder(); self.fc = nn.Linear(self.enc.dim, 3)

    def forward(self, x):
        return self.fc(self.enc(x))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def fit(model, batch, steps, lr=3e-3, wd=1e-4, seed=0, groups=None, log=None, every=25):
    """Adam on the cross-entropy. batch(rng) returns (x, y) tensors. groups: optional list of parameter groups (dicts with
    'params' and 'lr'). log(model) -> number is called every `every` steps; the list of (step, loss, value) is returned."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); model.to(DEV).train()
    opt = torch.optim.Adam(groups or model.parameters(), lr=lr, weight_decay=wd); hist = []
    for s in range(steps):
        x, t = batch(rng); loss = F.cross_entropy(model(x), t)
        opt.zero_grad(); loss.backward(); opt.step()
        if log is not None and (s % every == every - 1 or s == 0):
            hist.append((s + 1, loss.item(), log(model))); model.train()
    return hist


@torch.no_grad()
def predict(model, X, bs=4096):
    model.eval()
    return torch.cat([model(X[i:i + bs]).argmax(1) for i in range(0, len(X), bs)]).cpu().numpy()


@torch.no_grad()
def embed(enc, X, bs=4096):
    enc.eval()
    return torch.cat([enc(X[i:i + bs]) for i in range(0, len(X), bs)]).cpu().numpy()


# ------------------------------------------------------------------------------------------------ labels and probes
NS = [6, 12, 24, 48, 96, 192, 384]                                              # numbers of labelled columns (a third per class); then "all"
DRAWS = 10


def draw(y_tr, n, seed):
    """n labelled columns from the training candidates: n / 3 of each class, at random. Returns indices into the training set."""
    rng = np.random.default_rng(1000 * n + seed)
    return np.concatenate([rng.choice(np.nonzero(y_tr == c)[0], n // 3, replace=False) for c in range(3)])


def probe(Htr, ytr, Hte, C=1.0, mu=None, sd=None):
    """A linear probe: logistic regression on frozen embeddings. The embeddings are standardised with mu, sd (default: of the
    labelled rows). Returns the predicted classes of the test rows."""
    from sklearn.linear_model import LogisticRegression
    if mu is None:
        mu, sd = Htr.mean(0), Htr.std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    clf = LogisticRegression(C=C, max_iter=2000).fit((Htr - mu) / sd, ytr)
    return clf.predict((Hte - mu) / sd), clf


def precision_at_k(Hq, yq, Hdb, ydb, k=10):
    """Retrieval: for every query, the k rows of the database with the largest cosine similarity; the share with the class of the query."""
    a = Hq / (np.linalg.norm(Hq, axis=1, keepdims=True) + 1e-12); b = Hdb / (np.linalg.norm(Hdb, axis=1, keepdims=True) + 1e-12)
    nn_ = np.argsort(-(a @ b.T), 1)[:, :k]
    return float((ydb[nn_] == yq[:, None]).mean()), nn_


# ------------------------------------------------------------------------------------------------ SimCLR
def nt_xent(z, tau=0.2):
    """NT-Xent / InfoNCE for 2N rows: rows i and i + N are the two views of image i. Returns the mean loss over the 2N rows."""
    z = F.normalize(z, dim=1); n2 = len(z); n = n2 // 2
    s = z @ z.T / tau
    s = s.masked_fill(torch.eye(n2, dtype=torch.bool, device=z.device), float("-inf"))   # k != i
    target = torch.cat([torch.arange(n, n2), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(s, target)


class Projector(nn.Module):
    def __init__(self, din=64, dout=32):
        super().__init__(); self.l1 = nn.Linear(din, din); self.l2 = nn.Linear(din, dout)

    def forward(self, h):
        return self.l2(F.relu(self.l1(h)))


def pool_sampler(pos_list, n_img=16, per=32):
    """A function rng -> (image indices, positions) of n_img * per candidates of the pool: n_img images, chosen with a
    probability proportional to the square root of their number of candidates; `per` candidates of each."""
    w = np.sqrt([len(p) for p in pos_list]); w = w / w.sum()

    def sample(rng):
        im = rng.choice(len(pos_list), n_img, p=w); ii, pp = [], []
        for i in im:
            k = rng.integers(0, len(pos_list[i]), per); ii.append(np.full(per, i)); pp.append(pos_list[i][k])
        return np.concatenate(ii), np.concatenate(pp)
    return sample


def simclr(cutter, sample, aug, steps=3000, tau=0.2, lr=2e-3, seed=0, negatives=True, log=None, every=100):
    """Train an Encoder with SimCLR on unlabelled candidates. negatives=False: the loss is only -cos(z_i, z_j) (no other
    images in the denominator): this collapses. Returns the encoder, the projector and the history (step, loss, spread of the unit embedding, log)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    enc, proj = Encoder().to(DEV), Projector().to(DEV)
    opt = torch.optim.Adam(list(enc.parameters()) + list(proj.parameters()), lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); hist = []
    for s in range(steps):
        ii, pos = sample(rng)
        x = torch.cat([views(cutter, ii, pos, rng, aug), views(cutter, ii, pos, rng, aug)])
        z = proj(enc(x))
        if negatives:
            loss = nt_xent(z, tau)
        else:
            zn = F.normalize(z, dim=1); n = len(zn) // 2; loss = -(zn[:n] * zn[n:]).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if s % every == every - 1 or s == 0:
            with torch.no_grad():
                hn = F.normalize(enc(x), dim=1); sd = float(hn.std(0).mean() * np.sqrt(hn.shape[1]))
            hist.append((s + 1, loss.item(), sd, log(enc) if log else None)); enc.train()
    return enc, proj, hist


# ------------------------------------------------------------------------------------------------ a simulator: label -> image
def simulate(rng, n=512, vary=True, noise=True, sublattice=True, amorphous=True, P=None):
    """One synthetic HAADF-like image of the interface on the 20 pm grid, with the true columns.
    Model: a substrate with a square lattice of bright columns (a = 0.38 nm) and weak columns at the cell centres; a film with
    the same cell, darker, where the centre columns are almost as bright as the corner columns; an amorphous layer without
    columns. Columns are Gaussians. The class of a column is known by construction.
      vary      : the nuisance parameters (small tilt, strain, column width, intensities, thickness ramp, blur, noise level) are
                  drawn from wide ranges. False: one fixed value each (a 'clean textbook' simulation).
      noise     : add shot-like noise and a correlated background texture
      sublattice: False leaves the centre columns of the film out (a generator that omits a feature of the real film)
      amorphous : False replaces the amorphous layer by vacuum without texture
    Returns the image (standardised), the column positions (row, column in pixels) and their classes (0 substrate, 1 film)."""
    P = dict(P or {})
    U = (lambda lo, hi, fix: rng.uniform(lo, hi)) if vary else (lambda lo, hi, fix: fix)
    a = 0.38 / GRID * U(0.95, 1.05, 1.0)                                         # lattice constant in pixels
    th = np.deg2rad(rng.uniform(-4, 4) if vary else P.get("theta", 0.0))    # the film is epitaxial: lattice and interface turn together
    sig = U(0.045, 0.085, 0.06) / GRID                                           # column width (sigma)
    A_sub, A_subB = U(0.8, 1.2, 1.0), U(0.03, 0.25, 0.12)
    A_film, A_filmB = U(0.30, 0.60, 0.45), U(0.20, 0.50, 0.35)
    bg_sub, bg_film, bg_am = U(0.30, 0.50, 0.40), U(0.20, 0.40, 0.30), U(0.15, 0.35, 0.25)
    w_film = U(2.2, 3.2, 2.8) / GRID; x0 = n * U(0.35, 0.60, 0.5)                # film thickness and interface position (pixels)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    k = int(np.ceil(n / a)) + 2; gi, gj = np.mgrid[-k:k + 1, -k:k + 1]
    corner = np.stack([gi.ravel(), gj.ravel()], 1) * a; centre = corner + a / 2
    off = rng.uniform(0, a, 2); c0 = np.array([n / 2, n / 2])
    pts = lambda L: (L + off) @ R.T + c0
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    img = np.zeros((n, n), np.float32); pos, cls = [], []
    zone = lambda x: np.where(x < x0, 0, np.where(x < x0 + w_film, 1, 2))        # by the column coordinate: substrate | film | amorphous
    base = np.where(xx < x0, bg_sub, np.where(xx < x0 + w_film, bg_film, bg_am if amorphous else 0.0)).astype(np.float32)
    img += ndi.gaussian_filter(base, 4.0)
    for L, amps in ((pts(corner), (A_sub, A_film)), (pts(centre), (A_subB, A_filmB if sublattice else 0.0))):
        keep = (L[:, 0] > -8) & (L[:, 0] < n + 8) & (L[:, 1] > -8) & (L[:, 1] < n + 8); L = L[keep]; z = zone(L[:, 1])
        for (py, px), zz in zip(L, z):
            if zz == 2 or amps[zz] == 0:
                continue
            amp = amps[zz] * (rng.normal(1, 0.08) if vary else 1.0)
            r0, r1 = int(max(py - 4 * sig, 0)), int(min(py + 4 * sig + 1, n)); q0, q1 = int(max(px - 4 * sig, 0)), int(min(px + 4 * sig + 1, n))
            if r1 <= r0 or q1 <= q0:
                continue
            img[r0:r1, q0:q1] += amp * np.exp(-((yy[r0:r1, q0:q1] - py) ** 2 + (xx[r0:r1, q0:q1] - px) ** 2) / (2 * sig ** 2))
            if amp > 0.18 and 0 <= py < n and 0 <= px < n:                        # weak centre columns of the substrate are not "columns" for the finder
                pos.append((py, px)); cls.append(zz)
    if vary:
        t = rng.uniform(0, 2 * np.pi); img *= 1 + rng.normal(0, 0.15) * (np.cos(t) * (xx / n - 0.5) + np.sin(t) * (yy / n - 0.5)) * 2
        img = ndi.gaussian_filter(img, rng.uniform(0, 1.2))
    if noise:
        lvl = U(0.03, 0.12, 0.06)
        tex = ndi.gaussian_filter(rng.normal(0, 1, (n, n)), U(1.5, 3.0, 2.2)); tex /= tex.std()
        img = img + lvl * 1.2 * tex * np.where(xx >= x0 + w_film, 1.0, 0.35) + lvl * np.sqrt(np.clip(img, 0.02, None)) * rng.normal(0, 1, (n, n))
    img = (img - img.mean()) / img.std()
    return img.astype(np.float32), np.array(pos, np.float32).reshape(-1, 2), np.array(cls, int), dict(x0=x0, x1=x0 + w_film, a=a, theta=float(th))


def find(img, scale=GRID, sig_nm=0.04, dmin_nm=0.12, thr=0.04, border=26):
    """The column finder of Week 5 (step 3): local maxima of the smoothed image above a threshold."""
    sm = ndi.gaussian_filter(img, sig_nm / scale); d = sm - ndi.gaussian_filter(img, 0.8 / scale)
    w = int(round(dmin_nm / scale)); pk = (d == ndi.maximum_filter(d, size=2 * w + 1)) & (d > thr * np.percentile(d, 99.5))
    y, x = np.nonzero(pk); k = (y > border) & (y < img.shape[0] - border) & (x > border) & (x < img.shape[1] - border)
    return np.stack([y[k], x[k]], 1).astype(np.float32)


def sim_candidates(img, pos, cls, info, tol=3.0, edge=6.0):
    """Candidates of the column finder in a simulated image, with labels by construction: the class of the true column within
    tol pixels; no true column and in the amorphous layer -> class 2 (no column); all other candidates get no label (-1).
    Candidates closer than `edge` pixels to a zone boundary get no label (as in the real images)."""
    from scipy.spatial import cKDTree
    c = find(img); y = np.full(len(c), -1)
    if len(c) == 0:
        return c, y
    if len(pos):
        d, j = cKDTree(pos).query(c); hit = d <= tol; y[hit] = cls[j[hit]]
    else:
        hit = np.zeros(len(c), bool)
    y[(~hit) & (c[:, 1] > info["x1"] + edge)] = 2
    near = (np.abs(c[:, 1] - info["x0"]) < edge) | (np.abs(c[:, 1] - info["x1"]) < edge)
    y[near] = -1
    return c, y
