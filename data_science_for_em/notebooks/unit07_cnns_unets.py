# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo", "numpy", "matplotlib", "torch"]
# ///
import marimo

__generated_with = "0.23.11"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def title(mo):
    mo.md(r"""
    # Unit 7 · Hands-on: CNNs and U-Nets on real HAADF-STEM images

    **Data Science for Electron Microscopy** · Prof. Dr. Philipp Pelz · FAU Erlangen-Nürnberg · WS 26/27

    This notebook goes with the Week 7 lecture *CNNs & U-Nets for microscopy*.
    The data are the four HAADF-STEM images of Weeks 5 and 6 (one oxide film on LaAlO₃), now on one grid of 20 pm per pixel.
    Every pixel has a label: background, substrate column or film column.
    This is your first contact with **PyTorch**. You write a convolution in NumPy, then the same layers with `torch.nn`.
    You train a small CNN on the patches of Week 6, and a U-Net that labels every pixel of an image.
    Then you measure the U-Net honestly, and you look at what it uses.

    | part | question | data |
    |---|---|---|
    | **1 · Convolution** | what does one kernel compute? | image B |
    | **2 · Layer** | why share the weights between all positions? | 16 × 16 patches |
    | **3 · Depth** | how does a CNN see more, and how does it train? | patches of images A, C, D; test on image B |
    | **4 · U-Net** | how do you get a label for every pixel? | the pixel labels of images A, C, D |
    | **5 · Validate** | how good is the U-Net on a new image? | image B and the ladder of Weeks 5 and 6 |
    | **6 · Explain** | which pixels does the U-Net use, and where does it fail? | image B with a changed intensity |

    **After this notebook you can:**

    1. Write a 2D convolution in NumPy and with `torch.nn.functional.conv2d`, and find atom columns with a template.
    2. Calculate the output size, the number of parameters and the receptive field of a stack of layers.
    3. Show numerically that a convolution is equivariant to a shift, and that a dense layer is not.
    4. Write a PyTorch training loop, and train a CNN and a U-Net.
    5. Measure a segmentation with IoU and Dice, and say why the pixel accuracy is not sufficient.
    6. Use a gradient and an intervention to find out what a network uses, and find a failure that the test score does not show.

    **Time:** about 2.5 hours; the two ⭐ exercises are optional. **Prerequisites:** the Unit 1–6 notebooks.
    The notebook uses NumPy, Matplotlib and PyTorch, and it runs on a CPU. It downloads about 5 MB of data once.
    A run from top to bottom with all exercises solved takes about 1.5 minutes on a CPU with 8 cores (measured;
    a laptop can need about 3 minutes). The longest step is the training of the U-Net in Part 4 (about 30 s).

    **To edit and run this notebook:** a shared molab link opens as a read-only preview.
    Sign in to molab and click **Fork** to get your own copy.

    Cells marked ✏️ are exercises. A check under each exercise tells you if your answer is correct.
    Solutions are in closed boxes: open them only after you have tried.
    """)
    return


@app.cell(hide_code=True)
def marimo_intro(mo):
    mo.callout(mo.md(r"""
    ### How this notebook works (marimo is not Jupyter)

    - **Run a cell:** `Ctrl`/`Cmd` + `Enter`. When you change a cell or a selector, every cell that
      *uses* its variables runs again by itself.
    - **One name, one cell.** Each variable is defined in exactly one cell. Names that start with an
      underscore (`_x`, `_fig`) are private to their cell.
    - **Exercises** define functions or classes with `None`. Replace each `None` and the check below runs.
    - **Reference functions** (`ref_…`, `Ref…`) are correct versions of the exercises. Later parts use them,
      so every part runs even if an earlier exercise is open. Do not read them before you have tried.
    - **Data** are loaded from the course repository on GitHub (or from the local repository, if you
      run the notebook from a clone).
    """), kind="info")
    return


@app.cell
def imports():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(0)
    plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    print(f"PyTorch {torch.__version__}, {torch.get_num_threads()} CPU threads")
    return F, ListedColormap, mo, nn, np, plt, torch


@app.cell(hide_code=True)
def helpers(mo, np, torch):
    import base64 as _b64
    import json as _json
    import urllib.request as _ur
    from pathlib import Path as _Path

    _URL = ("https://raw.githubusercontent.com/ECLIPSE-Lab/public_presentations/main/"
            "data_science_for_em/07_cnns_for_microscopy/xp/data/{}.json")
    _DT = {"f4": "<f4", "u2": "<u2", "u1": "u1", "i2": "<i2"}

    def _decode(v):
        if isinstance(v, dict) and "b64" in v and "dtype" in v:
            return np.frombuffer(_b64.b64decode(v["b64"]), _DT[v["dtype"]]).reshape(v["shape"])
        if isinstance(v, dict):
            return {k: _decode(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_decode(x) for x in v]
        return v

    def load(name):
        """Load one data set of the Week 7 lecture: the local repository first, else GitHub."""
        _here = _Path(mo.notebook_dir() or ".")
        _local = _here.parent / "07_cnns_for_microscopy" / "xp" / "data" / f"{name}.json"
        if _local.exists():
            _txt = _local.read_text()
        else:
            with _ur.urlopen(_URL.format(name), timeout=120) as _r:
                _txt = _r.read().decode()
        return _decode(_json.loads(_txt))

    def checklist(items, empty_msg=None):
        """items: list of (passed, text). Shows a green or orange box with one line per check."""
        if empty_msg is not None:
            return mo.callout(mo.md(empty_msg), kind="neutral")
        ok = all(p for p, _ in items)
        lines = [("✅ " if p else "❌ ") + t for p, t in items]
        head = "**All checks pass. Well done!**\n\n" if ok else "**Not yet.** Look at the red lines.\n\n"
        return mo.callout(mo.md(head + "\n\n".join(lines)), kind="success" if ok else "warn")

    def safe(f, *a, **kw):
        """Call a student function; return (result, error message)."""
        try:
            return f(*a, **kw), None
        except Exception as e:  # noqa: BLE001
            return None, f"`{type(e).__name__}: {e}`"

    def same(a, b, tol=1e-6):
        """True if a is an array (or tensor) of the shape of b with the same numbers."""
        try:
            if isinstance(a, torch.Tensor):
                a = a.detach().numpy()
            if isinstance(b, torch.Tensor):
                b = b.detach().numpy()
            a = np.asarray(a, float)
            return a.shape == np.shape(b) and bool(np.allclose(a, b, rtol=tol, atol=tol))
        except Exception:  # noqa: BLE001
            return False

    def todo(*fs):
        """True if one of the exercise functions still has a `None` placeholder."""
        import inspect as _inspect
        import re as _re
        for f in fs:
            try:
                if _re.search(r"(=\s*None\s*(#.*)?$)|(return None\s*(#.*)?$)", _inspect.getsource(f), _re.M):
                    return True
            except Exception:  # noqa: BLE001
                pass
        return False

    def n_params(model):
        """Number of trainable numbers of a torch model."""
        return sum(p.numel() for p in model.parameters())

    return checklist, load, n_params, safe, same, todo


@app.cell(hide_code=True)
def reference(F, nn, np, torch):
    # Reference implementations. The checks compare your answers with these functions,
    # and later parts use them, so that every part runs even if an exercise is open.
    def ref_corr2d(image, kernel):
        k = kernel.shape[0]
        H, W = image.shape[0] - k + 1, image.shape[1] - k + 1
        out = np.zeros((H, W))
        for i in range(k):
            for j in range(k):
                out += kernel[i, j] * image[i:i + H, j:j + W]
        return out

    def ref_conv_torch(image, kernel):
        x = torch.tensor(image, dtype=torch.float32)[None, None]
        w = torch.tensor(kernel, dtype=torch.float32)[None, None]
        return F.conv2d(x, w, padding=kernel.shape[0] // 2)[0, 0].numpy()

    def ref_find_peaks(R, radius, thr):
        M = F.max_pool2d(torch.tensor(R)[None, None], 2 * radius + 1, stride=1, padding=radius)[0, 0].numpy()
        return np.argwhere((R == M) & (R > thr))

    def ref_out_size(H, k, p=0, s=1):
        return (H + 2 * p - k) // s + 1

    def ref_conv_params(c_in, c_out, k):
        return c_out * (c_in * k * k + 1)

    def ref_receptive_field(layers):
        r, j = 1, 1
        for k, s in layers:
            r += (k - 1) * j
            j *= s
        return r

    class RefPatchCNN(nn.Module):
        def __init__(self, head="gap"):
            super().__init__()
            self.head = head
            self.c1 = nn.Conv2d(1, 8, 3, padding=1)
            self.c2 = nn.Conv2d(8, 16, 3, padding=1)
            self.c3 = nn.Conv2d(16, 32, 3, padding=1)
            self.fc = nn.Linear(32 if head == "gap" else 32 * 4 * 4, 3)

        def forward(self, x):
            a1 = F.relu(self.c1(x))
            a2 = F.relu(self.c2(F.max_pool2d(a1, 2)))
            a3 = F.relu(self.c3(F.max_pool2d(a2, 2)))
            h = a3.mean((2, 3)) if self.head == "gap" else a3.flatten(1)
            return self.fc(h)

    def ref_shift_error(layer, x, d, border=4):
        y_full = layer(x)
        y_moved = layer(torch.roll(x, d, dims=-1))
        diff = y_moved - torch.roll(y_full, d, dims=-1)
        return float(diff[..., border:-border, d + border:-border].abs().max())

    def ref_train_epoch(model, opt, X, y, batch, rng):
        model.train()
        order = rng.permutation(len(y))
        total = 0.0
        for start in range(0, len(y), batch):
            rows = order[start:start + batch]
            xb = torch.tensor(X[rows][:, None])
            yb = torch.tensor(y[rows])
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(rows)
        return total / len(y)

    class RefDeepCNN(nn.Module):
        def __init__(self, n=16, c=16, residual=False):
            super().__init__()
            self.first = nn.Conv2d(1, c, 3, padding=1)
            self.convs = nn.ModuleList([nn.Conv2d(c, c, 3, padding=1) for _ in range(n - 1)])
            self.residual = residual
            self.fc = nn.Linear(c, 3)

        def forward(self, x):
            x = F.relu(self.first(x))
            if not self.residual:
                for conv in self.convs:
                    x = F.relu(conv(x))
            else:
                for i in range(0, len(self.convs) - 1, 2):
                    h = self.convs[i + 1](F.relu(self.convs[i](x)))
                    x = F.relu(x + h)
                if len(self.convs) % 2:
                    x = F.relu(self.convs[-1](x))
            return self.fc(x.mean((2, 3)))

    def block(c_in, c_out):
        """Two 3 x 3 convolutions with ReLU: the building block of the U-Net."""
        return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(), nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU())

    class RefUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.b = block(1, 16), block(16, 32), block(32, 64)
            self.u2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.u1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.d2, self.d1 = block(64, 32), block(32, 16)
            self.out = nn.Conv2d(16, 3, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(F.max_pool2d(e1, 2))
            b = self.b(F.max_pool2d(e2, 2))
            d2 = self.d2(torch.cat([e2, self.u2(b)], 1))
            d1 = self.d1(torch.cat([e1, self.u1(d2)], 1))
            return self.out(d1)

    def ref_random_crops(xs, ms, batch, crop, rng):
        X, M = [], []
        while len(X) < batch:
            i = rng.integers(len(xs))
            H, W = xs[i].shape
            r = rng.integers(0, H - crop + 1)
            c = rng.integers(0, W - crop + 1)
            xc, mc = xs[i][r:r + crop, c:c + crop], ms[i][r:r + crop, c:c + crop]
            if (mc != 255).mean() < 0.3:
                continue
            X.append(xc)
            M.append(mc)
        return torch.tensor(np.stack(X))[:, None], torch.tensor(np.stack(M))

    def ref_seg_loss(logits, mask):
        return F.cross_entropy(logits, mask, ignore_index=255)

    def ref_iou(pred, mask, c):
        v = mask != 255
        p, t = pred[v] == c, mask[v] == c
        return float((p & t).sum() / (p | t).sum())

    def ref_dice(pred, mask, c):
        v = mask != 255
        p, t = pred[v] == c, mask[v] == c
        return float(2 * (p & t).sum() / (p.sum() + t.sum()))

    PIX2COL = (2, 0, 1)        # pixel class (background, substrate, film) -> candidate class of Weeks 5 and 6

    def ref_column_classes(prob, pos, r=3.5):
        H, W = prob.shape[1:]
        k = int(np.ceil(r))
        dy, dx = np.mgrid[-k:k + 1, -k:k + 1]
        out = []
        for py, px in pos:
            iy, ix = int(round(py)), int(round(px))
            sel = (dy + iy - py) ** 2 + (dx + ix - px) ** 2 <= r * r
            yy, xx = np.clip(dy[sel] + iy, 0, H - 1), np.clip(dx[sel] + ix, 0, W - 1)
            mean_p = prob[:, yy, xx].mean(1)
            out.append(PIX2COL[int(mean_p.argmax())])
        return np.array(out)

    def ref_saliency(model, win, cls, r, c):
        model.eval()
        xi = torch.tensor(win, dtype=torch.float32)[None, None].requires_grad_(True)
        z = model(xi)[0, cls, r, c]
        z.backward()
        return xi.grad[0, 0].abs().numpy()

    def ref_add_ramp(x, a):
        xx = np.linspace(-1, 1, x.shape[1])[None, :]
        v = x + a * xx
        return ((v - v.mean()) / v.std()).astype(np.float32)

    def ref_random_intensity(xc, rng):
        n = xc.shape[0]
        yy, xx = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
        t = rng.uniform(0, 2 * np.pi)
        gain = np.exp(rng.normal(0, 0.25))
        offset = rng.normal(0, 0.5)
        slope = rng.normal(0, 0.5)
        return (gain * xc + offset + slope * (np.cos(t) * xx + np.sin(t) * yy)).astype(np.float32)

    return (PIX2COL, RefDeepCNN, RefPatchCNN, RefUNet, block, ref_add_ramp, ref_column_classes, ref_conv_params,
            ref_conv_torch, ref_corr2d, ref_dice, ref_find_peaks, ref_iou, ref_out_size, ref_random_crops,
            ref_random_intensity, ref_receptive_field, ref_saliency, ref_seg_loss, ref_shift_error, ref_train_epoch)


@app.cell(hide_code=True)
def tools(F, np, ref_random_crops, ref_seg_loss, ref_train_epoch, torch):
    # Tools that are not exercises: weights from the lecture, training and prediction loops, scores.
    def set_cnn_weights(model, w):
        """Copy the weights of a patch CNN of the lecture (nets.json, key cnn.gap / cnn.flat / cnn.aug) into a model."""
        with torch.no_grad():
            for name in ("c1", "c2", "c3", "fc"):
                getattr(model, name).weight.copy_(torch.tensor(w[name]["W"]))
                getattr(model, name).bias.copy_(torch.tensor(w[name]["b"]))
        return model.eval()

    def set_unet_weights(model, w):
        """Copy the weights of a U-Net of the lecture (nets.json, key unet.w.plain / unet.w.aug) into a model."""
        with torch.no_grad():
            for name in ("e1", "e2", "b", "d2", "d1"):
                for j, idx in enumerate((0, 2)):                     # the two convolutions of each block
                    getattr(model, name)[idx].weight.copy_(torch.tensor(w[name][j]["W"]))
                    getattr(model, name)[idx].bias.copy_(torch.tensor(w[name][j]["b"]))
            for name in ("u2", "u1", "out"):
                getattr(model, name).weight.copy_(torch.tensor(w[name]["W"]))
                getattr(model, name).bias.copy_(torch.tensor(w[name]["b"]))
        return model.eval()

    @torch.no_grad()
    def predict_patches(model, X):
        """Class probabilities (N, 3) for a stack of patches (N, 16, 16)."""
        model.eval()
        return F.softmax(model(torch.tensor(np.ascontiguousarray(X, dtype=np.float32))[:, None]), 1).numpy()

    def fit_patches(make, X, y, epochs=60, lr=3e-3, wd=1e-4, batch=64, seed=0, X_test=None, y_test=None):
        """Make a model with make(), train it with Adam. Returns the model and the history (loss, test accuracy) per epoch."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = make()
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        hist = []
        for _ in range(epochs):
            loss = ref_train_epoch(model, opt, X, y, batch, rng)
            acc = np.nan if X_test is None else float(np.mean(predict_patches(model, X_test).argmax(1) == y_test))
            hist.append((loss, acc))
        return model, np.array(hist)

    @torch.no_grad()
    def predict_image(model, x):
        """Class probabilities (3, H, W) for a whole image (H, W); the image is mirrored at the border to a multiple of 4 pixels."""
        model.eval()
        H, W = x.shape
        xp = F.pad(torch.tensor(np.ascontiguousarray(x, dtype=np.float32))[None, None], (0, (-W) % 4, 0, (-H) % 4), mode="reflect")
        return F.softmax(model(xp), 1)[0, :, :H, :W].numpy()

    def fit_unet(model, xs, ms, steps=1000, crop=96, batch=8, lr=2e-3, seed=0, augment=None):
        """Train a U-Net on random crops of the images xs with the masks ms. augment: function (crop, rng) -> crop."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        hist = []
        for _ in range(steps):
            xb, mb = ref_random_crops(xs, ms, batch, crop, rng)
            if augment is not None:
                xb = torch.stack([torch.tensor(augment(q[0].numpy(), rng)) for q in xb])[:, None]
            model.train()
            loss = ref_seg_loss(model(xb), mb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            hist.append(loss.item())
        return np.array(hist)

    def seg_scores(prob, mask):
        """Pixel accuracy, the accuracy of the answer 'all background', and IoU / Dice of substrate and film."""
        v = mask != 255
        p, t = prob.argmax(0)[v], mask[v]
        out = {"acc": float(np.mean(p == t)), "acc_bg": float(np.mean(t == 0))}
        for c, name in ((1, "sub"), (2, "film")):
            i, u = np.sum((p == c) & (t == c)), np.sum((p == c) | (t == c))
            out["iou_" + name] = float(i / u)
            out["dice_" + name] = float(2 * i / (np.sum(p == c) + np.sum(t == c)))
        out["miou"] = (out["iou_sub"] + out["iou_film"]) / 2
        return out

    return fit_patches, fit_unet, predict_image, predict_patches, seg_scores, set_cnn_weights, set_unet_weights


@app.cell
def load_data(load, np):
    _I = load("images")         # five images on one grid of 20 pm per pixel; A-D with a label for every pixel
    NETS = load("nets")         # weights and tables of the trained networks of the lecture

    IMNAMES = "ABCDE"
    IMG = [(_im["img"].astype(np.float32) - 127.5) / 127.5 * 4 for _im in _I["images"]]   # standardised images
    MASK = [_im["mask"].astype(np.int64) for _im in _I["images"][:4]]   # 0 background, 1 substrate column, 2 film column, 255 no label
    CPOS = [_im["pos"].astype(np.float32) for _im in _I["images"][:4]]  # candidates of the Week 5 column finder (row, column) in pixels
    CY = [_im["y"].astype(int) for _im in _I["images"][:4]]             # their class: 0 substrate, 1 film, 2 no column, -1 no label
    PX_PM = 1000 * _I["grid_nm"]                                         # 20 pm per pixel
    PCLASSES = ["background", "substrate column", "film column"]        # classes of the pixels
    CCLASSES = ["substrate column", "film column", "no column"]         # classes of the candidates (Weeks 5 and 6)
    for _k in range(5):
        _m = f"; labelled pixels {np.mean(MASK[_k] != 255):.2f}" if _k < 4 else " (no labels)"
        print(f"image {IMNAMES[_k]}: {IMG[_k].shape[0]} x {IMG[_k].shape[1]} pixels ({IMG[_k].shape[0] * PX_PM / 1000:.2f} nm){_m}")
    return CCLASSES, CPOS, CY, IMG, IMNAMES, MASK, NETS, PCLASSES, PX_PM


@app.cell(hide_code=True)
def s1(mo):
    mo.md(r"""
    ---
    # Part 1 · Convolution: what does one kernel compute?

    ## 1.1 · ✏️ Exercise 1: a convolution in NumPy

    A convolution moves a small array of weights (the **kernel**) over the image. At each position it multiplies the
    kernel with the pixels below it and adds the products:

    $$R[y, x] = \sum_{i=0}^{k-1}\sum_{j=0}^{k-1} K[i, j]\; I[y + i,\; x + j].$$

    Mathematicians call this a cross-correlation (a convolution has the kernel mirrored). PyTorch computes this formula,
    and deep learning calls it a convolution. This notebook does the same.

    Write `corr2d(image, kernel)` for a square kernel of size $k$. The output has the size $(H - k + 1) \times (W - k + 1)$:
    the kernel stays inside the image ("valid" convolution).

    1. Make an output array of zeros.
    2. Loop over the $k^2$ positions `(i, j)` of the kernel, **not** over the pixels.
    3. For each `(i, j)`, add `kernel[i, j]` times the shifted part of the image `image[i:i + H_out, j:j + W_out]`.

    So the loop has only $k^2$ steps, and each step is one NumPy operation on the whole image.
    """)
    return


@app.cell
def ex1(np):
    # ✏️ YOUR TURN: replace each `None`.
    def corr2d(image, kernel):
        k = kernel.shape[0]
        H_out, W_out = image.shape[0] - k + 1, image.shape[1] - k + 1
        out = np.zeros((H_out, W_out))
        for i in range(k):
            for j in range(k):
                out = None            # add kernel[i, j] times the shifted part of the image
        return out

    return (corr2d,)


@app.cell
def kernels(np):
    # Three kernels. The template is a Gaussian of sigma 3.5 pixels (70 pm) minus its mean:
    # it gives a large response where the image has a bright spot of about the size of an atom column.
    _y, _x = np.mgrid[-4:5, -4:5]
    _gauss = np.exp(-(_x ** 2 + _y ** 2) / (2 * 3.5 ** 2))
    KERNELS = {
        "mean 5 × 5": np.full((5, 5), 1 / 25),
        "Sobel (d/dx)": np.array([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]]),
        "column template 9 × 9": _gauss - _gauss.mean(),
    }
    TEMPLATE = KERNELS["column template 9 × 9"]
    return KERNELS, TEMPLATE


@app.cell(hide_code=True)
def ex1_check(IMG, KERNELS, checklist, corr2d, mo, np, plt, ref_corr2d, safe, same, todo):
    if todo(corr2d):
        _out = checklist([], "Write `corr2d` in the cell above.")
    else:
        _rng = np.random.default_rng(0)
        _im, _k = _rng.normal(size=(12, 10)), _rng.normal(size=(3, 3))
        _r, _e = safe(corr2d, _im, _k)
        _delta = np.zeros((5, 5))
        _delta[2, 2] = 1.0
        _rd, _ = safe(corr2d, _im, _delta)
        _items = [(_r is not None and np.shape(_r) == (10, 8), f"image 12 × 10, kernel 3 × 3: the output is 10 × 8 {_e or ''}"),
                  (same(_r, ref_corr2d(_im, _k)), "equal to the reference"),
                  (same(_rd, _im[2:-2, 2:-2]), "a kernel with a single 1 at its centre gives back the inner part of the image")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _crop = IMG[1][150:310, 150:310]
            _fig, _ax = plt.subplots(1, 4, figsize=(13, 3.6))
            _ax[0].imshow(_crop, cmap="gray")
            _ax[0].set_title("image B, 160 × 160 pixels (3.2 nm)", fontsize=9)
            for _a, (_n, _kk) in zip(_ax[1:], KERNELS.items()):
                _a.imshow(corr2d(_crop, _kk), cmap="gray" if "Sobel" not in _n else "RdBu_r")
                _a.set_title(f"{_n}: {_kk.shape[0]}² = {_kk.size} weights", fontsize=9)
            for _a in _ax:
                _a.set_xticks([])
                _a.set_yticks([])
                _a.grid(False)
            _fig.tight_layout()
            _parts += [_fig, mo.md("Your `corr2d` with the three kernels. The mean kernel removes noise. The Sobel kernel responds to "
                                   "a change of intensity along x (red: brighter to the right). The template responds to bright spots "
                                   "of the size of a column.\n\n"
                                   "**Think:** the three outputs come from the same formula; only the 9 to 81 weights differ. "
                                   "Which kernel would you use to find columns? Which part of the image gives bright spots that are not columns?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex1_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def corr2d(image, kernel):
        k = kernel.shape[0]
        H_out, W_out = image.shape[0] - k + 1, image.shape[1] - k + 1
        out = np.zeros((H_out, W_out))
        for i in range(k):
            for j in range(k):
                out = out + kernel[i, j] * image[i:i + H_out, j:j + W_out]
        return out
    ```
    The same weights are used at every position of the image. This is **weight sharing**: a 9 × 9 kernel has 81 weights
    for an image of any size. A loop over the pixels gives the same result, but it is about 10 000 times slower in Python.
    """)})
    return


@app.cell(hide_code=True)
def s1_2(mo):
    mo.md(r"""
    ## 1.2 · ✏️ Exercise 2: the first PyTorch call, and columns from a template

    PyTorch stores data in **tensors**. A tensor is an array like a NumPy array, but it can also store gradients and run on a GPU.
    `torch.tensor(a)` makes a tensor from a NumPy array, and `t.numpy()` makes an array from a tensor.

    The convolution of PyTorch is `F.conv2d(x, w, padding=p)` (with `import torch.nn.functional as F`). It expects 4D tensors:

    - the input `x` has the shape `(N, C_in, H, W)`: N images, each with C_in channels (1 for a HAADF image);
    - the kernels `w` have the shape `(C_out, C_in, k, k)`: one kernel for each pair of output and input channel.

    The index `[None, None]` adds two axes of length 1 in front: an array `(H, W)` becomes `(1, 1, H, W)`.
    With `padding = k // 2` the output has the size of the input ("same" convolution).

    1. Write `conv_torch(image, kernel)`: make the two tensors (`float32`, shape `(1, 1, ., .)`), call `F.conv2d` with `padding = k // 2`,
       and return the 2D NumPy array.
    2. Write `find_peaks(R, radius, thr)`: a pixel is a peak if it is the largest value within `radius` pixels and larger than `thr`.
       - `M` = the largest value of `R` in a window of `2 * radius + 1` pixels around each pixel. Use
         `F.max_pool2d(t, 2 * radius + 1, stride=1, padding=radius)` on the tensor `t` of shape `(1, 1, H, W)`, and take `[0, 0]`.
       - `peaks` = a boolean array: `R == M` and `R > thr`.
    """)
    return


@app.cell
def ex2(F, np, torch):
    # ✏️ YOUR TURN: replace each `None`.
    def conv_torch(image, kernel):
        x = None                      # tensor (1, 1, H, W), float32
        w = None                      # tensor (1, 1, k, k), float32
        out = None                    # F.conv2d with padding k // 2
        return out[0, 0].numpy()

    def find_peaks(R, radius, thr):
        M = None                      # (H, W) NumPy array: the local maximum around each pixel
        peaks = None                  # (H, W) boolean array
        return np.argwhere(peaks)     # (K, 2): row and column of each peak

    return conv_torch, find_peaks


@app.cell(hide_code=True)
def ex2_check(CPOS, CY, IMG, MASK, PX_PM, TEMPLATE, checklist, conv_torch, find_peaks, mo, np, plt, ref_conv_torch,
              ref_corr2d, ref_find_peaks, safe, same, todo):
    if todo(conv_torch, find_peaks):
        _out = checklist([], "Write `conv_torch` and `find_peaks` in the cell above.")
    else:
        _rng = np.random.default_rng(1)
        _im, _k = _rng.normal(size=(20, 17)).astype(np.float32), _rng.normal(size=(5, 5))
        _r, _e1 = safe(conv_torch, _im, _k)
        _R = _rng.normal(size=(40, 40)).astype(np.float32)
        _p, _e2 = safe(find_peaks, _R, 3, 0.5)
        _items = [(_r is not None and np.shape(_r) == (20, 17), f"`conv_torch`: the output has the size of the input (20 × 17) {_e1 or ''}"),
                  (_r is not None and same(np.asarray(_r)[2:-2, 2:-2], ref_corr2d(_im, _k), 1e-4),
                   "`conv_torch`: away from the border it is equal to `corr2d` (the reference)"),
                  (_p is not None and same(_p, ref_find_peaks(_R, 3, 0.5)), f"`find_peaks` is equal to the reference {_e2 or ''}")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _x = IMG[1]
            _Rb = conv_torch(_x, TEMPLATE)
            _thr = 2.0
            _pk = find_peaks(_Rb, 4, _thr)
            _pk = _pk[MASK[1][_pk[:, 0], _pk[:, 1]] != 255]                 # peaks inside the labelled area
            _cp, _cy = CPOS[1], CY[1]
            _col = _cp[(_cy == 0) | (_cy == 1)]
            _col = _col[MASK[1][np.round(_col[:, 0]).astype(int), np.round(_col[:, 1]).astype(int)] != 255]
            _noc = _cp[_cy == 2]
            _d = np.hypot(*(_pk[:, None, :] - _col[None, :, :]).transpose(2, 0, 1))
            _hit_col = np.mean(_d.min(0) <= 3)                               # columns with a peak within 3 pixels (60 pm)
            _on_col = np.mean(_d.min(1) <= 3)                                # peaks within 3 pixels of a column
            _dn = np.hypot(*(_pk[:, None, :] - _noc[None, :, :]).transpose(2, 0, 1)).min(1) if len(_noc) else np.full(len(_pk), 99)
            _on_noise = np.mean(_dn <= 3)
            _fig, _ax = plt.subplots(1, 2, figsize=(12, 5.2))
            _ax[0].imshow(_Rb, cmap="magma")
            _ax[0].set_title("template response of image B (your conv_torch)", fontsize=9)
            _ax[1].imshow(_x, cmap="gray")
            _ax[1].plot(_pk[:, 1], _pk[:, 0], "+", color="tab:red", ms=5, label=f"peaks of the template response (> {_thr})")
            for _c, _cc in ((0, "tab:blue"), (1, "tab:orange"), (2, "tab:purple")):
                _q = _cp[_cy == _c]
                _ax[1].plot(_q[:, 1], _q[:, 0], "o", mfc="none", color=_cc, ms=4, mew=0.7, label=["substrate column", "film column", "no column"][_c] + " (Week 5)")
            _ax[1].legend(fontsize=7, loc="lower left")
            for _a in _ax:
                _a.set_xticks([])
                _a.set_yticks([])
                _a.grid(False)
            _fig.tight_layout()
            _parts += [_fig, mo.md(
                f"Inside the labelled area of image B the template finds {len(_pk)} peaks. "
                f"**{100 * _hit_col:.0f} %** of the labelled columns have a peak within 3 pixels ({3 * PX_PM:.0f} pm), and "
                f"{100 * _on_col:.0f} % of the peaks are on a labelled column. "
                f"{100 * _on_noise:.0f} % of the peaks are on a candidate of the class \"no column\" (a noise maximum in the amorphous layer).\n\n"
                "**Think:** the template finds bright spots. Does it know if a spot is a substrate column, a film column or noise? "
                "What must a model see around a spot to decide this? This is the job of the next layers.")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex2_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def conv_torch(image, kernel):
        x = torch.tensor(image, dtype=torch.float32)[None, None]
        w = torch.tensor(kernel, dtype=torch.float32)[None, None]
        out = F.conv2d(x, w, padding=kernel.shape[0] // 2)
        return out[0, 0].numpy()

    def find_peaks(R, radius, thr):
        M = F.max_pool2d(torch.tensor(R)[None, None], 2 * radius + 1, stride=1, padding=radius)[0, 0].numpy()
        peaks = (R == M) & (R > thr)
        return np.argwhere(peaks)
    ```
    - A hand-made template is a convolutional layer with one fixed kernel. A CNN learns its kernels from the labels.
    - `max_pool2d` with `stride=1` is a "local maximum" filter. With `stride=2` (Part 3) it also makes the image smaller.
    - The template answers "bright spot here", not "which class". The class depends on the neighbourhood of a spot.
    """)})
    return


@app.cell(hide_code=True)
def s2(mo):
    mo.md(r"""
    ---
    # Part 2 · Layer: why share the weights between all positions?

    ## 2.1 · ✏️ Exercise 3: the arithmetic of a layer

    A convolutional layer has $C_\text{in}$ input channels and $C_\text{out}$ output channels. Each output channel has
    one $k \times k$ kernel for each input channel, and one bias. The layer has the **padding** $p$ (pixels added at each border)
    and the **stride** $s$ (step of the kernel). Then:

    $$H_\text{out} = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1, \qquad
      \text{parameters} = C_\text{out}\,(C_\text{in}\,k^2 + 1).$$

    The **receptive field** is the size of the input region that one output pixel can see. For a stack of layers with kernel
    sizes $k_l$ and strides $s_l$: start with $r = 1$ and the step $j = 1$; for each layer, $r \leftarrow r + (k_l - 1)\,j$, then $j \leftarrow j \cdot s_l$.
    A max pooling of 2 × 2 is a layer with $k = 2$, $s = 2$.

    1. Write `out_size(H, k, p, s)`.
    2. Write `conv_params(c_in, c_out, k)`.
    3. Complete `receptive_field(layers)`. `layers` is a list of pairs `(k, s)`.
    """)
    return


@app.cell
def ex3():
    # ✏️ YOUR TURN: replace each `None`.
    def out_size(H, k, p=0, s=1):
        return None                   # output size along one axis

    def conv_params(c_in, c_out, k):
        return None                   # weights and biases of one convolutional layer

    def receptive_field(layers):
        r, j = 1, 1
        for k, s in layers:
            r = None                  # the receptive field grows by (k - 1) steps of the input grid
            j = None                  # the step of the input grid between two neighbouring outputs
        return r

    return conv_params, out_size, receptive_field


@app.cell(hide_code=True)
def ex3_check(checklist, conv_params, mo, out_size, receptive_field, ref_receptive_field, safe, todo):
    if todo(out_size, conv_params, receptive_field):
        _out = checklist([], "Write `out_size`, `conv_params` and `receptive_field` in the cell above.")
    else:
        _o = [safe(out_size, *a) for a in ((16, 3, 1, 1), (16, 2, 0, 2), (502, 9, 0, 1), (15, 3, 1, 2))]
        _c = [safe(conv_params, *a) for a in ((1, 8, 3), (8, 16, 3), (16, 32, 3))]
        _pcnn = [(3, 1), (2, 2), (3, 1), (2, 2), (3, 1)]
        _unet_enc = [(3, 1), (3, 1), (2, 2), (3, 1), (3, 1), (2, 2), (3, 1), (3, 1)]
        _r = [safe(receptive_field, L) for L in ([(3, 1)], [(3, 1)] * 2, _pcnn, [(3, 1)] * 16)]
        _items = [([v for v, _ in _o] == [16, 8, 494, 8], f"`out_size`: 16 → 16 (k 3, p 1), 16 → 8 (pooling 2 × 2), 502 → 494 (k 9, no padding), 15 → 8 (stride 2) {_o[0][1] or ''}"),
                  ([v for v, _ in _c] == [80, 1168, 4640], f"`conv_params`: 80, 1 168 and 4 640 for the three layers of the patch CNN {_c[0][1] or ''}"),
                  ([v for v, _ in _r] == [3, 5, ref_receptive_field(_pcnn), 33], f"`receptive_field`: 3, 5, the patch CNN, 16 convolutions {_r[0][1] or ''}")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _rp, _ru = receptive_field(_pcnn), receptive_field(_unet_enc)
            _parts += [mo.md(
                f"- The patch CNN of the next exercise (conv, pool, conv, pool, conv) has a receptive field of **{_rp} pixels**: its last layer sees the whole 16 × 16 patch.\n"
                f"- A stack of 16 convolutions 3 × 3 without pooling sees only 33 pixels. Pooling makes the receptive field grow much faster.\n"
                f"- The encoder of the U-Net of Part 4 (two levels of pooling) has a receptive field of **{_ru} pixels** ({_ru * 20} pm) at its bottom.\n\n"
                "The patch CNN has 80 + 1 168 + 4 640 = 5 888 numbers in its convolutions. "
                "**Think:** the dense network of Week 6 had 256 · 64 + 64 = 16 448 numbers in its first layer alone. Where does the difference come from?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex3_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def out_size(H, k, p=0, s=1):
        return (H + 2 * p - k) // s + 1

    def conv_params(c_in, c_out, k):
        return c_out * (c_in * k * k + 1)

    def receptive_field(layers):
        r, j = 1, 1
        for k, s in layers:
            r = r + (k - 1) * j
            j = j * s
        return r
    ```
    The number of parameters of a convolution does not depend on the size of the image. A dense layer has one weight
    for each pair of input pixel and hidden unit. A convolution has one weight for each pair of channels and kernel position.
    """)})
    return


@app.cell(hide_code=True)
def s2_2(mo):
    mo.md(r"""
    ## 2.2 · ✏️ Exercise 4: the patch CNN with `torch.nn`

    In PyTorch a network is a class that inherits from `nn.Module`. Its layers are made in `__init__`; `forward` computes the output.
    The patch CNN of the lecture reads one 16 × 16 patch of Week 6 and gives 3 class scores (logits):

    | layer | output shape |
    |---|---|
    | input | (N, 1, 16, 16) |
    | `c1`: conv 3 × 3, 1 → 8 channels, padding 1, ReLU | (N, 8, 16, 16) |
    | max pooling 2 × 2, `c2`: conv 3 × 3, 8 → 16, ReLU | (N, 16, 8, 8) |
    | max pooling 2 × 2, `c3`: conv 3 × 3, 16 → 32, ReLU | (N, 32, 4, 4) |
    | head `"gap"`: global average pooling (mean over the 4 × 4 positions), linear 32 → 3 | (N, 3) |
    | head `"flat"`: flatten (32 · 4 · 4 = 512 numbers), linear 512 → 3 | (N, 3) |

    1. Make the three layers with `nn.Conv2d(c_in, c_out, 3, padding=1)`.
    2. Complete `forward` with `F.max_pool2d(a, 2)` and `F.relu`.

    The check loads the weights of the lecture network into your class, and compares the logits with the lecture.
    """)
    return


@app.cell
def ex4(F, nn):
    # ✏️ YOUR TURN: replace each `None`.
    class PatchCNN(nn.Module):
        def __init__(self, head="gap"):
            super().__init__()
            self.head = head
            self.c1 = None            # conv 3 x 3, 1 -> 8 channels, padding 1
            self.c2 = None            # conv 3 x 3, 8 -> 16 channels, padding 1
            self.c3 = None            # conv 3 x 3, 16 -> 32 channels, padding 1
            self.fc = nn.Linear(32 if head == "gap" else 32 * 4 * 4, 3)

        def forward(self, x):
            a1 = F.relu(self.c1(x))   # (N, 8, 16, 16)
            a2 = None                 # pool 2 x 2, then c2, then ReLU: (N, 16, 8, 8)
            a3 = None                 # pool 2 x 2, then c3, then ReLU: (N, 32, 4, 4)
            h = a3.mean((2, 3)) if self.head == "gap" else a3.flatten(1)
            return self.fc(h)

    return (PatchCNN,)


@app.cell(hide_code=True)
def ex4_check(NETS, PatchCNN, checklist, mo, n_params, np, safe, set_cnn_weights, todo, torch):
    if todo(PatchCNN.__init__, PatchCNN.forward):
        _out = checklist([], "Complete the class `PatchCNN` in the cell above.")
    else:
        _mg, _e1 = safe(PatchCNN, "gap")
        _mf, _ = safe(PatchCNN, "flat")
        _x = torch.tensor((NETS["patchesB"]["z"][:5].astype(np.float32) - 127.5) / 127.5 * 4)[:, None]   # five patches of image B
        _yg, _e2 = (None, None) if _mg is None else safe(lambda: set_cnn_weights(_mg, NETS["cnn"]["gap"])(_x).detach().numpy())
        _yf, _e3 = (None, None) if _mf is None else safe(lambda: set_cnn_weights(_mf, NETS["cnn"]["flat"])(_x).detach().numpy())
        _items = [(_mg is not None and n_params(_mg) == 5987, f"head \"gap\": 5 987 parameters {_e1 or ''}"),
                  (_mf is not None and n_params(_mf) == 7427, "head \"flat\": 7 427 parameters"),
                  (_yg is not None and np.shape(_yg) == (5, 3), f"5 patches in, logits of shape (5, 3) out {_e2 or ''}"),
                  (_yg is not None and np.allclose(_yg[0], NETS["check"]["cnn_gap_patch0"], atol=1e-2),
                   "with the weights of the lecture, the logits of the first patch of image B are equal to the lecture (head \"gap\")"),
                  (_yf is not None and np.allclose(_yf[0], NETS["check"]["cnn_flat_patch0"], atol=1e-2),
                   f"the same for the head \"flat\" {_e3 or ''}")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _rows = "\n".join(f"| `{n}` | {tuple(p.shape)} | {p.numel()} |" for n, p in _mg.named_parameters())
            _parts += [mo.md("| parameter | shape | numbers |\n|---|---|---|\n" + _rows +
                             f"\n| **total** | | **{n_params(_mg)}** |\n\n"
                             f"The patch CNN has {n_params(_mg)} parameters; the dense network 256-64-32-3 of Week 6 had 18 627. "
                             "The lecture network gives the logits " + ", ".join(f"{v:.2f}" for v in _yg[0]) +
                             " for the first patch of image B: it says \"film column\" (class 1).\n\n"
                             "**Think:** with the head \"flat\", the linear layer has one weight for each of the 4 × 4 positions. "
                             "With the head \"gap\" it has one weight per channel. Which head knows where in the patch a feature is?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex4_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    class PatchCNN(nn.Module):
        def __init__(self, head="gap"):
            super().__init__()
            self.head = head
            self.c1 = nn.Conv2d(1, 8, 3, padding=1)
            self.c2 = nn.Conv2d(8, 16, 3, padding=1)
            self.c3 = nn.Conv2d(16, 32, 3, padding=1)
            self.fc = nn.Linear(32 if head == "gap" else 32 * 4 * 4, 3)

        def forward(self, x):
            a1 = F.relu(self.c1(x))
            a2 = F.relu(self.c2(F.max_pool2d(a1, 2)))
            a3 = F.relu(self.c3(F.max_pool2d(a2, 2)))
            h = a3.mean((2, 3)) if self.head == "gap" else a3.flatten(1)
            return self.fc(h)
    ```
    `nn.Module` finds all layers that are attributes of the class. So `model.parameters()` gives all weights to the optimiser,
    and `model.state_dict()` stores them. The head "flatten" keeps the position of each feature; global average pooling removes it.
    """)})
    return


@app.cell(hide_code=True)
def s2_3(mo):
    mo.md(r"""
    ## 2.3 · ✏️ Exercise 5: a convolution is equivariant to a shift

    **Equivariance** means: shift the input, and the output shifts by the same amount. Test it numerically.
    `torch.roll(x, d, dims=-1)` shifts a tensor by `d` pixels along x (the pixels that leave at the right come back at the left).

    Complete `shift_error(layer, x, d)`:

    1. `y_full` = the output of the layer for `x` (given).
    2. `y_moved` = the output of the layer for the input shifted by `d` pixels.
    3. `diff` = `y_moved` minus `y_full` shifted by `d` pixels.

    The last line returns the largest difference away from the border, where the rolled pixels do not matter.
    The check tests two layers on a 64 × 64 region of image B: a convolution, and a layer with one weight for each pixel
    position (as each unit of a dense layer has).
    """)
    return


@app.cell
def ex5(torch):
    # ✏️ YOUR TURN: replace each `None`.
    def shift_error(layer, x, d, border=4):
        y_full = layer(x)
        y_moved = None                # the output for the input shifted by d pixels along x
        diff = None                   # y_moved minus y_full shifted by d pixels along x
        return float(diff[..., border:-border, d + border:-border].abs().max())

    return (shift_error,)


@app.cell(hide_code=True)
def ex5_check(IMG, checklist, mo, nn, ref_shift_error, safe, shift_error, todo, torch):
    if todo(shift_error):
        _out = checklist([], "Complete `shift_error` in the cell above.")
    else:
        torch.manual_seed(0)
        _x = torch.tensor(IMG[1][200:264, 200:264])[None, None]
        _conv = nn.Conv2d(1, 8, 3, padding=1)
        _wmap = torch.randn(1, 1, 64, 64)                       # one weight for each pixel position
        _pix = lambda t: t * _wmap
        with torch.no_grad():
            _ec, _e = safe(shift_error, _conv, _x, 3)
            _ep, _ = safe(shift_error, _pix, _x, 3)
            _rc, _rp = ref_shift_error(_conv, _x, 3), ref_shift_error(_pix, _x, 3)
        _items = [(_ec is not None and abs(_ec - _rc) < 1e-6, f"convolution: equal to the reference {_e or ''}"),
                  (_ep is not None and abs(_ep - _rp) < 1e-6, "layer with one weight per pixel position: equal to the reference"),
                  (_ec is not None and _ec < 1e-4, f"convolution: the difference is zero up to rounding ({_ec if _ec is None else f'{_ec:.1e}'})")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _parts += [mo.md(f"| layer | largest difference after a shift of 3 pixels |\n|---|---|\n"
                             f"| convolution 3 × 3, 8 channels | {_ec:.1e} |\n| one weight per pixel position | {_ep:.2f} |\n\n"
                             "The convolution is exactly equivariant: it uses the same weights at each position. "
                             "The layer with one weight per position gives a different answer for the shifted input.\n\n"
                             "**Think:** a max pooling of 2 × 2 with stride 2 follows a shift of 2 pixels, but not a shift of 1 pixel. Why? "
                             "Is a CNN with pooling still exactly equivariant?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex5_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def shift_error(layer, x, d, border=4):
        y_full = layer(x)
        y_moved = layer(torch.roll(x, d, dims=-1))
        diff = y_moved - torch.roll(y_full, d, dims=-1)
        return float(diff[..., border:-border, d + border:-border].abs().max())
    ```
    - Equivariance is a property of the architecture. It holds for random weights too: nothing was trained.
    - Each unit of the dense network of Week 6 has one weight per pixel position. So it must learn each pattern at each position again.
    - Pooling with stride 2 is equivariant only to shifts by multiples of 2. A CNN with pooling is equivariant only approximately.
      Part 3 measures how much of this is left in a trained network.
    """)})
    return


@app.cell(hide_code=True)
def s3(mo):
    mo.md(r"""
    ---
    # Part 3 · Depth: how does a CNN see more, and how does it train?

    ## 3.1 · The patches, cut from the images

    The task is the task of Weeks 5 and 6: label each candidate of the column finder as substrate column, film column or no column.
    The input is a patch of 16 × 16 samples around the candidate, one sample every 60 pm (3 pixels of the 20 pm grid), 0.9 nm wide.
    The cell below cuts these patches directly from the images. To test a network with a rotated or shifted patch, the cell
    cuts the patch again with a rotated or shifted sampling grid, as a rotated or shifted scan would record it.
    So a rotated patch is as sharp as a plain patch.
    """)
    return


@app.cell
def patch_set(CPOS, CY, F, IMG, NETS, np, torch):
    def _gauss_smooth(img, sigma):
        """Gaussian filter (mirrored border), as scipy.ndimage.gaussian_filter."""
        r = int(4 * sigma + 0.5)
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        k /= k.sum()
        p = np.pad(img, r, mode="symmetric")
        p = sum(k[i] * p[i:i + p.shape[0] - 2 * r, :] for i in range(2 * r + 1))
        p = sum(k[i] * p[:, i:i + p.shape[1] - 2 * r] for i in range(2 * r + 1))
        return torch.tensor(p, dtype=torch.float32)

    _SM = [_gauss_smooth(IMG[_i], 0.7) for _i in range(4)]       # a little smoothing, as in the lecture
    _lab = [np.nonzero(CY[_i] >= 0)[0] for _i in range(4)]
    PPOS = np.concatenate([CPOS[_i][_lab[_i]] for _i in range(4)])         # positions of the 1 934 labelled candidates
    PY = np.concatenate([CY[_i][_lab[_i]] for _i in range(4)])             # class: 0 substrate, 1 film, 2 no column
    PG = np.concatenate([np.full(len(_lab[_i]), _i) for _i in range(4)])   # image 0..3 (A..D)

    def cut_patches(rows, angle=0.0, shift_y=0.0, shift_x=0.0, flip=False, n=16, step=3.0):
        """Standardised patches (len(rows), 16, 16) around the candidates `rows`.
        angle (degrees), shifts (in samples of 60 pm) and flip: one number for all, or one per row."""
        rows = np.asarray(rows)
        K, c = len(rows), (n - 1) / 2
        per = lambda v: torch.tensor(np.broadcast_to(np.asarray(v, np.float32), (K,)).copy())[:, None, None]
        a, sy, sx = per(np.deg2rad(angle)), per(shift_y), per(shift_x)
        fl = per(np.where(np.broadcast_to(flip, (K,)), -1.0, 1.0))
        yy, xx = torch.meshgrid(torch.arange(n) - c, torch.arange(n) - c, indexing="ij")
        u = torch.cos(a) * yy + torch.sin(a) * xx - sy
        v = (-torch.sin(a) * yy + torch.cos(a) * xx - sx) * fl
        out = torch.zeros((K, n, n))
        for i in range(4):
            sel = np.nonzero(PG[rows] == i)[0]
            if len(sel) == 0:
                continue
            H, W = _SM[i].shape
            p = torch.tensor(PPOS[rows[sel]])
            r = p[:, 0, None, None] + step * u[sel]
            q = p[:, 1, None, None] + step * v[sel]
            grid = torch.stack([2 * q / (W - 1) - 1, 2 * r / (H - 1) - 1], -1)
            out[sel] = F.grid_sample(_SM[i][None, None].expand(len(sel), 1, H, W), grid, mode="bilinear",
                                     padding_mode="border", align_corners=True)[:, 0]
        out = (out - out.mean((1, 2), keepdim=True)) / out.std((1, 2), keepdim=True, unbiased=False)
        return out.numpy()

    ZP = cut_patches(np.arange(len(PY)))          # the plain patches
    TRP, TEP = PG != 1, PG == 1                   # training patches: images A, C, D; test patches: image B
    ROWS_B = np.nonzero(TEP)[0]

    _Wm = [w.astype(np.float64) for w in NETS["mlp"]["W"]]
    _bm = [b.astype(np.float64) for b in NETS["mlp"]["b"]]

    def mlp_predict(Q):
        """The dense network 256-64-32-3 of Week 6 (trained there on A, C, D): the class of each patch."""
        a = Q.reshape(len(Q), -1).astype(np.float64)
        for l in range(3):
            a = a @ _Wm[l] + _bm[l]
            if l < 2:
                a = np.maximum(a, 0)
        return a.argmax(1)

    print(f"{len(PY)} patches; per class {np.bincount(PY)}; per image {np.bincount(PG)}; "
          f"dense network of Week 6 on the patches of image B: {np.mean(mlp_predict(ZP[TEP]) == PY[TEP]):.3f}")
    return PY, ROWS_B, TEP, TRP, ZP, cut_patches, mlp_predict


@app.cell(hide_code=True)
def patch_gallery(CCLASSES, PY, ROWS_B, cut_patches, mo, np, plt):
    _rng = np.random.default_rng(0)
    _pick = [int(_rng.choice(ROWS_B[PY[ROWS_B] == _c])) for _c in range(3)]
    _variants = [("as cut", {}), ("rotated 20°", {"angle": 20.0}), ("rotated 45°", {"angle": 45.0}),
                 ("shifted 1 sample", {"shift_x": 1.0}), ("shifted 2 samples", {"shift_x": 2.0}), ("mirrored", {"flip": True})]
    _fig, _ax = plt.subplots(3, 6, figsize=(10, 5.2))
    for _r, _i in enumerate(_pick):
        for _c, (_n, _kw) in enumerate(_variants):
            _ax[_r, _c].imshow(cut_patches([_i], **_kw)[0], cmap="gray", vmin=-2.5, vmax=2.5)
            _ax[_r, _c].set_xticks([])
            _ax[_r, _c].set_yticks([])
            _ax[_r, _c].grid(False)
            if _r == 0:
                _ax[_r, _c].set_title(_n, fontsize=9)
        _ax[_r, 0].set_ylabel(CCLASSES[_r], fontsize=8)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("One patch of each class of image B, cut with six different sampling grids. "
                           "One sample is 60 pm: a shift of 2 samples is 120 pm.")])
    return


@app.cell(hide_code=True)
def s3_2(mo):
    mo.md(r"""
    ## 3.2 · ✏️ Exercise 6: the PyTorch training loop

    In Week 6 you wrote the backward pass by hand. PyTorch does it with **autograd**: every operation on tensors is recorded,
    and `loss.backward()` computes the gradient of `loss` with respect to every parameter. An **optimiser**
    (here `torch.optim.Adam`, the method of Week 6) then changes the parameters. One training step has five lines:

    1. `logits = model(xb)`: the forward pass of the mini-batch.
    2. `loss = F.cross_entropy(logits, yb)`: the mean cross-entropy (the softmax is inside this function).
    3. `opt.zero_grad()`: set the old gradients to zero. PyTorch **adds** new gradients to old ones.
    4. `loss.backward()`: backpropagation.
    5. `opt.step()`: one step of the optimiser.

    Complete `train_epoch`. It makes one pass through all training patches in a random order and returns the mean loss.
    """)
    return


@app.cell
def ex6(F, torch):
    # ✏️ YOUR TURN: replace each `None` and add the three lines.
    def train_epoch(model, opt, X, y, batch, rng):
        model.train()
        order = rng.permutation(len(y))
        total = 0.0
        for start in range(0, len(y), batch):
            rows = order[start:start + batch]
            xb = torch.tensor(X[rows][:, None])           # (B, 1, 16, 16)
            yb = torch.tensor(y[rows])                     # (B,) classes 0, 1, 2
            logits = None             # forward pass
            loss = None               # mean cross-entropy
            # three lines: set the gradients to zero, backpropagate, one step of the optimiser

            total += loss.item() * len(rows)
        return total / len(y)

    return (train_epoch,)


@app.cell(hide_code=True)
def ex6_check(PY, RefPatchCNN, TRP, ZP, checklist, mo, np, ref_train_epoch, safe, todo, torch, train_epoch):
    if todo(train_epoch):
        _out = checklist([], "Complete `train_epoch` in the cell above.")
    else:
        _X, _y = ZP[TRP][:320], PY[TRP][:320]

        def _run(f):
            torch.manual_seed(0)
            m = RefPatchCNN("gap")
            opt = torch.optim.Adam(m.parameters(), lr=3e-3)
            loss = f(m, opt, _X, _y, 64, np.random.default_rng(1))
            return loss, [p.detach().clone() for p in m.parameters()]

        _r, _e = safe(_run, train_epoch)
        _lr, _pr = _run(ref_train_epoch)
        _p0 = [p.detach().clone() for p in (torch.manual_seed(0), RefPatchCNN("gap"))[1].parameters()]
        _items = [(_r is not None and abs(_r[0] - _lr) < 1e-5, f"the mean loss of one epoch is equal to the reference ({_lr:.4f}) {_e or ''}"),
                  (_r is not None and not all(torch.equal(a, b) for a, b in zip(_r[1], _p0)), "the parameters change"),
                  (_r is not None and all(torch.allclose(a, b, atol=1e-5) for a, b in zip(_r[1], _pr)),
                   "the parameters after one epoch are equal to the reference (same random numbers)")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _parts += [mo.md(f"One epoch on 320 patches: mean loss {_lr:.3f}; ln 3 = {np.log(3):.3f} is the loss of the answer "
                             "\"every class has the probability 1/3\".\n\n"
                             "**Think:** what happens if you forget `opt.zero_grad()`? Try it: the check finds it. "
                             "Compare these five lines with the code of Week 6 Parts 3 and 4.")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex6_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    ```
    These five lines are the same in almost every PyTorch project. `model.train()` and `model.eval()` switch layers that
    act differently during training (dropout, batch normalisation); this notebook has none, but the habit is good.
    Without `zero_grad`, each step uses the sum of all gradients so far: the steps become larger and larger.
    """)})
    return


@app.cell(hide_code=True)
def s3_3(mo):
    mo.md(r"""
    ## 3.3 · Train the patch CNN, and test it with shifts and rotations

    The next cell trains the patch CNN with both heads on the patches of the images A, C and D (60 epochs, Adam, about 10 s).
    Then it tests both networks on image B, with the plain patches and with shifted and rotated patches.
    For comparison it uses two networks that were trained earlier:

    - the **dense network** 256-64-32-3 of Week 6 (weights from the Week 6 lecture);
    - the **patch CNN of the lecture, trained with rotations**: in each of its 300 epochs, every training patch was cut again
      with a random angle, a random shift of up to 1 sample and a random mirror operation.
    """)
    return


@app.cell
def train_cnn(PY, RefPatchCNN, TEP, TRP, ZP, fit_patches):
    CNN_GAP, H_GAP = fit_patches(lambda: RefPatchCNN("gap"), ZP[TRP], PY[TRP], epochs=60, X_test=ZP[TEP], y_test=PY[TEP])
    CNN_FLAT, H_FLAT = fit_patches(lambda: RefPatchCNN("flat"), ZP[TRP], PY[TRP], epochs=60, X_test=ZP[TEP], y_test=PY[TEP])
    print(f"accuracy on image B: global pooling {H_GAP[-1, 1]:.3f}, flatten {H_FLAT[-1, 1]:.3f}; "
          f"training loss {H_GAP[-1, 0]:.4f}, {H_FLAT[-1, 0]:.4f}")
    return CNN_FLAT, CNN_GAP, H_FLAT, H_GAP


@app.cell
def robust_cnn(CNN_FLAT, CNN_GAP, NETS, PY, ROWS_B, RefPatchCNN, cut_patches, mlp_predict, np, predict_patches,
               set_cnn_weights):
    _cnn_aug = set_cnn_weights(RefPatchCNN("gap"), NETS["cnn"]["aug"])          # the lecture network trained with rotations
    _yB = PY[ROWS_B]
    _models = {"dense network (Week 6)": mlp_predict,
               "CNN, flatten": lambda Q: predict_patches(CNN_FLAT, Q).argmax(1),
               "CNN, global pooling": lambda Q: predict_patches(CNN_GAP, Q).argmax(1),
               "CNN, trained with rotations (lecture)": lambda Q: predict_patches(_cnn_aug, Q).argmax(1)}
    ANGLES = list(range(0, 95, 5))
    SHIFTS = [0, 0.5, 1, 1.5, 2, 2.5, 3]
    _rot = {a: cut_patches(ROWS_B, angle=float(a)) for a in ANGLES}
    _sh = {s: cut_patches(ROWS_B, shift_x=float(s)) for s in SHIFTS}
    ROB = {n: {"rot": np.array([np.mean(f(_rot[a]) == _yB) for a in ANGLES]),
               "shift": np.array([np.mean(f(_sh[s]) == _yB) for s in SHIFTS])} for n, f in _models.items()}
    return ANGLES, ROB, SHIFTS


@app.cell(hide_code=True)
def robust_plot(ANGLES, H_FLAT, H_GAP, NETS, PX_PM, ROB, SHIFTS, mo, np, plt):
    _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.7))
    _ax[0].plot(np.arange(1, len(H_GAP) + 1), H_GAP[:, 0], label="global pooling")
    _ax[0].plot(np.arange(1, len(H_FLAT) + 1), H_FLAT[:, 0], label="flatten")
    _ax[0].set_yscale("log")
    _ax[0].set_xlabel("epoch")
    _ax[0].set_ylabel("training loss")
    _ax[0].legend(fontsize=8)
    for _n, _r in ROB.items():
        _ax[1].plot(SHIFTS, 100 * _r["shift"], "o-", ms=3, label=_n)
        _ax[2].plot(ANGLES, 100 * _r["rot"], "o-", ms=3, label=_n)
    _ax[1].set_xlabel("shift of the test patches (samples of 60 pm)")
    _ax[1].set_ylabel("accuracy on image B (%)")
    _ax[2].set_xlabel("rotation of the test patches (degrees)")
    _ax[2].legend(fontsize=7)
    _fig.tight_layout()
    _a = lambda n, k, v: 100 * ROB[n][k][(SHIFTS if k == "shift" else ANGLES).index(v)]
    _rows = "\n".join(f"| {n} | {_a(n, 'shift', 0):.1f} % | {_a(n, 'shift', 1):.1f} % | **{_a(n, 'shift', 2):.1f} %** | "
                      f"{_a(n, 'rot', 20):.1f} % | **{_a(n, 'rot', 45):.1f} %** | {_a(n, 'rot', 90):.1f} % |" for n in ROB)
    _lad = {r["model"] + ", " + r["input"]: r["image"] for r in NETS["ladder"]}
    mo.vstack([_fig, mo.md(
        "| network, test on image B | as cut | shift 1 | shift 2 samples | rotation 20° | rotation 45° | rotation 90° |\n|---|---|---|---|---|---|---|\n"
        + _rows +
        f"\n\nA shift of 2 samples is {2 * 3 * PX_PM:.0f} pm. The dense network and the CNN with flatten have one weight for each position "
        "of their last feature map; the CNN with global pooling does not. "
        "From the lecture (the same networks, trained on a GPU): dense network 96.0 % → 8.8 % after a shift of 2 samples; "
        "CNN with global pooling 97.1 % → 95.2 %; CNN with flatten 95.7 % → 69.0 %. At a rotation of 45°: dense network 8.8 %, "
        "CNN with global pooling 68.6 %, CNN trained with rotations 98.6 %. "
        "Your numbers for the two CNNs differ by some points: one training run with other random numbers.\n\n"
        f"Leave one image out (lecture, 3 seeds): CNN with global pooling {100 * _lad['CNN, global pooling, 256 pixels']:.1f} %, "
        f"dense network of Week 6 {100 * _lad['network 256-64-32-3, 256 pixels']:.1f} %, "
        f"random forest on the pixels {100 * _lad['random forest, 256 pixels']:.1f} %.\n\n"
        "**Think:** a convolution is equivariant to a shift. Which part of the network makes the answer *invariant*? "
        "Why does the CNN with global pooling still fail at 45°? What did the network trained with rotations learn that the others did not?")])
    return


@app.cell(hide_code=True)
def s3_4(mo):
    mo.md(r"""
    ## 3.4 · ✏️ Exercise 7 (⭐): a deep stack, with and without residual connections

    More layers give a larger receptive field. But a deep plain stack can fail to train: the gradient must go back through
    every layer, and it can become very small. A **residual connection** adds the input of a block to its output:

    $$\mathbf x \leftarrow \mathrm{ReLU}\big(\mathbf x + \mathrm{conv}_2(\mathrm{ReLU}(\mathrm{conv}_1(\mathbf x)))\big).$$

    So the gradient has a direct path through the addition. `DeepCNN` has a first convolution, then `n - 1` convolutions
    with 16 channels at the full 16 × 16 resolution, then global average pooling and a linear layer.

    Complete the residual branch of `forward`: for each pair of convolutions `(i, i + 1)`:

    1. `h` = conv `i`, ReLU, conv `i + 1` (no ReLU at the end).
    2. `x` = ReLU of `x + h`.

    The check then trains a stack of 16 convolutions three times without and three times with residual connections (10 epochs each, about 20 s).
    """)
    return


@app.cell
def ex7(F, nn, torch):
    # ✏️ YOUR TURN (optional): replace each `None`.
    class DeepCNN(nn.Module):
        def __init__(self, n=16, c=16, residual=False):
            super().__init__()
            self.first = nn.Conv2d(1, c, 3, padding=1)
            self.convs = nn.ModuleList([nn.Conv2d(c, c, 3, padding=1) for _ in range(n - 1)])
            self.residual = residual
            self.fc = nn.Linear(c, 3)

        def forward(self, x):
            x = F.relu(self.first(x))
            if not self.residual:
                for conv in self.convs:
                    x = F.relu(conv(x))
            else:
                for i in range(0, len(self.convs) - 1, 2):
                    h = None          # conv i, ReLU, conv i + 1
                    x = None          # add the input of the block, then ReLU
                if len(self.convs) % 2:                    # an odd number of convolutions: the last one is plain
                    x = F.relu(self.convs[-1](x))
            return self.fc(x.mean((2, 3)))

    _ = torch
    return (DeepCNN,)


@app.cell(hide_code=True)
def ex7_check(DeepCNN, PY, RefDeepCNN, TEP, TRP, ZP, checklist, fit_patches, mo, np, plt, safe, todo, torch):
    if todo(DeepCNN.forward):
        _out = checklist([], "Optional ⭐: complete the residual branch of `DeepCNN` in the cell above.")
    else:
        _x = torch.tensor(ZP[:8])[:, None]
        _items = []
        for _res in (False, True):
            torch.manual_seed(1)
            _ref = RefDeepCNN(6, 16, _res)
            _m, _e = safe(DeepCNN, 6, 16, _res)
            _y, _e2 = (None, _e) if _m is None else safe(lambda: (_m.load_state_dict(_ref.state_dict()), _m(_x))[1])
            with torch.no_grad():
                _ok = _y is not None and torch.allclose(_y, _ref(_x), atol=1e-5)
            _items.append((bool(_ok), f"6 convolutions, residual {_res}: the output is equal to the reference {_e2 or ''}"))
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _fig, _ax = plt.subplots(figsize=(7.5, 3.6))
            _txt = []
            _share = np.bincount(PY[TRP]) / TRP.sum()
            _ent = float(-np.sum(_share * np.log(_share)))
            for _res, _col in ((False, "tab:red"), (True, "tab:blue")):
                _fin = []
                for _sd in range(3):
                    _, _h = fit_patches(lambda: DeepCNN(16, 16, _res), ZP[TRP], PY[TRP], epochs=10, lr=1e-3, seed=_sd,
                                        X_test=ZP[TEP], y_test=PY[TEP])
                    _ax.plot(np.arange(1, 11), _h[:, 0], color=_col, label=("residual" if _res else "plain") if _sd == 0 else None)
                    _fin.append(_h[-1])
                _fin = np.array(_fin)
                _txt.append(f"| {'with' if _res else 'without'} residual connections | {', '.join(f'{v:.3f}' for v in _fin[:, 0])} | "
                            f"{', '.join(f'{100 * v:.1f} %' for v in _fin[:, 1])} |")
            _ax.axhline(_ent, color="k", ls=":", label=f"entropy of the class shares ({_ent:.3f})")
            _ax.set_xlabel("epoch")
            _ax.set_ylabel("training loss")
            _ax.legend(fontsize=8)
            _fig.tight_layout()
            _parts += [_fig, mo.md(
                "16 convolutions, 3 seeds each, 10 epochs.\n\n| stack | training loss after 10 epochs | accuracy on image B |\n|---|---|---|\n"
                + "\n".join(_txt) +
                f"\n\nA network that ignores its input and answers with the class shares has the loss {_ent:.3f}. "
                "From the lecture (40 epochs, 5 seeds on a GPU): the plain stack of 16 convolutions stayed at this loss in 4 of 5 seeds; "
                "with residual connections all 5 trained. Which seeds fail can differ between a CPU and a GPU.\n\n"
                "**Think:** a plain run that stays at the dotted line has learned nothing. Why is the gradient so small at the start? "
                "What does the residual connection give the gradient?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex7_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
                for i in range(0, len(self.convs) - 1, 2):
                    h = self.convs[i + 1](F.relu(self.convs[i](x)))
                    x = F.relu(x + h)
    ```
    - In a plain stack the gradient is a product of one factor per layer. Without normalisation layers and with the default
      initialisation of PyTorch, the product becomes very small, and the loss stays at the entropy of the class shares.
    - With `x + h` the derivative of the block is "1 + something": the gradient always has a path back to the first layers.
      This is the idea of ResNet (He et al., 2016), and the reason why networks with 100 layers can train.
    """)})
    return


@app.cell(hide_code=True)
def s4(mo):
    mo.md(r"""
    ---
    # Part 4 · U-Net: how do you get a label for every pixel?

    ## 4.1 · The pixel labels

    The patch task needs a column finder first. A **segmentation** network labels every pixel of the image directly.
    The labels come from the column table of Week 5: a disc of 70 pm radius around each labelled column is "substrate column"
    or "film column"; all other pixels are "background". Pixels near the image border and near candidates without a label have the
    value 255: "no label". The loss and the scores ignore them.
    """)
    return


@app.cell(hide_code=True)
def labels_plot(IMG, IMNAMES, ListedColormap, MASK, PCLASSES, mo, np, plt):
    _cm = ListedColormap(["#00000000", "tab:blue", "tab:orange"])
    _fig, _ax = plt.subplots(1, 4, figsize=(13, 3.6))
    for _i in range(4):
        _ax[_i].imshow(IMG[_i], cmap="gray")
        _m = np.where(MASK[_i] == 255, 0, MASK[_i])
        _ax[_i].imshow(np.ma.masked_equal(_m, 0), cmap=_cm, vmin=0, vmax=2, alpha=0.6, interpolation="nearest")
        _ax[_i].imshow(np.ma.masked_not_equal(MASK[_i], 255), cmap=ListedColormap(["red"]), alpha=0.15, interpolation="nearest")
        _ax[_i].set_title(f"image {IMNAMES[_i]}", fontsize=9)
        _ax[_i].set_xticks([])
        _ax[_i].set_yticks([])
        _ax[_i].grid(False)
    _fig.tight_layout()
    _all = np.concatenate([_m[_m != 255] for _m in MASK])
    _sh = [np.mean(_all == _c) for _c in range(3)]
    mo.vstack([_fig, mo.md(
        "Blue: substrate column, orange: film column, red tint: no label. "
        f"Of the {len(_all):,} labelled pixels of the four images, " +
        ", ".join(f"{100 * s:.1f} % are {n}" for s, n in zip(_sh, PCLASSES)) +
        ".\n\n**Think:** a network that answers \"background\" for every pixel is correct for "
        f"{100 * _sh[0]:.0f} % of the pixels. What does this mean for the pixel accuracy as a score?")])
    return


@app.cell(hide_code=True)
def s4_2(mo):
    mo.md(r"""
    ## 4.2 · ✏️ Exercise 8: the forward pass of a U-Net

    A U-Net has two paths. The **encoder** makes the image smaller and the receptive field larger (convolutions and pooling).
    The **decoder** makes it large again (`nn.ConvTranspose2d` with stride 2 doubles the size). The **skip connections**
    give the decoder the fine detail of the encoder at the same size. A skip connection is one `torch.cat` along the channels (`dim=1`).

    The U-Net of the lecture has the channels 16, 32, 64 and two levels of pooling; each `block` is two 3 × 3 convolutions with ReLU:

    | step | output shape for an input (N, 1, H, W) |
    |---|---|
    | `e1 = self.e1(x)` | (N, 16, H, W) |
    | `e2 = self.e2(pool(e1))` | (N, 32, H/2, W/2) |
    | `b = self.b(pool(e2))` | (N, 64, H/4, W/4) |
    | `self.u2(b)`: up-sampling | (N, 32, H/2, W/2) |
    | `c2` = `e2` and `self.u2(b)` joined along the channels; `d2 = self.d2(c2)` | (N, 64, …) → (N, 32, H/2, W/2) |
    | `c1` = `e1` and `self.u1(d2)` joined; `d1 = self.d1(c1)` | (N, 32, …) → (N, 16, H, W) |
    | `self.out(d1)`: conv 1 × 1, 16 → 3 | (N, 3, H, W): one logit per class and pixel |

    Write the two lines `c2` and `c1` with `torch.cat([..., ...], 1)`. Put the encoder map **first**, as the lecture network does.
    The check loads the weights of the lecture into your class and compares the logits with the lecture.
    """)
    return


@app.cell
def ex8(F, block, nn, torch):
    # ✏️ YOUR TURN: replace each `None`.
    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1, self.e2, self.b = block(1, 16), block(16, 32), block(32, 64)
            self.u2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.u1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.d2, self.d1 = block(64, 32), block(32, 16)
            self.out = nn.Conv2d(16, 3, 1)

        def forward(self, x):
            e1 = self.e1(x)
            e2 = self.e2(F.max_pool2d(e1, 2))
            b = self.b(F.max_pool2d(e2, 2))
            c2 = None                 # e2 and the up-sampled b, joined along the channels
            d2 = self.d2(c2)
            c1 = None                 # e1 and the up-sampled d2, joined along the channels
            d1 = self.d1(c1)
            return self.out(d1)

    _ = torch
    return (UNet,)


@app.cell(hide_code=True)
def ex8_check(IMG, NETS, UNet, checklist, mo, n_params, np, safe, set_unet_weights, todo, torch):
    if todo(UNet.forward):
        _out = checklist([], "Complete `forward` of the class `UNet` in the cell above.")
    else:
        _r0, _c0, _s = NETS["check"]["unet_window"]
        _x = torch.tensor(IMG[1][_r0:_r0 + _s, _c0:_c0 + _s])[None, None]
        _m = UNet()
        with torch.no_grad():
            _y, _e = safe(lambda: set_unet_weights(_m, NETS["unet"]["w"]["plain"])(_x).numpy())
        _ref = NETS["check"]["unet_logits"]
        _items = [(n_params(_m) == 116787, "116 787 parameters"),
                  (_y is not None and np.shape(_y) == (1, 3, 32, 32), f"a window of 32 × 32 pixels gives logits of shape (1, 3, 32, 32) {_e or ''}"),
                  (_y is not None and np.shape(_y) == (1, 3, 32, 32) and np.allclose(_y[0], _ref, atol=0.05),
                   "with the weights of the lecture, the logits are equal to the lecture (the encoder map first)")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _parts += [mo.md(f"Largest difference to the logits of the lecture: {np.abs(_y[0] - _ref).max():.3f} "
                             f"(the logits go up to {np.abs(_ref).max():.0f}; the lecture computed them on a GPU).\n\n"
                             "**Think:** the U-Net has only convolutions, pooling and up-sampling: no dense layer. "
                             "Why can it then take an image of any size (a multiple of 4 pixels)? "
                             "The U-Net has 20 times the parameters of the patch CNN. Where are most of them?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex8_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
            c2 = torch.cat([e2, self.u2(b)], 1)
            d2 = self.d2(c2)
            c1 = torch.cat([e1, self.u1(d2)], 1)
            d1 = self.d1(c1)
    ```
    The decoder block `d2` expects 64 input channels: 32 from the encoder and 32 from the up-sampling. With the other order the
    shapes are correct too, but the weights of the lecture then multiply the wrong channels. A network with the skip connections
    removed is an encoder-decoder: it must carry all detail through the bottom of 64 channels at a quarter of the resolution.
    """)})
    return


@app.cell(hide_code=True)
def s4_3(mo):
    mo.md(r"""
    ## 4.3 · ✏️ Exercise 9: random crops and the loss with "no label"

    The U-Net trains on random **crops** of the training images. The loss is the cross-entropy of every labelled pixel.
    `F.cross_entropy(logits, mask, ignore_index=255)` accepts logits of shape `(N, 3, H, W)` and a mask of shape `(N, H, W)`
    with the class of every pixel, and it leaves out the pixels with the value 255.

    1. Complete `random_crops(xs, ms, batch, crop, rng)`. Draw the random numbers in this order (the check uses the same order):
       - `i = rng.integers(len(xs))`: a random image;
       - `r = rng.integers(0, H - crop + 1)`, then `c = rng.integers(0, W - crop + 1)`: the top-left corner of the crop.

       A crop with less than 30 % labelled pixels is not used (given).
    2. Write `seg_loss(logits, mask)`.
    """)
    return


@app.cell
def ex9(F, np, torch):
    # ✏️ YOUR TURN: replace each `None`.
    def random_crops(xs, ms, batch, crop, rng):
        X, M = [], []
        while len(X) < batch:
            i = None                  # a random image index
            H, W = xs[i].shape
            r = None                  # random top row: 0 ... H - crop
            c = None                  # random left column: 0 ... W - crop
            xc, mc = xs[i][r:r + crop, c:c + crop], ms[i][r:r + crop, c:c + crop]
            if (mc != 255).mean() < 0.3:                   # too few labelled pixels: draw again
                continue
            X.append(xc)
            M.append(mc)
        return torch.tensor(np.stack(X))[:, None], torch.tensor(np.stack(M))   # (batch, 1, crop, crop), (batch, crop, crop)

    def seg_loss(logits, mask):
        return None                   # cross-entropy of all labelled pixels

    _ = F
    return random_crops, seg_loss


@app.cell(hide_code=True)
def ex9_check(IMG, MASK, checklist, mo, np, random_crops, ref_random_crops, ref_seg_loss, safe, seg_loss, todo, torch):
    if todo(random_crops, seg_loss):
        _out = checklist([], "Complete `random_crops` and `seg_loss` in the cell above.")
    else:
        _xs, _ms = [IMG[0], IMG[2], IMG[3]], [MASK[0], MASK[2], MASK[3]]
        _r, _e1 = safe(random_crops, _xs, _ms, 6, 48, np.random.default_rng(3))
        _rx, _rm = ref_random_crops(_xs, _ms, 6, 48, np.random.default_rng(3))
        torch.manual_seed(0)
        _z = torch.randn(6, 3, 48, 48)
        _l, _e2 = safe(seg_loss, _z, _rm)
        _z2 = _z.clone()
        _z2[:, :, _rm[0] == 255] = 100.0 if (_rm == 255).any() else 0.0    # change the logits of the pixels without a label
        _mm = _rm.clone()
        _mm[:, :24] = 255
        _l2, _ = safe(seg_loss, _z2, _rm)
        _l3, _ = safe(seg_loss, _z, _mm)
        _num = lambda v, w: v is not None and abs(float(v) - float(w)) < 1e-5
        _items = [(_r is not None and tuple(_r[0].shape) == (6, 1, 48, 48) and tuple(_r[1].shape) == (6, 48, 48),
                   f"`random_crops`: shapes (6, 1, 48, 48) and (6, 48, 48) {_e1 or ''}"),
                  (_r is not None and torch.equal(_r[0], _rx) and torch.equal(_r[1], _rm), "`random_crops`: equal to the reference (same random numbers)"),
                  (_num(_l, ref_seg_loss(_z, _rm)), f"`seg_loss` is equal to the reference {_e2 or ''}"),
                  (_num(_l2, ref_seg_loss(_z2, _rm)) and _num(_l3, ref_seg_loss(_z, _mm)),
                   "`seg_loss` ignores the pixels with the value 255")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _parts += [mo.md(f"Random logits give the loss {float(_l):.3f}. Labelled pixels in the six crops: "
                             f"{100 * float((_rm != 255).float().mean()):.0f} %.\n\n"
                             "**Think:** why does the network not need to see the whole image during training? "
                             "What sets a lower limit for the size of a crop?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex9_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def random_crops(xs, ms, batch, crop, rng):
        X, M = [], []
        while len(X) < batch:
            i = rng.integers(len(xs))
            H, W = xs[i].shape
            r = rng.integers(0, H - crop + 1)
            c = rng.integers(0, W - crop + 1)
            ...

    def seg_loss(logits, mask):
        return F.cross_entropy(logits, mask, ignore_index=255)
    ```
    A convolutional network computes each output pixel from its receptive field only. So a crop is a good training example
    for all pixels that are far enough from its border. The crop must be clearly larger than the receptive field (here 32 pixels).
    """)})
    return


@app.cell(hide_code=True)
def s4_4(mo):
    mo.md(r"""
    ## 4.4 · Train the U-Net on images A, C, D

    The next cell trains a U-Net on the images A, C and D: 1 000 steps of Adam, 8 random crops of 96 × 96 pixels per step.
    This is a short version of the lecture training (1 500 steps with 16 crops of 128 × 128 pixels on a GPU), and it takes about 30 s on a CPU.
    Then it predicts every pixel of the new image B.
    """)
    return


@app.cell
def train_unet(IMG, MASK, RefUNet, fit_unet, predict_image, seg_scores, torch):
    torch.manual_seed(0)
    UNET_SHORT = RefUNet()
    H_UNET = fit_unet(UNET_SHORT, [IMG[0], IMG[2], IMG[3]], [MASK[0], MASK[2], MASK[3]], steps=1000, crop=96, batch=8)
    S_SHORT = seg_scores(predict_image(UNET_SHORT, IMG[1]), MASK[1])
    print(f"short training, image B: pixel accuracy {S_SHORT['acc']:.4f}; IoU substrate {S_SHORT['iou_sub']:.3f}, film {S_SHORT['iou_film']:.3f}")
    return H_UNET, S_SHORT, UNET_SHORT


@app.cell(hide_code=True)
def unet_choice_cell(mo):
    unet_choice = mo.ui.radio(["the U-Net of the lecture", "your short training"], value="the U-Net of the lecture",
                              label="U-Net for Parts 4.5 to 6")
    mo.vstack([mo.md("The lecture network has the same architecture and was trained longer on the same three images. "
                     "Parts 5 and 6 use the network that you select here. The text there gives the numbers of the lecture network."),
               unet_choice])
    return (unet_choice,)


@app.cell
def unet_sel(IMG, NETS, RefUNet, UNET_SHORT, predict_image, set_unet_weights, unet_choice):
    UNET_LECT = set_unet_weights(RefUNet(), NETS["unet"]["w"]["plain"])        # trained without augmentation
    UNET_AUG = set_unet_weights(RefUNet(), NETS["unet"]["w"]["aug"])           # trained with rotations and random intensities
    UNET = UNET_LECT if unet_choice.value == "the U-Net of the lecture" else UNET_SHORT
    PROB_B = predict_image(UNET, IMG[1])                                        # (3, H, W) probabilities for image B
    return PROB_B, UNET, UNET_AUG


@app.cell(hide_code=True)
def unet_plot(H_UNET, IMG, ListedColormap, MASK, PROB_B, S_SHORT, mo, np, plt, unet_choice):
    _cm = ListedColormap(["0.15", "tab:blue", "tab:orange"])
    _fig, _ax = plt.subplots(1, 5, figsize=(14, 3.3), gridspec_kw={"width_ratios": [1.2, 1, 1, 1, 1]})
    _ax[0].plot(np.convolve(H_UNET, np.ones(25) / 25, "valid"))
    _ax[0].set_yscale("log")
    _ax[0].set_xlabel("step")
    _ax[0].set_title("loss of the short training (mean of 25 steps)", fontsize=8)
    _sl = np.s_[100:300, 100:300]
    _m = MASK[1][_sl]
    _ax[1].imshow(IMG[1][_sl], cmap="gray")
    _ax[1].set_title("image B (part, 4 nm)", fontsize=9)
    _ax[2].imshow(np.where(_m == 255, 0, _m), cmap=_cm, vmin=0, vmax=2, interpolation="nearest")
    _ax[2].set_title("label", fontsize=9)
    _ax[3].imshow(PROB_B.argmax(0)[_sl], cmap=_cm, vmin=0, vmax=2, interpolation="nearest")
    _ax[3].set_title("prediction (largest probability)", fontsize=9)
    _ax[4].imshow(PROB_B[2][_sl], cmap="magma", vmin=0, vmax=1)
    _ax[4].set_title("probability of \"film column\"", fontsize=9)
    for _a in _ax[1:]:
        _a.set_xticks([])
        _a.set_yticks([])
        _a.grid(False)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        f"Selected network: **{unet_choice.value}**. Your short training reaches IoU {S_SHORT['iou_sub']:.2f} (substrate) and "
        f"{S_SHORT['iou_film']:.2f} (film) on image B; the lecture network 0.93 and 0.69. "
        "Part 5 defines IoU.\n\n"
        "**Think:** look at the film region. Where is the network not sure (a probability near 0.5)?")])
    return


@app.cell(hide_code=True)
def s5(mo):
    mo.md(r"""
    ---
    # Part 5 · Validate: how good is the U-Net on a new image?

    ## 5.1 · ✏️ Exercise 10: IoU and Dice

    The pixel accuracy counts all pixels, and 91 % of them are background. Two scores look at one class $c$ only.
    Let $P$ be the set of pixels predicted as $c$, and $T$ the set of pixels labelled $c$:

    $$\mathrm{IoU} = \frac{|P \cap T|}{|P \cup T|}, \qquad \mathrm{Dice} = \frac{2\,|P \cap T|}{|P| + |T|}.$$

    Both are 1 for a perfect prediction and 0 if no pixel is correct. Write `iou(pred, mask, c)` and `dice(pred, mask, c)`.
    `pred` and `mask` are integer arrays of the same shape. Leave out the pixels where `mask` is 255.
    """)
    return


@app.cell
def ex10(np):
    # ✏️ YOUR TURN: replace each `None`.
    def iou(pred, mask, c):
        v = mask != 255                          # only labelled pixels
        p, t = pred[v] == c, mask[v] == c        # boolean arrays: predicted c, labelled c
        inter = None                  # number of pixels in both
        union = None                  # number of pixels in one or both
        return float(inter / union)

    def dice(pred, mask, c):
        v = mask != 255
        p, t = pred[v] == c, mask[v] == c
        return None                   # 2 |P and T| / (|P| + |T|)

    _ = np
    return dice, iou


@app.cell(hide_code=True)
def ex10_check(MASK, NETS, PCLASSES, PROB_B, checklist, dice, iou, mo, np, ref_dice, ref_iou, safe, todo):
    if todo(iou, dice):
        _out = checklist([], "Write `iou` and `dice` in the cell above.")
    else:
        _pred = PROB_B.argmax(0)
        _m = MASK[1]
        _a = np.array([[0, 1, 1], [2, 2, 255]])
        _b = np.array([[0, 1, 2], [2, 1, 1]])
        _i, _e1 = safe(iou, _b, _a, 1)
        _d, _e2 = safe(dice, _b, _a, 1)
        _ib, _ = safe(iou, _pred, _m, 2)
        _db, _ = safe(dice, _pred, _m, 2)
        _num = lambda v, w: v is not None and abs(float(v) - w) < 1e-9
        _items = [(_num(_i, 1 / 3) and _num(_d, 0.5), f"a small example: IoU 1/3, Dice 1/2 (the pixel with 255 is left out) {_e1 or _e2 or ''}"),
                  (_num(_ib, ref_iou(_pred, _m, 2)) and _num(_db, ref_dice(_pred, _m, 2)), "film class of image B: equal to the reference"),
                  (_num(safe(iou, _m, _m, 1)[0], 1.0), "the label compared with itself: IoU 1")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _v = _m != 255
            _acc, _bg = np.mean(_pred[_v] == _m[_v]), np.mean(_m[_v] == 0)
            _rows = "\n".join(f"| {PCLASSES[c]} | {iou(_pred, _m, c):.3f} | {dice(_pred, _m, c):.3f} |" for c in (1, 2))
            _ce = NETS["unet"]["ce"]["mean"]
            _parts += [mo.md(
                f"Image B, selected U-Net: pixel accuracy **{100 * _acc:.1f} %**; the answer \"all background\" gives {100 * _bg:.1f} %.\n\n"
                "| class | IoU | Dice |\n|---|---|---|\n" + _rows +
                f"\n| answer \"all background\" | 0 | 0 |\n\n"
                f"From the lecture, leave one image out (4 folds, 3 seeds): pixel accuracy {100 * _ce['acc']:.1f} % "
                f"(\"all background\" {100 * _ce['acc_bg']:.1f} %); IoU substrate {_ce['iou_sub']:.2f}, film {_ce['iou_film']:.2f}.\n\n"
                "**Think:** the pixel accuracy and the answer \"all background\" differ by only some points. Which score shows "
                "that the film class is much harder than the substrate class? Dice is always at least as large as IoU. Why?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex10_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def iou(pred, mask, c):
        v = mask != 255
        p, t = pred[v] == c, mask[v] == c
        inter = np.sum(p & t)
        union = np.sum(p | t)
        return float(inter / union)

    def dice(pred, mask, c):
        v = mask != 255
        p, t = pred[v] == c, mask[v] == c
        return float(2 * np.sum(p & t) / (np.sum(p) + np.sum(t)))
    ```
    Dice = 2 IoU / (1 + IoU), so the two scores give the same ranking. Neither counts the true background pixels:
    a large class cannot make a small class look good. Report IoU or Dice for each class, not one pixel accuracy.
    """)})
    return


@app.cell(hide_code=True)
def s5_2(mo):
    mo.md(r"""
    ## 5.2 · The threshold of the film class

    The prediction above takes the class with the largest probability. You can also call a pixel "film column" when
    its film probability is larger than a threshold $t$. The next cell changes $t$ and measures the film IoU on image B.
    """)
    return


@app.cell(hide_code=True)
def threshold_plot(MASK, PROB_B, mo, np, plt, ref_iou):
    _m = MASK[1]
    _ts = np.linspace(0.05, 0.95, 19)
    _arg = PROB_B.argmax(0)
    _io = []
    for _t in _ts:
        _p = np.where(PROB_B[2] > _t, 2, np.where(_arg == 2, 0, _arg))
        _io.append(ref_iou(_p, _m, 2))
    _k = int(np.argmax(_io))
    _fig, _ax = plt.subplots(figsize=(6.4, 3.3))
    _ax.plot(_ts, _io, "o-")
    _ax.axhline(ref_iou(_arg, _m, 2), color="k", ls=":", label="largest probability")
    _ax.set_xlabel("threshold t of the film probability")
    _ax.set_ylabel("film IoU on image B")
    _ax.legend(fontsize=8)
    _fig.tight_layout()
    mo.hstack([_fig, mo.md(f"Film IoU with the largest probability: {ref_iou(_arg, _m, 2):.3f}. "
                           f"The best threshold on image B is t = {_ts[_k]:.2f} (IoU {_io[_k]:.3f}).\n\n"
                           "**Think:** you selected t with image B. Can you now report the IoU at this t as the score on a new image? "
                           "Which image must select t?")], widths=[1.3, 1])
    return


@app.cell(hide_code=True)
def s5_3(mo):
    mo.md(r"""
    ## 5.3 · ✏️ Exercise 11: the class of every candidate, and the ladder of Weeks 5 and 6

    The U-Net gives a probability map. To compare it with the models of Weeks 5 and 6, give each candidate of the
    column finder one class: the pixel class with the largest **mean probability** in a disc of radius 3.5 pixels (70 pm) around the candidate.
    The pixel class "background" becomes the candidate class "no column".

    Complete `column_classes(prob, pos, r)`. The disc is given: `yy`, `xx` are the pixels of the disc around one candidate.

    1. `mean_p` = the mean of `prob[:, yy, xx]` over the pixels: 3 numbers.
    2. `k_best` = the index of the largest of them.

    `PIX2COL[k_best]` then gives the candidate class (background → 2, substrate → 0, film → 1).
    """)
    return


@app.cell
def ex11(PIX2COL, np):
    # ✏️ YOUR TURN: replace each `None`.
    def column_classes(prob, pos, r=3.5):
        H, W = prob.shape[1:]
        k = int(np.ceil(r))
        dy, dx = np.mgrid[-k:k + 1, -k:k + 1]
        out = []
        for py, px in pos:
            iy, ix = int(round(py)), int(round(px))
            sel = (dy + iy - py) ** 2 + (dx + ix - px) ** 2 <= r * r
            yy, xx = np.clip(dy[sel] + iy, 0, H - 1), np.clip(dx[sel] + ix, 0, W - 1)
            mean_p = None             # (3,) the mean probability of each pixel class in the disc
            k_best = None             # the pixel class with the largest mean probability
            out.append(PIX2COL[k_best])
        return np.array(out)

    return (column_classes,)


@app.cell(hide_code=True)
def ex11_check(CCLASSES, CPOS, CY, NETS, PROB_B, checklist, column_classes, mo, np, ref_column_classes, safe, todo):
    if todo(column_classes):
        _out = checklist([], "Complete `column_classes` in the cell above.")
    else:
        _lab = CY[1] >= 0
        _pos, _y = CPOS[1][_lab], CY[1][_lab]
        _c, _e = safe(column_classes, PROB_B, _pos)
        _rc = ref_column_classes(PROB_B, _pos)
        _items = [(_c is not None and np.shape(_c) == (len(_y),), f"one class for each of the {len(_y)} labelled candidates of image B {_e or ''}"),
                  (_c is not None and np.array_equal(_c, _rc), "equal to the reference")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _acc = np.mean(_c == _y)
            _conf = "\n".join(f"| {CCLASSES[a]} | " + " | ".join(str(int(np.sum((_y == a) & (_c == b)))) for b in range(3)) + " |" for a in range(3))
            _lad = "\n".join(f"| {r['model']} | {r['input']} | {100 * r['image']:.1f} % |" for r in NETS["ladder"])
            _parts += [mo.md(
                f"Selected U-Net, candidates of image B: **{100 * _acc:.1f} %** correct (the lecture network: 92.1 %).\n\n"
                "| true class \\ U-Net | substrate column | film column | no column |\n|---|---|---|---|\n" + _conf +
                "\n\n**The ladder of Weeks 5 to 7**, leave one image out, all 1 934 candidates (from the lecture):\n\n"
                "| model | input | new image |\n|---|---|---|\n" + _lad +
                "\n\nThe U-Net row pools the four folds of the lecture (3 seeds). The U-Net never saw the column finder, "
                "and it was trained for a different task: a label for every pixel.\n\n"
                "**Think:** the U-Net is behind the patch models on this table. Is the table fair to the U-Net? "
                "Which errors in the confusion matrix are the most frequent, and why are they hard?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex11_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
            mean_p = prob[:, yy, xx].mean(1)
            k_best = int(mean_p.argmax())
    ```
    - The patch models get the position of each candidate from the column finder, and they answer only the class question.
      The U-Net must also find the columns. So the table compares models with different tasks.
    - Most errors are between "film column" and "no column": a weak film column and a bright noise maximum in the
      amorphous layer look similar in a small neighbourhood.
    """)})
    return


@app.cell(hide_code=True)
def s6(mo):
    mo.md(r"""
    ---
    # Part 6 · Explain: which pixels does the U-Net use, and where does it fail?

    ## 6.1 · ✏️ Exercise 12: gradient saliency

    Which input pixels change the output at one pixel most? The gradient of the output logit with respect to the input image
    answers this for small changes. PyTorch gives it with three lines:

    1. Make the input a tensor that records gradients: `xi = torch.tensor(win)[None, None].requires_grad_(True)` (given).
    2. `z` = the logit of class `cls` at pixel `(r, c)`: `model(xi)[0, cls, r, c]`.
    3. `z.backward()`; then `xi.grad` holds the gradient (given in the return line).

    Complete `saliency(model, win, cls, r, c)`. `win` is a window of 64 × 64 pixels of image B.
    """)
    return


@app.cell
def ex12(torch):
    # ✏️ YOUR TURN: replace each `None`.
    def saliency(model, win, cls, r, c):
        model.eval()
        xi = torch.tensor(win, dtype=torch.float32)[None, None].requires_grad_(True)
        z = None                      # one number: the logit of class cls at pixel (r, c)
        z.backward()
        return xi.grad[0, 0].abs().numpy()

    return (saliency,)


@app.cell
def targets(CPOS, CY, IMG, PROB_B, np):
    # Three targets in image B, away from the border: one candidate of each class that the selected U-Net labels correctly.
    _n = IMG[1].shape[0]
    _rng = np.random.default_rng(3)
    _pix = lambda j: (int(round(CPOS[1][j][0])), int(round(CPOS[1][j][1])))
    TARGETS = []
    for _c in (0, 1, 2):
        _ok = [j for j in range(len(CY[1])) if CY[1][j] == _c and np.all((CPOS[1][j] > 36) & (CPOS[1][j] < _n - 36))
               and PROB_B[(1, 2, 0)[_c]][_pix(j)] > 0.5]
        _j = int(_rng.choice(_ok))
        TARGETS.append((int(round(CPOS[1][_j][0])), int(round(CPOS[1][_j][1])), _c))
    HALF = 32
    return HALF, TARGETS


@app.cell(hide_code=True)
def ex12_check(CCLASSES, HALF, IMG, RefUNet, TARGETS, UNET, checklist, mo, np, plt, ref_saliency, safe, saliency,
               todo, torch):
    if todo(saliency):
        _out = checklist([], "Complete `saliency` in the cell above.")
    else:
        _r0, _c0, _ = TARGETS[1]
        _win = IMG[1][_r0 - HALF:_r0 + HALF, _c0 - HALF:_c0 + HALF]
        _s, _e = safe(saliency, UNET, _win, 2, HALF, HALF)
        _items = [(_s is not None and np.shape(_s) == (64, 64), f"one number for each pixel of the window {_e or ''}"),
                  (_s is not None and np.allclose(_s, ref_saliency(UNET, _win, 2, HALF, HALF), atol=1e-6), "equal to the reference")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            torch.manual_seed(5)
            _rand = RefUNet()
            _yy, _xx = np.mgrid[-HALF:HALF, -HALF:HALF]
            _rr = np.hypot(_yy, _xx)
            _fig, _ax = plt.subplots(2, 4, figsize=(11, 5.6))
            _share = {"trained": [], "random": []}
            for _k, (_r, _c, _cls) in enumerate(TARGETS):
                _w = IMG[1][_r - HALF:_r + HALF, _c - HALF:_c + HALF]
                _sc = 2 if _cls == 2 else _cls + 1          # substrate -> logit 1, film -> 2, no column -> the film logit
                _ax[0, _k].imshow(_w, cmap="gray")
                _ax[0, _k].plot(HALF, HALF, "r+", ms=10)
                _ax[0, _k].set_title(CCLASSES[_cls], fontsize=9)
                _st = saliency(UNET, _w, _sc, HALF, HALF)
                _ax[1, _k].imshow(_st, cmap="magma")
                _ax[1, _k].set_title("saliency, trained U-Net", fontsize=8)
                for _n, _m in (("trained", UNET), ("random", _rand)):
                    _q = saliency(_m, _w, _sc, HALF, HALF) ** 2
                    _share[_n].append([_q[_rr <= rad].sum() / _q.sum() for rad in (4, 10)])
                if _k == 1:
                    _ax[0, 3].imshow(saliency(_rand, _w, _sc, HALF, HALF), cmap="magma")
                    _ax[0, 3].set_title("film target, random U-Net", fontsize=8)
            _ax[1, 3].axis("off")
            for _a in _ax.ravel():
                _a.set_xticks([])
                _a.set_yticks([])
                _a.grid(False)
            _fig.tight_layout()
            _t, _rd = np.mean(_share["trained"], 0), np.mean(_share["random"], 0)
            _parts += [_fig, mo.md(
                "Share of the squared gradient within 4 pixels (80 pm) and 10 pixels (200 pm) of the target, mean of the three targets:\n\n"
                f"| network | within 80 pm | within 200 pm |\n|---|---|---|\n| selected U-Net | {_t[0]:.2f} | {_t[1]:.2f} |\n"
                f"| U-Net with random weights | {_rd[0]:.2f} | {_rd[1]:.2f} |\n\n"
                "From the lecture (26 targets): trained U-Net 0.45 and 0.86; random U-Net 0.95 and 1.00.\n\n"
                "**Think:** the random network also gives a map that looks like a spot at the target. What does this "
                "sanity check tell you about a saliency map that you cannot compare with anything? "
                "The trained network uses pixels up to about 200 pm away. Which structures are there?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex12_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def saliency(model, win, cls, r, c):
        model.eval()
        xi = torch.tensor(win, dtype=torch.float32)[None, None].requires_grad_(True)
        z = model(xi)[0, cls, r, c]
        z.backward()
        return xi.grad[0, 0].abs().numpy()
    ```
    The gradient is a **local** explanation: it says what a very small change of each pixel does. It is noisy, and part of its
    shape comes from the architecture alone (the random network). Always compare it with a control, such as a random network
    or another explanation (occlusion, below).
    """)})
    return


@app.cell(hide_code=True)
def s6_2(mo):
    mo.md(r"""
    ## 6.2 · Occlusion: cover a region and measure the change

    Occlusion makes a large change: it covers a square of 5 × 5 pixels with the mean value of the window, and it measures how much
    the film **logit** at the target falls. The cell moves the square over all positions within ±24 pixels of the film target.
    The cell uses the logit and not the probability: a probability near 1 hardly changes, even when the logit falls a lot.
    """)
    return


@app.cell
def occlusion(HALF, IMG, F, PX_PM, TARGETS, UNET, mo, np, plt, torch):
    _r, _c, _ = TARGETS[1]
    _win = torch.tensor(IMG[1][_r - HALF:_r + HALF, _c - HALF:_c + HALF])
    _offs = list(range(-24, 25, 2))
    _batch = []
    for _dy in _offs:
        for _dx in _offs:
            _w = _win.clone()
            _y0, _x0 = HALF + _dy - 2, HALF + _dx - 2
            _w[max(0, _y0):_y0 + 5, max(0, _x0):_x0 + 5] = _win.mean()
            _batch.append(_w)
    with torch.no_grad():
        _z0 = UNET(_win[None, None])
        _p0 = F.softmax(_z0, 1)[0, 2, HALF, HALF].item()
        _zb = UNET(torch.stack(_batch)[:, None])
        _pb = F.softmax(_zb, 1)[:, 2, HALF, HALF].numpy()
    OCC = (_z0[0, 2, HALF, HALF].item() - _zb[:, 2, HALF, HALF].numpy()).reshape(len(_offs), len(_offs))
    _yy, _xx = np.meshgrid(_offs, _offs, indexing="ij")
    _far = np.hypot(_yy, _xx) * PX_PM > 280
    _fig, _ax = plt.subplots(1, 2, figsize=(8, 3.8))
    _ax[0].imshow(_win.numpy(), cmap="gray")
    _ax[0].plot(HALF, HALF, "r+", ms=10)
    _ax[0].set_title("film target (window of 64 × 64 pixels)", fontsize=9)
    _v = np.abs(OCC).max()
    _im = _ax[1].imshow(OCC, cmap="RdBu_r", vmin=-_v, vmax=_v, extent=[-24 * PX_PM, 24 * PX_PM, 24 * PX_PM, -24 * PX_PM])
    _ax[1].set_xlabel("position of the square (pm)")
    _ax[1].set_title("fall of the film logit", fontsize=9)
    plt.colorbar(_im, ax=_ax[1], fraction=0.046)
    for _a in _ax:
        _a.grid(False)
    _ax[0].set_xticks([])
    _ax[0].set_yticks([])
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"Film probability at the target without a square: {_p0:.2f}. "
                           f"The film logit falls by up to {OCC.max():.1f} when the square covers the target, and by up to "
                           f"{OCC[_far].max():.1f} when it covers a place farther than 280 pm. The largest fall of the probability is {(_p0 - _pb).max():.2f}. "
                           "From the lecture (12 film targets, probability): it falls by 0.37 on average when the square covers the target, "
                           "and by at most 0.04 when it covers a place farther than 280 pm.\n\n"
                           "**Think:** occlusion and saliency answer different questions. Which one tests a large change, "
                           "and which one a very small change? Does the grey square itself create a new structure?")])
    return


@app.cell(hide_code=True)
def s6_3(mo):
    mo.md(r"""
    ## 6.3 · ✏️ Exercise 13: an intervention: an intensity ramp

    A test image from the same session as the training images cannot show a shortcut that all of these images share.
    An **intervention** changes one property of the input on purpose and measures the effect.
    Here the property is a slow change of the background intensity across the image (as from a thickness gradient or a
    detector offset): add a linear ramp along x, then standardise the image again, as the data pipeline does.

    Write `add_ramp(x, a)`:

    1. `v` = `x + a * xx`, where `xx` goes from −1 at the left to +1 at the right (given).
    2. Return `v` standardised again: subtract its mean and divide by its standard deviation.

    The check then measures the IoU on image B for ramps from −2 to +2 (in units of the standard deviation of the image),
    for the selected U-Net and for the lecture U-Net that was trained with random intensities.
    """)
    return


@app.cell
def ex13(np):
    # ✏️ YOUR TURN: replace each `None`.
    def add_ramp(x, a):
        xx = np.linspace(-1, 1, x.shape[1])[None, :]   # -1 at the left, +1 at the right
        v = None                      # the image plus a times the ramp
        return None                   # v standardised again (mean 0, standard deviation 1), as float32

    return (add_ramp,)


@app.cell(hide_code=True)
def ex13_check(IMG, MASK, UNET, UNET_AUG, add_ramp, checklist, mo, np, plt, predict_image, ref_add_ramp, safe, seg_scores,
               todo, unet_choice):
    if todo(add_ramp):
        _out = checklist([], "Write `add_ramp` in the cell above.")
    else:
        _x = IMG[1]
        _r, _e = safe(add_ramp, _x, 1.0)
        _r0, _ = safe(add_ramp, _x, 0.0)
        _items = [(_r is not None and np.allclose(_r, ref_add_ramp(_x, 1.0), atol=1e-5), f"equal to the reference for a = 1 {_e or ''}"),
                  (_r0 is not None and abs(float(np.mean(_r0))) < 1e-4 and abs(float(np.std(_r0)) - 1) < 1e-4,
                   "for a = 0: the image standardised again (mean 0, standard deviation 1)")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _ramps = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]
            _res = {n: [seg_scores(predict_image(m, add_ramp(_x, a)), MASK[1]) for a in _ramps]
                    for n, m in (("selected U-Net", UNET), ("U-Net trained with random intensities (lecture)", UNET_AUG))}
            _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
            _ax[0].imshow(add_ramp(_x, 1.5), cmap="gray")
            _ax[0].set_title("image B with a ramp a = +1.5", fontsize=9)
            _ax[0].set_xticks([])
            _ax[0].set_yticks([])
            _ax[0].grid(False)
            for _n, _s in _res.items():
                _ax[1].plot(_ramps, [q["miou"] for q in _s], "o-", label=_n)
                _ax[2].plot(_ramps, [q["iou_film"] for q in _s], "o-", label=_n)
            _ax[1].set_ylabel("mean IoU on image B")
            _ax[2].set_ylabel("film IoU on image B")
            for _a in _ax[1:]:
                _a.set_xlabel("amplitude a of the ramp")
            _ax[2].legend(fontsize=7)
            _fig.tight_layout()
            _k0, _k15 = _ramps.index(0), _ramps.index(1.5)
            _rows = "\n".join(f"| {n} | {s[_k0]['miou']:.2f} | **{s[_k15]['miou']:.2f}** | {s[_k0]['iou_film']:.2f} | {s[_k15]['iou_film']:.2f} |"
                              for n, s in _res.items())
            _parts += [_fig, mo.md(
                "| network | mean IoU, a = 0 | mean IoU, a = +1.5 | film IoU, a = 0 | film IoU, a = +1.5 |\n|---|---|---|---|---|\n" + _rows +
                f"\n\nSelected: {unet_choice.value}. From the lecture: the plain U-Net falls from a mean IoU of 0.81 to 0.44 at a = +1.5 "
                "(film IoU 0.69 → 0.23); the U-Net trained with random gain, offset and ramp goes from 0.83 to 0.82.\n\n"
                "**Think:** the test score on image B (a = 0) did not show this weakness. Why not? "
                "Which property of the image does the plain U-Net use to find the film? "
                "Is a falling score under a ramp a property of the network or of the data it saw?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex13_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def add_ramp(x, a):
        xx = np.linspace(-1, 1, x.shape[1])[None, :]
        v = x + a * xx
        return ((v - v.mean()) / v.std()).astype(np.float32)
    ```
    - All training images and image B were recorded with the same kind of background. So a test on image B cannot find
      a dependence on the background level: the shortcut works on the test image too.
    - The intervention changes only the background, and the score falls. So the plain network uses the local intensity level,
      not only the shape of the columns.
    - Training with random intensities (Week 8: augmentation) removes the dependence. It is a property of the training data, not of the architecture.
    """)})
    return


@app.cell(hide_code=True)
def s6_4(mo):
    mo.md(r"""
    ## 6.4 · ✏️ Exercise 14 (⭐): augment the intensity, and train again

    The lecture network `UNET_AUG` saw a random gain, offset and ramp on every training crop. Write this augmentation
    for one crop `xc` (a square NumPy array). Draw the random numbers in this order (the check uses the same order):

    1. `t = rng.uniform(0, 2π)`: the direction of the ramp (given).
    2. `gain = exp(rng.normal(0, 0.25))`.
    3. `offset = rng.normal(0, 0.5)`.
    4. `slope = rng.normal(0, 0.5)`.

    The return line is given. The check then trains the lecture network further for 300 steps (about 10 s) with your
    augmentation, and repeats the ramp test.
    """)
    return


@app.cell
def ex14(np):
    # ✏️ YOUR TURN (optional): replace each `None`.
    def random_intensity(xc, rng):
        n = xc.shape[0]
        yy, xx = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
        t = rng.uniform(0, 2 * np.pi)
        gain = None                   # exp of a normal number with standard deviation 0.25
        offset = None                 # a normal number with standard deviation 0.5
        slope = None                  # a normal number with standard deviation 0.5
        return (gain * xc + offset + slope * (np.cos(t) * xx + np.sin(t) * yy)).astype(np.float32)

    return (random_intensity,)


@app.cell(hide_code=True)
def ex14_check(IMG, MASK, NETS, RefUNet, add_ramp, checklist, fit_unet, mo, np, predict_image, random_intensity,
               ref_add_ramp, ref_random_intensity, safe, seg_scores, set_unet_weights, todo):
    if todo(random_intensity):
        _out = checklist([], "Optional ⭐: write `random_intensity` in the cell above.")
    else:
        _xc = IMG[0][100:164, 100:164]
        _r, _e = safe(random_intensity, _xc, np.random.default_rng(4))
        _items = [(_r is not None and np.allclose(_r, ref_random_intensity(_xc, np.random.default_rng(4)), atol=1e-5),
                   f"equal to the reference (same random numbers) {_e or ''}")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _ramp = add_ramp if not todo(add_ramp) else ref_add_ramp
            _m = set_unet_weights(RefUNet(), NETS["unet"]["w"]["plain"])
            fit_unet(_m, [IMG[0], IMG[2], IMG[3]], [MASK[0], MASK[2], MASK[3]], steps=300, crop=64, batch=8, lr=1e-3,
                     augment=random_intensity)
            _base = set_unet_weights(RefUNet(), NETS["unet"]["w"]["plain"])
            _rows = []
            for _a in (0.0, 1.5, -1.5, 2.0):
                _s0 = seg_scores(predict_image(_base, _ramp(IMG[1], _a)), MASK[1])
                _s1 = seg_scores(predict_image(_m, _ramp(IMG[1], _a)), MASK[1])
                _rows.append(f"| {_a:+.1f} | {_s0['miou']:.2f} | **{_s1['miou']:.2f}** | {_s0['iou_film']:.2f} | {_s1['iou_film']:.2f} |")
            _parts += [mo.md(
                "| ramp a | mean IoU, lecture U-Net | mean IoU, + 300 steps with your augmentation | film IoU, before | film IoU, after |\n|---|---|---|---|---|\n"
                + "\n".join(_rows) +
                "\n\nThe lecture network trained with this augmentation from the start (6 000 steps) keeps a mean IoU of 0.81 to 0.83 for all ramps "
                "from −2 to +2.\n\n"
                "**Think:** the augmentation covers ramps with a standard deviation of 0.5. What do you expect for a ramp of 4? "
                "Which other changes of a real microscope would you add (Week 8)?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex14_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def random_intensity(xc, rng):
        n = xc.shape[0]
        yy, xx = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")
        t = rng.uniform(0, 2 * np.pi)
        gain = np.exp(rng.normal(0, 0.25))
        offset = rng.normal(0, 0.5)
        slope = rng.normal(0, 0.5)
        return (gain * xc + offset + slope * (np.cos(t) * xx + np.sin(t) * yy)).astype(np.float32)
    ```
    The augmentation tells the network: "the background level carries no information". Like the rotations of Week 6,
    it teaches this only inside the range that you show. The intervention of Exercise 13 is the test of it.
    """)})
    return


@app.cell(hide_code=True)
def summary(mo):
    mo.md(r"""
    ---
    ## What you learned

    1. A convolution uses the same small kernel at every position, so it needs few parameters and it is equivariant to a shift.
    2. Pooling and depth make the receptive field larger; global average pooling makes the answer almost invariant to a shift, and residual connections make a deep stack trainable.
    3. A U-Net gives a label for every pixel: the encoder collects context, the decoder and the skip connections give back the detail.
    4. With 91 % background pixels the pixel accuracy says little; report IoU or Dice for each class, measured on a new image.
    5. A good test score does not prove that a network uses the correct features: compare saliency with a control, and test with an intervention.

    **Next: Unit 8, *Small data*.** Four labelled images are few. Week 8 shows three ways to get more out of them:
    augmentation, transfer learning and self-supervision.
    """)
    return


@app.cell(hide_code=True)
def refs(mo):
    mo.md(r"""
    ---
    ## References

    **Data**

    - G. Hollyer, E. Stach, *STEM-Bank-26*, arXiv:2610.36086 (2026), CC BY 4.0: folder `SFO_LAO`,
      HAADF-STEM images of one oxide film on LaAlO₃ (JEOL, 200 kV).
    - The images on the 20 pm grid and the pixel labels come from `07_cnns_for_microscopy/xp/prep/make_images.py`, the networks and
      the numbers of the lecture from `07_cnns_for_microscopy/xp/prep/make_nets.py`, all in the course repository.
      The labels come from the column table of Week 5.

    **Methods**

    - Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, *Gradient-based learning applied to document recognition*, Proc. IEEE **86**, 2278 (1998).
    - O. Ronneberger, P. Fischer, T. Brox, *U-Net: convolutional networks for biomedical image segmentation*, MICCAI (2015).
    - K. He, X. Zhang, S. Ren, J. Sun, *Deep residual learning for image recognition*, CVPR (2016).
    - K. Simonyan, A. Vedaldi, A. Zisserman, *Deep inside convolutional networks: visualising image classification models and saliency maps*, ICLR Workshop (2014).
    - M. D. Zeiler, R. Fergus, *Visualizing and understanding convolutional networks*, ECCV (2014).
    - J. Adebayo et al., *Sanity checks for saliency maps*, NeurIPS (2018).
    - R. Geirhos et al., *Shortcut learning in deep neural networks*, Nat. Mach. Intell. **2**, 665 (2020).
    """)
    return


if __name__ == "__main__":
    app.run()
