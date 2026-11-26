# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo", "numpy", "matplotlib"]
# ///
import marimo

__generated_with = "0.23.11"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell(hide_code=True)
def title(mo):
    mo.md(r"""
    # Unit 6 · Hands-on: a neural network from scratch, on real HAADF-STEM data

    **Data Science for Electron Microscopy** · Prof. Dr. Philipp Pelz · FAU Erlangen-Nürnberg · WS 26/27

    This notebook goes with the Week 6 lecture *Neural networks & backpropagation*.
    The task is the task of Week 5: label each candidate of the atom-column finder as substrate column, film column or no column.
    The data are the same four HAADF-STEM images of one oxide film on LaAlO₃.
    You write a neuron, a network, backpropagation and the training loop in NumPy.
    Then you measure if the network is better than the models of Week 5 on a new image, and what it did not learn.

    | part | question | data |
    |---|---|---|
    | **1 · Neuron** | what can one unit compute? | two descriptors of 1 934 candidates |
    | **2 · Network** | why layers and non-linearities? | six invariant descriptors |
    | **3 · Backprop** | how do you get all gradients at once? | 32 training rows |
    | **4 · Train** | how do you make it converge? | training rows of images A, C, D |
    | **5 · Validate** | is the network better than the ladder on a new image? | four images, leave one image out |
    | **6 · Features** | what did the network learn, and what not? | one 16 × 16 patch per candidate |

    **After this notebook you can:**

    1. Write a neuron and say which problems one neuron cannot solve.
    2. Write the forward pass of a network, and explain why it needs a non-linearity.
    3. Write backpropagation as a recursion, and test it with a gradient check.
    4. Train a network with mini-batch gradient descent, and find a good learning rate and initialisation.
    5. Compare a network with simpler models on a new image, and stop the training at the correct epoch.
    6. Test if a network is invariant to a rotation or a shift of its input.

    **Time:** about 2 hours; the two ⭐ exercises are optional. **Prerequisites:** the Unit 1–5 notebooks.
    The notebook uses only NumPy and Matplotlib, and it runs on a CPU. It downloads about 2.3 MB of data once.
    The first run trains about 50 small networks; this takes about one minute.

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

    - **Run a cell:** `Ctrl`/`Cmd` + `Enter`. When you change a cell or move a slider, every cell that
      *uses* its variables runs again by itself.
    - **One name, one cell.** Each variable is defined in exactly one cell. Names that start with an
      underscore (`_x`, `_fig`) are private to their cell.
    - **Exercises** define functions with `None`. Replace each `None` and the check below runs.
    - **Reference functions** (`ref_…`) are correct versions of the exercise functions. Later parts use them,
      so every part runs even if an earlier exercise is open. Do not read them before you have tried.
    - **Data** are loaded from the course repository on GitHub (or from the local repository, if you
      run the notebook from a clone).
    """), kind="info")
    return


@app.cell
def imports():
    import os as _os

    # The matrices of this notebook are small: more than two BLAS threads make the training slower.
    # The setting has an effect only if NumPy is not loaded yet.
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        _os.environ.setdefault(_v, "2")

    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
    return mo, np, plt


@app.cell(hide_code=True)
def helpers(mo, np):
    import base64 as _b64
    import json as _json
    import urllib.request as _ur
    from pathlib import Path as _Path

    _URL = ("https://raw.githubusercontent.com/ECLIPSE-Lab/public_presentations/main/"
            "data_science_for_em/06_neural_networks/xp/data/{}.json")
    _DT = {"f4": "<f4", "u2": "<u2", "u1": "u1", "i2": "<i2"}

    def _decode(v):
        if isinstance(v, dict) and "b64" in v and "dtype" in v:
            return np.frombuffer(_b64.b64decode(v["b64"]), _DT[v["dtype"]]).reshape(v["shape"]).astype(float)
        if isinstance(v, dict):
            return {k: _decode(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_decode(x) for x in v]
        return v

    def load(name):
        """Load one data set of the Week 6 lecture: the local repository first, else GitHub."""
        _here = _Path(mo.notebook_dir() or ".")
        _local = _here.parent / "06_neural_networks" / "xp" / "data" / f"{name}.json"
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
        """True if a is an array of the shape of b with the same numbers."""
        try:
            a = np.asarray(a, float)
            return a.shape == np.shape(b) and bool(np.allclose(a, b, rtol=tol, atol=tol))
        except Exception:  # noqa: BLE001
            return False

    def same_params(a, b, tol=1e-6):
        """True if a and b are lists of (W, b) pairs with the same numbers."""
        try:
            return len(a) == len(b) and all(same(p[0], q[0], tol) and same(p[1], q[1], tol) for p, q in zip(a, b))
        except Exception:  # noqa: BLE001
            return False

    def todo(f):
        """True if the exercise function still has a `None` placeholder."""
        import inspect as _inspect
        import re as _re
        try:
            return bool(_re.search(r"(=\s*None\s*(#.*)?$)|(return None\s*(#.*)?$)|(if None:)", _inspect.getsource(f), _re.M))
        except Exception:  # noqa: BLE001
            return False

    def flat(grads):
        """All numbers of a list of (W, b) pairs as one vector."""
        return np.concatenate([a.ravel() for pair in grads for a in pair])

    def copy_params(params):
        return [(W.copy(), b.copy()) for W, b in params]

    def transform(Q, angle=0.0, shift=(0.0, 0.0), flip=False):
        """Rotate (degrees), shift (patch pixels, (dy, dx)) and mirror a stack of patches [N, n, n].

        `angle`, `dy`, `dx` and `flip` are one number for all patches, or one number per patch.
        Sampling is bilinear. Outside the patch, the edge values are repeated. Each new patch is
        standardised again (mean 0, standard deviation 1).
        """
        N, n = len(Q), Q.shape[-1]
        per = lambda v, t: np.broadcast_to(np.asarray(v, t), (N,))[:, None, None]
        Q = np.where(per(flip, bool), Q[:, :, ::-1], Q)
        if np.all(np.asarray(angle) == 0) and np.all(np.asarray(shift[0]) == 0) and np.all(np.asarray(shift[1]) == 0):
            return Q
        a = np.deg2rad(per(angle, float))
        c = (n - 1) / 2
        yy, xx = np.mgrid[:n, :n] - c
        ys = np.clip(np.cos(a) * yy + np.sin(a) * xx + c - per(shift[0], float), 0, n - 1)
        xs = np.clip(-np.sin(a) * yy + np.cos(a) * xx + c - per(shift[1], float), 0, n - 1)
        y0 = np.minimum(np.floor(ys).astype(int), n - 2)
        x0 = np.minimum(np.floor(xs).astype(int), n - 2)
        fy, fx = ys - y0, xs - x0
        i = np.arange(N)[:, None, None]
        out = (Q[i, y0, x0] * (1 - fy) * (1 - fx) + Q[i, y0 + 1, x0] * fy * (1 - fx)
               + Q[i, y0, x0 + 1] * (1 - fy) * fx + Q[i, y0 + 1, x0 + 1] * fy * fx)
        return (out - out.mean((1, 2), keepdims=True)) / out.std((1, 2), keepdims=True)

    return checklist, copy_params, flat, load, safe, same, same_params, todo, transform


@app.cell(hide_code=True)
def reference(np, transform):
    # Reference implementations. The checks compare your answers with these functions,
    # and later parts use them, so that every part runs even if an exercise is open.
    def ref_neuron(Z, w, b):
        return 1 / (1 + np.exp(-(Z @ w + b)))

    def ref_bce(p, t):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))

    def ref_neuron_gradient(Z, t, w, b):
        p = ref_neuron(Z, w, b)
        return Z.T @ (p - t) / len(t), float(np.mean(p - t))

    def ref_train_neuron(Z, t, lr=0.5, steps=500):
        w, b = np.zeros(Z.shape[1]), 0.0
        losses = []
        for _ in range(steps):
            losses.append(ref_bce(ref_neuron(Z, w, b), t))
            gw, gb = ref_neuron_gradient(Z, t, w, b)
            w, b = w - lr * gw, b - lr * gb
        return w, b, np.array(losses)

    def ref_softmax(S):
        S = S - S.max(1, keepdims=True)
        e = np.exp(S)
        return e / e.sum(1, keepdims=True)

    def ref_forward(params, X):
        A = [X]
        for l, (W, b) in enumerate(params):
            s = A[-1] @ W + b
            A.append(np.maximum(s, 0) if l < len(params) - 1 else s)
        return A, ref_softmax(A[-1])

    def ref_collapse(W1, b1, W2, b2):
        return W1 @ W2, b1 @ W2 + b2

    def ref_cross_entropy(p, y):
        return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))

    def ref_backward(params, A, p, y, wd=0.0):
        delta = p.copy()
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        grads = [None] * len(params)
        for l in range(len(params) - 1, -1, -1):
            W, b = params[l]
            grads[l] = (A[l].T @ delta + wd * W, delta.sum(0))
            if l > 0:
                delta = (delta @ W.T) * (A[l] > 0)
        return grads

    def ref_numerical_gradient(params, X, y, eps=1e-5):
        grads = []
        for W, b in params:
            gW, gb = np.zeros_like(W), np.zeros_like(b)
            for arr, gr in ((W, gW), (b, gb)):
                for i in np.ndindex(arr.shape):
                    old = arr[i]
                    arr[i] = old + eps
                    lp = ref_cross_entropy(ref_forward(params, X)[1], y)
                    arr[i] = old - eps
                    lm = ref_cross_entropy(ref_forward(params, X)[1], y)
                    arr[i] = old
                    gr[i] = (lp - lm) / (2 * eps)
            grads.append((gW, gb))
        return grads

    def ref_relative_error(ga, gn):
        a = np.concatenate([q.ravel() for pair in ga for q in pair])
        n = np.concatenate([q.ravel() for pair in gn for q in pair])
        return float(np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n)))

    def ref_he_init(sizes, rng, scale=1.0):
        return [(rng.normal(0, scale * np.sqrt(2 / n_in), (n_in, n_out)), np.zeros(n_out))
                for n_in, n_out in zip(sizes[:-1], sizes[1:])]

    def ref_train_sgd(params, X, y, lr, epochs, batch, rng):
        losses = []
        for _ in range(epochs):
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch):
                rows = order[start:start + batch]
                A, p = ref_forward(params, X[rows])
                grads = ref_backward(params, A, p, y[rows])
                params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, grads)]
            losses.append(ref_cross_entropy(ref_forward(params, X)[1], y))
        return params, np.array(losses)

    def ref_stop_epoch(val_loss, patience):
        best = 0
        for epoch in range(len(val_loss)):
            if val_loss[epoch] < val_loss[best]:
                best = epoch
            if epoch - best >= patience:
                break
        return best

    def ref_weight_decay(grads, params, wd):
        return [(gW + wd * W, gb) for (gW, gb), (W, b) in zip(grads, params)]

    def ref_accuracy_vs_angle(params, Q, y, angles):
        acc = []
        for a in angles:
            Qa = transform(Q, angle=a)
            acc.append(np.mean(ref_forward(params, Qa.reshape(len(Qa), -1))[1].argmax(1) == y))
        return np.array(acc)

    def ref_augment(Q, rng):
        n = len(Q)
        angle = rng.uniform(0, 360, n)
        dy = rng.uniform(-1, 1, n)
        dx = rng.uniform(-1, 1, n)
        flip = rng.integers(0, 2, n) == 1
        return transform(Q, angle, (dy, dx), flip)

    return (ref_accuracy_vs_angle, ref_augment, ref_backward, ref_bce, ref_collapse, ref_cross_entropy, ref_forward,
            ref_he_init, ref_neuron, ref_neuron_gradient, ref_numerical_gradient, ref_relative_error, ref_softmax,
            ref_stop_epoch, ref_train_neuron, ref_train_sgd, ref_weight_decay)


@app.cell
def load_data(load, np):
    cols = load("columns")     # the feature table of Week 5: four images, 2 266 candidates
    pat = load("patches")      # one 16 x 16 patch around every candidate, the same row order

    NAMES = cols["names"]                       # 11 descriptor names
    CLASSES = cols["classes"]                   # substrate column, film column, no column
    _lab = cols["y"] >= 0                       # candidates near a boundary or the border have no label
    X = cols["X"][_lab]                         # [1934, 11] descriptors
    y = cols["y"][_lab].astype(int)             # class 0, 1, 2
    g = cols["g"][_lab].astype(int)             # image index 0..3 (images A..D)
    col = NAMES.index                           # col("d4") -> column index
    FD = X[:, [col(_n) for _n in ("I_rel", "d1", "d4", "d_spread", "n_near", "psi4")]]   # six invariant descriptors
    Z = ((pat["z"] - 127.5) / 127.5 * 4)[_lab]  # [1934, 16, 16] patches, each with mean 0 and standard deviation 1
    PMEAN, PSTD = pat["mean"][_lab], pat["std"][_lab]        # mean and standard deviation in detector counts
    NPX, STEP_NM = int(pat["n"]), pat["step_nm"]             # 16 samples, 0.06 nm per sample
    CCOL = ["tab:blue", "tab:orange", "tab:purple"]
    IMG = "ABCD"
    print(f"{len(y)} labelled candidates; per class {np.bincount(y)}; per image {np.bincount(g)}; patches {Z.shape[1:]}")
    return CCOL, CLASSES, FD, IMG, NPX, PMEAN, PSTD, STEP_NM, X, Z, col, g, y


@app.cell
def split_b(FD, Z, g, np, y):
    def standardise(F, train, how="column"):
        """Scale all rows of F with the mean and the standard deviation of the training rows.

        how = "column": one mean and one standard deviation per column.
        how = "global": one mean and one standard deviation for all columns.
        how = "none": no change.
        """
        if how == "column":
            return (F - F[train].mean(0)) / (F[train].std(0) + 1e-9)
        if how == "global":
            return (F - F[train].mean()) / F[train].std()
        return F

    # The standard split of this notebook: training rows = images A, C, D; new image = B.
    TR, TE = g != 1, g == 1
    _S = standardise(FD, TR)
    DTR, DTE = _S[TR], _S[TE]                   # standardised descriptors
    YTR, YTE = y[TR], y[TE]
    FP = Z.reshape(len(y), -1)                  # [1934, 256] the pixels of each patch as one row
    print(f"{TR.sum()} training rows (images A, C, D); {TE.sum()} rows of the new image B")
    print("mean of the training columns:", np.round(DTR.mean(0), 6), " standard deviation:", np.round(DTR.std(0), 3))
    return DTE, DTR, FP, TE, TR, YTE, YTR, standardise


@app.cell(hide_code=True)
def s1(mo):
    mo.md(r"""
    ---
    # Part 1 · Neuron: what can one unit compute?

    ## 1.1 · One neuron by hand

    A neuron computes a weighted sum of its inputs and sends it through a non-linear function.
    With the sigmoid $\sigma(s) = 1/(1+e^{-s})$ the output is a number between 0 and 1:

    $$p = \sigma(\mathbf w^\top \mathbf z + b).$$

    The neuron answers "yes" where $p > 0.5$, that is where $\mathbf w^\top \mathbf z + b > 0$.
    The boundary $\mathbf w^\top \mathbf z + b = 0$ is a straight line.

    The plot shows two descriptors of Week 5 for all labelled candidates: `d4` (mean distance to the four nearest candidates)
    and `d_spread` (spread of the distances to the four nearest candidates). Both are standardised.

    1. Select the task "substrate column against the rest".
    2. Move the sliders until the line separates the blue points from the other points.
    3. Select the task "film column against the rest", and try again.
    """)
    return


@app.cell
def neuron_data(X, col, y):
    _F = X[:, [col("d4"), col("d_spread")]]
    Z2 = (_F - _F.mean(0)) / _F.std(0)          # [1934, 2], standardised with all rows (Part 1 has no test set)
    T_SUB = (y == 0).astype(float)              # target 1 = substrate column
    T_FILM = (y == 1).astype(float)             # target 1 = film column
    return T_FILM, T_SUB, Z2


@app.cell
def neuron_controls(mo):
    task_s = mo.ui.radio(["substrate column against the rest", "film column against the rest"],
                         value="substrate column against the rest", label="task")
    w1_s = mo.ui.slider(-5.0, 5.0, 0.1, value=1.0, label="w1 (weight of d4)", show_value=True)
    w2_s = mo.ui.slider(-5.0, 5.0, 0.1, value=1.0, label="w2 (weight of d_spread)", show_value=True)
    b_s = mo.ui.slider(-5.0, 5.0, 0.1, value=0.0, label="b (bias)", show_value=True)
    mo.hstack([task_s, mo.vstack([w1_s, w2_s, b_s])])
    return b_s, task_s, w1_s, w2_s


@app.cell(hide_code=True)
def neuron_plot(CCOL, CLASSES, T_FILM, T_SUB, Z2, b_s, mo, np, plt, task_s, w1_s, w2_s, y):
    _t = T_SUB if task_s.value.startswith("substrate") else T_FILM
    _w, _b = np.array([w1_s.value, w2_s.value]), b_s.value
    _p = np.clip(1 / (1 + np.exp(-(Z2 @ _w + _b))), 1e-12, 1 - 1e-12)
    _loss = -np.mean(_t * np.log(_p) + (1 - _t) * np.log(1 - _p))
    _acc = np.mean((_p > 0.5) == (_t == 1))
    _lim = [np.percentile(Z2[:, _k], [0.5, 99.5]) + [-0.3, 0.3] for _k in (0, 1)]
    _xx, _yy = np.meshgrid(np.linspace(*_lim[0], 200), np.linspace(*_lim[1], 200))
    _P = 1 / (1 + np.exp(-(_w[0] * _xx + _w[1] * _yy + _b)))
    _fig, _ax = plt.subplots(figsize=(6.4, 4.6))
    _ax.contourf(_xx, _yy, _P, levels=[0, 0.5, 1], colors=["0.85", "#ffe9a8"], alpha=0.6)
    if _P.min() < 0.5 < _P.max():
        _ax.contour(_xx, _yy, _P, levels=[0.5], colors="k", linewidths=1.5)
    for _c in range(3):
        _ax.plot(Z2[y == _c, 0], Z2[y == _c, 1], ".", color=CCOL[_c], ms=3, label=CLASSES[_c])
    _ax.set_xlim(*_lim[0])
    _ax.set_ylim(*_lim[1])
    _ax.set_xlabel("d4 (standardised)")
    _ax.set_ylabel("d_spread (standardised)")
    _ax.legend(fontsize=8, loc="upper right")
    _ax.set_title("yellow: the neuron answers yes (p > 0.5)")
    _fig.tight_layout()
    _maj = max(_t.mean(), 1 - _t.mean())
    mo.hstack([_fig, mo.md(f"**Task:** {task_s.value}.\n\n"
                           f"- accuracy of this neuron: **{100 * _acc:.1f} %**\n"
                           f"- accuracy of the constant answer (majority): {100 * _maj:.1f} %\n"
                           f"- mean cross-entropy: {_loss:.3f}\n\n"
                           "**Think:** the film class lies between the other two classes. "
                           "Can one straight line have the film class on one side and both other classes on the other side?")],
              widths=[1.4, 1])
    return


@app.cell(hide_code=True)
def s1_2(mo):
    mo.md(r"""
    ## 1.2 · ✏️ Exercise 1: a neuron and its loss

    `Z` is an array `[N, D]` with one candidate per row. `w` has `D` weights, `b` is one number.
    The target `t` is 1 or 0 for each row.

    1. Write `neuron(Z, w, b)`. It returns $p = \sigma(\mathbf z^\top \mathbf w + b)$ for every row, an array `[N]`.
    2. Write `bce(p, t)`. It returns the mean binary cross-entropy

    $$L = -\frac1N \sum_n \big[\,t_n \ln p_n + (1 - t_n)\ln(1 - p_n)\,\big].$$

    The first line of `bce` keeps `p` away from 0 and 1, so that the logarithm stays finite.
    """)
    return


@app.cell
def ex1(np):
    # ✏️ YOUR TURN: replace each `None`.
    def neuron(Z, w, b):
        s = None                      # [N] weighted sum of every row
        return None                   # sigmoid of s

    def bce(p, t):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return None                   # mean binary cross-entropy

    return bce, neuron


@app.cell(hide_code=True)
def ex1_check(T_SUB, Z2, bce, checklist, mo, neuron, np, ref_bce, ref_neuron, safe, same, todo):
    if todo(neuron) or todo(bce):
        _out = checklist([], "Write `neuron` and `bce` in the cell above.")
    else:
        _w, _b = np.array([1.5, -2.0]), -0.5
        _p, _e1 = safe(neuron, Z2, _w, _b)
        _p0, _ = safe(neuron, Z2, np.zeros(2), 0.0)
        _l, _e2 = safe(bce, ref_neuron(Z2, _w, _b), T_SUB)
        _l0, _ = safe(bce, np.full(len(T_SUB), 0.5), T_SUB)
        _l1, _ = safe(bce, T_SUB, T_SUB)
        _num = lambda v, r, tol=1e-6: v is not None and np.ndim(v) == 0 and abs(float(v) - r) < tol
        _items = [(same(_p, ref_neuron(Z2, _w, _b)), f"`neuron` is equal to the reference for w = (1.5, −2), b = −0.5 {_e1 or ''}"),
                  (same(_p0, np.full(len(Z2), 0.5)), "with w = 0 and b = 0 every output is 0.5"),
                  (_num(_l, ref_bce(ref_neuron(Z2, _w, _b), T_SUB)), f"`bce` is equal to the reference {_e2 or ''}"),
                  (_num(_l0, np.log(2)), f"`bce` of the answer p = 0.5 is ln 2 = {np.log(2):.3f}"),
                  (_num(_l1, 0.0, 1e-9), "`bce` of the perfect answer is 0 (and finite)")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _parts += [mo.md("**Think:** a neuron that knows nothing answers p = 0.5 and has the loss ln 2. "
                             "Which loss does a neuron have that answers p = 0.99 for a row with t = 0? "
                             "Why does the cross-entropy punish a confident wrong answer more than the squared error does?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex1_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def neuron(Z, w, b):
        s = Z @ w + b
        return 1 / (1 + np.exp(-s))

    def bce(p, t):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))
    ```
    The cross-entropy is the negative log-likelihood of a Bernoulli variable (Unit 2: the loss follows from the noise model).
    For p = 0.99 and t = 0 the loss of this row is −ln 0.01 = 4.6. The squared error of the same row is less than 1.
    """)})
    return


@app.cell(hide_code=True)
def s1_3(mo):
    mo.md(r"""
    ## 1.3 · ✏️ Exercise 2: the gradient, and gradient descent

    For the sigmoid with the cross-entropy, the derivative of the loss of one row with respect to the weighted sum $s$
    is $p - t$: the prediction minus the target. The chain rule then gives

    $$\frac{\partial L}{\partial \mathbf w} = \frac1N\sum_n (p_n - t_n)\,\mathbf z_n, \qquad
      \frac{\partial L}{\partial b} = \frac1N\sum_n (p_n - t_n).$$

    1. Write `neuron_gradient(Z, t, w, b)`. It returns the two gradients.
    2. Complete `train_neuron(Z, t, lr, steps)`: one gradient step is $\mathbf w \leftarrow \mathbf w - \eta\,\partial L/\partial \mathbf w$,
       and the same for $b$. The learning rate is $\eta$ (`lr`).

    The check then trains one neuron for each of the two tasks of Part 1.1.
    """)
    return


@app.cell
def ex2(np, ref_bce, ref_neuron):
    # ✏️ YOUR TURN: replace each `None`.
    def neuron_gradient(Z, t, w, b):
        p = ref_neuron(Z, w, b)
        gw = None                     # [D] mean over the rows of (p - t) * z
        gb = None                     # one number: mean of (p - t)
        return gw, gb

    def train_neuron(Z, t, lr=0.5, steps=500):
        w, b = np.zeros(Z.shape[1]), 0.0
        losses = []
        for step in range(steps):
            losses.append(ref_bce(ref_neuron(Z, w, b), t))
            gw, gb = neuron_gradient(Z, t, w, b)
            w = None                  # gradient step for the weights
            b = None                  # gradient step for the bias
        return w, b, np.array(losses)

    return neuron_gradient, train_neuron


@app.cell(hide_code=True)
def ex2_check(CCOL, T_FILM, T_SUB, Z2, checklist, mo, neuron_gradient, np, plt, ref_neuron, ref_neuron_gradient,
              ref_train_neuron, safe, same, todo, train_neuron, y):
    if todo(neuron_gradient) or todo(train_neuron):
        _out = checklist([], "Write `neuron_gradient` and `train_neuron` in the cell above.")
    else:
        _w, _b = np.array([0.7, -1.2]), 0.3
        _gr, _e1 = safe(neuron_gradient, Z2, T_SUB, _w, _b)
        _rg = ref_neuron_gradient(Z2, T_SUB, _w, _b)
        _r, _e2 = safe(train_neuron, Z2, T_SUB, 0.5, 50)
        _rr = ref_train_neuron(Z2, T_SUB, 0.5, 50)
        _items = [(_gr is not None and same(_gr[0], _rg[0]) and same(_gr[1], _rg[1]),
                   f"`neuron_gradient` is equal to the reference {_e1 or ''}"),
                  (_r is not None and same(_r[2], _rr[2]), f"`train_neuron`: the loss of 50 steps is equal to the reference {_e2 or ''}"),
                  (_r is not None and same(_r[0], _rr[0]) and same(_r[1], _rr[1]), "`train_neuron`: the same weights and bias after 50 steps")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.9))
            _lim = [np.percentile(Z2[:, _k], [0.5, 99.5]) + [-0.3, 0.3] for _k in (0, 1)]
            _xx, _yy = np.meshgrid(np.linspace(*_lim[0], 200), np.linspace(*_lim[1], 200))
            _txt = []
            for _a, _t, _n in zip(_ax, (T_SUB, T_FILM), ("substrate column against the rest", "film column against the rest")):
                _wf, _bf, _ls = train_neuron(Z2, _t, 0.5, 500)
                _acc = np.mean((ref_neuron(Z2, _wf, _bf) > 0.5) == (_t == 1))
                _P = _wf[0] * _xx + _wf[1] * _yy + _bf
                _a.contourf(_xx, _yy, _P, levels=[-1e9, 0, 1e9], colors=["0.85", "#ffe9a8"], alpha=0.6)
                for _c in range(3):
                    _a.plot(Z2[y == _c, 0], Z2[y == _c, 1], ".", color=CCOL[_c], ms=2)
                _a.set_xlim(*_lim[0])
                _a.set_ylim(*_lim[1])
                _a.set_xlabel("d4 (standardised)")
                _a.set_title(f"{_n}: {100 * _acc:.1f} %", fontsize=9)
                _ax[2].plot(_ls, label=_n)
                _txt.append(f"| {_n} | {100 * _acc:.1f} % | {100 * max(_t.mean(), 1 - _t.mean()):.1f} % | {_ls[-1]:.3f} |")
            _ax[0].set_ylabel("d_spread (standardised)")
            _ax[2].axhline(np.log(2), color="k", ls=":", label="ln 2")
            _ax[2].set_xlabel("gradient step")
            _ax[2].set_ylabel("mean cross-entropy")
            _ax[2].legend(fontsize=8)
            _fig.tight_layout()
            _parts += [_fig, mo.md("| task | accuracy of the neuron | accuracy of the constant answer | loss after 500 steps |\n|---|---|---|---|\n"
                                   + "\n".join(_txt) +
                                   "\n\nThese are accuracies on the training rows. "
                                   "**Think:** the optimiser found the best line for each task. Why is the second line "
                                   "almost useless? Which shape must the yellow region have for the film class?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex2_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def neuron_gradient(Z, t, w, b):
        p = ref_neuron(Z, w, b)
        gw = Z.T @ (p - t) / len(t)
        gb = np.mean(p - t)
        return gw, gb

    def train_neuron(Z, t, lr=0.5, steps=500):
        w, b = np.zeros(Z.shape[1]), 0.0
        losses = []
        for step in range(steps):
            losses.append(ref_bce(ref_neuron(Z, w, b), t))
            gw, gb = neuron_gradient(Z, t, w, b)
            w = w - lr * gw
            b = b - lr * gb
        return w, b, np.array(losses)
    ```
    One neuron is logistic regression: its boundary is one straight line. The substrate class is at one end of the
    descriptor space, so one line is sufficient. The film class lies between the two other classes. It needs a band,
    and a band has two boundaries. The loss is convex, so a longer training does not help: the model is the limit, not the optimiser.
    """)})
    return


@app.cell(hide_code=True)
def s2(mo):
    mo.md(r"""
    ---
    # Part 2 · Network: why layers and non-linearities?

    ## 2.1 · ✏️ Exercise 3: the forward pass

    A network is a chain of layers. Layer $l$ has a weight matrix $W_l$ of shape `[D_in, D_out]` and a bias vector $\mathbf b_l$.
    The rows of the array `X` are the candidates. With $A_0 = X$:

    $$S_l = A_{l-1} W_l + \mathbf b_l, \qquad A_l = \mathrm{ReLU}(S_l) = \max(S_l, 0) \quad\text{for the hidden layers}.$$

    The last layer has no ReLU. Its output (the *logits*) goes through the **softmax**, which gives one probability per class:

    $$p_k = \frac{e^{s_k}}{\sum_j e^{s_j}}.$$

    In this notebook `params` is a list with one pair `(W, b)` per layer. A network 6-32-3 has 6 inputs, one hidden layer
    with 32 hidden units, and 3 outputs.

    1. Write `softmax(S)` for an array `[N, K]`. Subtract the largest logit of each row first: the result is the same, and `np.exp` cannot overflow.
    2. Write `forward(params, X)`. It returns the list `A` of the activations of all layers (`A[0]` is `X`, `A[-1]` are the logits)
       and the probabilities `p`.
    """)
    return


@app.cell
def ex3(np):
    # ✏️ YOUR TURN: replace each `None`.
    def softmax(S):
        S = None                      # subtract the largest value of each row
        e = np.exp(S)
        return None                   # every row has the sum 1

    def forward(params, X):
        A = [X]
        for l, (W, b) in enumerate(params):
            S = None                  # affine map of the last activation
            if l < len(params) - 1:
                S = None              # ReLU, only for the hidden layers
            A.append(S)
        return A, softmax(A[-1])

    return forward, softmax


@app.cell(hide_code=True)
def ex3_check(DTE, DTR, YTE, checklist, forward, mo, np, ref_forward, ref_he_init, ref_softmax, safe, same, softmax, todo):
    if todo(softmax) or todo(forward):
        _out = checklist([], "Write `softmax` and `forward` in the cell above.")
    else:
        _rng = np.random.default_rng(0)
        _S = _rng.normal(size=(5, 3))
        _sm, _e1 = safe(softmax, _S)
        _big, _ = safe(softmax, np.array([[1000.0, 1001.0, 1002.0]]))
        _par = [(W, _rng.normal(0, 0.1, len(b))) for W, b in ref_he_init([6, 8, 5, 3], _rng)]
        _r, _e2 = safe(forward, _par, DTR[:50])
        _A, _p = ref_forward(_par, DTR[:50])
        _okA = (_r is not None and len(_r[0]) == 4 and all(same(a, b) for a, b in zip(_r[0], _A)))
        _items = [(same(_sm, ref_softmax(_S)) and np.allclose(np.sum(_sm, 1), 1), f"`softmax`: equal to the reference; every row has the sum 1 {_e1 or ''}"),
                  (same(_big, ref_softmax(np.array([[0.0, 1.0, 2.0]]))), "`softmax` of the logits (1000, 1001, 1002) is finite and equal to that of (0, 1, 2)"),
                  (bool(_okA), f"`forward`: 4 activations for a network 6-8-5-3, equal to the reference {_e2 or ''}"),
                  (_r is not None and same(_r[1], _p), "`forward`: the probabilities are equal to the reference")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _acc = [np.mean(forward(ref_he_init([6, 32, 3], np.random.default_rng(_s)), DTE)[1].argmax(1) == YTE) for _s in range(20)]
            _parts += [mo.md(f"A network 6-32-3 with random weights labels {100 * np.mean(_acc):.0f} % of the candidates of image B "
                             f"correctly (mean of 20 random networks; lowest {100 * np.min(_acc):.0f} %, highest {100 * np.max(_acc):.0f} %). "
                             "The forward pass is only arithmetic. All knowledge of a network is in its weights.\n\n"
                             "**Think:** how many numbers does a network 6-32-3 have? Count the weights and the biases.")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex3_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def softmax(S):
        S = S - S.max(1, keepdims=True)
        e = np.exp(S)
        return e / e.sum(1, keepdims=True)

    def forward(params, X):
        A = [X]
        for l, (W, b) in enumerate(params):
            S = A[-1] @ W + b
            if l < len(params) - 1:
                S = np.maximum(S, 0)
            A.append(S)
        return A, softmax(A[-1])
    ```
    The softmax does not change when you add the same number to all logits of a row. So you can subtract the maximum.
    A network 6-32-3 has 6·32 + 32 = 224 numbers in the first layer and 32·3 + 3 = 99 numbers in the second layer: 323 parameters.
    """)})
    return


@app.cell(hide_code=True)
def s2_2(mo):
    mo.md(r"""
    ## 2.2 · ✏️ Exercise 4: without a non-linearity, two layers are one layer

    Remove the ReLU. Then two layers compute $(X W_1 + \mathbf b_1) W_2 + \mathbf b_2$. This is again one affine map $X W + \mathbf b$.

    1. Write `collapse(W1, b1, W2, b2)`. It returns the `W` and the `b` of the one layer that is equal to the two linear layers.
    2. Write `cross_entropy(p, y)`: the mean of $-\ln p_{n, y_n}$, where $y_n$ is the correct class (0, 1 or 2) of row $n$.
       This is the loss of the network for the rest of the notebook.
    """)
    return


@app.cell
def ex4(np):
    # ✏️ YOUR TURN: replace each `None`.
    def collapse(W1, b1, W2, b2):
        W = None                      # [D_in, D_out] one matrix
        b = None                      # [D_out] one bias vector
        return W, b

    def cross_entropy(p, y):
        p_correct = None              # [N] the probability of the correct class of every row
        return -np.mean(np.log(p_correct + 1e-12))

    return collapse, cross_entropy


@app.cell(hide_code=True)
def ex4_check(DTR, YTR, checklist, collapse, cross_entropy, mo, np, ref_cross_entropy, ref_forward, ref_he_init, ref_softmax,
              safe, same, todo):
    if todo(collapse) or todo(cross_entropy):
        _out = checklist([], "Write `collapse` and `cross_entropy` in the cell above.")
    else:
        _rng = np.random.default_rng(1)
        (_W1, _), (_W2, _) = ref_he_init([6, 8, 3], _rng)
        _b1, _b2 = _rng.normal(size=8), _rng.normal(size=3)
        _two = (DTR @ _W1 + _b1) @ _W2 + _b2
        _c, _e1 = safe(collapse, _W1, _b1, _W2, _b2)
        _one = None if _c is None else safe(lambda: DTR @ _c[0] + _c[1])[0]
        _p = ref_softmax(_two)
        _l, _e2 = safe(cross_entropy, _p, YTR)
        _lu, _ = safe(cross_entropy, np.full((len(YTR), 3), 1 / 3), YTR)
        _num = lambda v, r: v is not None and np.ndim(v) == 0 and abs(float(v) - r) < 1e-6
        _items = [(_c is not None and np.shape(_c[0]) == (6, 3) and np.shape(_c[1]) == (3,), f"`collapse` returns a matrix [6, 3] and a vector [3] {_e1 or ''}"),
                  (_one is not None and same(_one, _two, 1e-9), "the one layer gives the same output as the two linear layers"),
                  (_num(_l, ref_cross_entropy(_p, YTR)), f"`cross_entropy` is equal to the reference {_e2 or ''}"),
                  (_num(_lu, np.log(3)), f"`cross_entropy` of the answer p = (1/3, 1/3, 1/3) is ln 3 = {np.log(3):.3f}")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _relu = np.maximum(DTR @ _W1 + _b1, 0) @ _W2 + _b2
            _l0 = cross_entropy(ref_forward(ref_he_init([6, 32, 3], np.random.default_rng(0)), DTR)[1], YTR)
            _parts += [mo.md(f"Largest difference between the two linear layers and your one layer: {np.abs(_one - _two).max():.1e}. "
                             f"With a ReLU between the two layers, the output differs from the one layer by up to {np.abs(_relu - _two).max():.2f}: "
                             "the ReLU network is a different function.\n\n"
                             f"The loss of a network 6-32-3 with random weights on the training rows is {_l0:.2f}; "
                             f"ln 3 = {np.log(3):.2f} is the loss of the answer \"every class has the probability 1/3\".\n\n"
                             "**Think:** a stack of 100 linear layers has many parameters. Which decision boundaries can it draw?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex4_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def collapse(W1, b1, W2, b2):
        W = W1 @ W2
        b = b1 @ W2 + b2
        return W, b

    def cross_entropy(p, y):
        p_correct = p[np.arange(len(y)), y]
        return -np.mean(np.log(p_correct + 1e-12))
    ```
    A product of matrices is a matrix. A linear network of any depth is logistic regression: its class boundaries are straight lines (planes).
    The non-linearity between the layers is the reason why depth adds something. With ReLU, each hidden unit switches on at its own
    line, and the network adds these pieces together.
    """)})
    return


@app.cell(hide_code=True)
def s2_3(mo):
    mo.md(r"""
    ## 2.3 · A hidden layer solves the film task

    The next cell trains three models on the task "film column against the rest" of Part 1, with the same two descriptors.
    The models have 0, 4 and 32 hidden units. The cell uses the function `fit` of Part 4.3; you write its parts in Parts 3 and 4.
    """)
    return


@app.cell
def film_preview(CCOL, T_FILM, Z2, fit, mo, np, plt, predict, y):
    _t = T_FILM.astype(int)
    _lim = [np.percentile(Z2[:, _k], [0.5, 99.5]) + [-0.3, 0.3] for _k in (0, 1)]
    _xx, _yy = np.meshgrid(np.linspace(*_lim[0], 200), np.linspace(*_lim[1], 200))
    _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    _txt = []
    for _a, _sizes in zip(_ax, ([2, 2], [2, 4, 2], [2, 32, 2])):
        _par, _ = fit(Z2, _t, _sizes, lr=3e-3, epochs=200)
        _acc = np.mean(predict(_par, Z2) == _t)
        _a.contourf(_xx, _yy, predict(_par, np.c_[_xx.ravel(), _yy.ravel()]).reshape(_xx.shape),
                    levels=[-0.5, 0.5, 1.5], colors=["0.85", "#ffe9a8"], alpha=0.6)
        for _c in range(3):
            _a.plot(Z2[y == _c, 0], Z2[y == _c, 1], ".", color=CCOL[_c], ms=2)
        _a.set_xlim(*_lim[0])
        _a.set_ylim(*_lim[1])
        _a.set_xlabel("d4 (standardised)")
        _name = "no hidden layer" if len(_sizes) == 2 else f"{_sizes[1]} hidden units"
        _a.set_title(f"{_name}: {100 * _acc:.1f} %")
        _txt.append(f"{_name} {100 * _acc:.1f} %")
    _ax[0].set_ylabel("d_spread (standardised)")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("Accuracy on the training rows, film column (orange) against the rest: " + ", ".join(_txt) + ". "
                           "Yellow: the model answers \"film column\". The boundary of a ReLU network is made of straight pieces.")])
    return


@app.cell(hide_code=True)
def s3(mo):
    mo.md(r"""
    ---
    # Part 3 · Backprop: how do you get all gradients at once?

    ## 3.1 · ✏️ Exercise 5: the backward pass

    Training needs the derivative of the loss with respect to every weight. Backpropagation computes all of them with
    one pass from the output to the input. Define $\delta_l = \partial L / \partial S_l$, the derivative of the loss with
    respect to the weighted sums of layer $l$ (an array of the shape of $S_l$).

    For the softmax with the cross-entropy, the output layer has the same simple form as the neuron of Part 1
    ($Y$ is the one-hot array of the correct classes, $N$ the number of rows):

    $$\delta_L = \frac{P - Y}{N}.$$

    Then, for each layer from the last to the first:

    $$\frac{\partial L}{\partial W_l} = A_{l-1}^\top \delta_l, \qquad
      \frac{\partial L}{\partial \mathbf b_l} = \sum_n \delta_{l,n}, \qquad
      \delta_{l-1} = \big(\delta_l W_l^\top\big) \odot \big[A_{l-1} > 0\big].$$

    The last factor is the derivative of the ReLU: 1 where the hidden unit is on, 0 where it is off.

    Complete `backward(params, A, p, y)`. `A` and `p` come from the forward pass. In the code, `A[l]` is the **input**
    of the layer `params[l]`. The function returns a list with one pair `(gW, gb)` per layer.
    """)
    return


@app.cell
def ex5(np):
    # ✏️ YOUR TURN: replace each `None`.
    def backward(params, A, p, y):
        N = len(y)
        delta = p.copy()
        delta[np.arange(N), y] -= 1               # P - Y
        delta /= N
        grads = [None] * len(params)
        for l in range(len(params) - 1, -1, -1):
            W, b = params[l]
            gW = None                 # [D_in, D_out] gradient of the weights of this layer
            gb = None                 # [D_out] gradient of the biases of this layer
            grads[l] = (gW, gb)
            if l > 0:
                delta = None          # delta of the layer before: through W, then through the ReLU
        return grads

    return (backward,)


@app.cell
def gc_data(DTR, YTR, np, ref_he_init):
    # A small problem for the tests of Part 3: 32 training rows and a network 6-5-4-3.
    # The biases are random, not zero (the solution of Exercise 6 says why).
    def gc_params(seed=0, sizes=(6, 5, 4, 3)):
        rng = np.random.default_rng(seed)
        return [(W, rng.normal(0, 0.1, len(b))) for W, b in ref_he_init(list(sizes), rng)]

    GC_X, GC_Y = DTR[:32], YTR[:32]
    return GC_X, GC_Y, gc_params


@app.cell(hide_code=True)
def ex5_check(GC_X, GC_Y, backward, checklist, gc_params, mo, np, ref_backward, ref_forward, safe, same, todo):
    if todo(backward):
        _out = checklist([], "Complete `backward` in the cell above.")
    else:
        _items = []
        for _sizes in ((6, 3), (6, 8, 3), (6, 5, 4, 3)):
            _par = gc_params(1, _sizes)
            _A, _p = ref_forward(_par, GC_X)
            _gr, _e = safe(backward, _par, _A, _p, GC_Y)
            _rg = ref_backward(_par, _A, _p, GC_Y)
            _ok = (_gr is not None and len(_gr) == len(_rg)
                   and all(_q is not None and same(_q[0], _r[0], 1e-9) and same(_q[1], _r[1], 1e-9) for _q, _r in zip(_gr, _rg)))
            _items.append((bool(_ok), f"network {'-'.join(map(str, _sizes))}: all gradients are equal to the reference {_e or ''}"))
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _par = gc_params(1)
            _A, _p = ref_forward(_par, GC_X)
            _gr = backward(_par, _A, _p, GC_Y)
            _n = sum(W.size + b.size for W, b in _par)
            _parts += [mo.md(f"One backward pass gave the {_n} derivatives of the network 6-5-4-3. "
                             f"Gradient norm per layer, first to last: {', '.join(f'{np.linalg.norm(q[0]):.3f}' for q in _gr)}.\n\n"
                             "**Think:** the cost of the backward pass is about the cost of one forward pass. "
                             "How many forward passes do you need if you compute each derivative with a finite difference?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex5_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def backward(params, A, p, y):
        N = len(y)
        delta = p.copy()
        delta[np.arange(N), y] -= 1
        delta /= N
        grads = [None] * len(params)
        for l in range(len(params) - 1, -1, -1):
            W, b = params[l]
            gW = A[l].T @ delta
            gb = delta.sum(0)
            grads[l] = (gW, gb)
            if l > 0:
                delta = (delta @ W.T) * (A[l] > 0)
        return grads
    ```
    Each layer needs three things: its input `A[l]` (stored by the forward pass), the `delta` of its output, and its own weights.
    The backward pass uses each stored activation one time. This is the reason why the forward pass keeps the list `A`:
    backpropagation exchanges memory for time. Unit 1 did the same with automatic differentiation; here you wrote it by hand.
    """)})
    return


@app.cell(hide_code=True)
def s3_2(mo):
    mo.md(r"""
    ## 3.2 · ✏️ Exercise 6: the gradient check

    A wrong backward pass does not crash. The network trains, but badly, and you do not know why.
    So test each backward pass against a slow method that is easy to write: the central difference

    $$\frac{\partial L}{\partial \theta_i} \approx \frac{L(\theta_i + \varepsilon) - L(\theta_i - \varepsilon)}{2\varepsilon}.$$

    1. Complete `numerical_gradient(params, X, y, eps)`. The loops are given. For each number of each array:
       add `eps` and compute the loss, subtract `eps` and compute the loss, put the old value back, and store the central difference.
       Compute the loss with `ref_cross_entropy(ref_forward(params, X)[1], y)`.
    2. Write `relative_error(ga, gn)` $= \lVert g_a - g_n\rVert / (\lVert g_a\rVert + \lVert g_n\rVert)$.
       The helper `flat(grads)` makes one vector from a list of `(gW, gb)` pairs.

    All arrays are `float64`. With `float32` the central difference has too few digits.
    The check then tests the reference backward pass, a backward pass with a typical error, and your `backward` of Exercise 5.
    """)
    return


@app.cell
def ex6(flat, np, ref_cross_entropy, ref_forward):
    # ✏️ YOUR TURN: replace each `None`.
    def numerical_gradient(params, X, y, eps=1e-5):
        grads = []
        for W, b in params:
            gW, gb = np.zeros_like(W), np.zeros_like(b)
            for arr, g_arr in ((W, gW), (b, gb)):
                for i in np.ndindex(arr.shape):
                    old = arr[i]
                    arr[i] = old + eps
                    loss_plus = None          # the loss with this number increased
                    arr[i] = old - eps
                    loss_minus = None         # the loss with this number decreased
                    arr[i] = old
                    g_arr[i] = None           # the central difference
            grads.append((gW, gb))
        return grads

    def relative_error(ga, gn):
        a, n = flat(ga), flat(gn)
        return None

    return numerical_gradient, relative_error


@app.cell(hide_code=True)
def ex6_check(GC_X, GC_Y, backward, checklist, copy_params, gc_params, mo, np, numerical_gradient, ref_backward, ref_forward,
              ref_numerical_gradient, relative_error, safe, same_params, todo):
    def _broken(params, A, p, y):
        # a typical error: the ReLU mask is missing
        delta = p.copy()
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        grads = [None] * len(params)
        for l in range(len(params) - 1, -1, -1):
            W, b = params[l]
            grads[l] = (A[l].T @ delta, delta.sum(0))
            if l > 0:
                delta = delta @ W.T
        return grads

    if todo(numerical_gradient) or todo(relative_error):
        _out = checklist([], "Complete `numerical_gradient` and `relative_error` in the cell above.")
    else:
        _par = gc_params(0)
        _A, _p = ref_forward(_par, GC_X)
        _ga = ref_backward(_par, _A, _p, GC_Y)
        _gn, _e1 = safe(numerical_gradient, copy_params(_par), GC_X, GC_Y, 1e-5)
        _rn = ref_numerical_gradient(copy_params(_par), GC_X, GC_Y, 1e-5)
        _neg = [(-a, -b) for a, b in _ga]
        _r0, _e2 = safe(relative_error, _ga, _ga)
        _r1, _ = safe(relative_error, _ga, _neg)
        _okn = _gn is not None and same_params(_gn, _rn, 1e-7)
        _ea = safe(relative_error, _ga, _gn)[0] if _okn else None
        _eb = safe(relative_error, _broken(_par, _A, _p, GC_Y), _gn)[0] if _okn else None
        _fmt = lambda v: "–" if v is None else f"{v:.1e}"
        _items = [(_r0 is not None and abs(_r0) < 1e-12 and _r1 is not None and abs(_r1 - 1) < 1e-12,
                   f"`relative_error` is 0 for two equal gradients and 1 for g and −g {_e2 or ''}"),
                  (bool(_okn), f"`numerical_gradient` is equal to the reference for a network 6-5-4-3 {_e1 or ''}"),
                  (_ea is not None and _ea < 1e-7, f"reference backward pass: relative error {_fmt(_ea)} (a correct gradient gives less than 1e-7)"),
                  (_eb is not None and _eb > 1e-3, f"backward pass without the ReLU mask: relative error {_fmt(_eb)} (the check finds the error)")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            if todo(backward):
                _mine = "Your `backward` of Exercise 5 is still open."
            else:
                _gm, _em = safe(backward, _par, _A, _p, GC_Y)
                _err = None if _gm is None else safe(relative_error, _gm, _gn)[0]
                _mine = (f"{'✅' if _err is not None and _err < 1e-7 else '❌'} Your `backward` of Exercise 5: "
                         f"relative error {_fmt(_err)} {_em or ''}")
            _n = sum(W.size + b.size for W, b in _par)
            _parts += [mo.md(f"{_mine}\n\nThe numerical gradient used {2 * _n} forward passes for {_n} parameters. "
                             "**Think:** the patch network of Part 6 has 18 627 parameters. Why do you use the numerical "
                             "gradient only as a test, and only on a small network?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex6_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def numerical_gradient(params, X, y, eps=1e-5):
        grads = []
        for W, b in params:
            gW, gb = np.zeros_like(W), np.zeros_like(b)
            for arr, g_arr in ((W, gW), (b, gb)):
                for i in np.ndindex(arr.shape):
                    old = arr[i]
                    arr[i] = old + eps
                    loss_plus = ref_cross_entropy(ref_forward(params, X)[1], y)
                    arr[i] = old - eps
                    loss_minus = ref_cross_entropy(ref_forward(params, X)[1], y)
                    arr[i] = old
                    g_arr[i] = (loss_plus - loss_minus) / (2 * eps)
            grads.append((gW, gb))
        return grads

    def relative_error(ga, gn):
        a, n = flat(ga), flat(gn)
        return np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n))
    ```
    - The central difference has an error of order ε². The forward difference has an error of order ε.
    - A relative error below about 1e-7 means "correct". An error near 1e-2 or larger means "wrong".
    - **A trap with ReLU.** The ReLU has a kink at 0. If a weighted sum is exactly 0, the central difference gives half of the slope.
      This occurs when all biases are 0 and all hidden units of the layer before are off for one row. So the test network
      has small random biases. The lecture uses tanh for its gradient check for the same reason.
    """)})
    return


@app.cell(hide_code=True)
def s4(mo):
    mo.md(r"""
    ---
    # Part 4 · Train: how do you make it converge?

    ## 4.1 · ✏️ Exercise 7: mini-batch gradient descent

    The gradient of all training rows is expensive, and it is not necessary. **Stochastic gradient descent (SGD)** uses the
    gradient of a small random set of training rows (a *mini-batch*) for each step. One pass through all training rows is one **epoch**.

    Complete `train_sgd(params, X, y, lr, epochs, batch, rng)`:

    1. Compute the gradients of the mini-batch with `ref_backward(params, A, p, y[rows])`.
    2. Make the new list `params`: for every layer, `(W - lr * gW, b - lr * gb)`. Do not change the old arrays in place.

    The function returns the parameters and the loss of all training rows after each epoch.
    The training rows are the candidates of the images A, C and D, with standardised descriptors (`DTR`, `YTR`).
    """)
    return


@app.cell
def ex7(np, ref_backward, ref_cross_entropy, ref_forward):
    # ✏️ YOUR TURN: replace each `None`.
    def train_sgd(params, X, y, lr, epochs, batch, rng):
        losses = []
        for epoch in range(epochs):
            order = rng.permutation(len(y))               # a new random order in every epoch
            for start in range(0, len(y), batch):
                rows = order[start:start + batch]
                A, p = ref_forward(params, X[rows])
                grads = None          # the gradients of this mini-batch
                params = None         # one gradient step for every layer
            losses.append(ref_cross_entropy(ref_forward(params, X)[1], y))
        return params, np.array(losses)

    return (train_sgd,)


@app.cell(hide_code=True)
def ex7_check(DTR, YTR, checklist, mo, np, plt, ref_cross_entropy, ref_forward, ref_he_init, ref_train_sgd, safe, same,
              same_params, todo, train_sgd):
    if todo(train_sgd):
        _out = checklist([], "Complete `train_sgd` in the cell above.")
    else:
        _start = lambda: ref_he_init([6, 8, 3], np.random.default_rng(3))
        _r, _e = safe(train_sgd, _start(), DTR, YTR, 0.1, 3, 64, np.random.default_rng(4))
        _rp, _rl = ref_train_sgd(_start(), DTR, YTR, 0.1, 3, 64, np.random.default_rng(4))
        _items = [(_r is not None and same(_r[1], _rl), f"the loss of 3 epochs is equal to the reference (same random numbers) {_e or ''}"),
                  (_r is not None and same_params(_r[0], _rp), "the parameters after 3 epochs are equal to the reference")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _fig, _ax = plt.subplots(figsize=(7.5, 3.8))
            _txt = []
            for _lr, _c in ((0.003, "tab:green"), (0.3, "tab:blue"), (3.0, "tab:red")):
                _rng = np.random.default_rng(0)
                _p0 = ref_he_init([6, 32, 3], _rng)
                _l0 = ref_cross_entropy(ref_forward(_p0, DTR)[1], YTR)
                _, _ls = train_sgd(_p0, DTR, YTR, _lr, 100, 64, _rng)
                _ax.plot(np.arange(101), np.r_[_l0, _ls], color=_c, label=f"learning rate {_lr}")
                _txt.append(f"| {_lr} | {_l0:.3f} | {_ls[0]:.3f} | {_ls[9]:.3f} | {_ls[-1]:.3f} |")
            _ax.axhline(np.log(3), color="k", ls=":", label="ln 3")
            _ax.set_xlabel("epoch")
            _ax.set_ylabel("loss of the training rows")
            _ax.set_yscale("log")
            _ax.legend(fontsize=8)
            _fig.tight_layout()
            _parts += [_fig, mo.md("Network 6-32-3, plain SGD, mini-batches of 64 rows, the same start for the three runs.\n\n"
                                   "| learning rate | loss at the start | after 1 epoch | after 10 epochs | after 100 epochs |\n|---|---|---|---|---|\n"
                                   + "\n".join(_txt) +
                                   f"\n\nThe loss at the start must be near ln 3 = {np.log(3):.2f}. "
                                   "A much larger value at the start shows an error in the initialisation or in the data.\n\n"
                                   "**Think:** which of the three curves tells you \"the learning rate is too small\", and which "
                                   "\"too large\"? Why does the loss of one epoch not fall smoothly with a large learning rate?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex7_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def train_sgd(params, X, y, lr, epochs, batch, rng):
        losses = []
        for epoch in range(epochs):
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch):
                rows = order[start:start + batch]
                A, p = ref_forward(params, X[rows])
                grads = ref_backward(params, A, p, y[rows])
                params = [(W - lr * gW, b - lr * gb) for (W, b), (gW, gb) in zip(params, grads)]
            losses.append(ref_cross_entropy(ref_forward(params, X)[1], y))
        return params, np.array(losses)
    ```
    - **Too small:** the loss falls in a straight, slow line. The run stops before it converges.
    - **Too large:** each step goes past the minimum. The loss jumps, stops falling or rises.
    - **Good:** the loss falls fast in the first epochs and then becomes flat.

    The gradient of a mini-batch is a noisy estimate of the full gradient. The noise is the price for many cheap steps per epoch.
    The learning rate is the first hyperparameter to tune: try values that differ by a factor of about 3 to 10.
    """)})
    return


@app.cell(hide_code=True)
def s4_2(mo):
    mo.md(r"""
    ## 4.2 · ✏️ Exercise 8: the initialisation

    The weights start as random numbers. Their scale decides if a signal can go through many layers.
    For a ReLU layer with $D_\text{in}$ inputs, the **He initialisation** keeps the scale of the activations constant from layer to layer:

    $$W_{ij} \sim \mathcal N\!\Big(0,\ \frac{2}{D_\text{in}}\Big), \qquad b_j = 0 .$$

    Write `he_init(sizes, rng, scale)`. `sizes` is the list of layer sizes, for example `[6, 32, 3]`.
    For each layer, draw `W` with `rng.normal(0, std, (D_in, D_out))`, where `std = scale * sqrt(2 / D_in)`.
    The bias is a vector of zeros. Return the list of pairs `(W, b)`.

    With `scale = 1` this is the He initialisation. The check then uses other values of `scale` in a network with 10 layers.
    """)
    return


@app.cell
def ex8(np):
    # ✏️ YOUR TURN: replace each `None`.
    def he_init(sizes, rng, scale=1.0):
        params = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            W = None                  # [n_in, n_out] random weights
            b = None                  # [n_out] zeros
            params.append((W, b))
        return params

    return (he_init,)


@app.cell(hide_code=True)
def ex8_check(FD, TR, YTR, DTR, checklist, he_init, mo, np, plt, ref_forward, ref_he_init, ref_train_sgd, safe, same_params, todo):
    if todo(he_init):
        _out = checklist([], "Complete `he_init` in the cell above.")
    else:
        _r, _e = safe(he_init, [6, 32, 3], np.random.default_rng(0))
        _ref = ref_he_init([6, 32, 3], np.random.default_rng(0))
        _big, _ = safe(he_init, [400, 300, 3], np.random.default_rng(1))
        _big2, _ = safe(he_init, [400, 300, 3], np.random.default_rng(1), 0.5)
        _okstd = False
        try:
            _okstd = (abs(_big[0][0].std() / np.sqrt(2 / 400) - 1) < 0.02 and abs(_big[1][0].std() / np.sqrt(2 / 300) - 1) < 0.1
                      and abs(_big2[0][0].std() / (0.5 * np.sqrt(2 / 400)) - 1) < 0.02)
        except Exception:  # noqa: BLE001
            pass
        _items = [(_r is not None and len(_r) == 2 and np.shape(_r[0][0]) == (6, 32) and np.shape(_r[1][1]) == (3,)
                   and not np.any(_r[0][1]), f"network 6-32-3: two pairs (W, b) with the correct shapes; the biases are zero {_e or ''}"),
                  (bool(_okstd), "the standard deviation of the weights is scale · √(2 / D_in)"),
                  (_r is not None and same_params(_r, _ref), "equal to the reference (same random numbers)")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.8))
            _Xr = np.random.default_rng(0).normal(size=(500, 256))
            _txt = []
            for _sc, _c in ((0.5, "tab:green"), (1.0, "tab:blue"), (2.0, "tab:red")):
                _A, _ = ref_forward(he_init([256] * 11 + [3], np.random.default_rng(1), _sc), _Xr)
                _rms = [np.sqrt(np.mean(a ** 2)) for a in _A[:11]]
                _ax[0].plot(range(11), _rms, "o-", color=_c, label=f"scale {_sc}")
                _txt.append(f"scale {_sc}: {_rms[-1]:.2g}")
            _ax[0].set_yscale("log")
            _ax[0].set_xlabel("layer (0 = input)")
            _ax[0].set_ylabel("RMS of the activations")
            _ax[0].legend(fontsize=8)
            _res = {}
            for _n, _F in (("standardised descriptors", DTR), ("descriptors as they are", FD[TR])):
                _rng = np.random.default_rng(0)
                _, _ls = ref_train_sgd(he_init([6, 32, 3], _rng), _F, YTR, 0.3, 100, 64, _rng)
                _ax[1].plot(np.arange(1, 101), _ls, label=_n)
                _res[_n] = _ls[-1]
            _ax[1].set_xlabel("epoch")
            _ax[1].set_ylabel("loss of the training rows")
            _ax[1].legend(fontsize=8)
            _fig.tight_layout()
            _sd = FD[TR].std(0)
            _parts += [_fig, mo.md("**Left:** 10 hidden layers with 256 hidden units, random input. RMS of the activations after layer 10: "
                                   + "; ".join(_txt) + ". A factor of 2 in the weights becomes a factor of 2¹⁰ after 10 layers. "
                                   "The gradients go back through the same matrices and have the same problem.\n\n"
                                   f"**Right:** network 6-32-3, plain SGD, learning rate 0.3. Loss after 100 epochs: "
                                   f"{_res['standardised descriptors']:.3f} with standardised descriptors, "
                                   f"{_res['descriptors as they are']:.3f} with the descriptors as they are. "
                                   f"The standard deviations of the six descriptors go from {_sd.min():.2g} to {_sd.max():.2g}.\n\n"
                                   "**Think:** the He initialisation assumes inputs with a standard deviation of about 1. "
                                   "What happens to a hidden unit when one input is 100 times larger than the others? "
                                   "A tree of Week 5 needs no standardisation. Why does a network need it?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex8_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def he_init(sizes, rng, scale=1.0):
        params = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            W = rng.normal(0, scale * np.sqrt(2 / n_in), (n_in, n_out))
            b = np.zeros(n_out)
            params.append((W, b))
        return params
    ```
    A sum of $D_\text{in}$ terms with weight variance $v$ has the variance $D_\text{in}\,v$ times the mean square of the inputs.
    The ReLU sets half of the values to zero, so it halves the mean square. With $v = 2/D_\text{in}$ the two factors cancel.
    With smaller weights the signal vanishes, with larger weights it explodes, and both effects are exponential in the depth.

    Standardise the inputs with the mean and the standard deviation of the **training rows** only. Use the same two numbers for the new image.
    Statistics of the test rows must not enter the model (Unit 4).
    """)})
    return


@app.cell(hide_code=True)
def s4_3(mo):
    mo.md(r"""
    ## 4.3 · The training function for the rest of the notebook

    The function `fit` puts the parts together: He initialisation, forward pass, backward pass, mini-batches.
    Two things are new:

    - **Adam** replaces the plain gradient step. Adam keeps a running mean `m` of each gradient and a running mean `v` of its square.
      The step of each parameter is `lr * m / sqrt(v)`. So each parameter has its own step size, and one learning rate
      (about 1e-3) works for many problems.
    - **Weight decay** `wd` adds the penalty $\frac{\text{wd}}{2}\sum w^2$ to the loss (Exercise 9).

    `watch` is a dictionary of data sets. After each epoch, `fit` stores the loss and the accuracy of each of them.
    Read the code. All of its parts are yours.
    """)
    return


@app.cell
def fit_cell(np, ref_backward, ref_cross_entropy, ref_forward, ref_he_init):
    def fit(X, y, sizes, lr=3e-3, epochs=200, batch=64, wd=0.0, seed=0, scale=1.0, watch=None, augment=None):
        """Train a network with the layer sizes `sizes` with Adam. Returns (params, history).

        watch   : {"name": (X, y)}; the history then has "name_loss" and "name_acc", one value per epoch.
        augment : function (X, rng) -> X; it makes the training rows of one epoch (Part 6).
        scale   : factor for the He initialisation (0 gives zero weights: the start of a linear model).
        """
        rng = np.random.default_rng(seed)
        params = ref_he_init(sizes, rng, scale)
        arrays = [a for pair in params for a in pair]           # W1, b1, W2, b2, ...: Adam changes them in place
        m = [np.zeros_like(a) for a in arrays]
        v = [np.zeros_like(a) for a in arrays]
        hist = {}
        t = 0
        for epoch in range(epochs):
            Xe = augment(X, rng) if augment else X
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch):
                rows = order[start:start + batch]
                A, p = ref_forward(params, Xe[rows])
                grads = ref_backward(params, A, p, y[rows], wd)
                t += 1
                for i, gr in enumerate(a for pair in grads for a in pair):
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    arrays[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
            for name, (Xw, yw) in (watch or {}).items():
                p = ref_forward(params, Xw)[1]
                hist.setdefault(name + "_loss", []).append(ref_cross_entropy(p, yw))
                hist.setdefault(name + "_acc", []).append(np.mean(p.argmax(1) == yw))
        return params, {k: np.array(q) for k, q in hist.items()}

    def predict(params, X):
        """The class with the largest probability for every row."""
        return ref_forward(params, X)[1].argmax(1)

    def n_params(sizes):
        return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:]))

    return fit, n_params, predict


@app.cell(hide_code=True)
def s5(mo):
    mo.md(r"""
    ---
    # Part 5 · Validate: is the network better than the ladder on a new image?

    ## 5.1 · Random folds against a new image

    The claim is the claim of Week 5: *the model labels the candidates of a **new image** of this specimen.*
    So the test is: train on three images, test on the fourth image, and do this for each image (leave one image out).
    For comparison, the cell also uses 5 random folds, which mix the candidates of all images.

    The cell trains two models on the six invariant descriptors, for both types of folds:

    - **logistic regression**: a network without a hidden layer (sizes 6-3). This is the softmax version of the neuron of Part 1.
    - **network 6-32-3**: one hidden layer with 32 hidden units.

    Each fold standardises the descriptors with its own training rows.
    """)
    return


@app.cell
def ladder_cell(FD, fit, g, n_params, np, predict, standardise, y):
    _perm = np.random.default_rng(0).permutation(len(y)) % 5
    FOLDS = {"new image": [(g != _i, g == _i) for _i in range(4)],          # (training rows, test rows)
             "random folds": [(_perm != _i, _perm == _i) for _i in range(5)]}

    def cv_predict(F, folds, how, sizes, **kw):
        """Train one network per fold; return the prediction for every row when it was a test row."""
        pred = np.zeros(len(y), int)
        for train, test in folds:
            S = standardise(F, train, how)
            params, _ = fit(S[train], y[train], sizes, **kw)
            pred[test] = predict(params, S[test])
        return pred

    LADDER = {}
    for _name, _sizes, _kw in (("logistic regression", [6, 3], dict(scale=0.0)), ("network 6-32-3", [6, 32, 3], {})):
        _row = {"parameters": n_params(_sizes)}
        for _scheme, _folds in FOLDS.items():
            _pred = cv_predict(FD, _folds, "column", _sizes, lr=3e-3, epochs=200, **_kw)
            _row[_scheme] = np.mean(_pred == y)
            if _scheme == "new image":
                _row["per image"] = [np.mean(_pred[g == _i] == y[g == _i]) for _i in range(4)]
        LADDER[_name] = _row
        print(f"{_name:20s} random folds {_row['random folds']:.3f} | new image {_row['new image']:.3f} | per image {np.round(_row['per image'], 3)}")
    MAJORITY = float(np.mean(y == np.bincount(y).argmax()))
    return FOLDS, LADDER, MAJORITY, cv_predict


@app.cell(hide_code=True)
def ladder_text(IMG, LADDER, MAJORITY, mo):
    _rows = "\n".join(f"| {n} | {r['parameters']} | {100 * r['random folds']:.1f} % | **{100 * r['new image']:.1f} %** | "
                      + " / ".join(f"{100 * a:.0f}" for a in r["per image"]) + " |" for n, r in LADDER.items())
    _d = 100 * (LADDER["network 6-32-3"]["new image"] - LADDER["logistic regression"]["new image"])
    mo.md(f"| model, 6 descriptors | parameters | random folds | new image | new image = {' / '.join(IMG)} |\n|---|---|---|---|---|\n"
          f"| majority class | 0 | {100 * MAJORITY:.1f} % | {100 * MAJORITY:.1f} % | |\n" + _rows +
          "\n| random forest (from the lecture) | | 87.3 % | 84.0 % | |\n\n"
          f"The hidden layer adds {_d:.1f} points on a new image. The row of the random forest is from the lecture (300 trees, the same folds); "
          "this notebook does not train it again. Compare the network with that row.\n\n"
          "**Think:** is the network better than the random forest of Week 5? Each model loses some points from random folds "
          "to a new image. Which number do you report?")
    return


@app.cell(hide_code=True)
def s5_2(mo):
    mo.md(r"""
    ## 5.2 · How many hidden units?

    The next cell trains networks with one hidden layer of 4, 8 and 128 hidden units, and tests each on a new image.
    The values for 0 and 32 hidden units come from the table above.
    """)
    return


@app.cell
def width_cell(FD, FOLDS, LADDER, cv_predict, mo, n_params, np, plt, y):
    WIDTH = {0: LADDER["logistic regression"]["new image"], 32: LADDER["network 6-32-3"]["new image"]}
    for _H in (4, 8, 128):
        WIDTH[_H] = np.mean(cv_predict(FD, FOLDS["new image"], "column", [6, _H, 3], lr=3e-3, epochs=200) == y)
    _Hs = sorted(WIDTH)
    _fig, _ax = plt.subplots(figsize=(6.5, 3.4))
    _ax.plot(range(len(_Hs)), [100 * WIDTH[_H] for _H in _Hs], "o-")
    _ax.set_xticks(range(len(_Hs)), [f"{_H}\n({n_params([6, _H, 3] if _H else [6, 3])})" for _H in _Hs])
    _ax.set_xlabel("hidden units (parameters)")
    _ax.set_ylabel("accuracy on a new image (%)")
    _fig.tight_layout()
    mo.hstack([_fig, mo.md("| hidden units | new image |\n|---|---|\n" + "\n".join(f"| {_H} | {100 * WIDTH[_H]:.1f} % |" for _H in _Hs) +
                           "\n\nOne seed per point. From the lecture: two seeds differ by up to about 1 point.\n\n"
                           "**Think:** from 32 to 128 hidden units the network has four times the parameters. What does it gain? "
                           "What limits the accuracy now: the model or the six descriptors?")], widths=[1.3, 1])
    return


@app.cell(hide_code=True)
def s5_3(mo):
    mo.md(r"""
    ## 5.3 · A network that is too large learns the training rows

    The next cell trains a network 6-256-256-3 on the training rows of the images A, C and D for 300 epochs.
    After each epoch it stores the loss of the training rows and the loss of the new image B.
    """)
    return


@app.cell
def overfit_cell(DTE, DTR, YTE, YTR, fit, n_params):
    OVER_SIZES = [6, 256, 256, 3]
    _, H_OVER = fit(DTR, YTR, OVER_SIZES, lr=3e-3, epochs=300, watch={"train": (DTR, YTR), "new": (DTE, YTE)})
    print(f"{n_params(OVER_SIZES)} parameters, {len(YTR)} training rows")
    return H_OVER, OVER_SIZES


@app.cell(hide_code=True)
def overfit_plot(H_OVER, OVER_SIZES, YTR, mo, n_params, np, plt):
    _k = int(np.argmin(H_OVER["new_loss"]))
    _ep = np.arange(1, len(H_OVER["new_loss"]) + 1)
    _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.8))
    _ax[0].plot(_ep, H_OVER["train_loss"], label="training rows (A, C, D)")
    _ax[0].plot(_ep, H_OVER["new_loss"], label="new image B")
    _ax[0].plot(_k + 1, H_OVER["new_loss"][_k], "ko")
    _ax[0].set_yscale("log")
    _ax[0].set_ylabel("loss")
    _ax[1].plot(_ep, 100 * H_OVER["train_acc"], label="training rows (A, C, D)")
    _ax[1].plot(_ep, 100 * H_OVER["new_acc"], label="new image B")
    _ax[1].set_ylabel("accuracy (%)")
    for _a in _ax:
        _a.set_xscale("log")
        _a.set_xlabel("epoch")
        _a.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        f"The network has {n_params(OVER_SIZES)} parameters for {len(YTR)} training rows. "
        f"The loss of the new image is lowest at epoch {_k + 1} ({H_OVER['new_loss'][_k]:.2f}, accuracy {100 * H_OVER['new_acc'][_k]:.1f} %). "
        f"At epoch {len(_ep)} it is {H_OVER['new_loss'][-1]:.2f} (accuracy {100 * H_OVER['new_acc'][-1]:.1f} %), "
        f"while the loss of the training rows fell to {H_OVER['train_loss'][-1]:.3f} "
        f"(accuracy {100 * H_OVER['train_acc'][-1]:.1f} %). "
        "From the lecture: with 600 epochs the loss of the new image rises to 1.55 and the loss of the training rows falls to 0.025.\n\n"
        "**Think:** the accuracy on the new image falls by a few points, but the loss becomes several times larger. "
        "What does the network do with the candidates that it labels wrongly? "
        "The black point is the best epoch. Can you use image B to find it, and then report the accuracy on image B?")])
    return


@app.cell(hide_code=True)
def s5_4(mo):
    mo.md(r"""
    ## 5.4 · ✏️ Exercise 9: early stopping and weight decay

    Two standard methods against overfitting:

    - **Early stopping.** Measure the loss on a **validation** set after each epoch. Stop when this loss did not improve
      for `patience` epochs. Keep the weights of the best epoch.
    - **Weight decay.** Add the penalty $\frac{\text{wd}}{2}\sum w^2$ to the loss. Its gradient is $\text{wd}\cdot W$.
      Large weights now cost something, so the network cannot make its answers arbitrarily confident.

    The validation image selects the epoch. So it is not a test image any more. The honest protocol uses three roles:
    **train on the images C and D, validate on image A, test on image B.**

    1. Write `stop_epoch(val_loss, patience)`. Go through the epochs. Remember the index `best` of the lowest loss so far.
       Stop when the current epoch is `patience` epochs or more after `best`. Return `best` (the first epoch has the index 0).
    2. Write `weight_decay(grads, params, wd)`. It returns the list of gradients with `wd * W` added to each weight gradient.
       The bias gradients do not change.
    """)
    return


@app.cell
def ex9():
    # ✏️ YOUR TURN: replace each `None`.
    def stop_epoch(val_loss, patience):
        best = 0
        for epoch in range(len(val_loss)):
            if None:                  # is this epoch better than the best epoch so far?
                best = epoch
            if None:                  # no improvement for `patience` epochs?
                break
        return best

    def weight_decay(grads, params, wd):
        return None                   # list of (gW + wd * W, gb)

    return stop_epoch, weight_decay


@app.cell
def early_runs(FD, OVER_SIZES, fit, g, standardise, y):
    # Train on the images C and D, validate on image A, test on image B. One run without and one with weight decay.
    _tr, _va, _te = g >= 2, g == 0, g == 1
    _S = standardise(FD, _tr)
    H_ES = {}
    for _wd in (0.0, 1e-3):
        _, H_ES[_wd] = fit(_S[_tr], y[_tr], OVER_SIZES, lr=3e-3, epochs=120, wd=_wd,
                           watch={"train": (_S[_tr], y[_tr]), "val": (_S[_va], y[_va]), "test": (_S[_te], y[_te])})
    return (H_ES,)


@app.cell(hide_code=True)
def ex9_check(GC_X, GC_Y, H_ES, checklist, gc_params, mo, np, plt, ref_backward, ref_forward, ref_stop_epoch, ref_weight_decay,
              safe, same_params, stop_epoch, todo, weight_decay):
    if todo(stop_epoch) or todo(weight_decay):
        _out = checklist([], "Write `stop_epoch` and `weight_decay` in the cell above.")
    else:
        _v = [5.0, 4.0, 3.0, 3.5, 3.6, 3.7, 2.0, 1.0]
        _s3, _e1 = safe(stop_epoch, _v, 3)
        _s10, _ = safe(stop_epoch, _v, 10)
        _sm, _ = safe(stop_epoch, [3.0, 2.0, 1.0], 2)
        _sr, _ = safe(stop_epoch, H_ES[0.0]["val_loss"], 20)
        _par = gc_params(2)
        _A, _p = ref_forward(_par, GC_X)
        _gr = ref_backward(_par, _A, _p, GC_Y)
        _w, _e2 = safe(weight_decay, _gr, _par, 0.1)
        _items = [(_s3 == 2 and _s10 == 7, f"losses 5, 4, 3, 3.5, 3.6, 3.7, 2, 1: patience 3 keeps epoch index 2; patience 10 keeps index 7 {_e1 or ''}"),
                  (_sm == 2, "a loss that always falls: keep the last epoch"),
                  (_sr == ref_stop_epoch(H_ES[0.0]["val_loss"], 20), "the validation curve of the run below: equal to the reference"),
                  (_w is not None and same_params(_w, ref_weight_decay(_gr, _par, 0.1), 1e-9)
                   and same_params(_w, ref_backward(_par, _A, _p, GC_Y, 0.1), 1e-9),
                   f"`weight_decay` adds wd · W to the weight gradients and leaves the bias gradients {_e2 or ''}")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _h, _hw = H_ES[0.0], H_ES[1e-3]
            _k = stop_epoch(_h["val_loss"], 20)
            _kw = stop_epoch(_hw["val_loss"], 20)
            _ep = np.arange(1, len(_h["val_loss"]) + 1)
            _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
            for _a, _q, _kk, _t in ((_ax[0], _h, _k, "no weight decay"), (_ax[1], _hw, _kw, "weight decay 0.001")):
                _a.plot(_ep, _q["train_loss"], label="training images C, D")
                _a.plot(_ep, _q["val_loss"], label="validation image A")
                _a.plot(_ep, _q["test_loss"], label="test image B")
                _a.axvline(_kk + 1, color="k", lw=0.8)
                _a.set_yscale("log")
                _a.set_xlabel("epoch")
                _a.set_title(f"{_t}: early stopping keeps epoch {_kk + 1}")
                _a.legend(fontsize=8)
            _ax[0].set_ylabel("loss")
            _fig.tight_layout()
            _row = lambda n, q, i: f"| {n} | {i + 1} | {q['val_loss'][i]:.2f} | {q['test_loss'][i]:.2f} | {100 * q['test_acc'][i]:.1f} % |"
            _last = len(_ep) - 1
            _parts += [_fig, mo.md("Network 6-256-256-3, patience 20 epochs.\n\n"
                                   "| method | epoch | loss on validation image A | loss on test image B | accuracy on test image B |\n|---|---|---|---|---|\n"
                                   + "\n".join([_row("no method: the last epoch", _h, _last), _row("early stopping", _h, _k),
                                                _row("weight decay: the last epoch", _hw, _last), _row("weight decay and early stopping", _hw, _kw)]) +
                                   "\n\n**Think:** which method changes the loss most, and which changes the accuracy most? "
                                   "The loss on image A at the kept epoch is a selected number. Why is the loss on image B the number to report? "
                                   "Early stopping costs one image of training data. When is this price too high?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex9_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def stop_epoch(val_loss, patience):
        best = 0
        for epoch in range(len(val_loss)):
            if val_loss[epoch] < val_loss[best]:
                best = epoch
            if epoch - best >= patience:
                break
        return best

    def weight_decay(grads, params, wd):
        return [(gW + wd * W, gb) for (gW, gb), (W, b) in zip(grads, params)]
    ```
    - Early stopping is the stage selection of boosting in Week 5: the number of epochs is a measure of the complexity.
    - The patience protects against a stop at a random small rise of the noisy validation curve.
    - Weight decay is ridge regression (Unit 4) for a network. It keeps the weights small, so the loss of the new image rises much less.
    - A value that you selected with a set (the epoch, the weight decay, the number of hidden units) makes the score of this set optimistic.
      Report the score of a set that selected nothing.
    """)})
    return


@app.cell(hide_code=True)
def s6(mo):
    mo.md(r"""
    ---
    # Part 6 · Features: what did the network learn, and what not?

    ## 6.1 · From descriptors to pixels

    The six descriptors were made by hand in Week 5. A network can also read the image directly.
    `Z` holds one **patch** of 16 × 16 samples around each candidate (0.9 nm wide, 0.06 nm per sample).
    Each patch is standardised with its own pixels: mean 0 and standard deviation 1. So the gain and the offset of the detector are removed.
    The input of the network is the row of the 256 pixels of a patch.
    """)
    return


@app.cell(hide_code=True)
def patch_gallery(CLASSES, IMG, NPX, STEP_NM, Z, g, mo, np, plt, y):
    _rng = np.random.default_rng(0)
    _fig, _ax = plt.subplots(3, 12, figsize=(12, 3.4))
    for _c in range(3):
        for _j in range(12):
            _i = _rng.choice(np.nonzero((y == _c) & (g == _j % 4))[0])
            _ax[_c, _j].imshow(Z[_i], cmap="gray", vmin=-2.5, vmax=2.5)
            _ax[_c, _j].set_xticks([])
            _ax[_c, _j].set_yticks([])
            _ax[_c, _j].grid(False)
            if _c == 0:
                _ax[_c, _j].set_title(f"image {IMG[_j % 4]}", fontsize=8)
        _ax[_c, 0].set_ylabel(CLASSES[_c].replace(" column", ""), fontsize=8)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(f"Random patches of each class and each image; {NPX} × {NPX} samples, {NPX * STEP_NM:.2f} nm wide. "
                           "The candidate is at the centre of its patch.")])
    return


@app.cell
def patch_net(FP, TE, TR, YTE, YTR, fit, n_params, np, predict):
    # The patch network: 256 pixels -> 64 hidden units -> 32 hidden units -> 3 classes.
    # Training rows: images A, C, D. New image: B. Two runs: without and with weight decay.
    PATCH_SIZES = [256, 64, 32, 3]
    _watch = {"train": (FP[TR], YTR), "new": (FP[TE], YTE)}
    P_PLAIN, H_PLAIN = fit(FP[TR], YTR, PATCH_SIZES, lr=1e-3, epochs=60, watch=_watch)
    P_NET, H_PATCH = fit(FP[TR], YTR, PATCH_SIZES, lr=1e-3, epochs=150, wd=0.1, watch=_watch)
    ACC_PATCH_B = float(np.mean(predict(P_NET, FP[TE]) == YTE))
    print(f"{n_params(PATCH_SIZES)} parameters; accuracy on the new image B: "
          f"{np.mean(predict(P_PLAIN, FP[TE]) == YTE):.3f} without weight decay, {ACC_PATCH_B:.3f} with a weight decay of 0.1")
    return ACC_PATCH_B, H_PATCH, H_PLAIN, PATCH_SIZES, P_NET, P_PLAIN


@app.cell(hide_code=True)
def filters_plot(H_PATCH, H_PLAIN, PATCH_SIZES, P_NET, P_PLAIN, mo, n_params, np, plt):
    _fig, _ax = plt.subplots(4, 33, figsize=(13, 2.1), gridspec_kw={"wspace": 0.06, "hspace": 0.06})
    _stat = []
    for _k, (_par, _h) in enumerate(((P_PLAIN, H_PLAIN), (P_NET, H_PATCH))):
        _W = _par[0][0]                                # [256, 64]: one column per hidden unit
        _v = np.percentile(np.abs(_W), 99.8)           # one colour scale per network
        _size = np.abs(_W).sum(0)
        for _j in range(64):
            _a = _ax[_j // 16, 17 * _k + _j % 16]
            _a.imshow(_W[:, _j].reshape(16, 16), cmap="RdBu_r", vmin=-_v, vmax=_v)
        _stat.append((len(_h["new_loss"]), _h["train_acc"][-1], _h["new_acc"][-1], _h["train_loss"][-1], _h["new_loss"][-1],
                      np.sum(_W ** 2), int(np.sum(_size < 1e-3 * _size.max()))))
    for _a in _ax.ravel():
        _a.set_xticks([])
        _a.set_yticks([])
        _a.grid(False)
    for _a in _ax[:, 16]:
        _a.axis("off")
    _fig.suptitle("left: no weight decay                                                                  right: weight decay 0.1", fontsize=9)
    _row = lambda n, q: (f"| {n} | {q[0]} | {100 * q[1]:.1f} % | **{100 * q[2]:.1f} %** | {q[3]:.4f} | {q[4]:.3f} | {q[5]:.1f} | {q[6]} of 64 |")
    mo.vstack([mo.md(
        "## 6.2 · The first layer as images\n\n"
        "Each hidden unit of the first layer has 256 weights, one per pixel. The figure shows the weights of the 64 hidden units "
        "as 16 × 16 images (red: positive, blue: negative). A hidden unit is on when the patch looks like its weight image. "
        f"The network {'-'.join(map(str, PATCH_SIZES))} has {n_params(PATCH_SIZES)} parameters. "
        "The cell above trained it two times: without weight decay, and with a weight decay of 0.1."), _fig, mo.md(
        "| patch network | epochs | accuracy, training rows | accuracy, new image B | loss, training rows | loss, new image B | "
        "sum of w² in layer 1 | hidden units with weights of zero |\n|---|---|---|---|---|---|---|---|\n"
        + _row("no weight decay", _stat[0]) + "\n" + _row("weight decay 0.1", _stat[1]) +
        "\n\nThe rest of Part 6 uses the network with weight decay.\n\n"
        "**Think:** the two networks have a similar accuracy on the new image, but very different weights. "
        "Without weight decay, a weight that does not change the loss keeps its random start value. What does weight decay do to such a weight? "
        "The weight images on the right show a spot at the centre or a pattern of neighbours, at fixed pixel positions. "
        "What happens if the column is not at the centre of the patch?")])
    return


@app.cell(hide_code=True)
def s6_3(mo):
    mo.md(r"""
    ## 6.3 · The ladder with pixels, and the leak of Week 5

    The next cell tests three models on the 256 pixels, each with one new image per fold:

    - **logistic regression** (sizes 256-3), trained with 60 epochs of mini-batches, like the network;
    - **logistic regression**, trained to convergence: 1 000 steps with all training rows and a weight decay of 0.01;
    - the **patch network** 256-64-32-3, trained as in the lecture ladder: 60 epochs, no weight decay.

    Then it trains the patch network on the patches in **raw detector counts** (patch · standard deviation + mean),
    with random folds and with one new image per fold.
    """)
    return


@app.cell
def pixel_ladder(FOLDS, FP, PATCH_SIZES, PMEAN, PSTD, Z, cv_predict, np, y):
    _acc = lambda pred: float(np.mean(pred == y))
    PIX = {
        "logistic regression, 60 epochs": _acc(cv_predict(FP, FOLDS["new image"], "none", [256, 3], lr=1e-3, epochs=60, scale=0.0)),
        "logistic regression, converged": _acc(cv_predict(FP, FOLDS["new image"], "none", [256, 3], lr=3e-2, epochs=1000,
                                                          batch=len(y), wd=1e-2, scale=0.0)),
        "network 256-64-32-3": _acc(cv_predict(FP, FOLDS["new image"], "none", PATCH_SIZES, lr=1e-3, epochs=60)),
    }
    _raw = (Z * PSTD[:, None, None] + PMEAN[:, None, None]).reshape(len(y), -1)      # patches in detector counts
    RAW = {_s: _acc(cv_predict(_raw, FOLDS[_s], "global", PATCH_SIZES, lr=1e-3, epochs=60)) for _s in ("random folds", "new image")}
    for _n, _a in {**PIX, **{f"raw counts, {_s}": _a for _s, _a in RAW.items()}}.items():
        print(f"{_n:34s} {_a:.3f}")
    return PIX, RAW


@app.cell(hide_code=True)
def pixel_text(LADDER, PIX, RAW, mo):
    mo.md(f"""
    | model | input | new image |
    |---|---|---|
    | logistic regression | 6 descriptors | {100 * LADDER["logistic regression"]["new image"]:.1f} % |
    | network 6-32-3 | 6 descriptors | {100 * LADDER["network 6-32-3"]["new image"]:.1f} % |
    | logistic regression, 60 epochs | 256 pixels | {100 * PIX["logistic regression, 60 epochs"]:.1f} % |
    | logistic regression, converged | 256 pixels | {100 * PIX["logistic regression, converged"]:.1f} % |
    | network 256-64-32-3 | 256 pixels | **{100 * PIX["network 256-64-32-3"]:.1f} %** |
    | logistic regression (from the lecture, scikit-learn) | 256 pixels | 94.0 % |
    | random forest (from the lecture) | 256 pixels | 95.7 % |

    - **The gain comes from the input.** A linear model on the pixels is better than every model on the six descriptors.
      The patch contains information that the descriptors do not have. The two hidden layers add little to the converged linear model.
    - **A linear model can converge slowly.** The 256 pixels are strongly correlated, so the loss has directions with very
      different curvature. 60 epochs are not sufficient for the linear model.
    - **The network is not better than the random forest.** On a table of this size a forest is a strong baseline (Week 5).

    | patch network 256-64-32-3 | random folds | new image |
    |---|---|---|
    | patches in raw detector counts | {100 * RAW["random folds"]:.1f} % | **{100 * RAW["new image"]:.1f} %** |

    This is the leak of Week 5 again. In raw counts the network reads the brightness level of each image.
    This helps when the test rows are from the same images, and it fails on a new image.

    **Think:** the standardisation of each patch is one line of code. It changes the accuracy on a new image more than the two hidden layers do.
    Where is the larger part of the work in a machine-learning project: in the model or in the input?
    """)
    return


@app.cell(hide_code=True)
def s6_4(mo):
    mo.md(r"""
    ## 6.4 · ✏️ Exercise 10: is the patch network invariant to a rotation?

    The descriptors of Week 5 are invariant to a rotation of the image by construction. You tested this in Unit 5.
    Now test the patch network in the same way: apply the transformation to the test patches, and measure.

    The helper `transform(Q, angle, shift, flip)` is given. `Q` is a stack of patches `[N, 16, 16]`.
    It rotates the patches by `angle` degrees around the centre, shifts them by `shift = (dy, dx)` patch pixels, and mirrors them left-right if `flip` is true.
    The sampling is bilinear, and each new patch is standardised again.

    Complete `accuracy_vs_angle(params, Q, y, angles)`. For each angle:

    1. Rotate the patches `Q` with `transform`.
    2. Make one row of 256 pixels from each patch (`reshape`), and compute the class with `predict(params, rows)`.
    3. Store the accuracy.
    """)
    return


@app.cell
def ex10(np, predict, transform):
    # ✏️ YOUR TURN: replace each `None`.
    def accuracy_vs_angle(params, Q, y, angles):
        acc = []
        for angle in angles:
            Qa = None                 # [N, 16, 16] the rotated patches
            pred = None               # [N] the class of each rotated patch
            acc.append(np.mean(pred == y))
        return np.array(acc)

    return (accuracy_vs_angle,)


@app.cell(hide_code=True)
def ex10_check(ACC_PATCH_B, P_NET, STEP_NM, TE, YTE, Z, accuracy_vs_angle, checklist, mo, np, plt, predict,
               ref_accuracy_vs_angle, safe, same, todo, transform):
    if todo(accuracy_vs_angle):
        _out = checklist([], "Complete `accuracy_vs_angle` in the cell above.")
    else:
        _Q = Z[TE]
        _r, _e = safe(accuracy_vs_angle, P_NET, _Q, YTE, [0, 20, 90])
        _ref = ref_accuracy_vs_angle(P_NET, _Q, YTE, [0, 20, 90])
        _items = [(_r is not None and np.shape(_r) == (3,) and abs(_r[0] - ACC_PATCH_B) < 1e-9,
                   f"angle 0°: the accuracy is the accuracy of Part 6.2 with weight decay ({100 * ACC_PATCH_B:.1f} %) {_e or ''}"),
                  (same(_r, _ref), "angles 0°, 20°, 90°: equal to the reference")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _ang = np.arange(0, 95, 5)
            _acc = accuracy_vs_angle(P_NET, _Q, YTE, _ang)
            _sh = [0, 0.5, 1, 2, 3]
            _acs = [np.mean(predict(P_NET, transform(_Q, 0.0, (0.0, float(_s))).reshape(len(_Q), -1)) == YTE) for _s in _sh]
            _afl = np.mean(predict(P_NET, transform(_Q, flip=True).reshape(len(_Q), -1)) == YTE)
            _fig, _ax = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.4, 1, 1.2]})
            _ax[0].plot(_ang, 100 * _acc, "o-")
            _ax[0].axhline(100 * np.bincount(YTE).max() / len(YTE), color="k", ls=":", label="majority class of image B")
            _ax[0].set_xlabel("rotation of the test patches (degrees)")
            _ax[0].set_ylabel("accuracy on image B (%)")
            _ax[0].legend(fontsize=8)
            _ax[1].plot(_sh, 100 * np.array(_acs), "o-", color="tab:red")
            _ax[1].set_xlabel("shift of the test patches (patch pixels)")
            _i = int(np.nonzero(YTE == 1)[0][0])
            _ax[2].imshow(np.hstack([_Q[_i], transform(_Q[_i:_i + 1], 20.0)[0], transform(_Q[_i:_i + 1], 0.0, (0.0, 1.0))[0]]),
                          cmap="gray", vmin=-2.5, vmax=2.5)
            _ax[2].set_title("one film patch: as it is, rotated 20°, shifted 1 pixel", fontsize=8)
            _ax[2].set_xticks([])
            _ax[2].set_yticks([])
            _ax[2].grid(False)
            _fig.tight_layout()
            _a = lambda d: 100 * _acc[list(_ang).index(d)]
            _parts += [_fig, mo.md(
                f"| test patches of image B | accuracy |\n|---|---|\n| as they are | {_a(0):.1f} % |\n| rotated by 5° | {_a(5):.1f} % |\n| rotated by 10° | {_a(10):.1f} % |\n"
                f"| rotated by 20° | **{_a(20):.1f} %** |\n| rotated by 45° | {_a(45):.1f} % |\n| rotated by 90° | {_a(90):.1f} % |\n"
                f"| shifted by 1 patch pixel ({1000 * STEP_NM:.0f} pm) | **{100 * _acs[2]:.1f} %** |\n| shifted by 2 patch pixels | {100 * _acs[3]:.1f} % |\n"
                f"| mirrored left-right | {100 * _afl:.1f} % |\n\n"
                "All four images show the crystal in the same orientation, and the column finder puts each candidate at the centre of its patch. "
                "So the network never saw a rotated or a shifted patch.\n\n"
                "**Think:** for a person the three patches on the right show the same thing. Why not for the network? "
                "Compare the accuracy at 20° with the dotted line. What does this tell you? "
                "Which experimental changes give you a rotated or a shifted patch in practice?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex10_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def accuracy_vs_angle(params, Q, y, angles):
        acc = []
        for angle in angles:
            Qa = transform(Q, angle=angle)
            pred = predict(params, Qa.reshape(len(Qa), -1))
            acc.append(np.mean(pred == y))
        return np.array(acc)
    ```
    A fully connected network has **no built-in invariance**. Each weight belongs to one pixel position. A shifted or rotated patch
    is a different point in the space of 256 pixels, and the network has no training rows there. The high accuracy on the new image
    is true only for images with the same orientation, the same magnification and a candidate at the centre.

    A scan rotation, another zone-axis orientation on the detector, drift or a less exact column finder give such changes.
    There are two solutions. You can build the invariance into the architecture (Week 7: a convolutional network shares its weights
    between all positions). Or you can show the network transformed training rows (Exercise 11 below, and Week 8).
    """)})
    return


@app.cell(hide_code=True)
def s6_5(mo):
    mo.md(r"""
    ## 6.5 · ✏️ Exercise 11 (⭐): train with augmentation

    **Data augmentation** makes new training rows from the training rows: in each epoch, each training patch gets a
    random rotation, a random shift and a random mirror operation. The label does not change.

    Write `augment(Q, rng)` for a stack of patches `Q` of shape `[N, 16, 16]`. Draw the random numbers in this order
    (the check uses the same order):

    1. `angle = rng.uniform(0, 360, N)`: one angle per patch.
    2. `dy = rng.uniform(-1, 1, N)`, then `dx = rng.uniform(-1, 1, N)`: shifts of up to 1 patch pixel.
    3. `flip = rng.integers(0, 2, N) == 1`: mirror half of the patches.

    Return `transform(Q, angle, (dy, dx), flip)`. The check then trains the patch network for 150 epochs with your function
    (this takes some seconds) and repeats the test of Exercise 10. The task is harder now, so this run uses a smaller
    weight decay: 0.01.
    """)
    return


@app.cell
def ex11(transform):
    # ✏️ YOUR TURN (optional): replace each `None`.
    def augment(Q, rng):
        N = len(Q)
        angle = None                  # [N] random angles in degrees
        dy = None                     # [N] random shifts along y
        dx = None                     # [N] random shifts along x
        flip = None                   # [N] True for the patches to mirror
        return transform(Q, angle, (dy, dx), flip)

    return (augment,)


@app.cell(hide_code=True)
def ex11_check(FP, PATCH_SIZES, P_NET, STEP_NM, TE, TR, YTE, YTR, Z, augment, checklist, fit, mo, np, plt, predict,
               ref_accuracy_vs_angle, ref_augment, safe, same, todo, transform):
    if todo(augment):
        _out = checklist([], "Optional ⭐: write `augment` in the cell above.")
    else:
        _Q = Z[TE]
        _r, _e = safe(augment, _Q[:200], np.random.default_rng(5))
        _ref = ref_augment(_Q[:200], np.random.default_rng(5))
        _items = [(_r is not None and np.shape(_r) == (200, 16, 16) and np.allclose(np.mean(_r, (1, 2)), 0, atol=1e-9)
                   and np.allclose(np.std(_r, (1, 2)), 1), f"200 patches in, 200 standardised patches out {_e or ''}"),
                  (same(_r, _ref), "equal to the reference (same random numbers)")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _aug = lambda F, rng: augment(F.reshape(-1, 16, 16), rng).reshape(len(F), -1)
            _net, _ = fit(FP[TR], YTR, PATCH_SIZES, lr=1e-3, epochs=150, wd=0.01, augment=_aug)
            _ang = np.arange(0, 95, 5)
            _sh = [0, 0.5, 1, 1.5, 2, 2.5, 3]
            _shift = lambda net: [np.mean(predict(net, transform(_Q, 0.0, (0.0, float(_s))).reshape(len(_Q), -1)) == YTE) for _s in _sh]
            _flip = lambda net: np.mean(predict(net, transform(_Q, flip=True).reshape(len(_Q), -1)) == YTE)
            _ra, _rb = ref_accuracy_vs_angle(P_NET, _Q, YTE, _ang), ref_accuracy_vs_angle(_net, _Q, YTE, _ang)
            _sa, _sb = _shift(P_NET), _shift(_net)
            _fig, _ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
            _ax[0].plot(_ang, 100 * _ra, "o-", label="trained with the patches as they are")
            _ax[0].plot(_ang, 100 * _rb, "o-", label="trained with augmentation")
            _ax[0].set_xlabel("rotation of the test patches (degrees)")
            _ax[0].set_ylabel("accuracy on image B (%)")
            _ax[0].legend(fontsize=8)
            _ax[1].plot(_sh, 100 * np.array(_sa), "o-")
            _ax[1].plot(_sh, 100 * np.array(_sb), "o-")
            _ax[1].axvspan(0, 1, color="tab:orange", alpha=0.12)
            _ax[1].set_xlabel("shift of the test patches (patch pixels); shaded: the range of the augmentation")
            _fig.tight_layout()
            _parts += [_fig, mo.md(
                "| test patches of image B | trained with the patches as they are | trained with augmentation |\n|---|---|---|\n"
                f"| as they are | {100 * _ra[0]:.1f} % | {100 * _rb[0]:.1f} % |\n"
                f"| rotated by 20° | {100 * _ra[4]:.1f} % | {100 * _rb[4]:.1f} % |\n"
                f"| rotated, lowest value from 0° to 90° | {100 * _ra.min():.1f} % | {100 * _rb.min():.1f} % |\n"
                f"| mirrored left-right | {100 * _flip(P_NET):.1f} % | {100 * _flip(_net):.1f} % |\n"
                f"| shifted by 1 patch pixel ({1000 * STEP_NM:.0f} pm) | {100 * _sa[2]:.1f} % | {100 * _sb[2]:.1f} % |\n"
                f"| shifted by 2 patch pixels | {100 * _sa[4]:.1f} % | **{100 * _sb[4]:.1f} %** |\n\n"
                "This is one training run. A run with other random numbers gives values that differ by some points.\n\n"
                "**Think:** the augmented network is good at every angle. Why does it fail at a shift of 2 patch pixels? "
                "It lost some points on the patches as they are. Where did this accuracy go?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex11_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def augment(Q, rng):
        N = len(Q)
        angle = rng.uniform(0, 360, N)
        dy = rng.uniform(-1, 1, N)
        dx = rng.uniform(-1, 1, N)
        flip = rng.integers(0, 2, N) == 1
        return transform(Q, angle, (dy, dx), flip)
    ```
    - Augmentation teaches an invariance with data. The network learns it only **inside the range that you showed**:
      rotations by all angles, but shifts only up to 1 patch pixel. Outside this range it fails as before.
    - The network must now use its hidden units for all orientations. The task is harder, so the accuracy on the
      patches as they are can fall.
    - An invariance that is built into the architecture holds for every input, and it costs no parameters. This is the idea of the convolution (Week 7).
    """)})
    return


@app.cell(hide_code=True)
def s6_6(mo):
    mo.md(r"""
    ## 6.6 · ✏️ Exercise 12 (⭐): does the network know that its input is an image?

    Make one random order of the 256 pixel positions. Apply this same order to **all** patches, the training rows and the test rows.
    For a person the patches are now noise. Test what the network does.

    Complete `permute_pixels(Ftrain, Ftest, rng)`. `Ftrain` and `Ftest` are arrays with one row of 256 pixels per patch.

    1. Draw one order with `rng.permutation(256)`.
    2. Put the columns of both arrays in this order (`F[:, perm]`).

    The check then trains the patch network of Part 6.2 (weight decay 0.1) again, with the permuted pixels.
    """)
    return


@app.cell
def ex12():
    # ✏️ YOUR TURN (optional): replace each `None`.
    def permute_pixels(Ftrain, Ftest, rng):
        perm = None                   # [256] one random order of the pixel positions
        Ftrain_p = None               # the training rows with their columns in this order
        Ftest_p = None                # the test rows with their columns in the same order
        return Ftrain_p, Ftest_p, perm

    return (permute_pixels,)


@app.cell(hide_code=True)
def ex12_check(ACC_PATCH_B, FP, PATCH_SIZES, TE, TR, YTE, YTR, checklist, fit, mo, np, permute_pixels, plt, predict, safe, same, todo):
    if todo(permute_pixels):
        _out = checklist([], "Optional ⭐: complete `permute_pixels` in the cell above.")
    else:
        _r, _e = safe(permute_pixels, FP[TR], FP[TE], np.random.default_rng(7))
        _perm = np.random.default_rng(7).permutation(256)
        _ok = _r is not None and len(_r) == 3
        _items = [(_ok and same(_r[2], _perm) and sorted(np.asarray(_r[2]).tolist()) == list(range(256)),
                   f"`perm` is one order of the 256 pixel positions (same random numbers as the reference) {_e or ''}"),
                  (_ok and same(_r[0], FP[TR][:, _perm]), "the training rows have their columns in this order"),
                  (_ok and same(_r[1], FP[TE][:, _perm]), "the test rows have their columns in the same order")]
        _parts = [checklist(_items)]
        if all(p for p, _ in _items):
            _A, _B, _pm = _r
            _net, _ = fit(_A, YTR, PATCH_SIZES, lr=1e-3, epochs=150, wd=0.1)
            _acc = np.mean(predict(_net, _B) == YTE)
            _W = _net[0][0]
            _back = np.empty_like(_W)
            _back[_pm] = _W                                # put each weight back at the position of its pixel
            _j = np.argsort(-np.abs(_W).sum(0))[:4]        # the four hidden units with the largest weights
            _i = int(np.nonzero(YTE == 1)[0][0])
            _v = np.abs(_W).max()
            _fig, _ax = plt.subplots(1, 10, figsize=(13, 1.7))
            _ax[0].imshow(FP[TE][_i].reshape(16, 16), cmap="gray", vmin=-2.5, vmax=2.5)
            _ax[0].set_title("a film patch", fontsize=8)
            _ax[1].imshow(_B[_i].reshape(16, 16), cmap="gray", vmin=-2.5, vmax=2.5)
            _ax[1].set_title("permuted", fontsize=8)
            for _k in range(4):
                _ax[2 + _k].imshow(_W[:, _j[_k]].reshape(16, 16), cmap="RdBu_r", vmin=-_v, vmax=_v)
                _ax[6 + _k].imshow(_back[:, _j[_k]].reshape(16, 16), cmap="RdBu_r", vmin=-_v, vmax=_v)
            _ax[2].set_title("weights, as trained", fontsize=8, loc="left")
            _ax[6].set_title("the same weights, pixel order restored", fontsize=8, loc="left")
            for _a in _ax:
                _a.set_xticks([])
                _a.set_yticks([])
                _a.grid(False)
            _parts += [_fig, mo.md(
                f"| pixels of the patches | accuracy on the new image B |\n|---|---|\n| in their order | {100 * ACC_PATCH_B:.1f} % |\n"
                f"| in one random order | {100 * _acc:.1f} % |\n\n"
                "The two runs start from different random weights, so a small difference is seed noise.\n\n"
                "**Think:** why does the accuracy not fall? Which information about an image does the network never use? "
                "Would a person, or a method that smooths the patch first, pass this test?")]
        _out = mo.vstack(_parts)
    _out
    return


@app.cell(hide_code=True)
def ex12_sol(mo):
    mo.accordion({"💡 Solution": mo.md(r"""
    ```python
    def permute_pixels(Ftrain, Ftest, rng):
        perm = rng.permutation(Ftrain.shape[1])
        Ftrain_p = Ftrain[:, perm]
        Ftest_p = Ftest[:, perm]
        return Ftrain_p, Ftest_p, perm
    ```
    The first layer computes a weighted sum of all 256 inputs. A sum does not depend on the order of its terms, and the random
    start weights have no order. So the network with permuted pixels solves an equivalent problem: it learns the same weight images,
    with their pixels in the new order.

    The network does **not know that its input is an image**. It does not know which pixels are neighbours. It must learn from the data
    that neighbour pixels are similar, and it must learn each pattern again at each position. A convolutional network (Week 7)
    has this knowledge in its architecture, and it fails this test.
    """)})
    return


@app.cell(hide_code=True)
def summary(mo):
    mo.md(r"""
    ---
    ## What you should take away

    | step | what you must remember |
    |---|---|
    | neuron | $p = \sigma(\mathbf w^\top \mathbf z + b)$; the boundary is one straight line; a class between two others needs more |
    | network | layers of affine maps with a non-linearity between them; without the non-linearity, all layers collapse into one matrix |
    | loss | softmax with cross-entropy; a network that knows nothing has the loss $\ln K$ for $K$ classes |
    | backprop | $\delta_L = (P - Y)/N$; $\partial L/\partial W_l = A_{l-1}^\top \delta_l$; $\delta_{l-1} = (\delta_l W_l^\top) \odot [A_{l-1} > 0]$; one backward pass costs about one forward pass |
    | gradient check | central differences in `float64` on a small network; relative error below about 1e-7 |
    | training | mini-batches; the learning rate is the first hyperparameter; He initialisation; standardise the inputs with the training rows |
    | validation | test on a new image; compare with logistic regression and a random forest; a hidden layer is not automatically better than a forest |
    | overfitting | the training loss always falls; select the epoch (early stopping) or the weight decay with a validation image, and report a third image |
    | features | the input matters more than the depth; weight decay gives weight images that you can read; a fully connected network has no built-in invariance and does not know that its input is an image; augmentation teaches an invariance only inside the shown range |
    """)
    return


@app.cell(hide_code=True)
def refs(mo):
    mo.md(r"""
    ---
    ## Next week and references

    **Next: Unit 7, *Convolutional networks*.** The patch network has one weight for each pixel position.
    A convolutional network uses the same weights at every position, so a shift of the input is built into the architecture.
    Week 8 comes back to data augmentation.

    **Data**

    - G. Hollyer, E. Stach, *STEM-Bank-26*, arXiv:2610.36086 (2026), CC BY 4.0: folder `SFO_LAO`,
      four HAADF-STEM images of one oxide film on LaAlO₃ (JEOL, 200 kV).
    - The column table is the table of Week 5 (`05_features_trees/xp/prep/make_columns.py`). The patches come from
      `06_neural_networks/xp/prep/make_patches.py`, and the numbers of the lecture from `06_neural_networks/xp/prep/make_nets.py`,
      all in the course repository. The labels come from the position of a candidate (substrate, film, amorphous region).

    **Methods**

    - D. E. Rumelhart, G. E. Hinton, R. J. Williams, *Learning representations by back-propagating errors*, Nature **323**, 533 (1986).
    - G. Cybenko, *Approximation by superpositions of a sigmoidal function*, Math. Control Signals Syst. **2**, 303 (1989).
    - X. Glorot, Y. Bengio, *Understanding the difficulty of training deep feedforward neural networks*, AISTATS (2010).
    - K. He, X. Zhang, S. Ren, J. Sun, *Delving deep into rectifiers: surpassing human-level performance on ImageNet classification*, ICCV (2015).
    - D. P. Kingma, J. Ba, *Adam: a method for stochastic optimization*, ICLR (2015).
    - L. Prechelt, *Early stopping – but when?*, in *Neural Networks: Tricks of the Trade*, Springer (1998).
    - L. Grinsztajn, E. Oyallon, G. Varoquaux, *Why do tree-based models still outperform deep learning on typical tabular data?*, NeurIPS (2022).
    """)
    return


if __name__ == "__main__":
    app.run()
