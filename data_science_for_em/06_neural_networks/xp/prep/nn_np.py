"""A small multilayer perceptron in NumPy: forward pass, backpropagation, Adam or SGD. Used by make_nets.py and
make_figs.py. The notebook (notebooks/unit06_neural_networks.py) has the same code as exercises."""
import numpy as np

ACT = {"relu": (lambda z: np.maximum(z, 0), lambda a: (a > 0).astype(float)),
       "tanh": (np.tanh, lambda a: 1 - a * a),
       "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda a: a * (1 - a)),
       "linear": (lambda z: z, lambda a: np.ones_like(a))}


def init(sizes, rng, act="relu", scale=1.0):
    """He initialisation for ReLU (Var w = 2 / D_in), Xavier-type (1 / D_in) otherwise; biases zero."""
    gain = 2.0 if act == "relu" else 1.0
    W = [rng.normal(0, scale * np.sqrt(gain / sizes[i]), (sizes[i], sizes[i + 1])) for i in range(len(sizes) - 1)]
    return W, [np.zeros(n) for n in sizes[1:]]


def forward(W, b, X, act="relu"):
    """Returns the activations of all layers (A[0] = X, A[-1] = logits) and the softmax probabilities."""
    f = ACT[act][0]; A = [X]
    for i in range(len(W)):
        z = A[-1] @ W[i] + b[i]
        A.append(f(z) if i < len(W) - 1 else z)
    z = A[-1] - A[-1].max(1, keepdims=True); p = np.exp(z)
    return A, p / p.sum(1, keepdims=True)


def backward(W, A, p, y, act="relu", wd=0.0):
    """Gradients of the mean cross-entropy (+ wd/2 * sum w^2) for all weights and biases: the delta recursion."""
    df = ACT[act][1]; L = len(W); gW, gb = [None] * L, [None] * L
    d = p.copy(); d[np.arange(len(y)), y] -= 1; d /= len(y)              # softmax + cross-entropy: delta = p - y
    for i in range(L - 1, -1, -1):
        gW[i] = A[i].T @ d + wd * W[i]; gb[i] = d.sum(0)
        if i:
            d = (d @ W[i].T) * df(A[i])
    return gW, gb


def nll(p, y):
    return float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())


def fit(Xtr, ytr, sizes, act="relu", lr=3e-3, epochs=200, bs=64, wd=0.0, seed=0, opt="adam", val=None, scale=1.0,
        batches=None):
    """Train an MLP. val = (X, y) records [train loss, val loss, val accuracy, train accuracy] after every epoch.
    batches(epoch, rng) can supply the training set of an epoch (data augmentation). Returns (W, b, history)."""
    rng = np.random.default_rng(seed); W, b = init(sizes, rng, act, scale)
    P = W + b; m = [np.zeros_like(q) for q in P]; v = [np.zeros_like(q) for q in P]; t = 0; hist = []
    for ep in range(epochs):
        Xe, ye = batches(ep, rng) if batches else (Xtr, ytr)
        o = rng.permutation(len(ye))
        for s in range(0, len(o), bs):
            k = o[s:s + bs]; A, p = forward(W, b, Xe[k], act); gW, gb = backward(W, A, p, ye[k], act, wd); t += 1
            for i, gr in enumerate(gW + gb):
                if opt == "adam":
                    m[i] = 0.9 * m[i] + 0.1 * gr; v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    P[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
                elif opt == "momentum":
                    m[i] = 0.9 * m[i] + gr; P[i] -= lr * m[i]
                else:
                    P[i] -= lr * gr
        if val is not None:
            ptr, pva = forward(W, b, Xtr, act)[1], forward(W, b, val[0], act)[1]
            hist.append([nll(ptr, ytr), nll(pva, val[1]), float((pva.argmax(1) == val[1]).mean()), float((ptr.argmax(1) == ytr).mean())])
            if not np.isfinite(hist[-1][0]):
                break
    return W, b, np.array(hist)


def predict(W, b, X, act="relu"):
    return forward(W, b, X, act)[1]
