// Shared parts of the Week 6 explainers: the column table of four real HAADF-STEM images (xp/data/columns.json,
// the table of Week 5), the image patches (xp/data/patches.json), the trained networks (xp/data/nets.json),
// an image with clickable column markers, and a small multilayer perceptron with backpropagation.
import { T, h, s, chart } from "./core.js";
import { loadData } from "./data.js";

export const CLS = [
  { key: "substrate", label: "substrate column", short: "substrate", color: "#60a5fa", rgb: [96, 165, 250] },
  { key: "film", label: "film column", short: "film", color: "#fb923c", rgb: [251, 146, 60] },
  { key: "none", label: "no column (noise maximum)", short: "no column", color: "#c084fc", rgb: [192, 132, 252] },
];
export const SRC = "Data: HAADF-STEM of an oxide film on LaAlO₃, four images of one specimen; STEM-Bank-26 (Hollyer &amp; Stach 2026), CC BY 4.0.";
export const GEOM = ["I_rel", "d1", "d4", "d_spread", "n_near", "psi4"];
export const src = (html = SRC) => h("div", { class: "xp-src", html });
export const waiting = (el) => { const w = h("div", { class: "xp-caption" }, "loading data …"); el.append(w); return w; };

if (!document.getElementById("xp-w6-style")) {
  document.head.append(h("style", { id: "xp-w6-style" }, `
.xp-src { font-size: 17px; color: #64748b; margin-top: 4px; }
.xp-side { display: flex; flex-direction: column; gap: 14px; }
.xp-side .xp-readout { margin-top: 0; line-height: 1.5; }
.xp-big2 { font-family: Outfit, sans-serif; font-size: 64px; font-weight: 800; line-height: 1; }
.xp-colimg { position: relative; line-height: 0; }
.xp-colimg svg { position: absolute; left: 0; top: 0; }
.xp-colimg svg circle.pick { cursor: pointer; }
.xp-tbl { border-collapse: collapse; font-size: 21px; font-variant-numeric: tabular-nums; }
.xp-tbl td, .xp-tbl th { padding: 3px 12px; text-align: right; border-bottom: 1px solid rgba(255,255,255,0.07); }
.xp-tbl th { color: #94a3b8; font-weight: 500; }
.xp-tbl td:first-child, .xp-tbl th:first-child { text-align: left; }
.xp-tbl td { white-space: nowrap; }
.xp-heat { position: relative; line-height: 0; }
.xp-heat canvas { position: absolute; image-rendering: auto; border-radius: 2px; }
.xp-heat svg { position: relative; }
.xp-eq { font-size: 23px; line-height: 1.6; font-variant-numeric: tabular-nums; }
.xp-eq .d { color: #f43f5e; font-weight: 800; font-size: 32px; }
.xp-tiles { display: grid; gap: 4px; }
.xp-tiles canvas { image-rendering: pixelated; border-radius: 4px; border: 2px solid transparent; cursor: pointer; display: block; }
.xp-tiles canvas.on { border-color: #f43f5e; }
.xp-patches { display: flex; gap: 8px; flex-wrap: wrap; }
.xp-patches canvas { image-rendering: pixelated; border-radius: 6px; border: 3px solid rgba(255,255,255,0.12); display: block; }
`));
}

// ---------------------------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------------------------
// The column table. Returns {names, X: [N][F], y, g, pos: [N][2] (y, x in nm), images, lab (rows with a label), f(name)}.
let colsP = null;
export function loadCols() {
  if (!colsP) colsP = loadData("columns").then((d) => {
    const N = d.y.length, F = d.names.length;
    const X = Array.from({ length: N }, (_, i) => Array.from(d.X.subarray(i * F, (i + 1) * F)));
    const pos = Array.from({ length: N }, (_, i) => [d.pos[2 * i], d.pos[2 * i + 1]]);
    const y = Array.from(d.y), g = Array.from(d.g);
    const lab = []; y.forEach((v, i) => { if (v >= 0) lab.push(i); });
    return { ...d, N, F, X, pos, y, g, lab, f: (name) => d.names.indexOf(name) };
  });
  return colsP;
}

// The patches: P.z[i] is a Float64Array of n*n values (mean 0, std 1) for candidate i of the column table.
let patchP = null;
export function loadPatches() {
  if (!patchP) patchP = loadData("patches").then((p) => {
    const n = p.n, M = n * n, N = p.z.length / M, z = [];
    for (let i = 0; i < N; i++) { const a = new Float64Array(M); for (let k = 0; k < M; k++) a[k] = (p.z[i * M + k] - 127.5) / 127.5 * 4; z.push(a); }
    return { n, M, N, z, mean: p.mean, std: p.std, step: p.step_nm, half: p.half_nm };
  });
  return patchP;
}
export const loadNets = () => loadData("nets");

// Standardise the columns `cols` of the rows `fitRows`; returns {mu, sd, row(i) -> Float64Array}.
export function standardiser(X, cols, fitRows) {
  const mu = cols.map((j) => fitRows.reduce((a, i) => a + X[i][j], 0) / fitRows.length);
  const sd = cols.map((j, q) => Math.sqrt(fitRows.reduce((a, i) => a + (X[i][j] - mu[q]) ** 2, 0) / fitRows.length) || 1);
  return { mu, sd, row: (i) => Float64Array.from(cols, (j, q) => (X[i][j] - mu[q]) / sd[q]) };
}
// Rows -> one flat matrix (n x d).
export function stack(rows) {
  const d = rows[0].length, out = new Float64Array(rows.length * d);
  rows.forEach((r, i) => out.set(r, i * d));
  return out;
}

// ---------------------------------------------------------------------------------------------
// A multilayer perceptron. Matrices are flat Float64Arrays; W[l] has the shape (sizes[l], sizes[l+1]).
// ---------------------------------------------------------------------------------------------
const F_ACT = {
  relu: [(z) => (z > 0 ? z : 0), (a) => (a > 0 ? 1 : 0)],
  tanh: [Math.tanh, (a) => 1 - a * a],
  sigmoid: [(z) => 1 / (1 + Math.exp(-z)), (a) => a * (1 - a)],
  linear: [(z) => z, () => 1],
};
export function makeNet(sizes, { act = "relu", rand, scale = 1 } = {}) {
  const gain = act === "relu" ? 2 : 1;
  const W = [], b = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    const w = new Float64Array(sizes[l] * sizes[l + 1]), sd = scale * Math.sqrt(gain / sizes[l]);
    for (let i = 0; i < w.length; i++) w[i] = sd * rand.normal();
    W.push(w); b.push(new Float64Array(sizes[l + 1]));
  }
  return { sizes, act, W, b, t: 0, m: null, v: null };
}
// A network from stored weights (nets.json).
export const netFrom = (sizes, W, b, act = "relu") => ({ sizes, act, W: W.map((w) => Float64Array.from(w)), b: b.map((q) => Float64Array.from(q)), t: 0 });

// Forward pass of n rows (flat X). Returns {A: activations of all layers, P: softmax probabilities (n x K)}.
export function forward(net, X, n) {
  const { sizes, W, b } = net, L = W.length, f = F_ACT[net.act][0], A = [X];
  for (let l = 0; l < L; l++) {
    const di = sizes[l], dout = sizes[l + 1], a = A[l], z = new Float64Array(n * dout), w = W[l], bb = b[l], last = l === L - 1;
    for (let r = 0; r < n; r++) {
      const zo = r * dout, ao = r * di;
      for (let j = 0; j < dout; j++) z[zo + j] = bb[j];
      for (let i = 0; i < di; i++) {
        const v = a[ao + i];
        if (v === 0) continue;
        const wo = i * dout;
        for (let j = 0; j < dout; j++) z[zo + j] += v * w[wo + j];
      }
      if (!last) for (let j = 0; j < dout; j++) z[zo + j] = f(z[zo + j]);
    }
    A.push(z);
  }
  const K = sizes[L], Z = A[L], P = new Float64Array(n * K);
  for (let r = 0; r < n; r++) {
    let mx = -Infinity, sum = 0;
    for (let k = 0; k < K; k++) mx = Math.max(mx, Z[r * K + k]);
    for (let k = 0; k < K; k++) { P[r * K + k] = Math.exp(Z[r * K + k] - mx); sum += P[r * K + k]; }
    for (let k = 0; k < K; k++) P[r * K + k] /= sum;
  }
  return { A, P };
}
// Mean cross-entropy and accuracy of the probabilities P for the labels y.
export function score(P, y, K) {
  let loss = 0, ok = 0;
  for (let r = 0; r < y.length; r++) {
    let best = 0;
    for (let k = 1; k < K; k++) if (P[r * K + k] > P[r * K + best]) best = k;
    ok += best === y[r]; loss -= Math.log(P[r * K + y[r]] + 1e-12);
  }
  return { loss: loss / y.length, acc: ok / y.length };
}
// Backward pass: gradients of the mean cross-entropy for all weights and biases, and the norm of delta per layer.
export function backward(net, fw, y, n) {
  const { sizes, W } = net, L = W.length, df = F_ACT[net.act][1], K = sizes[L];
  let d = Float64Array.from(fw.P);
  for (let r = 0; r < n; r++) { d[r * K + y[r]] -= 1; for (let k = 0; k < K; k++) d[r * K + k] /= n; }
  const gW = new Array(L), gb = new Array(L), dn = new Array(L);
  for (let l = L - 1; l >= 0; l--) {
    const di = sizes[l], dout = sizes[l + 1], a = fw.A[l], gw = new Float64Array(di * dout), gbb = new Float64Array(dout);
    let nn = 0;
    for (let r = 0; r < n; r++) for (let j = 0; j < dout; j++) {
      const dj = d[r * dout + j];
      if (dj === 0) continue;
      gbb[j] += dj; nn += dj * dj;
      for (let i = 0; i < di; i++) gw[i * dout + j] += a[r * di + i] * dj;
    }
    gW[l] = gw; gb[l] = gbb; dn[l] = Math.sqrt(nn);
    if (l) {
      const nd = new Float64Array(n * di), w = W[l];
      for (let r = 0; r < n; r++) for (let i = 0; i < di; i++) {
        let sum = 0;
        for (let j = 0; j < dout; j++) sum += d[r * dout + j] * w[i * dout + j];
        nd[r * di + i] = sum * df(a[r * di + i]);
      }
      d = nd;
    }
  }
  return { gW, gb, dn };
}
// One optimiser step: opt = "sgd" | "momentum" | "adam".
export function step(net, g, lr, opt = "adam") {
  const P = [...net.W, ...net.b], G = [...g.gW, ...g.gb];
  if (!net.m) { net.m = P.map((p) => new Float64Array(p.length)); net.v = P.map((p) => new Float64Array(p.length)); }
  net.t++;
  const c1 = 1 - 0.9 ** net.t, c2 = 1 - 0.999 ** net.t;
  P.forEach((p, q) => {
    const gr = G[q], m = net.m[q], v = net.v[q];
    for (let i = 0; i < p.length; i++) {
      if (opt === "adam") { m[i] = 0.9 * m[i] + 0.1 * gr[i]; v[i] = 0.999 * v[i] + 0.001 * gr[i] * gr[i]; p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8); }
      else if (opt === "momentum") { m[i] = 0.9 * m[i] + gr[i]; p[i] -= lr * m[i]; }
      else p[i] -= lr * gr[i];
    }
  });
}
export const nParams = (sizes) => sizes.slice(0, -1).reduce((a, d, l) => a + d * sizes[l + 1] + sizes[l + 1], 0);

// ---------------------------------------------------------------------------------------------
// Patches: transform (rotate by `deg`, shift by (dy, dx) patch pixels, mirror left-right), then standardise again.
// The same operation as transform() in xp/prep/make_nets.py: bilinear, edge values repeated.
// ---------------------------------------------------------------------------------------------
export function transformPatch(z, n, deg = 0, dy = 0, dx = 0, flip = false) {
  if (!deg && !dy && !dx && !flip) return z;
  const out = new Float64Array(n * n), c = (n - 1) / 2, a = deg * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
  const at = (yy, xx) => z[Math.min(n - 1, Math.max(0, yy)) * n + Math.min(n - 1, Math.max(0, flip ? n - 1 - xx : xx))];
  let sum = 0, sq = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const yy = i - c, xx = j - c;
    const ys = Math.min(n - 1, Math.max(0, ca * yy + sa * xx + c - dy)), xs = Math.min(n - 1, Math.max(0, -sa * yy + ca * xx + c - dx));
    const y0 = Math.floor(ys), x0 = Math.floor(xs), fy = ys - y0, fx = xs - x0;
    const v = (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x0 + 1)) + fy * ((1 - fx) * at(y0 + 1, x0) + fx * at(y0 + 1, x0 + 1));
    out[i * n + j] = v; sum += v; sq += v * v;
  }
  const mu = sum / (n * n), sd = Math.sqrt(sq / (n * n) - mu * mu) || 1;
  for (let i = 0; i < n * n; i++) out[i] = (out[i] - mu) / sd;
  return out;
}
// Draw n x n values on a canvas of `size` screen pixels. cmap "gray": values in [-lim, lim]; "div": blue - dark - red.
export function patchCanvas(n, size) {
  const cv = h("canvas", { width: n, height: n });
  cv.style.width = `${size}px`; cv.style.height = `${size}px`;
  const ctx = cv.getContext("2d"), im = ctx.createImageData(n, n);
  cv.draw = (v, lim = 2.5, cmap = "gray") => {
    for (let i = 0; i < n * n; i++) {
      const t = Math.max(-1, Math.min(1, v[i] / lim));
      let r, g, b;
      if (cmap === "gray") r = g = b = 127.5 + 127.5 * t;
      else if (t >= 0) { r = 15 + (244 - 15) * t; g = 23 + (63 - 23) * t; b = 42 + (94 - 42) * t; }
      else { r = 15 + (59 - 15) * -t; g = 23 + (130 - 23) * -t; b = 42 + (246 - 42) * -t; }
      im.data[4 * i] = r; im.data[4 * i + 1] = g; im.data[4 * i + 2] = b; im.data[4 * i + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  };
  return cv;
}

// ---------------------------------------------------------------------------------------------
// One of the four images with an SVG overlay in nm coordinates.
//   const im = colImage(d, 1, 620); im.marks(rows, (i) => ({fill, r, stroke, pick: true}), onPick)
// ---------------------------------------------------------------------------------------------
export function colImage(d, k, size = 620) {
  const I = d.images[k], n = I.img.shape[0], [Hnm, Wnm] = I.size_nm;
  const cv = h("canvas", { width: n, height: n, class: "xp-image" });
  cv.style.width = `${size}px`; cv.style.height = `${size}px`; cv.style.imageRendering = "auto";
  const ctx = cv.getContext("2d"), im = ctx.createImageData(n, n);
  for (let i = 0; i < n * n; i++) { const v = I.img[i]; im.data[4 * i] = v; im.data[4 * i + 1] = v; im.data[4 * i + 2] = v; im.data[4 * i + 3] = 255; }
  ctx.putImageData(im, 0, 0);
  const svg = s("svg", { width: size, height: size, viewBox: `0 0 ${size} ${size}` });
  const gz = s("g"), gm = s("g"), gt = s("g");
  svg.append(gz, gm, gt);
  const el = h("div", { class: "xp-colimg", style: { width: `${size}px`, height: `${size}px` } }, cv, svg);
  el.sx = (xnm) => xnm / Wnm * size; el.sy = (ynm) => ynm / Hnm * size; el.size = size; el.top = gt; el.k = k;
  el.zones = (on = true) => {
    gz.replaceChildren();
    if (!on) return;
    const z = I.zones;
    for (const x of [(z[0] + z[1]) / 2, (z[2] + z[3]) / 2])
      gz.append(s("line", { x1: el.sx(x), x2: el.sx(x), y1: 0, y2: size, stroke: "#fff", "stroke-width": 2, "stroke-dasharray": "8 8", opacity: 0.55 }));
  };
  el.marks = (rows, style, onPick) => {
    gm.replaceChildren();
    for (const i of rows) {
      const st = style(i); if (!st) continue;
      const c = s("circle", { cx: el.sx(d.pos[i][1]), cy: el.sy(d.pos[i][0]), r: st.r || 5, fill: st.fill || "none", stroke: st.stroke || "none",
        "stroke-width": st.sw || 2, opacity: st.opacity ?? 0.95, class: onPick ? "pick" : null });
      if (onPick) c.addEventListener("click", () => onPick(i));
      gm.append(c);
    }
  };
  return el;
}

// ---------------------------------------------------------------------------------------------
// A chart with a painted background: heat.paint((x, y) => [r, g, b, alpha 0..1]) fills the plot area.
// ---------------------------------------------------------------------------------------------
export function heatChart(opts, res = 110) {
  const c = chart(opts), m = c.m, pw = c.width - m.l - m.r, ph = c.height - m.t - m.b;
  const nx = res, ny = Math.round(res * ph / pw);
  const cv = h("canvas", { width: nx, height: ny, style: { left: `${m.l}px`, top: `${m.t}px`, width: `${pw}px`, height: `${ph}px` } });
  const ctx = cv.getContext("2d"), im = ctx.createImageData(nx, ny);
  const el = h("div", { class: "xp-heat", style: { width: `${c.width}px`, height: `${c.height}px` } }, cv, c.el);
  const [x0, x1] = opts.x.domain, [y0, y1] = opts.y.domain;
  const paint = (fn) => {
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const col = fn(x0 + (i + 0.5) / nx * (x1 - x0), y1 - (j + 0.5) / ny * (y1 - y0)), q = 4 * (j * nx + i);
      im.data[q] = col[0]; im.data[q + 1] = col[1]; im.data[q + 2] = col[2]; im.data[q + 3] = 255 * col[3];
    }
    ctx.putImageData(im, 0, 0);
  };
  return { el, chart: c, paint, nx, ny };
}
export { T };
