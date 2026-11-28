// Shared parts of the Week 7 explainers: the four real HAADF-STEM images on one grid of 20 pm with a label for every
// pixel (xp/data/images.json), the trained networks (xp/data/nets.json), stored results (xp/data/seg.json), and the
// forward passes of the networks in plain JavaScript (the patch CNN, the U-Net, the dense network of Week 6).
// The forward passes give the same numbers as the PyTorch models of xp/prep/cnn7.py (xp/prep/make_nets.py checks this).
import { T, h, s } from "./core.js";
import { loadData } from "./data.js";

export const GRID = 0.02;                                    // nm per pixel of all images
// Classes of a pixel (segmentation): 0 background, 1 substrate column, 2 film column.
export const PIX = [
  { key: "bg", label: "background", short: "background", color: "#64748b", rgb: [100, 116, 139] },
  { key: "substrate", label: "substrate column", short: "substrate", color: "#60a5fa", rgb: [96, 165, 250] },
  { key: "film", label: "film column", short: "film", color: "#fb923c", rgb: [251, 146, 60] },
];
// Classes of a candidate of the column finder (Weeks 5 and 6): 0 substrate, 1 film, 2 no column.
export const CLS = [
  { key: "substrate", label: "substrate column", short: "substrate", color: "#60a5fa", rgb: [96, 165, 250] },
  { key: "film", label: "film column", short: "film", color: "#fb923c", rgb: [251, 146, 60] },
  { key: "none", label: "no column (noise maximum)", short: "no column", color: "#c084fc", rgb: [192, 132, 252] },
];
export const SRC = "Data: HAADF-STEM of an oxide film on LaAlO₃, four images of one specimen; STEM-Bank-26 (Hollyer &amp; Stach 2026), CC BY 4.0.";
export const src = (html = SRC) => h("div", { class: "xp-src", html });
export const waiting = (el) => { const w = h("div", { class: "xp-caption" }, "loading data …"); el.append(w); return w; };

if (!document.getElementById("xp-w7-style")) {
  document.head.append(h("style", { id: "xp-w7-style" }, `
.xp-src { font-size: 17px; color: #64748b; margin-top: 4px; }
.xp-side { display: flex; flex-direction: column; gap: 14px; }
.xp-side .xp-readout { margin-top: 0; line-height: 1.5; }
.xp-big2 { font-family: Outfit, sans-serif; font-size: 64px; font-weight: 800; line-height: 1; }
.xp-stack { position: relative; line-height: 0; }
.xp-stack canvas, .xp-stack svg { position: absolute; left: 0; top: 0; }
.xp-stack canvas:first-child { position: relative; }
.xp-tbl { border-collapse: collapse; font-size: 21px; font-variant-numeric: tabular-nums; }
.xp-tbl td, .xp-tbl th { padding: 3px 12px; text-align: right; border-bottom: 1px solid rgba(255,255,255,0.07); }
.xp-tbl th { color: #94a3b8; font-weight: 500; }
.xp-tbl td:first-child, .xp-tbl th:first-child { text-align: left; }
.xp-tbl td { white-space: nowrap; }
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
// The images. Returns {grid_nm, images: [{name, n, x: Float32Array(n*n) standardised, mask: Uint8Array(n*n) (255 = no label),
//   pos: [[row, col] in pixels], y: class of each candidate (-1 no label, 0 substrate, 1 film, 2 no column), zones (nm)}]}.
// Image 4 (name "E") has no labels: only n and x.
let imgP = null;
export function loadImages() {
  if (!imgP) imgP = loadData("images").then((d) => ({
    grid_nm: d.grid_nm, r_col_nm: d.r_col_nm, classes: d.classes,
    images: d.images.map((im) => {
      const n = im.n, x = new Float32Array(n * n);
      for (let i = 0; i < n * n; i++) x[i] = (im.img[i] - 127.5) / 127.5 * 4;
      const o = { name: im.name, n, x, u8: im.img, raw_pm: im.raw_pm };
      if (im.mask) {
        o.mask = im.mask; o.zones = im.zones; o.y = Array.from(im.y);
        o.pos = Array.from({ length: im.y.length }, (_, k) => [im.pos[2 * k], im.pos[2 * k + 1]]);
      }
      return o;
    }),
  }));
  return imgP;
}
export const loadNets = () => loadData("nets");
export const loadSeg = () => loadData("seg");
// The 16 x 16 patches for the labelled candidates of image B (the test image): {n: 16, z: [Float32Array(256)] (stored, not transformed),
//   y: [class 0 substrate, 1 film, 2 no column], pos: [[row, col] in pixels of image B]}. For a transformed patch use cutPatch().
let patP = null;
export function loadPatches() {
  if (!patP) patP = loadData("nets").then((d) => {
    const P = d.patchesB, N = P.y.length, n = P.n, z = [];
    for (let k = 0; k < N; k++) { const a = new Float32Array(n * n); for (let i = 0; i < n * n; i++) a[i] = (P.z[k * n * n + i] - 127.5) / 127.5 * 4; z.push(a); }
    return { n, z, y: Array.from(P.y), pos: Array.from({ length: N }, (_, k) => [P.pos[2 * k], P.pos[2 * k + 1]]) };
  });
  return patP;
}

// ---------------------------------------------------------------------------------------------
// Tensors: {c, h, w, d: Float32Array(c*h*w)} in the order channel, row, column.
// ---------------------------------------------------------------------------------------------
export const tensor = (c, hh, w, d) => ({ c, h: hh, w, d: d || new Float32Array(c * hh * w) });
// 3 x 3 convolution (cross-correlation as in PyTorch), zero padding 1, stride 1. L = {W: [cout, cin, 3, 3], b: [cout]}.
export function conv3(x, L, relu = true) {
  const cout = L.b.length, cin = x.c, H = x.h, W = x.w, out = tensor(cout, H, W), hw = H * W;
  for (let o = 0; o < cout; o++) {
    const od = out.d.subarray(o * hw, (o + 1) * hw); od.fill(L.b[o]);
    for (let i = 0; i < cin; i++) {
      const xd = x.d.subarray(i * hw, (i + 1) * hw), wo = (o * cin + i) * 9;
      for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
        const wv = L.W[wo + ky * 3 + kx]; if (wv === 0) continue;
        const dy = ky - 1, dx = kx - 1, y0 = Math.max(0, -dy), y1 = Math.min(H, H - dy), x0 = Math.max(0, -dx), x1 = Math.min(W, W - dx);
        for (let y = y0; y < y1; y++) { let p = y * W + x0, q = (y + dy) * W + x0 + dx; for (let xx = x0; xx < x1; xx++) od[p++] += wv * xd[q++]; }
      }
    }
    if (relu) for (let p = 0; p < hw; p++) if (od[p] < 0) od[p] = 0;
  }
  return out;
}
// 1 x 1 convolution, no activation. L = {W: [cout, cin, 1, 1], b: [cout]}.
export function conv1(x, L) {
  const cout = L.b.length, hw = x.h * x.w, out = tensor(cout, x.h, x.w);
  for (let o = 0; o < cout; o++) {
    const od = out.d.subarray(o * hw, (o + 1) * hw); od.fill(L.b[o]);
    for (let i = 0; i < x.c; i++) { const wv = L.W[o * x.c + i], xd = x.d.subarray(i * hw, (i + 1) * hw); for (let p = 0; p < hw; p++) od[p] += wv * xd[p]; }
  }
  return out;
}
export function maxpool2(x) {
  const H = x.h >> 1, W = x.w >> 1, out = tensor(x.c, H, W);
  for (let c = 0; c < x.c; c++) for (let y = 0; y < H; y++) for (let xx = 0; xx < W; xx++) {
    const q = c * x.h * x.w + 2 * y * x.w + 2 * xx;
    out.d[c * H * W + y * W + xx] = Math.max(x.d[q], x.d[q + 1], x.d[q + x.w], x.d[q + x.w + 1]);
  }
  return out;
}
// Transposed convolution 2 x 2 with stride 2 (PyTorch ConvTranspose2d). L = {W: [cin, cout, 2, 2], b: [cout]}.
export function up2(x, L) {
  const cout = L.b.length, H = 2 * x.h, W = 2 * x.w, out = tensor(cout, H, W), hw = x.h * x.w;
  for (let o = 0; o < cout; o++) {
    const od = out.d.subarray(o * H * W, (o + 1) * H * W); od.fill(L.b[o]);
    for (let i = 0; i < x.c; i++) {
      const xd = x.d.subarray(i * hw, (i + 1) * hw), wo = (i * cout + o) * 4;
      const w00 = L.W[wo], w01 = L.W[wo + 1], w10 = L.W[wo + 2], w11 = L.W[wo + 3];
      for (let y = 0; y < x.h; y++) for (let xx = 0; xx < x.w; xx++) {
        const v = xd[y * x.w + xx], q = 2 * y * W + 2 * xx;
        od[q] += v * w00; od[q + 1] += v * w01; od[q + W] += v * w10; od[q + W + 1] += v * w11;
      }
    }
  }
  return out;
}
export function concat(a, b) {
  const out = tensor(a.c + b.c, a.h, a.w); out.d.set(a.d, 0); out.d.set(b.d, a.d.length); return out;
}
// One channel of a tensor as a Float32Array view (h * w values).
export const channel = (x, c) => x.d.subarray(c * x.h * x.w, (c + 1) * x.h * x.w);
// Softmax over the channels: returns a tensor of probabilities.
export function softmax(z) {
  const hw = z.h * z.w, out = tensor(z.c, z.h, z.w);
  for (let p = 0; p < hw; p++) {
    let m = -Infinity; for (let c = 0; c < z.c; c++) m = Math.max(m, z.d[c * hw + p]);
    let sum = 0; for (let c = 0; c < z.c; c++) { const e = Math.exp(z.d[c * hw + p] - m); out.d[c * hw + p] = e; sum += e; }
    for (let c = 0; c < z.c; c++) out.d[c * hw + p] /= sum;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// The networks
// ---------------------------------------------------------------------------------------------
// The patch CNN: conv 3x3 (1 -> 8), pool, conv 3x3 (8 -> 16), pool, conv 3x3 (16 -> 32), then the head.
//   net = nets.cnn.gap | nets.cnn.flat | nets.cnn.aug : {c1, c2, c3, fc: {W: [3, D], b: [3]}, head: "gap" | "flat"}
//   z: 256 values of one 16 x 16 patch. Returns {a1, a2, a3 (tensors), feat (input of the linear layer), logits, p}.
export function cnnForward(net, z, n = 16) {
  const x = tensor(1, n, n, Float32Array.from(z));
  const a1 = conv3(x, net.c1), a2 = conv3(maxpool2(a1), net.c2), a3 = conv3(maxpool2(a2), net.c3);
  const hw = a3.h * a3.w;
  let feat;
  if (net.head === "flat") feat = a3.d;
  else { feat = new Float32Array(a3.c); for (let c = 0; c < a3.c; c++) { let sum = 0; for (let p = 0; p < hw; p++) sum += a3.d[c * hw + p]; feat[c] = sum / hw; } }
  const D = feat.length, logits = [0, 0, 0];
  for (let k = 0; k < 3; k++) { let v = net.fc.b[k]; for (let j = 0; j < D; j++) v += net.fc.W[k * D + j] * feat[j]; logits[k] = v; }
  const m = Math.max(...logits), e = logits.map((v) => Math.exp(v - m)), sum = e[0] + e[1] + e[2];
  return { a1, a2, a3, feat, logits, p: e.map((v) => v / sum) };
}
// The dense network of Week 6 (256 -> 64 -> 32 -> 3, ReLU). net = nets.mlp: {W: [[in*out] row-major (in, out)], b, sizes}.
export function mlpForward(net, z) {
  let a = z;
  for (let l = 0; l < net.W.length; l++) {
    const din = net.sizes[l], dout = net.sizes[l + 1], o = new Float32Array(dout);
    for (let j = 0; j < dout; j++) { let v = net.b[l][j]; for (let i = 0; i < din; i++) v += a[i] * net.W[l][i * dout + j]; o[j] = l < net.W.length - 1 ? Math.max(0, v) : v; }
    a = o;
  }
  const m = Math.max(...a), e = Array.from(a, (v) => Math.exp(v - m)), sum = e[0] + e[1] + e[2];
  return { logits: Array.from(a), p: e.map((v) => v / sum) };
}
// The U-Net (two levels). net = nets.unet.w.plain | nets.unet.w.aug: {e1: [L, L], e2: [L, L], b: [L, L], u2, d2: [L, L], u1, d1: [L, L], out}.
//   x: Float32Array(h * w), h and w multiples of 4. Returns {e1, e2, b, d2, d1 (tensors), z (logits), p (probabilities, 3 channels)}.
export function unetForward(net, x, hh, w) {
  const two = (t, B) => conv3(conv3(t, B[0]), B[1]);
  const x0 = tensor(1, hh, w, x instanceof Float32Array ? x : Float32Array.from(x));
  const e1 = two(x0, net.e1), e2 = two(maxpool2(e1), net.e2), b = two(maxpool2(e2), net.b);
  const d2 = two(concat(e2, up2(b, net.u2)), net.d2), d1 = two(concat(e1, up2(d2, net.u1)), net.d1);
  const z = conv1(d1, net.out);
  return { e1, e2, b, d2, d1, z, p: softmax(z) };
}

// ---------------------------------------------------------------------------------------------
// Patches: cut a 16 x 16 patch (one sample every 3 pixels = 60 pm) around the position (py, px) of an image, after a rotation
// by `deg`, a shift by (dy, dx) patch samples and an optional mirror (left-right); then standardise it.
// The patch is cut from the smoothed image (Gaussian, 0.7 pixels), exactly as PatchCutter.cut() in xp/prep/cnn7.py does.
// So a rotated or shifted patch is what a rotated or shifted scan would record; it is as sharp as the plain patch.
//   const xs = smoothed(images[1]);  const z = cutPatch(xs, images[1].n, py, px, deg, dy, dx, flip);
// ---------------------------------------------------------------------------------------------
export function smoothed(im, sigma = 0.7) {
  if (im.xs) return im.xs;
  const n = im.n, r = Math.floor(4 * sigma + 0.5), k = [];
  let sum = 0; for (let i = -r; i <= r; i++) { const v = Math.exp(-0.5 * (i / sigma) ** 2); k.push(v); sum += v; }
  const refl = (i) => (i < 0 ? -i - 1 : i >= n ? 2 * n - 1 - i : i);          // scipy mode "reflect"
  const tmp = new Float32Array(n * n), out = new Float32Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let v = 0; for (let i = -r; i <= r; i++) v += k[i + r] * im.x[y * n + refl(x + i)]; tmp[y * n + x] = v / sum; }
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { let v = 0; for (let i = -r; i <= r; i++) v += k[i + r] * tmp[refl(y + i) * n + x]; out[y * n + x] = v / sum; }
  return (im.xs = out);
}
export function cutPatch(xs, n, py, px, deg = 0, dy = 0, dx = 0, flip = false, np = 16, step = 3) {
  const out = new Float32Array(np * np), c = (np - 1) / 2, a = deg * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a), f = flip ? -1 : 1;
  let sum = 0, sq = 0;
  for (let i = 0; i < np; i++) for (let j = 0; j < np; j++) {
    const yy = i - c, xx = j - c, u = ca * yy + sa * xx - dy, v = (-sa * yy + ca * xx - dx) * f;
    const ys = Math.min(n - 1, Math.max(0, py + step * u)), xq = Math.min(n - 1, Math.max(0, px + step * v));
    const y0 = Math.min(n - 2, Math.floor(ys)), x0 = Math.min(n - 2, Math.floor(xq)), fy = ys - y0, fx = xq - x0, q = y0 * n + x0;
    const val = (1 - fy) * ((1 - fx) * xs[q] + fx * xs[q + 1]) + fy * ((1 - fx) * xs[q + n] + fx * xs[q + n + 1]);
    out[i * np + j] = val; sum += val; sq += val * val;
  }
  const mu = sum / (np * np), sd = Math.sqrt(sq / (np * np) - mu * mu) || 1;
  for (let i = 0; i < np * np; i++) out[i] = (out[i] - mu) / sd;
  return out;
}

// ---------------------------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------------------------
// A canvas of w x h data pixels, shown with `size` screen pixels of width.
//   cv.draw(values, lim, cmap): "gray" maps [-lim, lim] to black..white; "div": blue - dark - red; "heat": 0..lim to dark..yellow.
//   cv.rgba(fn): fn(i) -> [r, g, b, a] for every pixel i (a in 0..255).
export function pixCanvas(w, hh, size, pixelated = false) {
  const cv = h("canvas", { width: w, height: hh });
  cv.style.width = `${size}px`; cv.style.height = `${size * hh / w}px`; cv.style.imageRendering = pixelated ? "pixelated" : "auto";
  const ctx = cv.getContext("2d"), im = ctx.createImageData(w, hh);
  cv.draw = (v, lim = 2.5, cmap = "gray") => {
    for (let i = 0; i < w * hh; i++) {
      let r, g, b;
      if (cmap === "heat") { const t = Math.max(0, Math.min(1, v[i] / lim)); r = 15 + 240 * Math.min(1, 1.6 * t); g = 23 + 215 * t * t; b = 42 + 60 * t * t * t; }
      else {
        const t = Math.max(-1, Math.min(1, v[i] / lim));
        if (cmap === "gray") r = g = b = 127.5 + 127.5 * t;
        else if (t >= 0) { r = 15 + (244 - 15) * t; g = 23 + (63 - 23) * t; b = 42 + (94 - 42) * t; }
        else { r = 15 + (59 - 15) * -t; g = 23 + (130 - 23) * -t; b = 42 + (246 - 42) * -t; }
      }
      im.data[4 * i] = r; im.data[4 * i + 1] = g; im.data[4 * i + 2] = b; im.data[4 * i + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  };
  cv.rgba = (fn) => {
    for (let i = 0; i < w * hh; i++) { const c = fn(i); im.data[4 * i] = c[0]; im.data[4 * i + 1] = c[1]; im.data[4 * i + 2] = c[2]; im.data[4 * i + 3] = c[3]; }
    ctx.putImageData(im, 0, 0);
  };
  return cv;
}
// An image with layers on top: stack(base canvas, overlay canvas ..., svg). All layers have the same screen size.
export function stack(size, hh, ...layers) {
  return h("div", { class: "xp-stack", style: { width: `${size}px`, height: `${hh}px` } }, ...layers);
}
// Cut a window out of an image: crop(x, n, r0, c0, hh, w) -> Float32Array(hh * w).
export function crop(x, n, r0, c0, hh, w) {
  const out = new Float32Array(hh * w);
  for (let y = 0; y < hh; y++) out.set(x.subarray((r0 + y) * n + c0, (r0 + y) * n + c0 + w), y * w);
  return out;
}
// Resample a window of an image after a rotation about the window centre (degrees) and an optional mirror (left-right):
// warp(x, n, r0, c0, hh, w, deg, flip) -> Float32Array(hh * w); bilinear; outside the image the edge value is repeated.
export function warp(x, n, r0, c0, hh, w, deg = 0, flip = false) {
  if (!deg && !flip) return crop(x, n, r0, c0, hh, w);
  const out = new Float32Array(hh * w), cy = r0 + (hh - 1) / 2, cx = c0 + (w - 1) / 2, a = deg * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
  const at = (yy, xx) => x[Math.min(n - 1, Math.max(0, yy)) * n + Math.min(n - 1, Math.max(0, xx))];
  for (let i = 0; i < hh; i++) for (let j = 0; j < w; j++) {
    const yy = i - (hh - 1) / 2, xx = (flip ? w - 1 - j : j) - (w - 1) / 2;
    const ys = Math.min(n - 1, Math.max(0, ca * yy + sa * xx + cy)), xs = Math.min(n - 1, Math.max(0, -sa * yy + ca * xx + cx));
    const y0 = Math.floor(ys), x0 = Math.floor(xs), fy = ys - y0, fx = xs - x0;
    out[i * w + j] = (1 - fy) * ((1 - fx) * at(y0, x0) + fx * at(y0, x0 + 1)) + fy * ((1 - fx) * at(y0 + 1, x0) + fx * at(y0 + 1, x0 + 1));
  }
  return out;
}
export const argmax3 = (p, i, hw) => { const a = p[i], b = p[hw + i], c = p[2 * hw + i]; return a >= b && a >= c ? 0 : b >= c ? 1 : 2; };
export { T };
