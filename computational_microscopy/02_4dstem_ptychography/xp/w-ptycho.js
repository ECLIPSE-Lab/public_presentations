// Ptychography explainers (Part II).
//   phaseproblem : amplitude from one image, phase from another; the phase carries the picture
//   ptycho       : live ePIE reconstruction of the sample phase from simulated 4D-STEM data
//   multislice   : a focused probe in a thick crystal (x-z cross-section) against the thin model
// The engines (makePtycho, propagate1D) do not touch the DOM, so node can test them.
import { register, T, fmt, h, s, row, col, card, controls, caption, readout, slider, toggle, button, legend, chart, imageCanvas,
  fft1 } from "./core.js";
import { fft2, fftshift, makeProbe, transmission, exitWave, diffract, poisson } from "./sim.js";
import { loadData } from "./data.js";

if (typeof document !== "undefined" && !document.getElementById("xp-ptycho-style")) {
  document.head.append(h("style", { id: "xp-ptycho-style" }, `
.xp-pt-side { display: flex; flex-direction: column; gap: 14px; }
.xp-pt-side .xp-readout { margin-top: 0; line-height: 1.45; }
.xp-pt-grid { display: grid; grid-template-columns: auto repeat(3, auto); gap: 8px 14px; align-items: center; }
.xp-pt-rowlab { font-family: Outfit, sans-serif; font-size: 34px; font-weight: 700; color: #fff; padding-right: 4px; }
.xp-pt-cell { border: 3px solid transparent; border-radius: 14px; padding: 4px; transition: border-color 0.2s; }
.xp-pt-cell.amp { border-color: var(--gauss); }
.xp-pt-cell.pha { border-color: var(--pois); }
.xp-pt-arrow { font-size: 44px; color: var(--thread); align-self: center; }
.xp-src { font-size: 17px; color: #64748b; margin-top: 6px; }
.xp-ms .xp-slider input[type=range] { width: 220px; }
.xp-ms .xp-slider-value { min-width: 5em; }
`));
}

const SRC_SAMPLE = "Sample: 1 nm slab at the edge of a NiPdPt nanoparticle (measured atom positions, computed phase, 300 kV). All data on this slide: simulation.";
const src = (t = SRC_SAMPLE) => h("div", { class: "xp-src", html: t });
const waiting = (el) => { const w = h("div", { class: "xp-caption" }, "loading data …"); el.append(w); return w; };
const cls = (r) => (r > 0.9 ? "good" : r > 0.7 ? "warn" : "bad");
const cc = (r) => `<span class="${cls(r)}">${fmt(r, 2)}</span>`;
const maxOf = (a) => { let m = -Infinity; for (const v of a) if (v > m) m = v; return m; };
const minOf = (a) => { let m = Infinity; for (const v of a) if (v < m) m = v; return m; };

// Pearson correlation of two arrays (optionally only where mask is 1).
export function corr(a, b, mask) {
  let sa = 0, sb = 0, c = 0;
  for (let i = 0; i < a.length; i++) if (!mask || mask[i]) { sa += a[i]; sb += b[i]; c++; }
  const ma = sa / c, mb = sb / c;
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) if (!mask || mask[i]) { const x = a[i] - ma, y = b[i] - mb; ab += x * y; aa += x * x; bb += y * y; }
  return ab / Math.sqrt(aa * bb + 1e-30);
}

// An image with an SVG overlay in image coordinates (one unit = one pixel), and a scale bar.
//   pxA: Angstrom per image pixel; bar: length of the scale bar in Angstrom (0: none)
function view({ n, ny, size, height, label, pxA = 0, bar = 10 }) {
  const box = imageCanvas({ n, ny, size, height, label }), cv = box.canvas, H = ny || n;
  const wrap = h("div", { style: { position: "relative", width: `${size}px`, height: cv.style.height } });
  cv.replaceWith(wrap); wrap.append(cv);
  const svg = s("svg", { viewBox: `0 0 ${n} ${H}`, preserveAspectRatio: "none",
    style: "position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none;overflow:hidden" });
  wrap.append(svg);
  box.over = s("g");
  svg.append(box.over);
  if (pxA && bar) {
    const u = n / size, L = bar / pxA, x0 = 0.06 * n, y0 = 0.93 * H;
    svg.append(s("line", { x1: x0, x2: x0 + L, y1: y0, y2: y0, stroke: "#fff", "stroke-width": 5 * u }),
      s("text", { x: x0 + L / 2, y: y0 - 8 * u, fill: "#fff", "font-size": 20 * u, "text-anchor": "middle",
        style: `paint-order:stroke;stroke:rgba(11,15,25,0.8);stroke-width:${4 * u}` }, bar >= 10 ? `${bar / 10} nm` : `${bar} Å`));
  }
  return box;
}

// =============================================================================================
// Fast 2D FFT for one fixed size (tables made once). Unnormalised in both directions.
// =============================================================================================
export function fftPlan(n) {
  const rev = new Uint16Array(n), lg = Math.log2(n);
  for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < lg; b++) r |= ((i >> b) & 1) << (lg - 1 - b); rev[i] = r; }
  const c = new Float64Array(n / 2), sn = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) { c[i] = Math.cos(2 * Math.PI * i / n); sn[i] = -Math.sin(2 * Math.PI * i / n); }
  const one = (re, im, off, st, inv) => {
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (i < j) {
        const a = off + i * st, b = off + j * st;
        let t = re[a]; re[a] = re[b]; re[b] = t; t = im[a]; im[a] = im[b]; im[b] = t;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1, tstep = n / len;
      for (let i = 0; i < n; i += len) {
        for (let k = 0; k < half; k++) {
          const wr = c[k * tstep], wi = inv ? -sn[k * tstep] : sn[k * tstep];
          const a = off + (i + k) * st, b = a + half * st;
          const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        }
      }
    }
  };
  return (re, im, inv = false) => {
    for (let y = 0; y < n; y++) one(re, im, y * n, 1, inv);
    for (let x = 0; x < n; x++) one(re, im, x, n, inv);
  };
}

// =============================================================================================
// Ptychography engine: simulate the data, then ePIE. The probe is known (object update only), or it starts
// from a guess with the wrong defocus and ePIE updates it too (probeGuess = defocus of the guess).
//   const st = makePtycho({...}); while (!st.prepare(30)) {}; st.run(30);
// =============================================================================================
export const BETA = { 0: 1, 10000: 0.5, 1000: 0.15, 100: 0.05 };   // ePIE step: smaller with more noise

export function makePtycho({ phase, N0, px, wavelength, alpha, df, step, dose = 0, seed = 7, n = 64, beta, probeGuess = null }) {
  const h2 = n >> 1, N = N0 + n, nn = n * n, fft = fftPlan(n);
  if (beta === undefined) beta = BETA[dose] ?? 0.2;
  const p32 = makeProbe({ n, px, wavelength, alpha, defocus: df });
  const Pr = Float64Array.from(p32.re), Pi = Float64Array.from(p32.im);
  // The probe that the reconstruction uses: the true one, or a guess (wrong defocus) that ePIE also updates.
  const g32 = probeGuess === null ? p32 : makeProbe({ n, px, wavelength, alpha, defocus: probeGuess });
  const Qr = Float64Array.from(g32.re), Qi = Float64Array.from(g32.im);
  let pmax = 0;
  for (let j = 0; j < nn; j++) pmax = Math.max(pmax, Qr[j] * Qr[j] + Qi[j] * Qi[j]);
  // The true object, padded with vacuum, so that the probe window never leaves the array.
  const ph = new Float32Array(N * N);
  for (let y = 0; y < N0; y++) for (let x = 0; x < N0; x++) ph[(y + h2) * N + x + h2] = phase[y * N0 + x];
  const obj = transmission(ph);
  // Square scan grid, centred on the field of view.
  const m = Math.floor((N0 - 1) / step) + 1, o0 = Math.round((N0 - 1 - (m - 1) * step) / 2);
  const pos = [];
  for (let iy = 0; iy < m; iy++) for (let ix = 0; ix < m; ix++) pos.push([o0 + ix * step + h2, o0 + iy * step + h2]);
  let rs = seed >>> 0;
  const rand = () => {                                  // mulberry32
    rs = (rs + 0x6d2b79f5) >>> 0;
    let t = Math.imul(rs ^ (rs >>> 15), rs | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const amp = new Float32Array(pos.length * nn), adf = new Float64Array(pos.length), I = new Float32Array(nn);
  const w = { re: new Float32Array(nn), im: new Float32Array(nn) };
  const rADF = 1.35 * alpha / (1000 * wavelength / (n * px));          // ADF from 1.35 alpha outwards (detector pixels)
  const st = { N, N0, n, h: h2, m, step, pos, amp, adf, ph, probe: p32, beta, it: 0, k: 0, misfit: [], corr: [], acc: 0, tot: 0,
    simulated: 0, ready: false, adfInner: 1.35 * alpha };

  // Simulate the patterns for about `ms` milliseconds. Returns true when all patterns exist.
  st.prepare = (ms) => {
    const t0 = performance.now();
    while (st.simulated < pos.length && performance.now() - t0 < ms) {
      const k = st.simulated++, [cx, cy] = pos[k];
      exitWave(p32, obj, N, cx - h2, cy - h2, n, w);
      diffract(w, n, I);
      let a = 0;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        let v = I[y * n + x];
        if (dose) v = poisson(v * dose, rand) / dose;
        if ((x - h2) ** 2 + (y - h2) ** 2 >= rADF * rADF) a += v;
        amp[k * nn + ((y + h2) % n) * n + ((x + h2) % n)] = Math.sqrt(v) * n;   // FFT order, |FFT psi| scale
      }
      adf[k] = a;
    }
    if (st.simulated === pos.length && !st.ready) finish();
    return st.ready;
  };

  const O = { re: new Float64Array(N * N).fill(1), im: new Float64Array(N * N) };
  const mask = new Uint8Array(N * N);
  st.O = O; st.mask = mask;
  const order = pos.map((_, i) => i);
  const shuffle = () => { for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; } };
  function finish() {
    // Pixels that the probe lights with at least 10 % of the maximum dose count for the score.
    const illum = new Float64Array(N * N);
    for (const [cx, cy] of pos) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++)
      illum[(cy - h2 + y) * N + cx - h2 + x] += Pr[y * n + x] ** 2 + Pi[y * n + x] ** 2;
    const imax = maxOf(illum);
    for (let i = 0; i < N * N; i++) mask[i] = illum[i] > 0.1 * imax ? 1 : 0;
    st.lit = 0;
    for (let y = h2; y < h2 + N0; y++) for (let x = h2; x < h2 + N0; x++) st.lit += mask[y * N + x];
    st.lit /= N0 * N0;
    shuffle();
    st.ready = true;
  }

  // One ePIE step at scan position k: forward model, replace the amplitude by the data, correct the object.
  const fr = new Float64Array(nn), fi = new Float64Array(nn), er = new Float64Array(nn), ei = new Float64Array(nn);
  const update = (k) => {
    const [cx, cy] = pos[k], x0 = cx - h2, y0 = cy - h2, A = amp.subarray(k * nn, (k + 1) * nn);
    for (let y = 0; y < n; y++) {
      const ob = (y0 + y) * N + x0;
      for (let x = 0; x < n; x++) {
        const j = y * n + x, o = ob + x, a = O.re[o], b = O.im[o];
        er[j] = fr[j] = Qr[j] * a - Qi[j] * b; ei[j] = fi[j] = Qr[j] * b + Qi[j] * a;
      }
    }
    fft(fr, fi, false);
    let mis = 0, tot = 0;
    for (let j = 0; j < nn; j++) {
      const mg = Math.sqrt(fr[j] * fr[j] + fi[j] * fi[j]), t = A[j];
      mis += (mg - t) * (mg - t); tot += t * t;
      const sc = t / (mg + 1e-12) / nn;
      fr[j] *= sc; fi[j] *= sc;
    }
    fft(fr, fi, true);
    const bb = beta / pmax, solveP = probeGuess !== null && st.it >= 1;
    let omax = 1;
    if (solveP) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const o = (y0 + y) * N + x0 + x; omax = Math.max(omax, O.re[o] ** 2 + O.im[o] ** 2); }
    for (let y = 0; y < n; y++) {
      const ob = (y0 + y) * N + x0;
      for (let x = 0; x < n; x++) {
        const j = y * n + x, o = ob + x, dr = fr[j] - er[j], di = fi[j] - ei[j], a = O.re[o], b = O.im[o];
        O.re[o] += bb * (Qr[j] * dr + Qi[j] * di);
        O.im[o] += bb * (Qr[j] * di - Qi[j] * dr);
        if (solveP) {
          const bp = beta / omax;
          Qr[j] += bp * (a * dr + b * di);
          Qi[j] += bp * (a * di - b * dr);
        }
      }
    }
    if (solveP) { pmax = 0; for (let j = 0; j < nn; j++) pmax = Math.max(pmax, Qr[j] * Qr[j] + Qi[j] * Qi[j]); }
    st.acc += mis; st.tot += tot;
  };

  // The reconstructed phase of the field of view (N0 x N0).
  st.phaseImage = (out = new Float32Array(N0 * N0)) => {
    for (let y = 0; y < N0; y++) for (let x = 0; x < N0; x++) {
      const i = (y + h2) * N + x + h2;
      out[y * N0 + x] = Math.atan2(O.im[i], O.re[i]);
    }
    return out;
  };
  // Correlation with the true phase, on the lit pixels of the field of view, mean removed.
  const truth = new Float32Array(N0 * N0), m0 = new Uint8Array(N0 * N0), tmp = new Float32Array(N0 * N0);
  for (let y = 0; y < N0; y++) for (let x = 0; x < N0; x++) truth[y * N0 + x] = phase[y * N0 + x];
  st.score = () => {
    for (let y = 0; y < N0; y++) for (let x = 0; x < N0; x++) m0[y * N0 + x] = mask[(y + h2) * N + x + h2];
    return corr(st.phaseImage(tmp), truth, m0);
  };
  // Run ePIE steps for about `ms` milliseconds, or `count` positions. Returns the number of finished iterations.
  st.run = (ms, count = Infinity) => {
    if (!st.ready) return 0;
    const t0 = performance.now();
    let done = 0, c = 0;
    while (c < count && performance.now() - t0 < ms) {
      st.cur = order[st.k++]; update(st.cur); c++;
      if (st.k === order.length) {
        st.it++; st.misfit.push(Math.sqrt(st.acc / st.tot)); st.corr.push(st.score());
        st.acc = 0; st.tot = 0; st.k = 0; shuffle(); done++;
      }
    }
    return done;
  };
  return st;
}

// =============================================================================================
// Multislice engine in 1D (x) plus depth (z).
// =============================================================================================
export const MS = { n: 512, dx: 0.08, dz: 2, nz: 150, ncol: 14, phi: 0.35, sig: 0.3, every: 2, wavelength: 0.019687 };

// One slice of the model crystal: atom columns every a = L / ncol, one column at x = 0 (the centre).
export function slicePhase(on = true) {
  const { n, dx, ncol, phi, sig } = MS, L = n * dx, a = L / ncol, out = new Float64Array(n);
  if (!on) return out;
  for (let i = 0; i < n; i++) {
    const x = (i - n / 2) * dx;
    let v = 0;
    for (let c = -ncol; c <= ncol; c++) {
      let d = x - c * a;
      d -= L * Math.round(d / L);                    // periodic window
      v += Math.exp(-0.5 * (d / sig) ** 2);
    }
    out[i] = phi * v;
  }
  return out;
}

// Focused probe (defocus 0) at position xp (Angstrom), sum |psi|^2 = 1.
function probe1D(alpha, xp) {
  const { n, dx, wavelength } = MS, re = new Float64Array(n), im = new Float64Array(n), dk = 1 / (n * dx), kmax = alpha / 1000 / wavelength;
  for (let i = 0; i < n; i++) {
    const k = (i < n / 2 ? i : i - n) * dk;
    if (Math.abs(k) > kmax) continue;
    const ph = -2 * Math.PI * k * (xp);              // shift: the probe centre moves to x = xp (relative to the centre)
    re[i] = Math.cos(ph); im[i] = Math.sin(ph);
  }
  fft1(re, im, true);
  // move the zero of x to the window centre
  const r2 = new Float64Array(n), i2 = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) { const j = (i + n / 2) % n; r2[j] = re[i]; i2[j] = im[i]; sum += re[i] ** 2 + im[i] ** 2; }
  const f = 1 / Math.sqrt(sum);
  for (let i = 0; i < n; i++) { r2[i] *= f; i2[i] *= f; }
  return { re: r2, im: i2 };
}

// Far-field intensity of a wave (fftshifted, sum 1).
function farField(re, im) {
  const n = re.length, a = Float64Array.from(re), b = Float64Array.from(im), out = new Float64Array(n);
  fft1(a, b);
  let s = 0;
  for (let i = 0; i < n; i++) { const v = a[i] * a[i] + b[i] * b[i]; out[(i + n / 2) % n] = v; s += v; }
  for (let i = 0; i < n; i++) out[i] /= s;
  return out;
}

// Propagate the probe through nz slices. Returns |psi|^2 at every depth, and for each thickness the
// difference between the multislice and the thin-model diffraction patterns (half the L1 distance:
// the fraction of electrons that the thin model puts at a wrong angle).
export function propagate1D({ alpha, xp, on = true, nz = MS.nz }) {
  const { n, dx, dz, wavelength } = MS, ph = slicePhase(on), P = probe1D(alpha, xp);
  const tr = Float64Array.from(ph, Math.cos), ti = Float64Array.from(ph, Math.sin);
  // Fresnel propagator for one slice, band-limited to 2/3 of the grid (no aliasing).
  const dk = 1 / (n * dx), kb = (2 / 3) * (n / 2) * dk, pr = new Float64Array(n), pim = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const k = (i < n / 2 ? i : i - n) * dk;
    if (Math.abs(k) > kb) continue;
    const c = -Math.PI * wavelength * dz * k * k;
    pr[i] = Math.cos(c); pim[i] = Math.sin(c);
  }
  const re = Float64Array.from(P.re), im = Float64Array.from(P.im);
  const inten = new Float64Array((nz + 1) * n), err = new Float64Array(nz + 1), ms = [], thin = [];
  for (let i = 0; i < n; i++) inten[i] = re[i] ** 2 + im[i] ** 2;
  for (let z = 1; z <= nz; z++) {
    // transmit through the slice (atoms only in every `every`-th slice), then propagate dz
    const full = (z - 1) % MS.every === 0, na = Math.floor((z - 1) / MS.every) + 1;
    if (full) for (let i = 0; i < n; i++) { const a = re[i], b = im[i]; re[i] = a * tr[i] - b * ti[i]; im[i] = a * ti[i] + b * tr[i]; }
    const Ims = farField(re, im);
    fft1(re, im);
    for (let i = 0; i < n; i++) { const a = re[i], b = im[i]; re[i] = a * pr[i] - b * pim[i]; im[i] = a * pim[i] + b * pr[i]; }
    fft1(re, im, true);
    for (let i = 0; i < n; i++) inten[z * n + i] = re[i] ** 2 + im[i] ** 2;
    // thin model: the probe times the total projected phase, once
    const ur = new Float64Array(n), ui = new Float64Array(n);
    for (let i = 0; i < n; i++) { const c = Math.cos(na * ph[i]), sn = Math.sin(na * ph[i]); ur[i] = P.re[i] * c - P.im[i] * sn; ui[i] = P.re[i] * sn + P.im[i] * c; }
    const Ith = farField(ur, ui);
    let d = 0;
    for (let i = 0; i < n; i++) d += Math.abs(Ims[i] - Ith[i]);
    err[z] = d / 2;
    ms.push(Ims); thin.push(Ith);
  }
  return { inten, err, ms, thin, phase: ph };
}

// =============================================================================================
// Widget: phaseproblem
// =============================================================================================
// Object B: letters and a ring, drawn on a canvas, scaled to the phase range of the sample.
function drawB(n) {
  const cv = document.createElement("canvas");
  cv.width = n; cv.height = n;
  const g = cv.getContext("2d");
  g.fillStyle = "#000"; g.fillRect(0, 0, n, n);
  g.fillStyle = "#fff"; g.strokeStyle = "#fff";
  g.font = `bold ${Math.round(n * 0.42)}px Inter, Arial, sans-serif`;
  g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText("4D", n * 0.5, n * 0.4);
  g.lineWidth = n * 0.05;
  g.beginPath(); g.arc(n * 0.5, n * 0.4, n * 0.36, 0, 2 * Math.PI); g.stroke();
  g.fillRect(n * 0.14, n * 0.82, n * 0.72, n * 0.08);
  const d = g.getImageData(0, 0, n, n).data, out = new Float32Array(n * n);
  for (let i = 0; i < n * n; i++) out[i] = 0.6 * d[4 * i] / 255;
  return out;
}

function fourier(img, n) {
  const re = Float32Array.from(img), im = new Float32Array(n * n);
  fft2(re, im, n, false);
  return { re, im };
}

register("phaseproblem", (el, api) => {
  const w0 = waiting(el);
  loadData("sample").then((d) => {
    w0.remove();
    const n = d.n, A = d.phase, B = drawB(n), FA = fourier(A, n), FB = fourier(B, n);
    let ampFrom = api.data.amp || "A", phaFrom = api.data.pha || "B";
    const SZ = 236;
    const mk = (label) => view({ n, size: SZ, label });
    // grid cells: object, |F| (what the detector measures), phase of F
    const cells = {
      A: [mk("sample (simulation)"), mk("amplitude |F|"), mk("phase of F")],
      B: [mk("object (drawn)"), mk("amplitude |F|"), mk("phase of F")],
    };
    const wrapCell = (v) => h("div", { class: "xp-pt-cell" }, v);
    const cellEl = { A: cells.A.map(wrapCell), B: cells.B.map(wrapCell) };
    const logAmp = (F) => { const o = new Float32Array(n * n); for (let i = 0; i < n * n; i++) o[i] = Math.log(1 + Math.hypot(F.re[i], F.im[i])); return fftshift(o, n); };
    const phaseOf = (F) => { const o = new Float32Array(n * n); for (let i = 0; i < n * n; i++) o[i] = Math.atan2(F.im[i], F.re[i]); return fftshift(o, n); };
    for (const [key, img, F] of [["A", A, FA], ["B", B, FB]]) {
      cells[key][0].draw(img, minOf(img), maxOf(img), "gray");
      const la = logAmp(F);
      cells[key][1].draw(la, 0, maxOf(la), "magma");
      cells[key][2].draw(phaseOf(F), -Math.PI, Math.PI, "div");
    }
    const res = view({ n, size: 500, label: "&nbsp;" });
    const out = readout("", "big"), info = readout("");
    const draw = () => {
      const Fa = ampFrom === "A" ? FA : FB, Fp = phaFrom === "A" ? FA : phaFrom === "B" ? FB : null;
      const re = new Float32Array(n * n), im = new Float32Array(n * n);
      for (let i = 0; i < n * n; i++) {
        const a = Math.hypot(Fa.re[i], Fa.im[i]);
        if (Fp) { const p = Math.atan2(Fp.im[i], Fp.re[i]); re[i] = a * Math.cos(p); im[i] = a * Math.sin(p); }
        else re[i] = a;                                   // phase unknown: set to zero
      }
      fft2(re, im, n, true);
      const img = Fp ? re : fftshift(re, n);              // zero phase: the result sits at the corner; centre it
      // clip the brightest 0.5 % so that the image keeps its contrast
      const sorted = Float32Array.from(img).sort(), lo = sorted[Math.floor(0.005 * n * n)], hi = sorted[Math.floor(0.995 * n * n)];
      res.draw(img, lo, hi, "gray");
      res.setLabel(`inverse transform: amplitude of <b style="color:${T.gauss}">${ampFrom}</b>, ` +
        (Fp ? `phase of <b style="color:${T.pois}">${phaFrom}</b>` : `<b style="color:${T.pois}">phase = 0</b>`));
      const ra = corr(img, A), rb = corr(img, B);
      for (const key of ["A", "B"]) {
        cellEl[key][1].classList.toggle("amp", ampFrom === key);
        cellEl[key][2].classList.toggle("pha", phaFrom === key);
      }
      out.set(Fp ? `The result looks like <b>${Math.abs(ra) > Math.abs(rb) ? "A" : "B"}</b>.` : "The result is <b>not the object</b>.");
      info.set(`correlation with A: <b>${fmt(ra, 2)}</b> &nbsp; with B: <b>${fmt(rb, 2)}</b><br>` +
        (Fp ? (phaFrom !== ampFrom ? "The phase decides what we see. The amplitude adds little." : "Amplitude and phase from one object give that object back.")
          : "Without the phase we get the overlap of the object with itself: a bright centre and the lattice spacings, but no particle and no edge."));
    };
    const ta = toggle({ label: "amplitude from", options: [{ value: "A", label: "A", color: T.gauss }, { value: "B", label: "B", color: T.gauss }],
      value: ampFrom, onChange: (v) => { ampFrom = v; draw(); } });
    const tp = toggle({ label: "phase from", options: [{ value: "A", label: "A", color: T.pois }, { value: "B", label: "B", color: T.pois },
      { value: "zero", label: "unknown (set to zero)", color: T.pois }], value: phaFrom, onChange: (v) => { phaFrom = v; draw(); } });
    const grid = h("div", { class: "xp-pt-grid" },
      h("div", { class: "xp-pt-rowlab" }, "A"), ...cellEl.A,
      h("div", { class: "xp-pt-rowlab" }, "B"), ...cellEl.B);
    el.append(
      controls(ta, tp),
      row(card(grid), h("div", { class: "xp-pt-arrow" }, "→"), h("div", { class: "xp-card", style: { width: "620px" } }, res, out, info)),
      caption(`The detector records only the intensity |F|². One pattern alone does not give the image: the phase of F is lost.
        Blue frame: the amplitude in use. Orange frame: the phase in use.`));
    draw();
  });
});

// =============================================================================================
// Widget: ptycho
// =============================================================================================
const STEPS = [3, 4, 6, 8, 12, 16, 20, 24, 28, 32];        // scan step in pixels of 0.25 Angstrom
const DOSES = [0, 10000, 1000, 100];
const DF = 200, ALPHA = 20, DF_GUESS = 150;                 // defocus (Angstrom), convergence semi-angle (mrad), defocus of the probe guess

register("ptycho", (el, api) => {
  const w0 = waiting(el);
  loadData("sample").then((d) => {
    w0.remove();
    const N0 = d.n, pxA = d.px, D = 2 * DF * ALPHA / 1000 / pxA;   // probe diameter in pixels (2 * defocus * alpha)
    let step = +(api.data.step ?? 4), dose = +(api.data.dose ?? 0), solve = api.data.probe !== "known", st = null, running = false;
    const SZ = 340;
    const tv = view({ n: N0, size: SZ, label: "true phase (simulation) and probe positions", pxA, bar: 10 });
    tv.draw(d.phase, -0.1, 0.7, "gray");                              // same grey scale as the reconstruction
    const rv = view({ n: N0, size: SZ, label: "&nbsp;", pxA, bar: 10 });
    const av = view({ n: 32, size: SZ, label: "&nbsp;", pxA: 0 });
    const mc = chart({ width: 500, height: 250, x: { domain: [0, 20], label: "iteration (all patterns once)" },
      y: { domain: [1e-4, 1], type: "log", label: "data misfit" }, margin: { t: 12, b: 58, l: 86 } });
    const kc = chart({ width: 500, height: 250, x: { domain: [0, 20], label: "iteration (all patterns once)" },
      y: { domain: [0, 1], label: "correlation" }, margin: { t: 12, b: 58, l: 86 } });
    const out = readout("", "big"), info = readout(""), warn = readout("");
    const img = new Float32Array(N0 * N0);
    const overlap = (sp) => Math.max(0, 1 - sp / D);
    const npat = (sp) => (Math.floor((N0 - 1) / sp) + 1) ** 2;

    const drawScan = () => {
      tv.over.replaceChildren();
      if (!st) return;
      const h2 = st.h, R = D / 2, cx0 = st.pos[0][0] - h2, cy0 = st.pos[0][1] - h2;
      // all positions as dots; a few full probe circles near the centre to show the overlap
      for (const [x, y] of st.pos) tv.over.append(s("circle", { cx: x - h2 + 0.5, cy: y - h2 + 0.5, r: 0.45, fill: T.warn, "fill-opacity": 0.7 }));
      const mid = Math.floor(st.m / 2);
      for (const [i, j] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
        const p = st.pos[Math.min(st.m - 1, mid + j) * st.m + Math.min(st.m - 1, mid + i)];
        tv.over.append(s("circle", { cx: p[0] - h2 + 0.5, cy: p[1] - h2 + 0.5, r: R, fill: T.warn, "fill-opacity": 0.12, stroke: T.warn,
          "stroke-width": 2, "vector-effect": "non-scaling-stroke" }));
      }
      if (running && st.cur !== undefined) {
        const p = st.pos[st.cur];
        tv.over.append(s("circle", { cx: p[0] - h2 + 0.5, cy: p[1] - h2 + 0.5, r: R, fill: "none", stroke: T.thread,
          "stroke-width": 4, "vector-effect": "non-scaling-stroke" }));
      }
      void cx0; void cy0;
    };
    const drawCharts = () => {
      const X = Math.max(20, Math.ceil((st ? st.it : 0) / 10) * 10);
      mc.setDomain([0, X]); mc.clear(); kc.setDomain([0, X]); kc.clear();
      if (!st) return;
      if (st.misfit.length) mc.line([[0, 1], ...st.misfit.map((v, i) => [i + 1, Math.max(1e-4, v)])], { stroke: T.thread, width: 3 });
      if (st.corr.length) kc.line([[0, 0], ...st.corr.map((v, i) => [i + 1, Math.max(0, v)])], { stroke: T.truth, width: 3 });
      kc.ruleY(0.9, { stroke: T.muted });
      kc.text(X, 0.9, "0.9", { anchor: "end", dx: -6, dy: 24, size: 18, fill: T.muted });
    };
    const draw = () => {
      if (!st || !st.ready) {
        rv.draw(new Float32Array(N0 * N0), 0, 1, "gray");
        rv.setLabel(`simulating the patterns … ${st ? st.simulated : 0} of ${npat(step)}`);
        out.set("&nbsp;");
        drawCharts();
        return;
      }
      st.phaseImage(img);
      rv.draw(img, -0.1, 0.7, "gray");
      rv.setLabel(`reconstructed phase (−0.1 … 0.7 rad), iteration ${st.it}${st.k ? ` + ${Math.round(100 * st.k / st.pos.length)} %` : ""}`);
      // Before the first update the object is empty: say so, and say what to do.
      rv.over.replaceChildren();
      if (!st.it && !st.k) {
        rv.over.append(s("text", { x: N0 / 2, y: N0 / 2 - 5, "text-anchor": "middle", fill: "#e2e8f0", "font-size": 9, "font-weight": 600 }, "empty object"),
          s("text", { x: N0 / 2, y: N0 / 2 + 8, "text-anchor": "middle", fill: T.thread, "font-size": 9, "font-weight": 600 }, "press start"));
      }
      drawScan();
      drawCharts();
      const r = st.it ? st.corr[st.it - 1] : NaN, mf = st.it ? st.misfit[st.it - 1] : NaN;
      out.set(`iteration <b>${st.it}</b> &nbsp; misfit <b>${st.it ? fmt(mf, 4) : "–"}</b> &nbsp; correlation ${st.it ? cc(r) : "–"}`);
    };
    const drawAdf = () => {
      if (!st || !st.ready) { av.draw(new Float32Array(32 * 32), 0, 1, "gray"); av.setLabel("ADF image from the same data"); return; }
      const m = st.m, box = av;
      // rebuild the ADF canvas at the grid size of this scan
      box.canvas.width = m; box.canvas.height = m;
      const ctx = box.canvas.getContext("2d"), id = ctx.createImageData(m, m), lo = minOf(st.adf), hi = maxOf(st.adf);
      for (let i = 0; i < m * m; i++) {
        const g = Math.round(255 * (st.adf[i] - lo) / ((hi - lo) || 1));
        id.data[4 * i] = id.data[4 * i + 1] = id.data[4 * i + 2] = g; id.data[4 * i + 3] = 255;
      }
      ctx.putImageData(id, 0, 0);
      av.setLabel(`ADF image from the same data (${m} × ${m} pixels, beyond ${Math.round(st.adfInner)} mrad)`);
    };
    const doseText = () => {
      if (!dose) return "no noise";
      const perA2 = dose * npat(step) / (N0 * pxA) ** 2;
      return `${fmt(dose, 0)} e⁻ per pattern ≈ ${fmt(perA2, 0)} e⁻/Å²`;
    };
    const reset = () => {
      running = false; bStart.innerHTML = "start";
      st = makePtycho({ phase: d.phase, N0, px: pxA, wavelength: d.wavelength, alpha: ALPHA, df: DF, step, dose, probeGuess: solve ? DF_GUESS : null });
      info.set(`scan step <b>${+(step * pxA).toFixed(2)} Å</b> &nbsp; overlap <b>${Math.round(100 * overlap(step))} %</b> &nbsp; ` +
        `<b>${fmt(npat(step), 0)}</b> patterns &nbsp; ${doseText()}`);
      warn.set(overlap(step) < 0.55 ? `<span class="warn">Low overlap: each object pixel sees few patterns. ${solve ? "Probe and object cannot be separated." : "Few equations per unknown."}</span>`
        : dose && dose <= 1000 ? `<span class="warn">Few electrons: the misfit stops at the noise level.</span>` : "");
      draw(); drawAdf();
    };
    const sStep = slider({ label: "scan step", min: 0, max: STEPS.length - 1, step: 1, value: Math.max(0, STEPS.indexOf(step)),
      format: (i) => `${+(STEPS[i] * pxA).toFixed(2)} Å, overlap ${Math.round(100 * overlap(STEPS[i]))} %`,
      onInput: (i) => { step = STEPS[i]; reset(); } });
    sStep.querySelector(".xp-slider-value").style.minWidth = "8.6em";
    sStep.querySelector("input").style.width = "220px";
    const tDose = toggle({ label: "electrons per pattern", options: DOSES.map((v) => ({ value: v, label: v ? fmt(v, 0) : "no noise" })),
      value: dose, onChange: (v) => { dose = v; reset(); } });
    const tProbe = toggle({ label: "probe", options: [{ value: true, label: "unknown" }, { value: false, label: "known" }],
      value: solve, onChange: (v) => { solve = v; reset(); } });
    const bStart = button("start", () => {
      running = !running;
      bStart.innerHTML = running ? "pause" : "start";
    }, "primary");
    api.animate(() => {
      if (!st) return;
      if (!st.ready) { st.prepare(30); draw(); if (st.ready) drawAdf(); return; }
      if (!running) return;
      st.run(28, Math.ceil(st.pos.length / 12));          // at least 12 frames per iteration, so that small scans stay visible
      if (st.it >= 60) { running = false; bStart.innerHTML = "start"; }
      draw();
    });
    el.append(
      controls(sStep, tDose, tProbe, bStart, button("reset", reset)),
      row(h("div", { class: "xp-pt-side" }, row(card(tv), card(rv), card(av)), card(out, info, warn)),
        h("div", { class: "xp-pt-side" }, card(mc.el), card(kc.el))),
      caption(`Algorithm: ePIE. Each step: model one pattern, replace its amplitude by the measured one, correct the object
        (and the unknown probe: it is solved too) under the probe. True probe: ${ALPHA} mrad, ${DF / 10} nm defocus, diameter ${fmt(D * pxA, 0)} Å (circles);
        the unknown probe starts at ${DF_GUESS / 10} nm defocus. Overlap = 1 − step / diameter. Correlation: reconstruction against the true phase
        on the lit pixels, mean removed. With noise the update takes smaller steps. The ADF image is blurred by the wide probe.`),
      src());
    reset();
    if (api.data.run) running = true;
  });
});

// =============================================================================================
// Widget: multislice
// =============================================================================================
register("multislice", (el, api) => {
  el.classList.add("xp-ms");
  const { n, dx, dz, nz, ncol } = MS, a = n * dx / ncol;
  let tnm = +(api.data.t ?? 10), alpha = +(api.data.alpha ?? 20), where = api.data.pos || "column", on = api.data.sample !== "off";
  let res = null, reveal = 1;
  const XW = 12, ix0 = Math.round(n / 2 - XW / dx), ix1 = Math.round(n / 2 + XW / dx), nxv = ix1 - ix0;   // shown x range: ±12 Angstrom
  const depth = chart({ width: 520, height: 560, x: { domain: [-XW / 10, XW / 10], label: "x (nm)", tickCount: 4 },
    y: { domain: [nz * dz / 10, 0], label: "depth z (nm)" }, margin: { t: 14, b: 60, l: 76, r: 16 }, grid: false });
  const cv = h("canvas", { width: nxv, height: nz });
  const imgEl = s("image", { x: depth.m.l, y: depth.m.t, width: 520 - depth.m.l - 16, height: 560 - depth.m.t - 60,
    preserveAspectRatio: "none", style: "image-rendering: pixelated" });
  depth.gPlot.before(imgEl);
  const dc = chart({ width: 1100, height: 250, x: { domain: [-80, 80], label: "scattering angle (mrad)" },
    y: { domain: [1e-7, 0.1], type: "log", label: "intensity (fraction)" }, margin: { t: 14, b: 60, l: 90, r: 20 } });
  const ec = chart({ width: 1100, height: 190, x: { domain: [0, 30], label: "thickness (nm)" },
    y: { domain: [0, 100], label: "wrong (%)" }, margin: { t: 14, b: 60, l: 90, r: 20 } });
  const out = readout("", "big"), info = readout("");
  const dmrad = 1000 * MS.wavelength / (n * dx);

  const compute = () => {
    const xp = where === "column" ? 0 : a / 2;
    res = propagate1D({ alpha, xp, on });
    reveal = 0;
  };
  const nzT = () => Math.max(1, Math.round(tnm * 10 / dz));
  const drawDepth = () => {
    const ctx = cv.getContext("2d"), id = ctx.createImageData(nxv, nz), z1 = Math.min(nzT(), Math.round(reveal * nzT()));
    // brightness: intensity to the power 0.3, so that weak spreading stays visible
    let mx = 0;
    for (let z = 0; z <= nz; z++) for (let i = ix0; i < ix1; i++) mx = Math.max(mx, res.inten[z * n + i]);
    const L = [[0, 0, 4], [59, 15, 112], [140, 41, 129], [222, 73, 104], [254, 159, 109], [252, 253, 191]];
    for (let z = 0; z < nz; z++) for (let i = 0; i < nxv; i++) {
      const p = 4 * (z * nxv + i);
      if (z >= z1) { id.data[p] = 11; id.data[p + 1] = 15; id.data[p + 2] = 25; id.data[p + 3] = 255; continue; }
      const t = Math.min(1, Math.pow(res.inten[z * n + ix0 + i] / mx, 0.3)) * (L.length - 1), k = Math.min(L.length - 2, Math.floor(t)), f = t - k;
      for (let c = 0; c < 3; c++) id.data[p + c] = L[k][c] + f * (L[k + 1][c] - L[k][c]);
      id.data[p + 3] = 255;
    }
    ctx.putImageData(id, 0, 0);
    imgEl.setAttribute("href", cv.toDataURL());
    depth.clear();
    if (on) for (let c = -5; c <= 5; c++) {
      const xc = c * a / 10;
      if (Math.abs(xc) < XW / 10) depth.line([[xc, 0], [xc, tnm]], { stroke: "#94a3b8", width: 1.5, dash: "3 7", opacity: 0.6 });
    }
    depth.line([[-XW / 10, tnm], [XW / 10, tnm]], { stroke: T.thread, width: 3 });
    depth.text(XW / 10, tnm, "exit surface", { anchor: "end", dx: -8, dy: tnm > 27 ? -10 : 26, size: 19, fill: "#fda4af" });
  };
  const drawPatterns = () => {
    const k = nzT() - 1, A = res.ms[k], B = res.thin[k], P1 = [], P2 = [];
    for (let i = 0; i < n; i++) {
      const th = (i - n / 2) * dmrad;
      if (Math.abs(th) > 82) continue;
      P1.push([th, Math.max(1e-9, A[i])]); P2.push([th, Math.max(1e-9, B[i])]);
    }
    dc.clear();
    dc.ruleX(-alpha, { stroke: T.muted }); dc.ruleX(alpha, { stroke: T.muted });
    dc.line(P2, { stroke: T.pois, width: 3, dash: "9 6" });
    dc.line(P1, { stroke: T.truth, width: 3 });
    dc.note(`aperture ±${alpha} mrad`, { corner: "tr", fill: T.muted, size: 18 });
    ec.clear();
    const E = Array.from({ length: nz }, (_, z) => [(z + 1) * dz / 10, 100 * res.err[z + 1]]);
    ec.ruleY(10, { stroke: T.warn });
    ec.line(E, { stroke: T.thread, width: 3 });
    ec.ruleX(tnm, { stroke: T.ink, dash: "4 6" });
    ec.dots([[tnm, 100 * res.err[nzT()]]], { r: 8, fill: T.thread, stroke: "#fff" });
    const fail = E.find(([, e]) => e > 10);
    out.set(`at ${fmt(tnm, 0)} nm: the thin model puts <b class="${res.err[nzT()] > 0.1 ? "bad" : "good"}">${fmt(100 * res.err[nzT()], 0)} %</b> of the electrons at a wrong angle`);
    info.set(!on ? "No sample: the beam only spreads. Spreading does not change the diffraction pattern, so both models agree."
      : fail ? `Above <b>${fmt(fail[0], 1)} nm</b> the thin model is wrong by more than 10 %: the beam spreads and follows the columns.`
        : "The thin model stays within 10 % up to 30 nm here.");
  };
  const draw = () => { drawDepth(); drawPatterns(); };
  const sT = slider({ label: "thickness", min: 1, max: nz * dz / 10, step: 0.5, value: tnm, digits: 1, unit: "nm", onInput: (v) => { tnm = v; reveal = 1; draw(); } });
  const sA = slider({ label: "convergence α", min: 10, max: 30, step: 1, value: alpha, digits: 0, unit: "mrad", onInput: (v) => { alpha = v; compute(); draw(); } });
  const tP = toggle({ label: "probe", options: [{ value: "column", label: "on a column" }, { value: "between", label: "between columns" }], value: where,
    onChange: (v) => { where = v; compute(); draw(); } });
  const tS = toggle({ label: "sample", options: [{ value: true, label: "on" }, { value: false, label: "off" }], value: on,
    onChange: (v) => { on = v; compute(); draw(); } });
  api.onShow(() => { reveal = 0; });
  api.animate((dt) => {
    if (!res || reveal >= 1) return;
    reveal = Math.min(1, reveal + dt / 1.2);
    drawDepth();
  });
  el.append(
    controls(sT, sA, tP, tS),
    row(card(h("div", { class: "xp-imlabel" }, "|ψ(x, z)|²: the probe inside the crystal (simulation)"), depth.el),
      col(card(h("div", { class: "xp-imlabel" }, "diffraction pattern at the exit surface"),
        legend([[T.truth, "multislice (propagate slice by slice)"], [T.pois, "thin model: multiply once by the total phase", "dash"]]), dc.el),
      card(h("div", { class: "xp-imlabel" }, "electrons that the thin model puts at a wrong angle, against thickness (yellow: 10 %)"), ec.el, out, info))),
    caption(`Model crystal (simulation, 300 kV): columns ${fmt(a, 2)} Å apart, one atom every ${MS.every * dz} Å, 0.35 rad per atom, slices of ${dz} Å.
      Brightness: intensity<sup>0.3</sup>. A thick sample needs a forward model that propagates slice by slice.`));
  compute();
  draw();
});
