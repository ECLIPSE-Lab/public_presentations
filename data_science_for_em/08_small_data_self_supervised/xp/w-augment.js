// Week 8, "Change the patch, watch two networks" (xp/data/nets.json and small.json, written by xp/prep/make_figs.py).
//   augment : rotate, mirror or zoom a patch of image B, add an intensity ramp or noise, or invert its contrast. Four patch
//             classifiers, each trained on the same 48 labelled columns (no augmentation; the five allowed augmentations;
//             zoom only; contrast inversion only), run in the browser on the changed patch and on all 580 changed test
//             patches of image B. A network is invariant only to the changes that it saw in training.
// The patch is cut as Cutter.cut() in xp/prep/small8.py does it (cutPatch of w8-common.js with step 3 / zoom), then the
// value changes follow in the order ramp, noise, inversion, and the patch is standardised again (restd).
import { register, T, fmt, clamp, rng, h, s, row, card, caption, slider, toggle, button, legend } from "./core.js";
import { loadData } from "./data.js";
import { CLS, src, waiting, loadImages, loadNets, smoothed, cutPatch, pixCanvas, stack } from "./w8-common.js";

if (!document.getElementById("xp-w-augment-style")) {
  document.head.append(h("style", { id: "xp-w-augment-style" }, `
.xpa-img svg { cursor: pointer; }
.xpa-img canvas { border-radius: 10px; }
.xpa-pp { display: flex; gap: 14px; }
.xpa-pp canvas { image-rendering: pixelated; border-radius: 8px; display: block; }
.xpa-ctl { display: flex; flex-direction: column; gap: 10px; margin-top: 10px; }
.xpa-ctl .xp-slider { gap: 12px; }
.xpa-ctl .xp-slider-label { min-width: 86px; }
.xpa-ctl .xp-slider input[type=range] { width: 160px; }
.xpa-ctl .xp-slider-value { min-width: 4em; }
.xpa-ctl .xp-toggle .xp-slider-label { min-width: 86px; margin-right: 12px; }
.xpa-ctl .xp-toggle button { padding: 6px 13px; white-space: nowrap; }
.xpa-btns { display: flex; flex-wrap: wrap; gap: 8px; }
.xpa-btns .xp-button { padding: 5px 13px; }
.xpa-nets { display: grid; grid-template-columns: 178px 200px 92px 1fr; column-gap: 14px; align-items: center; }
.xpa-nets .hd { font-size: 20px; color: #94a3b8; line-height: 1.2; padding-bottom: 6px; align-self: end; }
.xpa-nets .cl { border-top: 1px solid rgba(255,255,255,0.08); padding: 12px 0; align-self: stretch; display: flex; align-items: center; }
.xpa-name { font-size: 22px; font-weight: 600; line-height: 1.25; color: #fff; }
.xpa-bars { display: flex; flex-direction: column; gap: 5px; width: 100%; }
.xpa-bar { display: grid; grid-template-columns: 1fr 64px; gap: 8px; align-items: center; }
.xpa-bar .tr { height: 19px; background: rgba(148,163,184,0.15); border-radius: 4px; overflow: hidden; }
.xpa-bar .tr div { height: 100%; border-radius: 4px; }
.xpa-bar .pc { font-size: 20px; text-align: right; font-variant-numeric: tabular-nums; color: #e2e8f0; }
.xpa-verdict { font-size: 23px; font-weight: 700; white-space: nowrap; }
.xpa-acc { display: flex; flex-direction: column; }
.xpa-acc .v { font-family: Outfit, sans-serif; font-size: 46px; font-weight: 800; line-height: 1.05; font-variant-numeric: tabular-nums; }
.xpa-acc .u { font-size: 20px; color: #94a3b8; font-variant-numeric: tabular-nums; white-space: nowrap; }
.xpa-note { font-size: 20px; color: #94a3b8; line-height: 1.35; margin-top: 10px; }
.xpa-true { font-size: 22px; margin-top: 8px; }
`));
}

const NETS = [
  { key: "plain", name: "no augmentation" },
  { key: "legal", name: "rotation, mirror, shift, ramp, noise" },
  { key: "zoom", name: "zoom only" },
  { key: "invert", name: "contrast inversion only" },
];
const NEUTRAL = { rot: 0, zoom: 1, ramp: 0, noise: 0, flip: false, inv: false };
const PRESETS = [
  { label: "rotate 45°", set: { rot: 45 } },
  { label: "zoom × 1.4", set: { zoom: 1.4 } },
  { label: "ramp 1", set: { ramp: 1 } },
  { label: "invert", set: { inv: true } },
];
const NP = 16, NN = NP * NP;
const pct = (v, d = 1) => `${fmt(100 * v, d)} %`;
const argmax = (p) => (p[0] >= p[1] && p[0] >= p[2] ? 0 : p[1] >= p[2] ? 1 : 2);
const pf = (v, d, lo, hi) => { const x = parseFloat(v); return Number.isFinite(x) ? clamp(x, lo, hi) : d; };
const yes = (v) => v === "1" || v === "true" || v === "yes";
// The state on the grid of the controls; the key names one state of the cache.
const norm = (S) => ({ rot: Math.round(S.rot) % 360, zoom: Math.round(100 * S.zoom) / 100, ramp: Math.round(100 * S.ramp) / 100,
  noise: Math.round(100 * S.noise) / 100, flip: !!S.flip, inv: !!S.inv });
const keyOf = (S) => `${S.rot}|${S.zoom}|${S.ramp}|${S.noise}|${S.flip ? 1 : 0}|${S.inv ? 1 : 0}`;
// standardise a patch to mean 0, standard deviation 1 (as restd() in small8.py: population standard deviation + 1e-6)
function restd(z) {
  let s0 = 0, s1 = 0;
  for (let i = 0; i < z.length; i++) { s0 += z[i]; s1 += z[i] * z[i]; }
  const mu = s0 / z.length, sd = Math.sqrt(Math.max(0, s1 / z.length - mu * mu)) + 1e-6;
  for (let i = 0; i < z.length; i++) z[i] = (z[i] - mu) / sd;
  return z;
}

// A fast forward pass of the patch classifier (Encoder + Classifier of small8.py: conv 3x3 1 -> C1, pool, conv C1 -> C2,
// pool, conv C2 -> C3, global average, linear C3 -> 3). Same arithmetic as cnnForward of w8-common.js (zero padding 1,
// ReLU, max pooling 2 x 2), written for speed: every convolution is an im2col step and a small matrix product that computes
// 4 output channels at 4 positions in one pass (16 sums in registers). All buffers are Float64Array (V8 is much slower on
// Float32Array arithmetic) and are allocated once.
//   const run = fastNet(net); run(Z, start, B, P): the patches start .. start + B - 1 of Z (256 values each) -> P[3 b + class]
function fastNet(net) {
  const L = [net.c1, net.c2, net.c3].map((l) => ({ W: Float64Array.from(l.W), b: Float64Array.from(l.b), cout: l.b.length, cin: l.W.length / l.b.length / 9 }));
  const C1 = L[0].cout, C2 = L[1].cout, C3 = L[2].cout, fcW = Float64Array.from(net.fc.W), fcb = Float64Array.from(net.fc.b);
  const x0 = new Float64Array(256), col1 = new Float64Array(256 * 9), a1 = new Float64Array(C1 * 256), q1 = new Float64Array(C1 * 64);
  const col2 = new Float64Array(64 * C1 * 9), a2 = new Float64Array(C2 * 64), q2 = new Float64Array(C2 * 16);
  const col3 = new Float64Array(16 * C2 * 9), a3 = new Float64Array(C3 * 16);
  // colT[p * K + k]: the 3 x 3 neighbourhood of position p = y * n + x of all input channels, k = 9 i + 3 (dy + 1) + dx + 1 (as W)
  const im2col = (A, cin, n, colT) => {
    const nn = n * n; let q = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) for (let i = 0; i < cin; i++) {
      const ib = i * nn;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy, okY = yy >= 0 && yy < n, rb = ib + yy * n;
        for (let dx = -1; dx <= 1; dx++) { const xx = x + dx; colT[q++] = okY && xx >= 0 && xx < n ? A[rb + xx] : 0; }
      }
    }
  };
  // out[o * P + p] = relu(b[o] + sum_k W[o * K + k] colT[p * K + k])
  const gemm = (l, colT, P, out) => {
    const W = l.W, b = l.b, K = l.cin * 9, cout = l.cout;
    if (cout % 4 || P % 4) {                                         // general case (not used by the networks of Week 8)
      for (let p = 0; p < P; p++) for (let o = 0; o < cout; o++) { let a = b[o]; for (let k = 0; k < K; k++) a += W[o * K + k] * colT[p * K + k]; out[o * P + p] = a > 0 ? a : 0; }
      return;
    }
    for (let p = 0; p < P; p += 4) {
      const c0 = p * K, c1 = c0 + K, c2 = c1 + K, c3 = c2 + K;
      for (let o = 0; o < cout; o += 4) {
        const w0 = o * K, w1 = w0 + K, w2 = w1 + K, w3 = w2 + K;
        let a00 = b[o], a10 = b[o + 1], a20 = b[o + 2], a30 = b[o + 3];
        let a01 = a00, a11 = a10, a21 = a20, a31 = a30, a02 = a00, a12 = a10, a22 = a20, a32 = a30, a03 = a00, a13 = a10, a23 = a20, a33 = a30;
        for (let k = 0; k < K; k++) {
          const u0 = W[w0 + k], u1 = W[w1 + k], u2 = W[w2 + k], u3 = W[w3 + k];
          let x = colT[c0 + k]; a00 += u0 * x; a10 += u1 * x; a20 += u2 * x; a30 += u3 * x;
          x = colT[c1 + k]; a01 += u0 * x; a11 += u1 * x; a21 += u2 * x; a31 += u3 * x;
          x = colT[c2 + k]; a02 += u0 * x; a12 += u1 * x; a22 += u2 * x; a32 += u3 * x;
          x = colT[c3 + k]; a03 += u0 * x; a13 += u1 * x; a23 += u2 * x; a33 += u3 * x;
        }
        const r0 = o * P + p, r1 = r0 + P, r2 = r1 + P, r3 = r2 + P;
        out[r0] = a00 > 0 ? a00 : 0; out[r0 + 1] = a01 > 0 ? a01 : 0; out[r0 + 2] = a02 > 0 ? a02 : 0; out[r0 + 3] = a03 > 0 ? a03 : 0;
        out[r1] = a10 > 0 ? a10 : 0; out[r1 + 1] = a11 > 0 ? a11 : 0; out[r1 + 2] = a12 > 0 ? a12 : 0; out[r1 + 3] = a13 > 0 ? a13 : 0;
        out[r2] = a20 > 0 ? a20 : 0; out[r2 + 1] = a21 > 0 ? a21 : 0; out[r2 + 2] = a22 > 0 ? a22 : 0; out[r2 + 3] = a23 > 0 ? a23 : 0;
        out[r3] = a30 > 0 ? a30 : 0; out[r3 + 1] = a31 > 0 ? a31 : 0; out[r3 + 2] = a32 > 0 ? a32 : 0; out[r3 + 3] = a33 > 0 ? a33 : 0;
      }
    }
  };
  const pool = (a, c, n, out) => {
    const m = n >> 1;
    for (let ch = 0; ch < c; ch++) for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) {
      const q = ch * n * n + 2 * y * n + 2 * x;
      let v = a[q]; if (a[q + 1] > v) v = a[q + 1]; if (a[q + n] > v) v = a[q + n]; if (a[q + n + 1] > v) v = a[q + n + 1];
      out[ch * m * m + y * m + x] = v;
    }
  };
  return (Z, start, B, P) => {
    for (let bb = 0; bb < B; bb++) {
      const zo = (start + bb) * 256;
      for (let q = 0; q < 256; q++) x0[q] = Z[zo + q];
      im2col(x0, 1, 16, col1); gemm(L[0], col1, 256, a1); pool(a1, C1, 16, q1);
      im2col(q1, C1, 8, col2); gemm(L[1], col2, 64, a2); pool(a2, C2, 8, q2);
      im2col(q2, C2, 4, col3); gemm(L[2], col3, 16, a3);
      let l0 = fcb[0], l1 = fcb[1], l2 = fcb[2];
      for (let c = 0; c < C3; c++) {
        let g = 0; for (let q = 0; q < 16; q++) g += a3[c * 16 + q];
        g /= 16; l0 += fcW[c] * g; l1 += fcW[C3 + c] * g; l2 += fcW[2 * C3 + c] * g;
      }
      const m = Math.max(l0, l1, l2), e0 = Math.exp(l0 - m), e1 = Math.exp(l1 - m), e2 = Math.exp(l2 - m), sum = e0 + e1 + e2;
      P[3 * bb] = e0 / sum; P[3 * bb + 1] = e1 / sum; P[3 * bb + 2] = e2 / sum;
    }
  };
}

register("augment", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadImages(), loadNets(), loadData("small")]).then(([D, N, S]) => {
    w0.remove();
    const BATCH = 20, PB = new Float64Array(3 * BATCH);                  // about 10 ms of work between two checks of the clock
    const nets = NETS.filter((m) => N.cls && N.cls[m.key]).map((m) => ({ ...m, run: fastNet(N.cls[m.key]), acc0: N.cls[m.key].acc }));
    if (!nets.length || !S.posB || !S.yB) { el.append(h("div", { class: "xp-missing" }, "augment: nets.json has no patch classifiers")); return; }
    const im = D.images[1], nB = im.n, xs = smoothed(im), posB = S.posB, yB = S.yB, NB = yB.length;

    // the state
    let st = norm({ rot: pf(api.data.rot, 0, 0, 360), zoom: pf(api.data.zoom, 1, 0.5, 2), ramp: pf(api.data.ramp, 0, 0, 2),
      noise: pf(api.data.noise, 0, 0, 1), flip: yes(api.data.flip), inv: yes(api.data.inv) });
    // default candidate: the film column closest to the middle of the film (zones in nm) and to the middle of the image height
    let sel = 0;
    { const z = im.zones || [0, 0, nB * D.grid_nm, 0], fc = (z[1] + z[2]) / 2 / D.grid_nm, fr = nB / 2; let bd = Infinity;
      for (let k = 0; k < NB; k++) { if (yB[k] !== 1) continue; const d = (posB[2 * k + 1] - fc) ** 2 + 0.3 * (posB[2 * k] - fr) ** 2; if (d < bd) { bd = d; sel = k; } } }
    const k0 = parseInt(api.data.k, 10);
    if (Number.isFinite(k0) && k0 >= 0 && k0 < NB) sel = k0;

    // the changed patch of candidate k: cut (rotation, mirror, zoom), standardise; then ramp, noise, inversion; standardise again
    const noiseBuf = new Array(NB);
    const noiseOf = (k) => {                                          // fixed white noise for each candidate (the seed depends only on k)
      if (!noiseBuf[k]) { const r = rng(7919 + 104729 * k), a = new Float32Array(NN); for (let i = 0; i < NN; i++) a[i] = r.normal(); noiseBuf[k] = a; }
      return noiseBuf[k];
    };
    const patchOf = (k, P) => {
      const z = cutPatch(xs, nB, posB[2 * k], posB[2 * k + 1], P.rot, 0, 0, P.flip, NP, 3 / P.zoom);
      if (!P.ramp && !P.noise && !P.inv) return z;
      if (P.ramp) for (let i = 0; i < NP; i++) for (let j = 0; j < NP; j++) z[i * NP + j] += P.ramp * (2 * j / (NP - 1) - 1);
      if (P.noise) { const e = noiseOf(k); for (let i = 0; i < NN; i++) z[i] += P.noise * e[i]; }
      if (P.inv) for (let i = 0; i < NN; i++) z[i] = -z[i];
      return restd(z);
    };

    // left: image B with the candidates and the window of the patch
    const SZ = 540, cvB = pixCanvas(nB, nB, SZ);
    cvB.draw(im.x, 2.5, "gray");
    const gDots = s("g");
    for (let k = 0; k < NB; k++) gDots.append(s("circle", { cx: posB[2 * k + 1] + 0.5, cy: posB[2 * k] + 0.5, r: 2.6, fill: CLS[yB[k]] ? CLS[yB[k]].color : T.muted, opacity: 0.9 }));
    const win = s("polygon", { fill: "none", stroke: "#fff", "stroke-width": 1.6, "stroke-linejoin": "round" });
    const corner = s("circle", { r: 2.6, fill: "#fff", stroke: "#0b0f19", "stroke-width": 0.8 });
    const ring = s("circle", { r: 7, fill: "none", stroke: T.thread, "stroke-width": 2.6 });
    const svgB = s("svg", { width: SZ, height: SZ, viewBox: `0 0 ${nB} ${nB}` }, gDots, win, ring, corner);
    svgB.addEventListener("click", (e) => {
      const b = svgB.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * nB, y = (e.clientY - b.top) / b.height * nB;
      let best = -1, bd = 15 ** 2;
      for (let k = 0; k < NB; k++) { const d = (posB[2 * k] + 0.5 - y) ** 2 + (posB[2 * k + 1] + 0.5 - x) ** 2; if (d < bd) { bd = d; best = k; } }
      if (best >= 0) { sel = best; drawSel(); }
      setTimeout(() => document.activeElement && document.activeElement.blur && document.activeElement.blur(), 0);
    });

    // middle: the two patches and the controls
    const PZ = 168, cvA = pixCanvas(NP, NP, PZ, true), cvT = pixCanvas(NP, NP, PZ, true);
    const mark = s("svg", { width: PZ, height: PZ }, s("circle", { cx: PZ / NP / 2, cy: PZ / NP / 2, r: 4.5, fill: "#fff", stroke: "#0b0f19", "stroke-width": 1.5 }));
    const trueTxt = h("div", { class: "xpa-true" });

    // right: one row for each network
    const grid = h("div", { class: "xpa-nets" },
      h("div", { class: "hd" }, "network trained on 48 labels with"), h("div", { class: "hd", html: "this patch: probability<br>of each class" }),
      h("div", { class: "hd" }, ""), h("div", { class: "hd", html: `all ${NB} test patches,<br>this change` }));
    const rows = nets.map((m) => {
      const bars = CLS.map((c) => { const fill = h("div", { style: { background: c.color, width: "0%" } }), pc = h("span", { class: "pc" });
        return { fill, pc, el: h("div", { class: "xpa-bar" }, h("div", { class: "tr" }, fill), pc) }; });
      const verdict = h("span", { class: "xpa-verdict" }), v = h("span", { class: "v" }, "…");
      const u = h("span", { class: "u" }, Number.isFinite(m.acc0) ? `unchanged ${pct(m.acc0)}` : "");
      grid.append(h("div", { class: "cl" }, h("span", { class: "xpa-name" }, m.name)), h("div", { class: "cl" }, h("div", { class: "xpa-bars" }, bars.map((b) => b.el))),
        h("div", { class: "cl" }, verdict), h("div", { class: "cl" }, h("div", { class: "xpa-acc" }, v, u)));
      return { m, bars, verdict, v };
    });
    const note = h("div", { class: "xpa-note" });
    // colour of an accuracy: green within 5 % points of the unchanged patches, yellow within 20, red more
    const colorOf = (v, v0) => (!Number.isFinite(v0) ? T.ink : v >= v0 - 0.05 ? T.truth : v >= v0 - 0.2 ? T.warn : T.thread);

    // ----------------------------------------------------------------------------------------- drawing
    const drawSel = () => {
      const py = posB[2 * sel], px = posB[2 * sel + 1], st3 = 3 / st.zoom, a = st.rot * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a), f = st.flip ? -1 : 1;
      const P = (yy, xx) => [px + 0.5 + st3 * (-sa * yy + ca * xx) * f, py + 0.5 + st3 * (ca * yy + sa * xx)];
      const c = NP / 2;
      win.setAttribute("points", [P(-c, -c), P(-c, c), P(c, c), P(c, -c)].map((q) => q.map((v) => v.toFixed(2)).join(",")).join(" "));
      const [mx, my] = P(-c + 0.5, -c + 0.5);
      corner.setAttribute("cx", mx); corner.setAttribute("cy", my);
      ring.setAttribute("cx", px + 0.5); ring.setAttribute("cy", py + 0.5);
      cvA.draw(patchOf(sel, NEUTRAL), 2.5, "gray");
      const z = patchOf(sel, st), yt = yB[sel];
      cvT.draw(z, 2.5, "gray");
      trueTxt.innerHTML = `true class: <b style="color:${CLS[yt].color}">${CLS[yt].label}</b>`;
      for (const r of rows) {
        r.m.run(z, 0, 1, PB);
        const p = [PB[0], PB[1], PB[2]], k = argmax(p), ok = k === yt;
        r.bars.forEach((b, q) => { b.fill.style.width = `${(100 * p[q]).toFixed(1)}%`; b.pc.textContent = `${fmt(100 * p[q], 0)} %`; });
        r.verdict.innerHTML = ok ? `<span style="color:${T.truth}">✓ right</span>` : `<span style="color:${T.thread}">✗ wrong</span>`;
      }
    };

    // ----------------------------------------------------------------------------------------- accuracy on all 580 patches
    // Work queue: the current state first, then (while the slide is on screen) the states of the preset buttons. Slices of
    // about 24 ms, so that the sliders stay responsive. cache: key -> {network key: accuracy}; a finished network is never lost.
    const cache = new Map();
    const missingNet = (key) => { const e = cache.get(key); return nets.find((m) => !e || e[m.key] === undefined); };
    const newJob = (P) => ({ P: { ...P }, key: keyOf(P), Z: null, m: null, i: 0, c: 0 });
    const pickJob = () => {
      if (missingNet(keyOf(st))) return newJob(st);
      if (!api.isActive()) return null;
      for (const pr of [NEUTRAL, ...PRESETS.map((q) => ({ ...NEUTRAL, ...q.set }))]) { const P = norm(pr); if (missingNet(keyOf(P))) return newJob(P); }
      return null;
    };
    let job = null, timer = null, tStart = 0, lastMs = 0;
    const step = () => {
      timer = null;
      const t0 = performance.now();
      while (performance.now() - t0 < 24) {
        const cur = keyOf(st);
        if (!job || (job.key !== cur && missingNet(cur))) job = pickJob();
        if (!job) return;
        if (job.key !== cur && !api.isActive()) { job = null; return; }
        if (!job.Z) { const Z = new Float32Array(NB * NN); for (let k = 0; k < NB; k++) Z.set(patchOf(k, job.P), k * NN); job.Z = Z; continue; }
        if (!job.m) { job.m = missingNet(job.key); job.i = 0; job.c = 0; if (!job.m) { job = null; continue; } }
        const B = Math.min(BATCH, NB - job.i);
        job.m.run(job.Z, job.i, B, PB);
        for (let b = 0; b < B; b++) if (argmax(PB.subarray(3 * b, 3 * b + 3)) === yB[job.i + b]) job.c++;
        job.i += B;
        if (job.i === NB) {
          let e = cache.get(job.key); if (!e) cache.set(job.key, (e = {}));
          e[job.m.key] = job.c / NB; job.m = null;
          if (job.key === cur) showAcc();
        }
      }
      timer = setTimeout(step, 0);
    };
    const pump = () => { if (!timer) timer = setTimeout(step, 0); };
    const showAcc = () => {
      const key = keyOf(st), e = cache.get(key) || {};
      let miss = 0;
      for (const r of rows) {
        const v = e[r.m.key];
        if (v === undefined) { miss++; r.v.textContent = "…"; r.v.style.color = T.muted; }
        else { r.v.textContent = pct(v); r.v.style.color = colorOf(v, r.m.acc0); }
      }
      note.innerHTML = miss ? `Your browser runs the ${nets.length} networks on all ${NB} changed patches …`
        : `Green: as good as on the unchanged patches (within 5 % points). Yellow: within 20 points. Red: the network fails.`;
      if (!miss) {                                                    // for tests: the numbers and the time of the last computation
        if (tStart) { lastMs = performance.now() - tStart; tStart = 0; }
        el.__info = { key, ms: lastMs, acc: { ...e } };
      }
    };
    const update = () => {
      drawSel();
      if (missingNet(keyOf(st))) tStart = performance.now();
      showAcc(); pump();
    };

    // ----------------------------------------------------------------------------------------- controls
    const set = (p) => { st = norm({ ...st, ...p }); update(); };
    const slR = slider({ label: "rotation", min: 0, max: 360, step: 5, value: st.rot, digits: 0, unit: "°", onInput: (v) => set({ rot: v }) });
    const slZ = slider({ label: "zoom", min: 0.5, max: 2, log: true, step: 0.05, value: st.zoom, format: (v) => `× ${fmt(v, 2)}`, onInput: (v) => set({ zoom: v }) });
    const slA = slider({ label: "ramp", min: 0, max: 2, step: 0.1, value: st.ramp, digits: 1, onInput: (v) => set({ ramp: v }) });
    const slN = slider({ label: "noise", min: 0, max: 1, step: 0.05, value: st.noise, digits: 2, onInput: (v) => set({ noise: v }) });
    const tgF = toggle({ label: "mirror", options: [{ value: "no", label: "off" }, { value: "yes", label: "left-right" }], value: st.flip ? "yes" : "no",
      onChange: (v) => set({ flip: v === "yes" }) });
    const tgI = toggle({ label: "contrast", options: [{ value: "no", label: "as recorded" }, { value: "yes", label: "inverted" }], value: st.inv ? "yes" : "no",
      onChange: (v) => set({ inv: v === "yes" }) });
    const setAll = (P) => {
      st = norm(P);
      slR.set(st.rot, false); slZ.set(st.zoom, false); slA.set(st.ramp, false); slN.set(st.noise, false);
      tgF.set(st.flip ? "yes" : "no", false); tgI.set(st.inv ? "yes" : "no", false);
      update();
    };
    const btns = h("div", { class: "xpa-btns" }, PRESETS.map((q) => button(q.label, () => setAll({ ...NEUTRAL, ...q.set }))),
      button("reset", () => setAll(NEUTRAL), "primary"));

    el.append(
      row(
        card(h("div", { class: "xp-imlabel" }, "image B: click a dot. White square: the patch."), h("div", { class: "xpa-img" }, stack(SZ, SZ, cvB, svgB)),
          legend(CLS.map((c) => [c.color, c.short]))),
        card(h("div", { class: "xpa-pp" },
          h("div", {}, h("div", { class: "xp-imlabel" }, "as recorded"), cvA),
          h("div", {}, h("div", { class: "xp-imlabel" }, "after the change"), stack(PZ, PZ, cvT, mark))),
        trueTxt,
        h("div", { class: "xpa-ctl" }, slR, slZ, slA, slN, tgF, tgI, btns)),
        card(grid, note)),
      caption("Rotate: the network without augmentation fails, the network trained with the five allowed changes does not. Zoom: now that network fails. It never saw a zoom."),
      src());
    update();
    api.onShow(pump);
  }).catch((err) => { console.error(err); el.append(h("pre", { class: "xp-missing" }, `augment: ${err.message}`)); });
});
