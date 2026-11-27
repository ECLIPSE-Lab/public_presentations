// 4D-STEM explainers. All data is simulated from one real sample (NiPdPt slab, phase image in data/sample.json).
//   probe   : the aperture sets the probe (size, defocus).
//   scan4d  : one diffraction pattern at every probe position (drag the probe).
//   virtual : choose the detector after the experiment (BF, ABF, ADF as sums over the pattern).
//   com     : the centre of mass of the pattern measures the phase gradient; integrate it (iDPC).
import { register, T, h, s, row, col, card, controls, caption, readout, slider, toggle, button, chart, imageCanvas, rng, fmt, clamp } from "./core.js";
import { loadData } from "./data.js";
import { fft2, makeProbe, transmission, exitWave, diffract, mradPerPixel } from "./sim.js";

// ---------------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------------
const SIM = "simulation";
const GAMMA = 0.25;                                     // display: intensity^0.25 makes weak dark-field signal visible
const DOSES = [
  { value: 0, label: "no noise" }, { value: 1e4, label: "10 000" }, { value: 1e3, label: "1 000" }, { value: 100, label: "100" },
];
// Number with a space as the thousands separator (SI style).
const num = (x, d = 0) => fmt(x, d).replace(/,/g, " ");
const doseText = (d) => (d ? `${d.toLocaleString("en-US").replace(",", " ")} electrons per pattern` : "no noise");

let SAMPLE = null;
// The sample with its transmission function exp(i * phase).
export function sample() {
  if (!SAMPLE) SAMPLE = loadData("sample").then((d) => ({ ...d, obj: transmission(d.phase) }));
  return SAMPLE;
}

const PROBES = new Map();
// Probe of the n = 64 window (0.25 Angstrom pixels), cached per parameter set.
function probe64(d, alpha, defocus) {
  const key = `${alpha}|${defocus}`;
  if (!PROBES.has(key)) {
    if (PROBES.size > 60) PROBES.clear();
    PROBES.set(key, makeProbe({ n: 64, px: d.px, wavelength: d.wavelength, alpha, defocus }));
  }
  return PROBES.get(key);
}

// Values of the array at quantiles qa and qb (for a robust colour range).
function range(a, qa = 0.01, qb = 0.99) {
  const b = Float32Array.from(a).sort();
  return [b[Math.floor(qa * (b.length - 1))], b[Math.ceil(qb * (b.length - 1))]];
}
// Pearson correlation coefficient.
export function corr(a, b) {
  const n = a.length;
  let ma = 0, mb = 0;
  for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
  ma /= n; mb /= n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; sab += x * y; saa += x * x; sbb += y * y; }
  return sab / Math.sqrt(saa * sbb);
}
// Intensity^gamma, scaled to 0..1, for display. q < 1: scale to that quantile and clip (a small bright disk
// then does not make the rest of the pattern dark).
function gammaImage(I, gamma = GAMMA, q = 1) {
  let mx = 0;
  if (q < 1) mx = range(I, 0, q)[1];
  if (!(mx > 0)) for (const v of I) if (v > mx) mx = v;
  const out = new Float32Array(I.length);
  if (mx > 0) for (let i = 0; i < I.length; i++) out[i] = Math.min(1, I[i] / mx) ** gamma;
  return out;
}

// An image canvas with an SVG layer on top (for scale bars, circles and markers).
function view({ n, size, label }) {
  const im = imageCanvas({ n, size, label });
  const wrap = h("div", { style: { position: "relative", width: `${size}px`, height: `${size}px` } });
  const ov = s("svg", { width: size, height: size, viewBox: `0 0 ${size} ${size}`,
    style: "position:absolute;left:0;top:0;pointer-events:none;overflow:visible" });
  im.canvas.replaceWith(wrap);
  wrap.append(im.canvas, ov);
  im.ov = ov; im.wrap = wrap; im.size = size;
  return im;
}
// Text with a dark outline, readable on any image.
const label = (x, y, str, { size = 21, fill = "#fff", anchor = "start", weight = 600 } = {}) =>
  s("text", { x, y, fill, "font-size": size, "font-weight": weight, "text-anchor": anchor,
    style: "paint-order:stroke;stroke:rgba(0,0,0,0.8);stroke-width:4px;font-family:Inter,sans-serif" }, str);
// Scale bar at the bottom left: length L in screen pixels.
function scaleBar(ov, size, L, text) {
  ov.append(
    s("rect", { x: 18, y: size - 26, width: L, height: 8, fill: "#fff", stroke: "rgba(0,0,0,0.7)", "stroke-width": 1 }),
    label(18 + L / 2, size - 36, text, { anchor: "middle" }));
}
const circle = (cx, cy, r, attrs = {}) => s("circle", { cx, cy, r, fill: "none", stroke: T.warn, "stroke-width": 3, ...attrs });

// Horizontal colour bar with labels: stops are CSS colours.
function colourBar(width, stops, left, mid, right) {
  return h("div", { style: { width: `${width}px`, marginTop: "4px" } },
    h("div", { style: { height: "14px", borderRadius: "4px", background: `linear-gradient(90deg, ${stops.join(",")})` } }),
    h("div", { style: { display: "flex", justifyContent: "space-between", fontSize: "18px", color: T.muted } },
      h("span", {}, left), h("span", {}, mid), h("span", {}, right)));
}
const DIV = ["rgb(59,130,246)", "rgb(15,23,42)", "rgb(244,63,94)"];
const GRAY = ["#000", "#fff"];

const note = (el, text) => { const w = h("div", { class: "xp-caption" }, text); el.append(w); return w; };
const fail = (w, name) => (err) => { console.error(err); w.textContent = `${name}: ${err.message}`; };

// ---------------------------------------------------------------------------------------------
// 1. probe
// ---------------------------------------------------------------------------------------------
const PN = 512, PPX = 0.0625;                           // big grid for the probe: 32 Angstrom window, 0.0625 Angstrom pixels

// FWHM of a line profile (outermost half-maximum crossings), in pixels.
export function fwhm(p) {
  let mx = 0;
  for (const v of p) mx = Math.max(mx, v);
  const half = mx / 2, n = p.length;
  let a = 0, b = n - 1;
  while (a < n - 1 && p[a + 1] < half) a++;
  while (b > 0 && p[b - 1] < half) b--;
  const xl = a + (half - p[a]) / (p[a + 1] - p[a]);
  const xr = b - (half - p[b]) / (p[b - 1] - p[b]);
  return { width: xr - xl, xl, xr, max: mx };
}

register("probe", (el, api) => {
  const w0 = note(el, "loading …");
  sample().then((d) => {
    w0.remove();
    const lam = d.wavelength;
    let alpha = +(api.data.alpha || 20), defocus = +(api.data.defocus || 0), W = 10;
    const focused = new Map();
    const intensity = (a, df) => {
      const p = makeProbe({ n: PN, px: PPX, wavelength: lam, alpha: a, defocus: df });
      const I = new Float32Array(PN * PN);
      for (let i = 0; i < I.length; i++) I[i] = p.re[i] ** 2 + p.im[i] ** 2;
      return I;
    };
    const peak0 = (a) => {
      if (!focused.has(a)) { const I = intensity(a, 0); focused.set(a, { I, peak: I[(PN / 2) * PN + PN / 2] }); }
      return focused.get(a);
    };

    // aperture panel: the disk in the detector plane, shaded by the phase that defocus adds
    const AM = 200, AR = 40, AS = 380;                  // grid points, half width (mrad), screen size
    const ap = view({ n: AM, size: AS, label: "<b>aperture</b> = bright disk on the detector" });
    // probe panel
    const PM = 210, PS = 420;
    const pv = view({ n: PM, size: PS, label: "<b>probe</b> intensity in the sample plane" });
    // line profile
    const ch = chart({ width: 600, height: 430, x: { domain: [-5, 5], label: "position x (Å)" },
      y: { domain: [0, 1.05], label: "intensity (focused probe = 1)" } });
    const rW = readout("", "big"), rD = readout(""), rP = readout("");

    const draw = () => {
      // aperture
      const A = new Float32Array(AM * AM), k = 2 * Math.PI / lam;
      for (let y = 0; y < AM; y++) for (let x = 0; x < AM; x++) {
        const tx = ((x + 0.5) / AM * 2 - 1) * AR, ty = ((y + 0.5) / AM * 2 - 1) * AR, th = Math.hypot(tx, ty);
        const edge = clamp((alpha - th) / (2 * AR / AM) + 0.5, 0, 1);
        const chi = k * 0.5 * defocus * (th / 1000) ** 2;
        A[y * AM + x] = edge * (0.35 + 0.65 * (0.5 + 0.5 * Math.cos(chi)));
      }
      ap.draw(A, 0, 1, "gray");
      ap.ov.replaceChildren();
      const sc = AS / (2 * AR);
      ap.ov.append(circle(AS / 2, AS / 2, alpha * sc, { "stroke-dasharray": "8 6", stroke: T.thread }),
        label(AS / 2 + alpha * sc * 0.72 + 6, AS / 2 - alpha * sc * 0.72 - 6, `α = ${fmt(alpha, 0)} mrad`));
      scaleBar(ap.ov, AS, 10 * sc, "10 mrad");

      // probe image, cropped to W Angstrom and resampled (bilinear)
      const I = intensity(alpha, defocus), f = peak0(alpha);
      const img = new Float32Array(PM * PM);
      let mx = 0;
      for (let y = 0; y < PM; y++) for (let x = 0; x < PM; x++) {
        const gx = PN / 2 + ((x + 0.5) / PM - 0.5) * W / PPX, gy = PN / 2 + ((y + 0.5) / PM - 0.5) * W / PPX;
        const x0 = Math.floor(gx), y0 = Math.floor(gy), fx = gx - x0, fy = gy - y0;
        const v = (1 - fx) * (1 - fy) * I[y0 * PN + x0] + fx * (1 - fy) * I[y0 * PN + x0 + 1]
          + (1 - fx) * fy * I[(y0 + 1) * PN + x0] + fx * fy * I[(y0 + 1) * PN + x0 + 1];
        img[y * PM + x] = v; mx = Math.max(mx, v);
      }
      pv.draw(img, 0, mx, "magma");
      pv.ov.replaceChildren();
      const bar = W <= 4 ? 1 : W <= 10 ? 2 : 5;
      scaleBar(pv.ov, PS, bar / W * PS, `${bar} Å`);
      pv.ov.append(label(PS - 14, 30, "brightest = white", { anchor: "end", size: 18, weight: 400 }));

      // line profile through the centre
      const line = (J) => { const out = []; for (let x = 0; x < PN; x++) out.push(J[(PN / 2) * PN + x]); return out; };
      const p = line(I), p0 = line(f.I), xs = (i) => (i - PN / 2) * PPX;
      ch.setDomain([-W / 2, W / 2]);
      ch.clear();
      if (defocus !== 0) ch.line(p0.map((v, i) => [xs(i), v / f.peak]), { stroke: T.truth, dash: "8 6", width: 2.5 });
      ch.line(p.map((v, i) => [xs(i), v / f.peak]), { stroke: T.thread, width: 3.5 });
      const fw = fwhm(p), wA = fw.width * PPX;
      ch.line([[xs(fw.xl), fw.max / 2 / f.peak], [xs(fw.xr), fw.max / 2 / f.peak]], { stroke: T.warn, width: 3, top: true });
      ch.note("probe now", { corner: "tr", fill: T.thread });
      if (defocus !== 0) ch.note("in focus", { corner: "tr", line: 1, fill: T.truth });
      ch.note("FWHM", { corner: "tr", line: defocus !== 0 ? 2 : 1, fill: T.warn });

      const lim = 0.61 * lam / (alpha / 1000);
      rW.set(`probe width (FWHM): <b>${fmt(wA, 2)} Å</b>`);
      rD.set(`diffraction limit 0.61 λ/α = <b>${fmt(lim, 2)} Å</b> <span style="color:${T.muted}">(radius of the first dark ring, in focus)</span>`);
      rP.set(`peak intensity: <b>${fmt(100 * fw.max / f.peak, 0)} %</b> of the focused probe`);
    };

    const slA = slider({ label: "aperture α", min: 5, max: 30, value: alpha, step: 0.5, digits: 1, unit: "mrad", onInput: (v) => { alpha = v; draw(); } });
    const slD = slider({ label: "defocus", min: -300, max: 300, value: defocus, step: 10, digits: 0, unit: "Å", onInput: (v) => { defocus = v; draw(); } });
    const tZ = toggle({ label: "field of view", options: [{ value: 4, label: "4 Å" }, { value: 10, label: "10 Å" }, { value: 30, label: "30 Å" }],
      value: W, onChange: (v) => { W = v; draw(); } });
    const bF = button("focus (defocus 0)", () => slD.set(0));

    el.append(
      controls(slA, slD, bF, tZ),
      row(
        card(ap, caption(`Rings in the disk: the phase that defocus adds.<br>300 kV electrons, λ = ${fmt(lam * 100, 2)} pm. ${SIM}.`)),
        card(pv, caption("Zoom with the field of view.")),
        col(card(ch.el), card(rW, rD, rP))),
      h("div", { class: "xp-readout", style: { textAlign: "center" }, html:
        `A <b>larger aperture</b> gives a <b>smaller probe</b>. <b>Defocus spreads</b> the probe.` }));
    draw();
  }).catch(fail(w0, "probe"));
});

// ---------------------------------------------------------------------------------------------
// 2. scan4d
// ---------------------------------------------------------------------------------------------
// Diffraction pattern (n = 64) with the probe centre on object pixel (px, py); dose 0 = no noise.
function pattern(d, P, px, py, dose, r) {
  const n = 64, w = { re: new Float32Array(n * n), im: new Float32Array(n * n) };
  exitWave(P, d.obj, d.n, Math.round(px) - n / 2, Math.round(py) - n / 2, n, w);
  const I = diffract(w, n);
  if (dose) for (let i = 0; i < I.length; i++) I[i] = r.poisson(dose * I[i]);
  return I;
}

register("scan4d", (el, api) => {
  const w0 = note(el, "loading …");
  sample().then((d) => {
    w0.remove();
    const N = d.n, mpp = mradPerPixel(64, d.px, d.wavelength), r = rng(11);
    let alpha = +(api.data.alpha || 20), defocus = +(api.data.defocus || 0), dose = +(api.data.dose || 0);
    let pos = [70, 64], scanning = false, si = 0, acc = 0;

    const SS = 512, sc = SS / N;
    const sv = view({ n: N, size: SS, label: "<b>sample</b>: phase image (drag the probe)" });
    sv.draw(d.phase, 0, 0.66, "gray");
    sv.wrap.style.cursor = "crosshair"; sv.wrap.style.touchAction = "none";
    const DS = 448;
    const dv = view({ n: 64, size: DS, label: "<b>diffraction pattern</b> at this position" });
    const rPos = readout("");
    rPos.style.width = `${SS}px`; rPos.style.minHeight = "2.8em";      // fixed size: the layout does not jump

    // third panel: coarse 6 x 6 grid of patterns, and the count of numbers
    const G = 6, TS = 64, GAP = 4, GW = G * TS + (G - 1) * GAP;
    const gcv = h("canvas", { width: GW, height: GW, class: "xp-image" });
    gcv.style.width = "360px"; gcv.style.height = "360px";
    const gctx = gcv.getContext("2d");
    const thumbs = [];
    const gpos = (i) => N * (i + 0.5) / G;

    const drawThumbs = () => {
      const P = probe64(d, alpha, defocus), rr = rng(5);
      gctx.fillStyle = "#0b0f19"; gctx.fillRect(0, 0, GW, GW);
      for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++) {
        const v = gammaImage(pattern(d, P, gpos(gx), gpos(gy), dose, rr), GAMMA, 0.99), im = gctx.createImageData(TS, TS);
        for (let i = 0; i < TS * TS; i++) {
          const g = Math.round(255 * v[i]);
          im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = g; im.data[4 * i + 3] = 255;
        }
        thumbs[gy * G + gx] = im;
      }
      drawGrid();
    };
    const drawGrid = () => {
      for (let k = 0; k < G * G; k++) gctx.putImageData(thumbs[k], (k % G) * (TS + GAP), Math.floor(k / G) * (TS + GAP));
      const gx = clamp(Math.floor(pos[0] / N * G), 0, G - 1), gy = clamp(Math.floor(pos[1] / N * G), 0, G - 1);
      gctx.strokeStyle = T.thread; gctx.lineWidth = 4;
      gctx.strokeRect(gx * (TS + GAP) + 2, gy * (TS + GAP) + 2, TS - 4, TS - 4);
    };

    const draw = () => {
      const P = probe64(d, alpha, defocus), I = pattern(d, P, pos[0], pos[1], dose, r);
      dv.draw(gammaImage(I, GAMMA, 0.99), 0, 1, "gray");
      dv.ov.replaceChildren();
      const ps = DS / 64;
      dv.ov.append(circle(DS / 2, DS / 2, alpha / mpp * ps, { stroke: T.warn, "stroke-dasharray": "8 6", opacity: 0.85 }),
        label(DS - 12, 30, "bright-field disk (radius α)", { anchor: "end", size: 19, fill: T.warn }),
        label(DS - 12, DS - 14, `edge: ±${fmt(32 * mpp, 0)} mrad`, { anchor: "end", size: 18, weight: 400 }));
      scaleBar(dv.ov, DS, 10 / mpp * ps, "10 mrad");

      // probe marker on the sample; dots = positions of the 6 x 6 thumbnails
      sv.ov.replaceChildren();
      for (let gy = 0; gy < G; gy++) for (let gx = 0; gx < G; gx++)
        sv.ov.append(s("circle", { cx: gpos(gx) * sc, cy: gpos(gy) * sc, r: 3, fill: T.gauss, opacity: 0.7 }));
      const rA = Math.max(0.61 * d.wavelength / (alpha / 1000), defocus * alpha / 1000) / d.px * sc;
      sv.ov.append(circle(pos[0] * sc, pos[1] * sc, Math.max(8, rA), { stroke: T.thread, "stroke-width": 4 }),
        s("circle", { cx: pos[0] * sc, cy: pos[1] * sc, r: 3, fill: T.thread }));
      scaleBar(sv.ov, SS, 5 / d.px * sc, "5 Å");
      sv.ov.append(label(SS - 12, 30, "vacuum: left · crystal: right", { anchor: "end", size: 18, weight: 400 }));

      // what is under the probe?
      let ph = 0;
      const R = Math.round(2 / d.px);
      for (let y = -R; y <= R; y++) for (let x = -R; x <= R; x++) {
        const X = Math.round(pos[0]) + x, Y = Math.round(pos[1]) + y;
        if (X >= 0 && X < N && Y >= 0 && Y < N) ph = Math.max(ph, d.phase[Y * N + X]);
      }
      let tot = 0;
      for (const v of I) tot += v;
      rPos.set(`probe at (<b>${fmt(pos[0] * d.px, 1)} Å</b>, <b>${fmt(pos[1] * d.px, 1)} Å</b>) · ` +
        (ph > 0.05 ? `<span style="color:${T.truth}">on the crystal</span>` : `<span style="color:${T.gauss}">in vacuum</span>`) +
        (dose ? `<br><b>${tot.toLocaleString("en-US").replace(/,/g, " ")}</b> electrons counted` : ""));
      if (thumbs.length) drawGrid();
    };

    // drag the probe
    const toPos = (e) => {
      const b = sv.canvas.getBoundingClientRect();
      return [clamp((e.clientX - b.left) / b.width * N, 0, N - 1), clamp((e.clientY - b.top) / b.height * N, 0, N - 1)];
    };
    let dragging = false;
    sv.wrap.addEventListener("pointerdown", (e) => {
      dragging = true; stop(); sv.wrap.setPointerCapture(e.pointerId); pos = toPos(e); draw();
    });
    sv.wrap.addEventListener("pointermove", (e) => { if (dragging) { pos = toPos(e); draw(); } });
    const up = () => { dragging = false; };
    sv.wrap.addEventListener("pointerup", up);
    sv.wrap.addEventListener("pointercancel", up);

    // raster scan: 32 x 32 positions, 4 pixels (1 Angstrom) apart
    const NS = 32, STEP = N / NS;
    const bScan = button("▶ scan", () => { scanning ? stop() : start(); }, "primary");
    const start = () => { scanning = true; bScan.innerHTML = "❚❚ stop"; };
    function stop() { scanning = false; bScan.innerHTML = "▶ scan"; }
    api.animate((dt) => {
      if (!scanning) return;
      acc += dt;
      if (acc < 1 / 40) return;
      acc = 0;
      si = (si + 1) % (NS * NS);
      pos = [(si % NS + 0.5) * STEP, (Math.floor(si / NS) + 0.5) * STEP];
      draw();
    });

    const slA = slider({ label: "aperture α", min: 2, max: 25, value: alpha, step: 0.5, digits: 1, unit: "mrad",
      onInput: (v) => { alpha = v; draw(); drawThumbs(); } });
    const slD = slider({ label: "defocus", min: 0, max: 300, value: defocus, step: 10, digits: 0, unit: "Å",
      onInput: (v) => { defocus = v; draw(); drawThumbs(); } });
    const tN = toggle({ label: "electrons per pattern", options: DOSES, value: dose, onChange: (v) => { dose = v; draw(); drawThumbs(); } });

    const big = (x) => x.toLocaleString("en-US").replace(/,/g, " ");
    const count = h("div", { style: { fontSize: "21px", lineHeight: "1.5", width: "360px" }, html:
      `A scan of <b>${NS} × ${NS}</b> positions with <b>64 × 64</b> detector pixels:<br>` +
      `${NS}·${NS}·64·64 = <b style="color:${T.warn}">${big(NS * NS * 64 * 64)}</b> numbers.<br>` +
      `<span style="color:${T.muted}">2 scan coordinates + 2 detector coordinates = </span><b>4D</b>.` });

    el.append(
      controls(slA, slD, tN, bScan),
      row(
        card(sv, rPos),
        card(dv, h("div", { class: "xp-caption", style: { maxWidth: `${DS}px` }, html:
          `Display: intensity<sup>1/4</sup>, so that weak signal is visible. ${SIM}.` })),
        card(h("div", { class: "xp-imlabel", html: "<b>6 × 6</b> of the patterns (blue dots)" }), gcv, count)));
    draw();
    setTimeout(drawThumbs, 0);
  }).catch(fail(w0, "scan4d"));
});

// ---------------------------------------------------------------------------------------------
// The shared 4D data set of "virtual" and "com": alpha 20 mrad, in focus, 48 x 48 positions, step 2 px (0.5 A).
// ---------------------------------------------------------------------------------------------
export const DSET = { alpha: 20, defocus: 0, n: 64, nx: 48, ny: 48, step: 2, x0: 16, y0: 16 };
let DATA = null;
const progress = new Set();

// Pixel classes by squared radius r^2 = dx^2 + dy^2 (dx, dy from the centre): a ring detector is a sum of classes.
function radialClasses(n) {
  const c = n / 2, r2 = new Int32Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) r2[y * n + x] = (x - c) ** 2 + (y - c) ** 2;
  const vals = [...new Set(r2)].sort((a, b) => a - b), idx = new Map(vals.map((v, i) => [v, i]));
  return { cls: Int32Array.from(r2, (v) => idx.get(v)), r: Float32Array.from(vals, Math.sqrt) };
}

// Sum the patterns into ring classes, and compute the centre of mass (in pixels from the centre).
// dose = 0: noise-free intensities. dose > 0: Poisson counts with mean dose * intensity (fixed seed).
export function reduce(D, dose) {
  const { data, n, nx, ny, cls, nC } = D, n2 = n * n, P = nx * ny, c = n / 2;
  const bins = new Float32Array(P * nC), cx = new Float32Array(P), cy = new Float32Array(P), tot = new Float32Array(P);
  const r = rng(7919 + dose);
  for (let p = 0; p < P; p++) {
    let sx = 0, sy = 0, st = 0;
    const o = p * n2, ob = p * nC;
    for (let i = 0; i < n2; i++) {
      const v = dose ? r.poisson(dose * data[o + i]) : data[o + i];
      if (!v) continue;
      bins[ob + cls[i]] += v;
      sx += v * ((i % n) - c); sy += v * (Math.floor(i / n) - c); st += v;
    }
    cx[p] = st ? sx / st : 0; cy[p] = st ? sy / st : 0; tot[p] = st;
  }
  return { bins, cx, cy, tot, dose };
}

// Compute the data set in small pieces, so that the page stays responsive. onProgress(fraction).
export function dataset(onProgress) {
  if (onProgress) progress.add(onProgress);
  if (DATA) return DATA;
  DATA = sample().then((d) => new Promise((resolve) => {
    const { n, nx, ny, step, x0, y0 } = DSET, n2 = n * n;
    const P = probe64(d, DSET.alpha, DSET.defocus);
    const data = new Float32Array(nx * ny * n2), w = { re: new Float32Array(n2), im: new Float32Array(n2) };
    let iy = 0;
    const chunk = () => {
      for (let k = 0; k < 4 && iy < ny; k++, iy++) for (let ix = 0; ix < nx; ix++) {
        exitWave(P, d.obj, d.n, x0 + ix * step - n / 2, y0 + iy * step - n / 2, n, w);
        diffract(w, n, data.subarray((iy * nx + ix) * n2, (iy * nx + ix + 1) * n2));
      }
      for (const f of progress) f(iy / ny);
      if (iy < ny) { setTimeout(chunk, 0); return; }
      const { cls, r } = radialClasses(n);
      const D = { d, probe: P, data, n, nx, ny, step, x0, y0, cls, rC: r, nC: r.length, mpp: mradPerPixel(n, d.px, d.wavelength) };
      // mean pattern
      D.mean = new Float32Array(n2);
      for (let p = 0; p < nx * ny; p++) for (let i = 0; i < n2; i++) D.mean[i] += data[p * n2 + i] / (nx * ny);
      // true phase at the scan positions, and the phase blurred by the probe intensity |P|^2
      D.phase = new Float32Array(nx * ny); D.blur = new Float32Array(nx * ny);
      const pI = Float32Array.from(P.re, (v, i) => v * v + P.im[i] * P.im[i]);
      for (let jy = 0; jy < ny; jy++) for (let jx = 0; jx < nx; jx++) {
        const X = x0 + jx * step, Y = y0 + jy * step;
        D.phase[jy * nx + jx] = d.phase[Y * d.n + X];
        let b = 0;
        for (let v = 0; v < n; v++) {
          const oy = Y - n / 2 + v;
          if (oy < 0 || oy >= d.n) continue;
          for (let u = 0; u < n; u++) {
            const ox = X - n / 2 + u;
            if (ox >= 0 && ox < d.n) b += pI[v * n + u] * d.phase[oy * d.n + ox];
          }
        }
        D.blur[jy * nx + jx] = b;
      }
      D.clean = reduce(D, 0);
      resolve(D);
    };
    setTimeout(chunk, 0);
  }));
  return DATA;
}

const REDUCED = new Map();
// Ring classes and centre of mass for one dose (cached).
export function reduced(D, dose) {
  if (!dose) return D.clean;
  if (!REDUCED.has(dose)) REDUCED.set(dose, reduce(D, dose));
  return REDUCED.get(dose);
}

// Virtual detector image: sum of the ring classes with inner <= r (mrad) < outer.
export function virtualImage(D, R, inner, outer) {
  const P = D.nx * D.ny, use = [];
  for (let k = 0; k < D.nC; k++) { const m = D.rC[k] * D.mpp; if (m >= inner && m < outer) use.push(k); }
  const img = new Float32Array(P);
  for (let p = 0; p < P; p++) { let v = 0; for (const k of use) v += R.bins[p * D.nC + k]; img[p] = v; }
  return img;
}

// Loading note with a progress figure, shared by "virtual" and "com".
function computing(el) {
  const w = note(el, "computing the 4D data set (simulation) …");
  dataset((f) => { w.textContent = `computing the 4D data set (simulation) … ${fmt(100 * f, 0)} %`; });
  return w;
}
// Pick the dose and show a "computing" note while the noise is drawn.
function doseToggle(onReady, value = 0) {
  const busy = h("span", { style: { color: T.warn, fontSize: "20px", marginLeft: "14px" } });
  const t = toggle({ label: "electrons per pattern", options: DOSES, value, onChange: (v) => {
    busy.textContent = v && !REDUCED.has(v) ? "drawing the noise …" : "";
    setTimeout(() => { onReady(v); busy.textContent = ""; }, 30);
  } });
  return h("span", { style: { display: "inline-flex", alignItems: "center" } }, t, busy);
}

// ---------------------------------------------------------------------------------------------
// 3. virtual
// ---------------------------------------------------------------------------------------------
const PRESETS = [
  { name: "bright field (BF)", inner: 0, outer: 20 },
  { name: "annular bright field (ABF)", inner: 10, outer: 20 },
  { name: "annular dark field (ADF)", inner: 22, outer: 39 },
];

register("virtual", (el, api) => {
  const w0 = computing(el);
  dataset().then((D) => {
    w0.remove();
    const { nx, step, d } = D, fov = nx * step * d.px;
    const p0 = PRESETS[+(api.data.preset || 2)];
    let inner = p0.inner, outer = p0.outer, dose = +(api.data.dose || 0);
    const S = 400, MS = 400;
    const mv = view({ n: D.n, size: MS, label: "<b>mean diffraction pattern</b> + detector" });
    mv.draw(gammaImage(D.mean), 0, 1, "gray");
    const vv = view({ n: nx, size: S, label: "<b>virtual image</b>: sum inside the ring" });
    const tv = view({ n: nx * step, size: S, label: "<b>true phase</b> of the same region" });
    const crop = new Float32Array((nx * step) ** 2);
    for (let y = 0; y < nx * step; y++) for (let x = 0; x < nx * step; x++)
      crop[y * nx * step + x] = d.phase[(D.y0 + y) * d.n + D.x0 + x];
    tv.draw(crop, 0, 0.66, "gray");
    scaleBar(tv.ov, S, 5 / fov * S, "5 Å");
    const rF = readout(""), rE = readout("");
    rF.style.maxWidth = rE.style.maxWidth = `${S}px`;

    const draw = () => {
      const R = reduced(D, dose), img = virtualImage(D, R, inner, outer), [lo, hi] = range(img, 0.005, 0.995);
      vv.draw(img, lo, hi, "gray");
      vv.ov.replaceChildren();
      scaleBar(vv.ov, S, 5 / fov * S, "5 Å");
      vv.ov.append(label(S - 12, 30, `${fmt(inner, 0)}–${fmt(outer, 0)} mrad`, { anchor: "end", fill: T.thread }));
      // ring on the mean pattern
      const k = MS / D.n / D.mpp, c = MS / 2, ri = inner * k, ro = outer * k;
      const ring = `M${c - ro},${c} a${ro},${ro} 0 1,0 ${2 * ro},0 a${ro},${ro} 0 1,0 ${-2 * ro},0 Z` +
        (ri > 0 ? ` M${c - ri},${c} a${ri},${ri} 0 1,0 ${2 * ri},0 a${ri},${ri} 0 1,0 ${-2 * ri},0 Z` : "");
      mv.ov.replaceChildren(
        s("path", { d: ring, fill: T.thread, "fill-opacity": 0.3, "fill-rule": "evenodd", stroke: T.thread, "stroke-width": 3 }),
        circle(c, c, DSET.alpha * k, { stroke: T.warn, "stroke-dasharray": "6 6", "stroke-width": 2 }),
        label(MS - 12, MS - 14, "dashed: α = 20 mrad", { anchor: "end", size: 18, fill: T.warn }));
      scaleBar(mv.ov, MS, 10 * k, "10 mrad");
      // electron fraction (noise-free) and counted electrons
      const P = nx * D.ny, clean = virtualImage(D, D.clean, inner, outer);
      let f = 0;
      for (const v of clean) f += v / P;
      rF.set(`this detector gets <b style="color:${T.thread}">${fmt(100 * f, f < 0.1 ? 1 : 0)} %</b> of all electrons`);
      rE.set(dose ? `with ${doseText(dose)}: about <b>${num(f * dose, f * dose < 10 ? 1 : 0)}</b> electrons per pixel of the image`
        : `<span style="color:${T.muted}">Choose a dose to see the noise.</span>`);
    };

    const slI = slider({ label: "inner angle", min: 0, max: 38, value: inner, step: 1, digits: 0, unit: "mrad",
      onInput: (v) => { inner = v; if (outer <= inner) slO.set(inner + 1, false), outer = inner + 1; draw(); } });
    const slO = slider({ label: "outer angle", min: 1, max: 39, value: outer, step: 1, digits: 0, unit: "mrad",
      onInput: (v) => { outer = v; if (inner >= outer) slI.set(outer - 1, false), inner = outer - 1; draw(); } });
    const pre = PRESETS.map((p) => button(`${p.name}<br><span style="font-size:17px;color:${T.muted}">${p.inner}–${p.outer} mrad</span>`, () => {
      inner = p.inner; outer = p.outer; slI.set(inner, false); slO.set(outer, false); draw();
    }));
    const tD = doseToggle((v) => { dose = v; draw(); }, dose);

    el.append(
      controls(slI, slO, tD),
      controls(...pre),
      row(
        card(mv, caption(`Display: intensity<sup>1/4</sup>. ${SIM}.`)),
        card(vv, rF, rE),
        card(tv, caption(`${nx} × ${nx} scan positions, 0.5 Å apart. ${SIM}.`))),
      h("div", { class: "xp-readout", style: { textAlign: "center" }, html:
        "Every classic STEM detector is a <b>sum over a part of the pattern</b>. With 4D-STEM you choose it <b>after</b> the experiment." }));
    draw();
  }).catch(fail(w0, "virtual"));
});

// ---------------------------------------------------------------------------------------------
// 4. com
// ---------------------------------------------------------------------------------------------
// 2D discrete Fourier transform of a complex m x m image (any m), in place. Forward: exp(-2 pi i k x / m).
function dft2(re, im, m, inverse = false) {
  const cs = new Float64Array(m * m), sn = new Float64Array(m * m), sg = inverse ? 1 : -1;
  for (let a = 0; a < m; a++) for (let b = 0; b < m; b++) { const t = 2 * Math.PI * ((a * b) % m) / m; cs[a * m + b] = Math.cos(t); sn[a * m + b] = sg * Math.sin(t); }
  const tr = new Float64Array(m), ti = new Float64Array(m);
  const pass = (get, set) => {
    for (let l = 0; l < m; l++) {
      for (let k = 0; k < m; k++) {
        let sr = 0, si = 0;
        for (let j = 0; j < m; j++) {
          const [a, b] = get(l, j), c = cs[k * m + j], s_ = sn[k * m + j];
          sr += a * c - b * s_; si += a * s_ + b * c;
        }
        tr[k] = sr; ti[k] = si;
      }
      for (let k = 0; k < m; k++) set(l, k, tr[k], ti[k]);
    }
  };
  pass((y, x) => [re[y * m + x], im[y * m + x]], (y, x, a, b) => { re[y * m + x] = a; im[y * m + x] = b; });
  pass((x, y) => [re[y * m + x], im[y * m + x]], (x, y, a, b) => { re[y * m + x] = a; im[y * m + x] = b; });
  if (inverse) for (let i = 0; i < m * m; i++) { re[i] /= m * m; im[i] /= m * m; }
}

// Integrate the gradient (gx, gy) (rad per Angstrom, N x N grid, spacing h Angstrom) in Fourier space.
// The image is mirrored to 2N x 2N first, so that it is periodic and has no edge artefacts.
export function integrate(gx, gy, N, hA) {
  const M = 2 * N, ax = new Float64Array(M * M), ay = new Float64Array(M * M), bx = new Float64Array(M * M), by = new Float64Array(M * M);
  for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
    const xm = x < N ? x : M - 1 - x, ym = y < N ? y : M - 1 - y, sx = x < N ? 1 : -1, sy = y < N ? 1 : -1;
    ax[y * M + x] = sx * gx[ym * N + xm]; ay[y * M + x] = sy * gy[ym * N + xm];
  }
  dft2(ax, bx, M); dft2(ay, by, M);
  // phi_hat = (qx Gx + qy Gy) / (2 pi i |q|^2)
  const re = new Float64Array(M * M), im = new Float64Array(M * M);
  for (let y = 0; y < M; y++) for (let x = 0; x < M; x++) {
    const qx = (x < M / 2 ? x : x - M) / (M * hA), qy = (y < M / 2 ? y : y - M) / (M * hA), q2 = qx * qx + qy * qy, i = y * M + x;
    if (q2 === 0) continue;
    const a = qx * ax[i] + qy * ay[i], b = qx * bx[i] + qy * by[i], f = 1 / (2 * Math.PI * q2);
    re[i] = b * f; im[i] = -a * f;                       // (a + i b) / i = b - i a
  }
  dft2(re, im, M, true);
  const out = new Float32Array(N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) out[y * N + x] = re[y * M + x];
  return out;
}

const COMS = new Map();
// Centre of mass in mrad, phase gradient, integrated phase and the correlations, for one dose (cached).
export function comResult(D, dose) {
  if (COMS.has(dose)) return COMS.get(dose);
  const R = reduced(D, dose), P = D.nx * D.ny, n = D.n, px = D.d.px, lam = D.d.wavelength;
  const mx = new Float32Array(P), my = new Float32Array(P), gx = new Float32Array(P), gy = new Float32Array(P);
  for (let p = 0; p < P; p++) {
    mx[p] = R.cx[p] * D.mpp; my[p] = R.cy[p] * D.mpp;
    // centre of mass k = pixels / (n px); phase gradient = 2 pi k
    gx[p] = 2 * Math.PI * R.cx[p] / (n * px); gy[p] = 2 * Math.PI * R.cy[p] / (n * px);
  }
  const phi = integrate(gx, gy, D.nx, D.step * px);
  const res = { mx, my, phi, rTrue: corr(phi, D.phase), rBlur: corr(phi, D.blur), lam };
  COMS.set(dose, res);
  return res;
}

register("com", (el, api) => {
  const w0 = computing(el);
  dataset().then((D) => {
    w0.remove();
    const { nx, step, d } = D, fov = nx * step * d.px, S = 280;
    let dose = +(api.data.dose || 0), sharp = true, cur = [30, 22];
    const vx = view({ n: nx, size: S, label: "<b>shift in x</b> (mrad)" });
    const vy = view({ n: nx, size: S, label: "<b>shift in y</b> (mrad)" });
    const vi = view({ n: nx, size: S, label: "<b>integrated</b> (iDPC, rad)" });
    const vt = view({ n: nx * step, size: S, label: "<b>true phase</b> (rad)" });
    const vp = view({ n: D.n, size: S, label: "<b>pattern</b> at the yellow box" });
    const cbX = h("div"), cbY = h("div"), cbI = h("div"), cbT = h("div");
    const rC = readout("", "big"), rC2 = readout("");
    const crop = (blur) => {
      if (blur) return D.blur;
      const m = nx * step, c = new Float32Array(m * m);
      for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) c[y * m + x] = d.phase[(D.y0 + y) * d.n + D.x0 + x];
      return c;
    };
    const vtBlur = view({ n: nx, size: S, label: "<b>true phase</b> blurred by the probe (rad)" });
    const tBox = h("div", {}, vt);

    const marks = () => {
      for (const v of [vx, vy, vi]) {
        v.ov.replaceChildren();
        const k = S / nx;
        v.ov.append(s("rect", { x: cur[0] * k - 6, y: cur[1] * k - 6, width: k + 12, height: k + 12, fill: "none", stroke: T.warn, "stroke-width": 3 }));
      }
      scaleBar(vi.ov, S, 5 / fov * S, "5 Å");
      // pattern with its centre of mass (arrow x 10)
      const p = cur[1] * nx + cur[0], n = D.n, ps = S / n, C = comResult(D, dose);
      vp.draw(gammaImage(D.data.subarray(p * n * n, (p + 1) * n * n)), 0, 1, "gray");
      const ex = S / 2 + 10 * C.mx[p] / D.mpp * ps, ey = S / 2 + 10 * C.my[p] / D.mpp * ps;
      vp.ov.replaceChildren(
        circle(S / 2, S / 2, DSET.alpha / D.mpp * ps, { stroke: T.warn, "stroke-dasharray": "6 6", "stroke-width": 2 }),
        s("line", { x1: S / 2, y1: S / 2, x2: ex, y2: ey, stroke: T.thread, "stroke-width": 4, "stroke-linecap": "round" }),
        s("circle", { cx: ex, cy: ey, r: 6, fill: T.thread }),
        s("circle", { cx: S / 2, cy: S / 2, r: 3, fill: "#fff" }),
        label(10, S - 12, `shift ${fmt(Math.hypot(C.mx[p], C.my[p]), 2)} mrad (arrow × 10)`, { size: 17, fill: T.thread }));
    };

    const draw = () => {
      const C = comResult(D, dose);
      const m = Math.max(Math.abs(range(C.mx)[0]), Math.abs(range(C.mx)[1]), Math.abs(range(C.my)[0]), Math.abs(range(C.my)[1]));
      vx.draw(C.mx, -m, m, "div"); vy.draw(C.my, -m, m, "div");
      cbX.replaceChildren(colourBar(S, DIV, `−${fmt(m, 1)}`, "0", `+${fmt(m, 1)} mrad`));
      cbY.replaceChildren(colourBar(S, DIV, `−${fmt(m, 1)}`, "0", `+${fmt(m, 1)} mrad`));
      const [lo, hi] = range(C.phi);
      vi.draw(C.phi, lo, hi, "gray");
      cbI.replaceChildren(colourBar(S, GRAY, `${fmt(lo, 2)}`, "", `${fmt(hi, 2)} rad`));
      if (sharp) { vt.draw(crop(false), 0, 0.66, "gray"); tBox.replaceChildren(vt); cbT.replaceChildren(colourBar(S, GRAY, "0", "", "0.66 rad")); }
      else {
        const [a, b] = range(D.blur, 0, 1);
        vtBlur.draw(D.blur, a, b, "gray"); tBox.replaceChildren(vtBlur);
        cbT.replaceChildren(colourBar(S, GRAY, fmt(a, 2), "", `${fmt(b, 2)} rad`));
      }
      vt.ov.replaceChildren(); scaleBar(vt.ov, S, 5 / fov * S, "5 Å");
      vtBlur.ov.replaceChildren(); scaleBar(vtBlur.ov, S, 5 / fov * S, "5 Å");
      rC.set(`iDPC vs true phase: correlation <b style="color:${T.truth}">${fmt(C.rTrue, 2)}</b>`);
      rC2.set(`iDPC vs phase blurred by the probe intensity: correlation <b style="color:${T.truth}">${fmt(C.rBlur, 3)}</b> · ${doseText(dose)}`);
      marks();
    };

    // hover a scan image: show the pattern at that position
    for (const v of [vx, vy, vi]) {
      v.wrap.style.cursor = "crosshair";
      v.wrap.addEventListener("pointermove", (e) => {
        const b = v.canvas.getBoundingClientRect();
        const ix = clamp(Math.floor((e.clientX - b.left) / b.width * nx), 0, nx - 1), iy = clamp(Math.floor((e.clientY - b.top) / b.height * nx), 0, nx - 1);
        if (ix !== cur[0] || iy !== cur[1]) { cur = [ix, iy]; marks(); }
      });
    }
    const tD = doseToggle((v) => { dose = v; draw(); }, dose);
    const tS = toggle({ label: "true phase", options: [{ value: true, label: "sharp" }, { value: false, label: "blurred by the probe" }],
      value: true, onChange: (v) => { sharp = v; draw(); } });

    el.append(
      controls(tD, tS),
      row(
        card(vx, cbX), card(vy, cbY), card(vi, cbI), card(tBox, cbT),
        card(vp, h("div", { class: "xp-caption", style: { maxWidth: `${S}px` } },
          "Pattern without noise. Arrow: the measured shift × 10. Hover the left images."))),
      row(card(rC, rC2, caption(`Centre of mass of each pattern → phase gradient → integrate (Fourier space). ${nx} × ${nx} positions, 0.5 Å apart, α = 20 mrad. ${SIM}.`))),
      h("div", { class: "xp-readout", style: { textAlign: "center" }, html:
        "The phase gradient of the sample <b>deflects the beam</b>. The shift is a <b>direct, linear</b> measurement of the phase gradient." }));
    draw();
  }).catch(fail(w0, "com"));
});
