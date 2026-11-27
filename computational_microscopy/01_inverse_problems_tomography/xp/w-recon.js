// Reconstruction group: one slice of a real NiPdPt nanoparticle (Moniri, Yang et al. 2023), 44 measured tilts.
//   project     : the object, the ray direction, one projection profile, the sinogram that fills row by row
//   backproject : smear the projections back, one at a time (plain or filtered)
//   sampling    : tilt range and number of tilts; FBP and its Fourier transform (the missing wedge)
//   iterate     : SIRT, live; step size, positivity, residual sinogram, misfit and correlation
//   prior       : noisy data at a chosen dose; FBP against SIRT with positivity and total variation
import { register, T, fmt, rng, h, s, row, col, card, controls, readout, slider, toggle, button, legend, chart, imageCanvas } from "./core.js";
import { SRC, DEG, loadTomo, project, backproject, fbp, corr, sirt, pick, logSpectrum, maxOf, minOf } from "./tomo.js";

if (!document.getElementById("xp-recon-style")) {
  document.head.append(h("style", { id: "xp-recon-style" }, `
.xp-src { font-size: 17px; color: #64748b; margin-top: 6px; }
.xp-side { display: flex; flex-direction: column; gap: 14px; }
.xp-side .xp-readout { margin-top: 0; line-height: 1.45; }
.xp-tbl { border-collapse: collapse; font-size: 20px; width: 100%; }
.xp-tbl th { color: #94a3b8; font-weight: 500; text-align: left; padding: 3px 8px; border-bottom: 1px solid rgba(255,255,255,0.12); }
.xp-tbl td { padding: 3px 8px; font-variant-numeric: tabular-nums; }
.xp-tbl tr.last td { color: #fff; font-weight: 700; }
`));
}

const src = () => h("div", { class: "xp-src", html: SRC });
const waiting = (el) => { const w = h("div", { class: "xp-caption" }, "loading data …"); el.append(w); return w; };
const PXNM = 10 / 0.347;                     // pixels per nm
const cls = (r) => (r > 0.85 ? "good" : r > 0.6 ? "warn" : "bad");
const cc = (r) => `<span class="${cls(r)}">${fmt(r, 2)}</span>`;

// An image with an SVG overlay in image coordinates (one unit = one pixel), and a 1 nm scale bar.
function view({ n, ny, size, height, label, bar = true }) {
  const box = imageCanvas({ n, ny, size, height, label }), cv = box.canvas, H = ny || n;
  const wrap = h("div", { style: { position: "relative", width: `${size}px`, height: cv.style.height } });
  cv.replaceWith(wrap); wrap.append(cv);
  const svg = s("svg", { viewBox: `0 0 ${n} ${H}`, preserveAspectRatio: "none",
    style: "position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none;overflow:hidden" });
  wrap.append(svg);
  box.over = s("g");
  svg.append(box.over);
  if (bar) {
    const u = n / size, x0 = 0.06 * n, y0 = 0.93 * H;
    svg.append(s("line", { x1: x0, x2: x0 + PXNM, y1: y0, y2: y0, stroke: "#fff", "stroke-width": 5 * u }),
      s("text", { x: x0 + PXNM / 2, y: y0 - 8 * u, fill: "#fff", "font-size": 20 * u, "text-anchor": "middle",
        style: "paint-order:stroke;stroke:rgba(11,15,25,0.8);stroke-width:" + 4 * u }, "1 nm"));
  }
  return box;
}
const draw01 = (v, a, lo = 0) => v.draw(a, lo, Math.max(1e-9, maxOf(a)), "gray");

// Sinogram view: K rows (tilts, top = most negative) by n detector pixels.
function sinoView(n, K, size, height, label) { return view({ n, ny: K, size, height, label, bar: false }); }
function rowMarks(v, n, used, cur) {
  v.over.replaceChildren();
  used.forEach((u, k) => { if (!u) v.over.append(s("rect", { x: 0, y: k, width: n, height: 1, fill: "#0b0f19", opacity: 0.72 })); });
  if (cur >= 0) v.over.append(s("rect", { x: 0.5, y: cur + 0.05, width: n - 1, height: 0.9, fill: "none", stroke: T.thread,
    "stroke-width": 3, "vector-effect": "non-scaling-stroke" }));
}

// ---------------------------------------------------------------------------------------------
// project
// ---------------------------------------------------------------------------------------------
register("project", (el, api) => {
  const w0 = waiting(el);
  loadTomo().then((d) => {
    w0.remove();
    const { n, K, theta, thr, obj, y, sino, fov } = d;
    let source = api.data.source === "measured" ? "measured" : "obj";
    let k = theta.reduce((b, t, i) => (Math.abs(t) < Math.abs(theta[b]) ? i : b), 0), sweep = -1, acc = 0;
    const filled = new Uint8Array(K);
    const ov = view({ n, size: 540, label: "one slice of the particle (object with known answer)" });
    const sv = sinoView(n, K, 1060, 250, "sinogram: one row per tilt (top −56°, bottom +63°), detector position across");
    const pc = chart({ width: 1100, height: 280, x: { domain: [-fov / 2, fov / 2], label: "detector position (nm)" },
      y: { domain: [0, 1], label: "sum along the ray" }, margin: { t: 14, b: 58, l: 86 } });
    const info = readout("");
    const P = () => (source === "obj" ? y : sino);
    const draw = () => {
      const p = P(), mx = maxOf(p);
      filled[k] = 1;
      // object and rays
      ov.over.replaceChildren();
      const a = thr[k], ca = Math.cos(a), sa = Math.sin(a), c = n / 2 + 0.5, L = 150;
      for (let t = -80; t <= 80; t += 20)
        ov.over.append(s("line", { x1: c + t * ca - L * sa, y1: c - t * sa - L * ca, x2: c + t * ca + L * sa, y2: c - t * sa + L * ca,
          stroke: T.thread, "stroke-width": 2, "vector-effect": "non-scaling-stroke", opacity: 0.75 }));
      const D = 0.46 * n;     // the detector, after the object, at s = +D
      ov.over.append(s("line", { x1: c - 95 * ca + D * sa, y1: c + 95 * sa + D * ca, x2: c + 95 * ca + D * sa, y2: c - 95 * sa + D * ca,
        stroke: T.warn, "stroke-width": 6, "vector-effect": "non-scaling-stroke" }));
      // profile
      pc.setDomain(null, [0, 1.1 * mx]); pc.clear();
      const row_ = Array.from({ length: n }, (_, j) => [(j - n / 2) * d.px / 10, p[k * n + j]]);
      pc.line(row_, { stroke: T.thread, width: 3 });
      pc.note(`projection at ${theta[k] > 0 ? "+" : ""}${fmt(theta[k], 1)}°`, { corner: "tl", fill: T.ink });
      // sinogram rows filled so far
      const img = new Float64Array(K * n);
      for (let q = 0; q < K; q++) if (filled[q]) img.set(p.subarray(q * n, q * n + n), q * n);
      sv.draw(img, 0, mx, "gray");
      rowMarks(sv, n, Array.from(filled, () => 1), k);
      info.set(source === "obj" ? "The computer sums the object along the red rays. The yellow line is the detector."
        : "Measured ADF-STEM signal. It looks like the computed one: the image is a projection.");
    };
    const sk = slider({ label: "tilt", min: 0, max: K - 1, step: 1, value: k, format: (v) => `${fmt(theta[v], 1)}° (${v + 1} of ${K})`,
      onInput: (v) => { k = v; sweep = -1; draw(); } });
    const tg = toggle({ label: "sinogram", options: [{ value: "obj", label: "computed from the object" }, { value: "measured", label: "measured" }],
      value: source, onChange: (v) => { source = v; draw(); } });
    api.animate((dt) => {
      if (sweep < 0) return;
      acc += dt;
      if (acc < 0.11) return;
      acc = 0; k = sweep; sk.set(k, false); draw();
      sweep = sweep + 1 < K ? sweep + 1 : -1;
    });
    el.append(
      controls(sk, button("sweep all tilts", () => { filled.fill(0); sweep = 0; acc = 1; }, "primary"), tg),
      row(card(ov), h("div", { class: "xp-side" }, card(pc.el), card(sv, info))),
      src());
    draw01(ov, obj);
    draw();
  });
});

// ---------------------------------------------------------------------------------------------
// backproject
// ---------------------------------------------------------------------------------------------
register("backproject", (el, api) => {
  const w0 = waiting(el);
  loadTomo().then((d) => {
    w0.remove();
    const { n, K, theta, thr, obj, pub, y, sino } = d;
    const order = Array.from({ length: K }, (_, i) => i).sort((a, b) => Math.abs(theta[a]) - Math.abs(theta[b]));
    let m = +(api.data.k ?? 1), mode = api.data.mode === "filtered" ? "filtered" : "plain", data = api.data.data === "measured" ? "measured" : "obj";
    let play = false, acc = 0;
    const rv = view({ n, size: 540, label: "" });
    const sv = sinoView(n, K, 640, 270, "sinogram: bright rows are in use; red: the newest");
    const ref = view({ n, size: 300, label: "" });
    const out = readout("", "big"), info = readout("");
    const draw = () => {
      const Y = data === "obj" ? y : sino, R = data === "obj" ? obj : pub, idx = order.slice(0, m);
      const sub = pick(Y, thr, idx, n);
      const b = mode === "plain" ? backproject(sub.p, sub.th, n) : fbp(sub.p, sub.th, n);
      if (mode === "plain") b.forEach((v, i) => { b[i] = v / m; });
      rv.draw(b, mode === "plain" ? minOf(b) : 0, maxOf(b), "gray");
      rv.setLabel(`${mode === "plain" ? "plain back-projection" : "filtered back-projection"} of ${m} projection${m > 1 ? "s" : ""}`);
      sv.draw(Y, 0, maxOf(Y), "gray");
      const used = new Uint8Array(K); idx.forEach((i) => { used[i] = 1; });
      rowMarks(sv, n, used, idx[m - 1]);
      draw01(ref, R);
      ref.setLabel(data === "obj" ? "the true object" : "published 3D result (same slice)");
      const r = corr(b, R);
      out.set(`${m} of ${K} tilts, newest ${theta[idx[m - 1]] > 0 ? "+" : ""}${fmt(theta[idx[m - 1]], 1)}°`);
      info.set(`${data === "obj" ? "correlation with the true object" : "correlation with the published result"}: ${cc(r)}<br>` +
        (mode === "plain" ? "Each projection is smeared back along its rays. The sum is blurred: the low frequencies get too much weight."
          : "The ramp filter removes the blur before the smearing. Few tilts still give streaks."));
    };
    const sk = slider({ label: "projections k", min: 1, max: K, step: 1, value: m, digits: 0, onInput: (v) => { m = v; play = false; draw(); } });
    const tm = toggle({ options: [{ value: "plain", label: "plain back-projection" }, { value: "filtered", label: "filtered" }], value: mode,
      onChange: (v) => { mode = v; draw(); } });
    const td = toggle({ label: "data", options: [{ value: "obj", label: "object with known answer" }, { value: "measured", label: "measured data" }], value: data,
      onChange: (v) => { data = v; draw(); } });
    api.animate((dt) => {
      if (!play) return;
      acc += dt;
      if (acc < 0.25) return;
      acc = 0;
      if (m >= K) { play = false; return; }
      m++; sk.set(m, false); draw();
    });
    el.append(
      controls(sk, button("play", () => { if (m >= K) m = 0; play = true; acc = 1; }, "primary"), tm, td),
      row(card(rv), h("div", { class: "xp-side" }, card(sv), row(card(ref), card(h("div", { style: { width: "300px" } }, out, info))))),
      src());
    draw();
  });
});

// ---------------------------------------------------------------------------------------------
// sampling
// ---------------------------------------------------------------------------------------------
const lin = (a, b, N, end = true) => Float64Array.from({ length: N }, (_, i) => (a + (b - a) * i / (end ? Math.max(1, N - 1) : N)) * DEG);

register("sampling", (el, api) => {
  const w0 = waiting(el);
  loadTomo().then((d) => {
    w0.remove();
    const { n, theta, thr, obj } = d, CROP = 160;
    let R = +(api.data.range ?? 90), N = +(api.data.tilts ?? 44), measured = api.data.measured === "1", dirty = true;
    const ov = view({ n, size: 440, label: "object" }), rv = view({ n, size: 440, label: "" });
    const fv = view({ n: CROP, size: 440, label: "|Fourier transform| of the reconstruction (log)", bar: false });
    const out = readout("", "big"), info = readout("");
    const compute = () => {
      const th = measured ? thr : R >= 90 ? lin(-90, 90, N, false) : lin(-R, R, N);
      const f = fbp(project(obj, th, n), th, n);
      rv.draw(f, 0, maxOf(f), "gray");
      rv.setLabel(measured ? "FBP, the 44 measured tilts" : `FBP, ${N} tilts over ±${fmt(R, 0)}°`);
      const sp = logSpectrum(f, n, 256, CROP), mx = maxOf(sp);
      fv.draw(sp, mx - 3.5, mx, "magma");
      // the tilts as spokes in Fourier space (central-slice theorem): each projection fills one line
      fv.over.replaceChildren();
      const c = CROP / 2;
      for (const a of th) for (const sg of [-1, 1]) fv.over.append(s("line", { x1: c + sg * 0.49 * CROP * Math.cos(a), y1: c - sg * 0.49 * CROP * Math.sin(a),
        x2: c + sg * 0.46 * CROP * Math.cos(a), y2: c - sg * 0.46 * CROP * Math.sin(a), stroke: T.truth, "stroke-width": 3, "vector-effect": "non-scaling-stroke" }));
      const r = corr(f, obj), Nn = th.length, dC = Math.PI * 4.5 / Nn;
      const lo = measured ? theta[0] : -R, hi = measured ? theta[theta.length - 1] : R, full = !measured && R >= 90;
      out.set(`correlation with the object ${cc(r)}`);
      info.set(`${Nn} tilts from ${fmt(lo, 0)}° to +${fmt(hi, 0)}°. Green ticks: the directions that each projection fills in Fourier space.<br>` +
        `Crowther: d = πD/N = <b>${fmt(dC, 2)} nm</b> for D = 4.5 nm. ` +
        (full ? "This holds here: the tilts cover ±90°." : `<span class="warn">This holds only for ±90°.</span> Here a wedge of ${fmt(180 - (hi - lo), 0)}° is missing; the resolution is worse along the beam.`));
    };
    const sr = slider({ label: "tilt range ±", min: 10, max: 90, step: 1, value: R, digits: 0, unit: "°", onInput: (v) => { R = v; measured = false; dirty = true; } });
    const sn = slider({ label: "number of tilts", min: 3, max: 120, step: 1, value: N, digits: 0, onInput: (v) => { N = v; measured = false; dirty = true; } });
    const bm = button("use the measured tilts", () => { measured = true; sr.set(63, false); sn.set(theta.length, false); dirty = true; }, "primary");
    api.animate(() => { if (dirty) { dirty = false; compute(); } });
    el.append(controls(sr, sn, bm), row(card(ov), card(rv), card(fv)), card(out, info), src());
    draw01(ov, obj);
    if (measured) { sr.set(63, false); sn.set(theta.length, false); }
    dirty = false; compute();
  });
});

// ---------------------------------------------------------------------------------------------
// iterate
// ---------------------------------------------------------------------------------------------
register("iterate", (el, api) => {
  const w0 = waiting(el);
  loadTomo().then((d) => {
    w0.remove();
    const { n, K, thr, obj, pub, y, sino } = d;
    let eta = +(api.data.eta ?? 1.5), pos = api.data.pos === "1", data = api.data.data === "measured" ? "measured" : "obj";
    let st = null, left = 0, cs = [], diverged = false;
    const rv = view({ n, size: 520, label: "" });
    const resv = sinoView(n, K, 560, 250, "residual y − Ax (red: model too low, blue: model too high)");
    const mc = chart({ width: 580, height: 270, x: { domain: [0, 100], label: "iteration" },
      y: { domain: [0.005, 3], type: "log", label: "‖y − Ax‖ / ‖y‖" }, margin: { t: 12, b: 58, l: 86 } });
    const kc = chart({ width: 520, height: 300, x: { domain: [0, 100], label: "iteration" },
      y: { domain: [0, 1], label: "correlation" }, margin: { t: 12, b: 58, l: 76 } });
    const out = readout("", "big"), info = readout(""), warn = readout("");
    const Y = () => (data === "obj" ? y : sino), REF = () => (data === "obj" ? obj : pub);
    const reset = () => { st = sirt(Y(), thr, n); cs = []; left = 0; diverged = false; draw(); };
    const draw = () => {
      const x = st.x, Yv = Y(), ym = maxOf(Yv);
      rv.draw(x, 0, Math.max(1e-9, maxOf(x)), "gray");
      rv.setLabel(`reconstruction x after ${st.it} iteration${st.it === 1 ? "" : "s"}`);
      if (st.it) resv.draw(st.r, -0.1 * ym, 0.1 * ym, "div"); else resv.draw(Yv, -0.1 * ym, 0.1 * ym, "div");
      const X = Math.max(100, Math.ceil(st.it / 100) * 100);
      mc.setDomain([0, X]); mc.clear();
      if (st.misfit.length > 1) mc.line(st.misfit.map((v, i) => [i + 1, Math.min(v, 1e3)]), { stroke: T.thread, width: 3 });
      kc.setDomain([0, X]); kc.clear();
      if (cs.length > 1) kc.line(cs.map((v, i) => [i + 1, v]), { stroke: T.truth, width: 3 });
      const r = st.it ? cs[cs.length - 1] : NaN, mf = st.it ? st.misfit[st.misfit.length - 1] : 1;
      out.set(`iteration <b>${st.it}</b> &nbsp; misfit <b>${fmt(mf, 3)}</b>`);
      info.set(`${data === "obj" ? "correlation with the true object" : "correlation with the published result"}: ${st.it ? cc(r) : "–"}<br>` +
        "Each step: project x, compare with the data, smear the difference back." +
        (data === "measured" ? " Real data has noise: the misfit stops falling at the noise level." : ""));
      warn.set(diverged ? `<span class="bad">The iteration diverged. Use a smaller η and press reset.</span>`
        : eta > 2 ? `<span class="warn">η &gt; 2: the step is too long. The iteration diverges.</span>` : "");
    };
    const se = slider({ label: "step size η", min: 0.2, max: 2.6, step: 0.1, value: eta, digits: 1, onInput: (v) => { eta = v; draw(); } });
    const tp = toggle({ label: "positivity", options: [{ value: false, label: "off" }, { value: true, label: "on", color: T.truth }], value: pos,
      onChange: (v) => { pos = v; } });
    const td = toggle({ label: "data", options: [{ value: "obj", label: "known object" }, { value: "measured", label: "measured" }], value: data,
      onChange: (v) => { data = v; reset(); } });
    api.animate(() => {
      if (left <= 0 || diverged) return;
      const t0 = performance.now();
      do {
        st.step({ eta, pos }); left--;
        cs.push(corr(st.x, REF()));
        const mf = st.misfit[st.misfit.length - 1];
        if (!(mf < 1e3)) { diverged = true; left = 0; }
      } while (left > 0 && performance.now() - t0 < 25);
      draw();
    });
    el.append(
      controls(se, tp, td, button("run 100 iterations", () => { left += 100; }, "primary"), button("reset", reset)),
      row(card(rv), h("div", { class: "xp-side" }, card(resv), card(mc.el)), h("div", { class: "xp-side", style: { width: "560px" } }, card(kc.el), card(out, info, warn))),
      src());
    reset();
    if (api.data.run) left = +api.data.run;
    if (api.data.check) setTimeout(() => selfCheck(d), 50);
  });
});

// The numbers of the speaker notes, computed in the browser (dev.html?w=iterate&check=1 prints them as warnings).
function selfCheck(d) {
  const { n, thr, obj, pub, y, sino } = d, run = (Y, its, pos) => { const st = sirt(Y, thr, n); for (let i = 0; i < its; i++) st.step({ eta: 1.5, pos }); return st.x; };
  const t0 = performance.now(); project(obj, thr, n); const tp = performance.now() - t0;
  console.warn(`xp check: project ${fmt(tp, 1)} ms; FBP ${fmt(corr(fbp(y, thr, n), obj), 3)} (0.73); SIRT 60 ${fmt(corr(run(y, 60, false), obj), 3)} (0.79); ` +
    `SIRT+pos 200 ${fmt(corr(run(y, 200, true), obj), 3)} (0.92); measured FBP ${fmt(corr(fbp(sino, thr, n), pub), 3)} (0.81); ` +
    `measured SIRT+pos 200 ${fmt(corr(run(sino, 200, true), pub), 3)} (0.97)`);
}

// ---------------------------------------------------------------------------------------------
// prior
// ---------------------------------------------------------------------------------------------
register("prior", (el, api) => {
  const w0 = waiting(el);
  loadTomo().then((d) => {
    w0.remove();
    const { n, thr, obj, y } = d, ITS = 150, ym = maxOf(y);
    let dose = +(api.data.dose ?? 20), noise = api.data.noise !== "0", prior = api.data.prior || "pos", lam = +(api.data.lam ?? 0.003);
    let yn = null, st = null, left = 0, cfg = null;
    const hist = [];
    const ov = view({ n, size: 380, label: "object" }), fv = view({ n, size: 380, label: "filtered back-projection" }), iv = view({ n, size: 380, label: "iterative" });
    const rf = readout(""), ri = readout(""), tbl = h("div", {}), msg = readout("");
    const name = (c) => (c.prior === "none" ? "no prior" : c.prior === "pos" ? "positivity" : `pos. + TV, λ ${fmt(c.lam, 4)}`);
    const doseTxt = (c) => (c.noise ? `${fmt(c.dose, 0)}` : "no noise");
    const makeData = () => {
      if (!noise) yn = y;
      else {
        const R = rng(7), sc = dose / ym;
        yn = Float64Array.from(y, (v) => R.poisson(Math.max(v, 0) * sc) / sc);
      }
      const f = fbp(yn, thr, n);
      fv.draw(f, 0, 1.1, "gray");
      rf.set(`correlation ${cc(corr(f, obj))}`);
    };
    const start = () => {
      cfg = { dose, noise, prior, lam };
      st = sirt(yn, thr, n); left = ITS;
      msg.set("");
    };
    const showTable = () => tbl.replaceChildren(h("table", { class: "xp-tbl" },
      h("tr", {}, h("th", {}, "counts"), h("th", {}, "prior"), h("th", {}, "corr.")),
      hist.map((e, i) => h("tr", { class: i === hist.length - 1 ? "last" : "" }, h("td", {}, doseTxt(e)), h("td", {}, e.prior === "tv" ? `pos. + TV ${e.lam.toPrecision(2)}` : name(e)),
        h("td", { html: `<span class="${cls(e.r)}">${fmt(e.r, 2)}</span>` })))));
    api.animate(() => {
      if (left <= 0) return;
      const t0 = performance.now();
      const o = { eta: 1.5, pos: cfg.prior !== "none", lam: cfg.prior === "tv" ? cfg.lam : 0 };
      do { st.step(o); left--; } while (left > 0 && performance.now() - t0 < 25);
      iv.draw(st.x, 0, Math.max(0.3, maxOf(st.x)), "gray");
      const r = corr(st.x, obj);
      iv.setLabel(`iterative, ${name(cfg)}`);
      ri.set(left > 0 ? `iteration ${st.it} of ${ITS} …` : `correlation ${cc(r)}`);
      if (left <= 0) {
        hist.push({ ...cfg, r }); if (hist.length > 9) hist.shift(); showTable();
      }
    });
    const stale = () => { if (cfg) msg.set(`<span class="warn">The settings changed. Press “reconstruct” to compare.</span>`); };
    const sd = slider({ label: "counts in the brightest pixel", min: 5, max: 5000, log: true, value: dose, digits: 0,
      onInput: (v) => { dose = v; if (noise) { makeData(); stale(); } } });
    const tn = toggle({ options: [{ value: true, label: "Poisson noise", color: T.pois }, { value: false, label: "no noise" }], value: noise,
      onChange: (v) => { noise = v; makeData(); stale(); } });
    const tp = toggle({ label: "prior", options: [{ value: "none", label: "none" }, { value: "pos", label: "positivity" }, { value: "tv", label: "positivity + total variation" }],
      value: prior, onChange: (v) => { prior = v; stale(); } });
    const sl = slider({ label: "λ (TV)", min: 0.0003, max: 0.03, log: true, value: lam, digits: 4, onInput: (v) => { lam = v; stale(); } });
    el.append(
      controls(sd, tn), controls(tp, sl, button(`reconstruct (${ITS} iterations)`, start, "primary")),
      row(card(ov, readout("the answer we want")), card(fv, rf), card(iv, ri),
        h("div", { class: "xp-side", style: { width: "380px" } }, card(h("div", { class: "xp-imlabel" }, "your runs"), tbl), card(msg,
          readout("Positivity always helps. TV helps at low dose; at high dose it smooths away real detail.")))),
      src());
    draw01(ov, obj);
    makeData(); showTable(); start();
  });
});
