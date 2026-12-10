// Simulator explainer (Week 8), on real data (STEM-Bank-26) and stored results (small.json: sim, from xp/prep/make_nets.py, part C).
//   sim : a real window of image B next to a simulated image that the browser makes from the labels (a port of simulate() in
//         xp/prep/small8.py). Five simulator settings; for each, the accuracy on the real image B of a CNN that saw only
//         simulated images of that setting.
import { register, T, fmt, rng, h, s, row, controls, caption, toggle, button, legend } from "./core.js";
import { CLS, src, waiting, loadImages, pixCanvas, crop } from "./w8-common.js";
import { loadData } from "./data.js";

if (!document.getElementById("xp-w-sim-style")) {
  document.head.append(h("style", { id: "xp-w-sim-style" }, `
.xpm-img canvas { border-radius: 10px; }
.xpm-bars { display: grid; grid-template-columns: 300px 1fr 92px; gap: 8px 14px; align-items: center; }
.xpm-bars .nm { font-size: 20px; line-height: 1.2; cursor: pointer; }
.xpm-bars .nm.on { color: #fff; font-weight: 700; }
.xpm-bars .tr { position: relative; height: 28px; background: rgba(148,163,184,0.12); border-radius: 5px; cursor: pointer; }
.xpm-bars .tr .f { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px; }
.xpm-bars .tr .e { position: absolute; top: 7px; bottom: 7px; border-left: 2.5px solid #fff; border-right: 2.5px solid #fff; }
.xpm-bars .tr .e::after { content: ""; position: absolute; left: 0; right: 0; top: 50%; border-top: 2.5px solid #fff; }
.xpm-bars .tr .m { position: absolute; top: -6px; bottom: -6px; border-left: 2px dashed #94a3b8; }
.xpm-bars .v { font-size: 22px; font-weight: 700; text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.xpm-big { font-family: Outfit, sans-serif; font-size: 56px; font-weight: 800; line-height: 1.05; font-variant-numeric: tabular-nums; }
.xpm-rd { font-size: 22px; line-height: 1.4; }
.xpm-mock { display: inline-block; font-size: 22px; font-weight: 800; color: #0b0f19; background: #fbbf24; border-radius: 8px; padding: 2px 12px; letter-spacing: 0.06em; }
.xpm-miss { font-size: 22px; color: #fbbf24; border: 1px dashed #fbbf24; border-radius: 12px; padding: 14px 18px; line-height: 1.4; }
`));
}

const GRID_NM = 0.02;
// The five settings of the stored experiment (make_nets.py, part C), by name; the buttons follow the order of small.sim.names.
const SETTINGS = {
  "clean": { vary: false, noise: false, sublattice: true, amorphous: true,
    miss: "It leaves out noise and all variation. The amorphous layer is flat, so the simulated images have no “no column” candidates at all." },
  "+ noise": { vary: false, noise: true, sublattice: true, amorphous: true,
    miss: "It leaves out the variation: every image has the same lattice constant, column width, intensities, no tilt and no blur." },
  "+ variation": { vary: true, noise: true, sublattice: true, amorphous: true,
    miss: "Little is left out: tilt, lattice constant, column width, intensities, thickness ramp, blur and noise level all vary from image to image." },
  "variation, no film sublattice": { vary: true, noise: true, sublattice: false, amorphous: true,
    miss: "It leaves out the centre columns of the film. In the real film they are almost as bright as the corner columns." },
  "variation, no amorphous layer": { vary: true, noise: true, sublattice: true, amorphous: false,
    miss: "It leaves out the amorphous layer (vacuum instead); the noise texture there stays, so “no column” candidates still occur." },
};
const NAMES0 = Object.keys(SETTINGS);
const pct = (v, d = 1) => `${fmt(100 * v, d)} %`;
const meanSd = (a) => { const m = a.reduce((x, y) => x + y, 0) / a.length; return [m, Math.sqrt(a.reduce((x, y) => x + (y - m) ** 2, 0) / a.length)]; };

// ---------------------------------------------------------------------------------------------
// The simulator: a port of simulate() in xp/prep/small8.py (same model, same parameter ranges).
// Random numbers come from three streams (parameters, column jitter, noise), so that a seed gives the same lattice and
// parameters in every setting where they apply; the distribution of the images is that of the Python code.
// ---------------------------------------------------------------------------------------------
// scipy.ndimage.gaussian_filter1d along rows (axis = 1) or columns (axis = 0), mode "reflect", truncate 4.
function gauss1(src, n, sigma, axis, out) {
  const r = Math.floor(4 * sigma + 0.5);
  if (r === 0) { out.set(src); return out; }
  const k = new Float64Array(2 * r + 1); let sum = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-0.5 * (i / sigma) ** 2); sum += k[i + r]; }
  for (let i = 0; i <= 2 * r; i++) k[i] /= sum;
  const refl = (i) => (i < 0 ? -i - 1 : i >= n ? 2 * n - 1 - i : i);
  const idx = new Int32Array(n + 2 * r);
  for (let i = -r; i < n + r; i++) idx[i + r] = refl(i);
  if (axis === 1) {
    for (let y = 0; y < n; y++) {
      const o = y * n;
      for (let x = 0; x < n; x++) { let v = 0; for (let t = 0; t <= 2 * r; t++) v += k[t] * src[o + idx[x + t]]; out[o + x] = v; }
    }
  } else {
    for (let y = 0; y < n; y++) {
      const o = y * n;
      for (let x = 0; x < n; x++) out[o + x] = 0;
      for (let t = 0; t <= 2 * r; t++) { const kt = k[t], q = idx[y + t] * n; for (let x = 0; x < n; x++) out[o + x] += kt * src[q + x]; }
    }
  }
  return out;
}
function gauss2(img, n, sigma) {
  if (!(sigma > 1e-15)) return img;
  const tmp = new Float64Array(n * n);
  gauss1(img, n, sigma, 0, tmp);
  return gauss1(tmp, n, sigma, 1, img);
}

// rec (optional, for tests): an object that receives the random values in the order of the Python code.
export function simulate(seed, { n = 512, vary = true, noise = true, sublattice = true, amorphous = true, rec = null } = {}) {
  const Rp = rng(seed * 3 + 1), Rj = rng(seed * 3 + 2), Rn = rng(seed * 3 + 3);
  if (rec) Object.assign(rec, { U: [], jit: [] });
  const U = (lo, hi, fix) => { const v = lo + (hi - lo) * Rp.u(); if (rec && vary) rec.U.push(v); return vary ? v : fix; };   // always draw: aligned streams
  const a = 0.38 / GRID_NM * U(0.95, 1.05, 1.0);                                                  // lattice constant (pixels)
  const thv = -4 + 8 * Rp.u(), th = (vary ? thv : 0) * Math.PI / 180;                              // the lattice turns; the interface stays vertical
  if (rec) rec.thv = thv;
  const sig = U(0.045, 0.085, 0.06) / GRID_NM;                                                    // column width (sigma, pixels)
  const A_sub = U(0.8, 1.2, 1.0), A_subB = U(0.03, 0.25, 0.12);
  const A_film = U(0.30, 0.60, 0.45), A_filmB = U(0.20, 0.50, 0.35);
  const bg_sub = U(0.30, 0.50, 0.40), bg_film = U(0.20, 0.40, 0.30), bg_am = U(0.15, 0.35, 0.25);
  const w_film = U(2.2, 3.2, 2.8) / GRID_NM, x0 = n * U(0.35, 0.60, 0.5), x1 = x0 + w_film;
  const off = [a * Rp.u(), a * Rp.u()];
  if (rec) rec.off = off;
  const ct = Math.cos(th), st = Math.sin(th), c0 = n / 2;
  const img = new Float64Array(n * n);
  // background of the three zones, smoothed with sigma 4 px (constant along y: the filter along y does not change it)
  const b0 = new Float64Array(n), b1 = new Float64Array(n);
  for (let x = 0; x < n; x++) b0[x] = x < x0 ? bg_sub : x < x1 ? bg_film : amorphous ? bg_am : 0;
  { const r = Math.floor(4 * 4 + 0.5), k = []; let sum = 0;
    for (let i = -r; i <= r; i++) { const v = Math.exp(-0.5 * (i / 4) ** 2); k.push(v); sum += v; }
    for (let x = 0; x < n; x++) { let v = 0; for (let i = -r; i <= r; i++) { let j = x + i; j = j < 0 ? -j - 1 : j >= n ? 2 * n - 1 - j : j; v += k[i + r] * b0[j]; } b1[x] = v / sum; }
    for (let y = 0; y < n; y++) img.set(b1, y * n); }
  // the columns: Gaussians on the corner and centre sites of a square lattice
  const zone = (x) => (x < x0 ? 0 : x < x1 ? 1 : 2);
  const K = Math.ceil(n / a) + 2, pos = [], cls = [];
  const ey = new Float64Array(64), ex = new Float64Array(64);
  for (const [shift, amps] of [[0, [A_sub, A_film]], [a / 2, [A_subB, sublattice ? A_filmB : 0]]]) {
    for (let gi = -K; gi <= K; gi++) for (let gj = -K; gj <= K; gj++) {
      const u = gi * a + shift + off[0], v = gj * a + shift + off[1];
      const py = ct * u - st * v + c0, px = st * u + ct * v + c0;
      if (!(py > -8 && py < n + 8 && px > -8 && px < n + 8)) continue;
      const jit = 1 + 0.08 * Rj.normal();                                           // drawn for every site: aligned streams
      const zz = zone(px);
      if (zz === 2 || amps[zz] === 0) continue;
      const amp = amps[zz] * (vary ? jit : 1);
      if (rec && vary) rec.jit.push(jit);
      const r0 = Math.floor(Math.max(py - 4 * sig, 0)), r1 = Math.floor(Math.min(py + 4 * sig + 1, n));
      const q0 = Math.floor(Math.max(px - 4 * sig, 0)), q1 = Math.floor(Math.min(px + 4 * sig + 1, n));
      if (r1 <= r0 || q1 <= q0) continue;
      for (let y = r0; y < r1; y++) ey[y - r0] = Math.exp(-((y - py) ** 2) / (2 * sig * sig));
      for (let x = q0; x < q1; x++) ex[x - q0] = Math.exp(-((x - px) ** 2) / (2 * sig * sig));
      for (let y = r0; y < r1; y++) { const o = y * n, fy = amp * ey[y - r0]; for (let x = q0; x < q1; x++) img[o + x] += fy * ex[x - q0]; }
      if (amp > 0.18 && py >= 0 && py < n && px >= 0 && px < n) { pos.push([py, px]); cls.push(zz); }   // weak substrate centre columns are not "columns"
    }
  }
  // thickness ramp and blur
  const t = 2 * Math.PI * Rp.u(), ramp = 0.15 * Rp.normal(), sblur = 1.2 * Rp.u();
  if (rec) Object.assign(rec, { t, ramp, sblur });
  if (vary) {
    const c = Math.cos(t), sn = Math.sin(t);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) img[y * n + x] *= 1 + ramp * (c * (x / n - 0.5) + sn * (y / n - 0.5)) * 2;
    gauss2(img, n, sblur);
  }
  // shot-like noise and a correlated texture (strong in the amorphous layer)
  const lvl = U(0.03, 0.12, 0.06), stex = U(1.5, 3.0, 2.2);
  if (noise) {
    const tex = new Float64Array(n * n);
    for (let i = 0; i < n * n; i++) tex[i] = Rn.normal();
    if (rec) { rec.lvl = lvl; rec.stex = stex; rec.tex = Float64Array.from(tex); rec.shot = new Float64Array(n * n); }
    gauss2(tex, n, stex);
    let m = 0, q = 0;
    for (let i = 0; i < n * n; i++) m += tex[i];
    m /= n * n;
    for (let i = 0; i < n * n; i++) q += (tex[i] - m) ** 2;
    const sd = Math.sqrt(q / (n * n)) || 1;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const i = y * n + x, v = img[i], e = Rn.normal();
      if (rec) rec.shot[i] = e;
      img[i] = v + lvl * 1.2 * (tex[i] / sd) * (x >= x1 ? 1 : 0.35) + lvl * Math.sqrt(Math.max(v, 0.02)) * e;
    }
  }
  // standardise
  let m = 0, q = 0;
  for (let i = 0; i < n * n; i++) m += img[i];
  m /= n * n;
  for (let i = 0; i < n * n; i++) q += (img[i] - m) ** 2;
  const sd = Math.sqrt(q / (n * n)) || 1;
  const out = new Float32Array(n * n);
  for (let i = 0; i < n * n; i++) out[i] = (img[i] - m) / sd;
  return { img: out, n, pos, cls, info: { x0, x1, a, theta: th } };
}

// ---------------------------------------------------------------------------------------------
// sim
// ---------------------------------------------------------------------------------------------
register("sim", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadImages(), loadData("small")]).then(([D, SM]) => {
    w0.remove();
    const im = D.images[1], n = im.n, W = 256, SZ = 400, sc = SZ / W;
    // the stored results, a clearly marked mock (only on request and only when the key is missing), or nothing
    let SIM = SM.sim && Array.isArray(SM.sim.names) && Array.isArray(SM.sim.acc) ? SM.sim : null, mock = false;
    if (!SIM && api.data.mock === "1") {
      mock = true;
      SIM = { names: NAMES0, acc: [[0.7, 0.72, 0.68], [0.8, 0.83, 0.78], [0.9, 0.92, 0.88], [0.6, 0.65, 0.55], [0.85, 0.87, 0.83]],
        per_class: [[0.9, 0.8, 0.1], [0.9, 0.8, 0.6], [0.95, 0.9, 0.8], [0.6, 0.7, 0.8], [0.9, 0.85, 0.6]] };
    }
    const names = SIM ? SIM.names : NAMES0;
    const cfg = names.map((nm, i) => SETTINGS[nm] || SETTINGS[NAMES0[i]] || SETTINGS["+ variation"]);
    let set = Math.min(names.length - 1, Math.max(0, Math.round(+(api.data.set ?? 0) || 0)));
    let seed = Math.max(1, Math.round(+(api.data.seed ?? 1) || 1)), truth = api.data.truth === "1";

    // left: the real window of image B across the interface (substrate | film | amorphous), centred on the film
    const zones = im.zones || [n * GRID_NM / 2, n * GRID_NM / 2, n * GRID_NM / 2, n * GRID_NM / 2];
    const fc = (zones[1] + zones[2]) / 2 / D.grid_nm;
    const rc0 = Math.round((n - W) / 2), cc0 = Math.max(0, Math.min(n - W, Math.round(fc - W / 2)));
    const cvR = pixCanvas(W, W, SZ); cvR.draw(crop(im.x, n, rc0, cc0, W, W), 2.5, "gray");
    // middle: the simulated image (n = 512 as in the training) and the window across its film
    const cvS = pixCanvas(W, W, SZ), dots = s("g");
    const svgS = s("svg", { width: SZ, height: SZ }, dots);
    const cache = new Map();
    const simOf = (k, sd) => {
      const key = `${k}|${sd}`;
      if (!cache.has(key)) {
        if (cache.size > 15) cache.delete(cache.keys().next().value);
        const t0 = performance.now(), r = simulate(sd, { n: 512, ...cfg[k] });
        r.ms = performance.now() - t0;
        const N = r.n, cy0 = Math.round((N - W) / 2), cx0 = Math.max(0, Math.min(N - W, Math.round((r.info.x0 + r.info.x1) / 2 - W / 2)));
        r.win = crop(r.img, N, cy0, cx0, W, W); r.cy0 = cy0; r.cx0 = cx0;
        cache.set(key, r);
      }
      return cache.get(key);
    };

    // right: the stored accuracies on the real image B
    const barsBox = h("div", { class: "xpm-bars" }), pcBox = h("div", { class: "xpm-bars" });
    const chartHead = h("div", { class: "xp-imlabel" });
    const rows = names.map((nm, k) => {
      const f = h("div", { class: "f" }), e = h("div", { class: "e" }), mj = h("div", { class: "m" });
      const nmEl = h("div", { class: "nm" }, nm), tr = h("div", { class: "tr" }, f, e, mj), v = h("div", { class: "v" });
      for (const x of [nmEl, tr]) x.addEventListener("click", () => { tSet.set(k); });
      barsBox.append(nmEl, tr, v);
      return { f, e, mj, nmEl, v };
    });
    const pcRows = CLS.map((c) => {
      const f = h("div", { class: "f", style: { background: c.color } }), v = h("div", { class: "v" });
      pcBox.append(h("div", { class: "nm", style: { cursor: "default", color: c.color } }, c.label), h("div", { class: "tr", style: { cursor: "default" } }, f), v);
      return { f, v };
    });
    const pcHead = h("div", { class: "xp-imlabel", style: { marginTop: "16px" } });
    const majNote = h("div", { class: "xp-imlabel" });
    const rd = h("div", { class: "xpm-rd" });

    const drawSim = () => {
      const r = simOf(set, seed);
      cvS.draw(r.win, 2.5, "gray");
      dots.replaceChildren();
      if (truth) r.pos.forEach(([py, px], i) => {
        const y = py - r.cy0, x = px - r.cx0;
        if (y < -1 || x < -1 || y > W || x > W) return;
        dots.append(s("circle", { cx: (x + 0.5) * sc, cy: (y + 0.5) * sc, r: 5, fill: CLS[r.cls[i]].color, stroke: "#0b0f19", "stroke-width": 1.2 }));
      });
      el.__ms = r.ms;
    };
    const drawChart = () => {
      if (!SIM) return;
      const maj = Number.isFinite(SM.majority) ? SM.majority : null;
      rows.forEach((r, k) => {
        const a = SIM.acc[k] || [], [m, sd] = a.length ? meanSd(a) : [NaN, NaN], on = k === set;
        r.f.style.width = Number.isFinite(m) ? `${100 * m}%` : "0";
        r.f.style.background = on ? T.thread : "#64748b";
        r.e.style.display = Number.isFinite(sd) && a.length > 1 ? "" : "none";
        r.e.style.left = `${100 * Math.max(0, m - sd)}%`; r.e.style.width = `${100 * (Math.min(1, m + sd) - Math.max(0, m - sd))}%`;
        r.mj.style.display = maj === null ? "none" : ""; r.mj.style.left = `${100 * (maj ?? 0)}%`;
        r.nmEl.classList.toggle("on", on);
        r.v.textContent = Number.isFinite(m) ? pct(m) : "–";
        r.v.style.color = on ? T.thread : T.ink;
      });
      const nSeeds = (SIM.acc[set] || []).length;
      chartHead.innerHTML = `accuracy on the <b>real</b> image B of a CNN trained only on simulated images<br>(mean of ${nSeeds} trainings; white bar: ± 1 standard deviation)`;
      majNote.innerHTML = maj === null ? "" : `dashed line: always guess the largest class (${pct(maj)})`;
      const pc = (SIM.per_class || [])[set] || [];
      pcHead.innerHTML = `share of each class found on image B, setting “${names[set]}”`;
      pcRows.forEach((r, c) => {
        const v = pc[c];
        r.f.style.width = Number.isFinite(v) ? `${100 * v}%` : "0";
        r.v.textContent = Number.isFinite(v) ? pct(v, 0) : "–";
      });
    };
    const drawRead = () => {
      const a = SIM ? SIM.acc[set] || [] : [], [m, sd] = a.length ? meanSd(a) : [NaN, NaN];
      rd.innerHTML = `<div class="xp-imlabel">setting <b style="color:#fff;font-size:24px">${names[set]}</b>: accuracy on the real image B</div>` +
        `<div><span class="xpm-big" style="color:${SIM ? T.thread : T.muted}">${SIM ? pct(m) : "–"}</span> ` +
        `<span style="color:${T.muted}">${SIM ? (a.length > 1 ? `± ${fmt(100 * sd, 1)} %` : "") : "results not loaded"}</span>` +
        `${mock ? ' <span class="xpm-mock">MOCK DATA</span>' : ""}</div>` +
        `<div style="margin-top:4px">${cfg[set].miss}</div>`;
    };
    // compute the other settings of this seed in idle time, so that a click on a setting is instant
    let pre = 0;
    const prefetch = () => {
      const my = ++pre, todo = names.map((_, k) => k).filter((k) => !cache.has(`${k}|${seed}`));
      const next = () => {
        if (my !== pre || !todo.length || !api.isActive()) return;
        simOf(todo.shift(), seed);
        setTimeout(next, 30);
      };
      setTimeout(next, 120);
    };
    const draw = () => { drawSim(); drawChart(); drawRead(); prefetch(); };

    const tSet = toggle({ label: "simulator", options: names.map((nm, k) => ({ value: k, label: nm })), value: set,
      onChange: (v) => { set = v; draw(); } });
    const bNew = button("new draw", () => { seed++; drawSim(); prefetch(); });
    const tTruth = toggle({ label: "true classes", options: [{ value: "0", label: "hide" }, { value: "1", label: "show" }], value: truth ? "1" : "0",
      onChange: (v) => { truth = v === "1"; drawSim(); } });

    const chartCard = h("div", { class: "xp-card" });
    if (SIM) {
      if (mock) chartCard.append(h("div", { style: { marginBottom: "8px" } }, h("span", { class: "xpm-mock" }, "MOCK DATA"),
        h("span", { class: "xp-imlabel", style: { marginLeft: "12px" } }, "placeholder values, not results")));
      chartCard.append(chartHead, h("div", { style: { height: "8px" } }), barsBox, majNote, pcHead, h("div", { style: { height: "6px" } }), pcBox);
    } else {
      chartCard.append(h("div", { class: "xpm-miss" }, "Results not loaded: small.json has no key “sim” yet. ",
        h("br"), "The simulator on the left works; the accuracies on the real image appear when the experiment has finished."));
    }
    const imCard = (label, ...kids) => h("div", { class: "xp-card xpm-img", style: { width: `${SZ + 42}px` } }, h("div", { class: "xp-imlabel", html: label }), ...kids);
    el.append(
      controls(tSet, bNew, tTruth),
      row(
        imCard(`<b>real</b>: image B, ${fmt(W * D.grid_nm, 2)} nm wide`, cvR,
          h("div", { class: "xp-imlabel", style: { marginTop: "6px" } }, "left to right: substrate, film, amorphous")),
        imCard(`<b>simulated</b> from the labels (${fmt(W * GRID_NM, 2)} nm)`, h("div", { class: "xp-stack", style: { width: `${SZ}px`, height: `${SZ}px` } }, cvS, svgS),
          legend([[CLS[0].color, "substrate column"], [CLS[1].color, "film column"]])),
        h("div", { class: "xp-col", style: { gap: "16px", width: "860px" } }, h("div", { class: "xp-card" }, rd), chartCard)),
      caption("The simulator knows every column, so its labels are exact and free. The network can only learn what the simulator shows."),
      src());
    draw();
    api.onShow(prefetch);
    el.__sim = () => ({ set, seed, truth, mock, hasSim: !!SM.sim, ms: el.__ms, names });
  }).catch((err) => { console.error(err); el.append(h("div", { class: "xp-missing" }, `sim: ${err.message}`)); });
});
