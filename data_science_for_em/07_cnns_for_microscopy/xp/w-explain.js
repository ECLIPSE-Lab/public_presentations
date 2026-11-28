// Explanations group (section 7 of Week 7), on real data (STEM-Bank-26). Networks and stored maps: xp/prep/make_nets.py.
//   explain : where does the U-Net look? Gradient saliency and occlusion maps for one output pixel of image B (stored maps).
//   interv  : intervene. Add an intensity ramp to image B, rotate or mirror it, and run the U-Net live on a window of image B.
import { register, T, fmt, clamp, h, s, row, controls, caption, readout, slider, toggle, button, legend, chart } from "./core.js";
import { PIX, CLS, src, waiting, loadImages, loadNets, loadSeg, unetForward, pixCanvas, stack, crop, warp, argmax3 } from "./w7-common.js";

if (!document.getElementById("xp-w-explain-style")) {
  document.head.append(h("style", { id: "xp-w-explain-style" }, `
.xpe-panels { display: flex; gap: 16px; }
.xpe-panel { display: flex; flex-direction: column; gap: 6px; }
.xpe-panel canvas, .xpe-pic canvas { border-radius: 8px; }
.xpe-tiles { display: flex; gap: 14px; }
.xpe-tile { flex: 1; background: rgba(15,23,42,0.55); border: 1px solid rgba(255,255,255,0.07); border-radius: 14px; padding: 10px 14px; }
.xpe-tile .l { font-size: 19px; color: #94a3b8; line-height: 1.25; }
.xpe-tile .v { font-family: Outfit, sans-serif; font-size: 52px; font-weight: 800; line-height: 1.1; font-variant-numeric: tabular-nums; }
.xpe-tile .v small { font-size: 26px; font-weight: 600; }
.xpe-tile .u { font-size: 19px; color: #cbd5e1; }
.xpe-note { font-size: 20px; color: #fbbf24; line-height: 1.3; max-width: 860px; }
.xpe-status { font-size: 20px; color: #fbbf24; min-height: 1.4em; }
.xpe-iou { display: grid; grid-template-columns: auto 1fr 1fr; gap: 2px 18px; align-items: baseline; }
.xpe-iou .hd { font-size: 19px; color: #94a3b8; }
.xpe-iou .k { font-size: 21px; }
.xpe-iou .v { font-family: Outfit, sans-serif; font-size: 50px; font-weight: 800; line-height: 1.1; font-variant-numeric: tabular-nums; }
.xpe-iou .o { font-size: 30px; color: #94a3b8; font-variant-numeric: tabular-nums; }
.xpe-target { cursor: crosshair; }
.xpe-chartcard .xp-legend { gap: 14px; flex-wrap: nowrap; }
`));
}

const blurActive = () => setTimeout(() => document.activeElement && document.activeElement.blur && document.activeElement.blur(), 0);
const pct = (v, d = 0) => `${fmt(100 * v, d)} %`;

// ---------------------------------------------------------------------------------------------
// explain
// ---------------------------------------------------------------------------------------------
register("explain", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadImages(), loadSeg()]).then(([D, S]) => {
    w0.remove();
    const im = D.images[1], n = im.n, Tg = S.targets, NT = Tg.rc.length;
    const HALF = Tg.half ?? 32, W = 2 * HALF, OH = Tg.occ_half ?? 24, OST = Tg.occ_stride ?? 2, NO = 2 * OH / OST + 1;
    const R1 = 5, R2 = 19;                                         // 100 pm and 380 pm in pixels of 20 pm
    const MAP = { plain: { sal: S.sal_plain, occ: S.occ_plain, p: Tg.p.plain },
      aug: { sal: S.sal_aug, occ: S.occ_aug, p: Tg.p.aug }, random: { sal: S.sal_random, occ: null, p: null } };
    let model = api.data.model || "plain";
    // default: the film column whose occlusion maps show the largest drop for both trained models
    const maxOf = (O, k) => { let m = 0; for (let q = 0; q < NO * NO; q++) m = Math.max(m, O[k * NO * NO + q]); return m; };
    let sel = 0, bestD = -1;
    Tg.cls.forEach((c, k) => { const v = Math.min(maxOf(S.occ_plain, k), maxOf(S.occ_aug, k)); if (c === 1 && v > bestD) { bestD = v; sel = k; } });
    if (api.data.target !== undefined) sel = +api.data.target;

    // left: image B with the 28 targets
    const SZ = 500, big = pixCanvas(n, n, SZ); big.draw(im.x, 2.5, "gray");
    const ov = s("svg", { width: SZ, height: SZ, viewBox: `0 0 ${n} ${n}`, class: "xpe-target" });
    const frame = s("rect", { width: W, height: W, fill: "none", stroke: T.thread, "stroke-width": 2.2 });
    const rings = Tg.rc.map(([r, c], k) => s("circle", { cx: c + 0.5, cy: r + 0.5, r: 6, fill: "none", stroke: CLS[Tg.cls[k]].color, "stroke-width": 2 }));
    ov.append(...rings, frame);
    ov.addEventListener("click", (e) => {
      const b = ov.getBoundingClientRect(), y = (e.clientY - b.top) / b.height * n, x = (e.clientX - b.left) / b.width * n;
      let best = -1, bd = 1e9;
      Tg.rc.forEach(([r, c], k) => { const d = Math.hypot(r + 0.5 - y, c + 0.5 - x); if (d < bd) { bd = d; best = k; } });
      if (best >= 0 && bd < 20) { sel = best; draw(); }
      blurActive();
    });

    // right: three panels
    const PS = 320, sc = PS / W;
    const mkPanel = () => {
      const cv = pixCanvas(W, W, PS), lab = h("div", { class: "xp-imlabel" });
      const txt = s("text", { x: PS / 2, y: PS / 2 + 10, "text-anchor": "middle", fill: "#e2e8f0", "font-size": 30, "font-weight": 600,
        style: "paint-order: stroke; stroke: rgba(11,15,25,0.85); stroke-width: 6px" });
      const svg = s("svg", { width: PS, height: PS },
        s("circle", { cx: (HALF + 0.5) * sc, cy: (HALF + 0.5) * sc, r: R2 * sc, fill: "none", stroke: "#e2e8f0", "stroke-width": 2, "stroke-dasharray": "8 7", opacity: 0.8 }),
        s("path", { d: `M${(HALF + 0.5) * sc - 12},${(HALF + 0.5) * sc}h24M${(HALF + 0.5) * sc},${(HALF + 0.5) * sc - 12}v24`, stroke: T.truth, "stroke-width": 3 }),
        txt);
      return { cv, lab, txt, el: h("div", { class: "xpe-panel" }, lab, stack(PS, PS, cv, svg)) };
    };
    const P1 = mkPanel(), P2 = mkPanel(), P3 = mkPanel();

    const tile = (label) => { const v = h("div", { class: "v" }), u = h("div", { class: "u" }); return { v, u, el: h("div", { class: "xpe-tile" }, h("div", { class: "l", html: label }), v, u) }; };
    const tP = tile("probability of the scored class"), tS1 = tile("squared saliency within 100 pm"),
      tS2 = tile("squared saliency within 380 pm"), tO = tile("largest drop of p (occlusion)");
    const head = readout("");
    const note = h("div", { class: "xpe-note" });

    const gray = (v) => 127.5 + 127.5 * clamp(v / 2.5, -1, 1);
    const draw = () => {
      const [r0, c0] = Tg.rc[sel], cls = Tg.cls[sel], scls = Tg.score_cls[sel], M = MAP[model];
      frame.setAttribute("x", c0 - HALF); frame.setAttribute("y", r0 - HALF);
      rings.forEach((g, k) => { g.setAttribute("stroke-width", k === sel ? 3.5 : 2); g.setAttribute("r", k === sel ? 8 : 6); });
      const win = crop(im.x, n, r0 - HALF, c0 - HALF, W, W);
      // (1) the image
      P1.cv.rgba((i) => { const g = gray(win[i]); return [g, g, g, 255]; });
      P1.lab.innerHTML = "the image (1.28 nm wide)"; P1.txt.textContent = "";
      // (2) saliency
      const sal = M.sal.subarray(sel * W * W, (sel + 1) * W * W);
      let s2 = 0, sIn1 = 0, sIn2 = 0;
      for (let i = 0; i < W * W; i++) {
        const v = (sal[i] / 255) ** 2, d = Math.hypot(Math.floor(i / W) - HALF, (i % W) - HALF);
        s2 += v; if (d <= R1) sIn1 += v; if (d <= R2) sIn2 += v;
      }
      P2.cv.rgba((i) => {
        const g = 0.55 * gray(win[i]), t = sal[i] / 255, a = Math.min(1, 1.15 * Math.sqrt(t));
        const hr = 15 + 240 * Math.min(1, 1.6 * t), hg = 23 + 215 * t * t, hb = 42 + 60 * t * t * t;
        return [g + a * (hr - g), g + a * (hg - g), g + a * (hb - g), 255];
      });
      P2.lab.innerHTML = "saliency |∂ score / ∂ pixel|"; P2.txt.textContent = "";
      // (3) occlusion
      let omax = 0, oarg = 0, lim = 0;
      if (M.occ) {
        const O = M.occ.subarray(sel * NO * NO, (sel + 1) * NO * NO);
        for (let q = 0; q < NO * NO; q++) { lim = Math.max(lim, Math.abs(O[q])); if (O[q] > omax) { omax = O[q]; oarg = q; } }
        lim = lim || 1;
        const at = (gy, gx) => O[clamp(gy, 0, NO - 1) * NO + clamp(gx, 0, NO - 1)];
        P3.cv.rgba((i) => {
          const g = 0.55 * gray(win[i]), dy = Math.floor(i / W) - HALF, dx = (i % W) - HALF;
          if (Math.abs(dy) > OH || Math.abs(dx) > OH) return [g, g, g, 255];
          const fy = (dy + OH) / OST, fx = (dx + OH) / OST, y0 = Math.floor(fy), x0 = Math.floor(fx), ay = fy - y0, ax = fx - x0;
          const v = (1 - ay) * ((1 - ax) * at(y0, x0) + ax * at(y0, x0 + 1)) + ay * ((1 - ax) * at(y0 + 1, x0) + ax * at(y0 + 1, x0 + 1));
          const t = clamp(v / lim, -1, 1), a = 0.9 * Math.abs(t), c = t >= 0 ? [244, 63, 94] : [59, 130, 246];
          return [g + a * (c[0] - g), g + a * (c[1] - g), g + a * (c[2] - g), 255];
        });
        const flat = lim < 0.005;
        P3.lab.innerHTML = flat ? "occlusion: p does not change" : `occlusion: drop of p (±${fmt(100 * lim, 0)} %)`;
        P3.txt.textContent = flat ? "no change" : "";
      } else {
        P3.cv.rgba((i) => { const g = 0.35 * gray(win[i]); return [g, g, g, 255]; });
        P3.lab.innerHTML = "occlusion"; P3.txt.textContent = "not computed";
      }
      // readout
      head.set(`target: <b style="color:${CLS[cls].color}">${CLS[cls].label}</b> · the map explains the score of the class ` +
        `<b style="color:${PIX[scls].color}">${PIX[scls].label}</b> at this pixel`);
      tP.v.innerHTML = M.p ? pct(M.p[sel]) : "–"; tP.u.innerHTML = M.p ? `class “${PIX[scls].short}”` : "not stored for random weights";
      tS1.v.innerHTML = pct(sIn1 / s2); tS1.u.innerHTML = "5 px around the target";
      tS2.v.innerHTML = pct(sIn2 / s2); tS2.u.innerHTML = "19 px: the nearest columns";
      if (M.occ) {
        const dy = -OH + OST * Math.floor(oarg / NO), dx = -OH + OST * (oarg % NO);
        tO.v.innerHTML = `${fmt(100 * omax, 0)}<small> % points</small>`;
        tO.u.innerHTML = omax < 0.005 ? "no square changes p" : `square at ${fmt(Math.hypot(dy, dx) * 20, 0)} pm from the target`;
      } else { tO.v.innerHTML = "–"; tO.u.innerHTML = "not computed"; }
      note.style.visibility = model === "random" ? "visible" : "hidden";
    };

    const tg = toggle({ label: "model", options: [{ value: "plain", label: "U-Net" }, { value: "aug", label: "trained with augmentation" },
      { value: "random", label: "random weights", color: T.warn }], value: model, onChange: (v) => { model = v; draw(); } });
    note.innerHTML = "A sanity check: if this map looked like the map of the trained network, the map would show the image, not the model.";

    el.append(
      controls(tg, note),
      row(
        h("div", { class: "xp-card" }, h("div", { class: "xp-imlabel" }, "image B (test image): click a ring"), stack(SZ, SZ, big, ov),
          legend([[CLS[0].color, "substrate"], [CLS[1].color, "film"], [CLS[2].color, "no column"], [T.thread, "window"]])),
        h("div", { class: "xp-side", style: { width: "1040px" } },
          h("div", { class: "xp-card" }, h("div", { class: "xpe-panels" }, P1.el, P2.el, P3.el),
            legend([[T.truth, "target"], ["#e2e8f0", "380 pm", "dash"], ["#fde047", "large gradient"], [T.thread, "covering lowers p"], [T.gauss, "covering raises p"]])),
          h("div", { class: "xp-card" }, head, h("div", { class: "xpe-tiles", style: { marginTop: "8px" } }, tP.el, tS1.el, tS2.el, tO.el)),
          caption("Saliency: which pixels change the score of this one output pixel most. Occlusion: which places lower its probability when they are covered. Both explain one decision, not the whole network."))),
      src());
    draw();
  });
});

// ---------------------------------------------------------------------------------------------
// interv
// ---------------------------------------------------------------------------------------------
// The true labels of a window after the same rotation and mirror as warp() in w7-common.js; nearest neighbour; outside: 255.
function warpLabels(m, n, r0, c0, hh, w, deg = 0, flip = false) {
  const out = new Uint8Array(hh * w), cy = r0 + (hh - 1) / 2, cx = c0 + (w - 1) / 2, a = deg * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
  for (let i = 0; i < hh; i++) for (let j = 0; j < w; j++) {
    const yy = i - (hh - 1) / 2, xx = (flip ? w - 1 - j : j) - (w - 1) / 2;
    const ys = Math.round(ca * yy + sa * xx + cy), xs = Math.round(-sa * yy + ca * xx + cx);
    out[i * w + j] = ys < 0 || ys >= n || xs < 0 || xs >= n ? 255 : m[ys * n + xs];
  }
  return out;
}
// Where a point (row, col) of the image lands in the window after warp(): the inverse of the warp() mapping.
function warpPoint(r, c, r0, c0, hh, w, deg, flip) {
  const cy = r0 + (hh - 1) / 2, cx = c0 + (w - 1) / 2, a = deg * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a);
  const dy = r - cy, dx = c - cx, yy = ca * dy - sa * dx, xx = sa * dy + ca * dx;
  const i = yy + (hh - 1) / 2, jj = xx + (w - 1) / 2;
  return [i, flip ? w - 1 - jj : jj];
}
function iou(pred, mask) {
  const I = [0, 0, 0], U = [0, 0, 0];
  for (let i = 0; i < mask.length; i++) {
    const t = mask[i]; if (t === 255) continue;
    const p = pred[i];
    for (const c of [1, 2]) { if (p === c && t === c) I[c]++; if (p === c || t === c) U[c]++; }
  }
  const sub = U[1] ? I[1] / U[1] : 1, film = U[2] ? I[2] / U[2] : 1;
  return { sub, film, miou: (sub + film) / 2 };
}

register("interv", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadImages(), loadNets()]).then(([D, N]) => {
    w0.remove();
    const im = D.images[1], n = im.n, R0 = 190, C0 = 232, HH = 128, WW = 160, MG = 16;       // window: rows 190..317, columns 232..391
    const ROB = N.unet.rob, KEYS = ["plain", "geo", "aug"];
    const MODELS = { plain: { label: "U-Net", color: T.thread }, geo: { label: "+ rotations", color: T.warn }, aug: { label: "+ rotations + intensity", color: T.truth } };
    const DEF = { model: api.data.model || "plain", a: +(api.data.ramp ?? 0), deg: +(api.data.deg ?? 0), flip: api.data.flip === "1" };
    let st = { ...DEF }, mode = "ramp";

    // the whole image B with the ramp a * u, standardised again (as restd() in xp/prep/make_nets.py; torch.std is the unbiased one)
    const rampCache = new Map();
    const ramped = (a) => {
      if (rampCache.has(a)) return rampCache.get(a);
      const N2 = n * n, out = new Float32Array(N2); let sum = 0;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const v = im.x[i * n + j] + a * (2 * j / (n - 1) - 1); out[i * n + j] = v; sum += v; }
      const mu = sum / N2; let sq = 0; for (let i = 0; i < N2; i++) sq += (out[i] - mu) ** 2;
      const sd = Math.sqrt(sq / (N2 - 1)); for (let i = 0; i < N2; i++) out[i] = (out[i] - mu) / sd;
      rampCache.set(a, out); return out;
    };
    // The network sees the window and a margin of 16 px (0.32 nm) on each side, so that the zero padding at the window edge does not change the result.
    const inputOf = (S) => warp(ramped(S.a), n, R0 - MG, C0 - MG, HH + 2 * MG, WW + 2 * MG, S.deg, S.flip);
    const viewOf = (S) => warp(ramped(S.a), n, R0, C0, HH, WW, S.deg, S.flip);
    const keyOf = (S) => `${S.model}|${S.a}|${S.deg}|${S.flip}`;
    const cache = new Map();
    const run = (S) => {
      const k = keyOf(S); if (cache.has(k)) return cache.get(k);
      const x = inputOf(S), t0 = performance.now();
      const f = unetForward(N.unet.w[S.model], x, HH + 2 * MG, WW + 2 * MG), ms = performance.now() - t0;
      const P = f.p.d, hw = (HH + 2 * MG) * (WW + 2 * MG), W2 = WW + 2 * MG, pred = new Uint8Array(HH * WW);
      for (let i = 0; i < HH; i++) for (let j = 0; j < WW; j++) pred[i * WW + j] = argmax3(P, (i + MG) * W2 + j + MG, hw);
      const mask = warpLabels(im.mask, n, R0, C0, HH, WW, S.deg, S.flip);
      const r = { pred, ms, ...iou(pred, mask) };
      cache.set(k, r); return r;
    };

    // pictures
    const PW = 460, PH = PW * HH / WW, sc = PW / WW;
    const cv1 = pixCanvas(WW, HH, PW), cv2 = pixCanvas(WW, HH, PW);
    const rings = s("g");
    const svg2 = s("svg", { width: PW, height: PH }, rings);
    const status = h("div", { class: "xpe-status" });
    const cols = im.pos.map((p, k) => [p, im.y[k]]).filter(([, y]) => y === 0 || y === 1);
    const drawPics = (S, res) => {
      const v = viewOf(S);
      cv1.draw(v, 2.5, "gray");
      cv2.rgba((i) => {
        const g = 127.5 + 127.5 * clamp(v[i] / 2.5, -1, 1), q = res ? res.pred[i] : 0;
        if (!q) return [0.6 * g, 0.6 * g, 0.6 * g, 255];
        const c = PIX[q].rgb, a = 0.8;
        return [0.6 * g + a * (c[0] - 0.6 * g), 0.6 * g + a * (c[1] - 0.6 * g), 0.6 * g + a * (c[2] - 0.6 * g), 255];
      });
      rings.replaceChildren(...cols.map(([[r, c], y]) => {
        const [i, j] = warpPoint(r, c, R0, C0, HH, WW, S.deg, S.flip);
        if (i < -2 || j < -2 || i > HH + 1 || j > WW + 1) return null;
        return s("circle", { cx: (j + 0.5) * sc, cy: (i + 0.5) * sc, r: 5.6 * sc, fill: "none", stroke: CLS[y].color, "stroke-width": 2.2 });
      }).filter(Boolean));
    };

    // readout
    const cell = (cls) => h("div", { class: cls });
    const vS = cell("v"), vF = cell("v"), vM = cell("v"), oS = cell("o"), oF = cell("o"), oM = cell("o");
    const tbl = h("div", { class: "xpe-iou" },
      h("div", { class: "hd" }, "IoU in this window"), h("div", { class: "hd" }, "changed"), h("div", { class: "hd" }, "unchanged"),
      h("div", { class: "k", html: `<span style="color:${PIX[1].color}">●</span> substrate columns` }), vS, oS,
      h("div", { class: "k", html: `<span style="color:${PIX[2].color}">●</span> film columns` }), vF, oF,
      h("div", { class: "k" }, "mean"), vM, oM);
    const info = readout("");
    // colour of a changed value: green = within 5 % points of the unchanged window, yellow = up to 20 % points lower, red = more
    const colorOf = (v, v0) => (v0 === undefined ? T.ink : v >= v0 - 0.05 ? T.truth : v >= v0 - 0.2 ? T.warn : T.thread);
    const setIoU = (res, base) => {
      for (const [e, k] of [[vS, "sub"], [vF, "film"], [vM, "miou"]]) {
        e.textContent = res ? pct(res[k]) : "…"; e.style.color = res ? colorOf(res[k], base && base[k]) : T.muted;
      }
      oS.textContent = base ? pct(base.sub) : "…"; oF.textContent = base ? pct(base.film) : "…"; oM.textContent = base ? pct(base.miou) : "…";
      info.set(res ? `U-Net in your browser: <b>${fmt(res.ms, 0)} ms</b>` : "&nbsp;");
    };

    // chart of the stored curves (whole image B)
    const XAX = { domain: [-2, 2], label: "ramp amplitude a" };
    const ch = chart({ width: 540, height: 300, x: XAX, y: { domain: [0, 100], label: "mean IoU, image B (%)" }, margin: { t: 14, l: 72 } });
    const drawChart = () => {
      const isR = mode === "ramp", xs = isR ? ROB.ramps : ROB.angles;
      XAX.label = isR ? "ramp amplitude a" : "rotation (degrees)";
      ch.setDomain(isR ? [-2, 2] : [0, 90]);
      ch.clear();
      for (const k of KEYS) {
        const ys = (isR ? ROB[k].ramp_x : ROB[k].rot).map((e) => 100 * e[0]);
        ch.line(xs.map((x, q) => [x, ys[q]]), { stroke: MODELS[k].color, width: k === st.model ? 5 : 3, opacity: k === st.model ? 1 : 0.55 });
      }
      const xv = isR ? st.a : st.deg, ys = (isR ? ROB[st.model].ramp_x : ROB[st.model].rot).map((e) => 100 * e[0]);
      let q = 0; while (q < xs.length - 2 && xs[q + 1] < xv) q++;
      const f = clamp((xv - xs[q]) / (xs[q + 1] - xs[q]), 0, 1), yv = ys[q] + f * (ys[q + 1] - ys[q]);
      ch.ruleX(xv, { stroke: "#fff", width: 2 });
      ch.dots([[xv, yv]], { r: 9, fill: MODELS[st.model].color, stroke: "#fff", strokeWidth: 3, top: true });
    };

    // the computation: draw first, compute later, debounce
    let timer = null, ticket = 0;
    const update = () => {
      const S = { ...st }, my = ++ticket;
      const base = cache.get(keyOf({ model: S.model, a: 0, deg: 0, flip: false })), res = cache.get(keyOf(S));
      drawChart(); drawPics(S, res); setIoU(res, base);
      if (res && base) { status.textContent = ""; return; }
      status.textContent = "computing …";
      clearTimeout(timer);
      timer = setTimeout(() => requestAnimationFrame(() => setTimeout(() => {
        if (my !== ticket) return;
        const b = run({ model: S.model, a: 0, deg: 0, flip: false });
        setIoU(cache.get(keyOf(S)), b);
        setTimeout(() => {
          if (my !== ticket) return;
          const r = run(S); drawPics(S, r); setIoU(r, b); status.textContent = "";
        }, 0);
      }, 0)), 150);
    };

    const tgM = toggle({ label: "model", options: KEYS.map((k) => ({ value: k, label: MODELS[k].label, color: MODELS[k].color })), value: st.model,
      onChange: (v) => { st.model = v; update(); } });
    const slA = slider({ label: "intensity ramp", min: -2, max: 2, step: 0.25, value: st.a, digits: 2, format: (v) => (v > 0 ? "+" : "") + fmt(v, 2), onInput: (v) => { st.a = v; update(); } });
    const slR = slider({ label: "rotation", min: 0, max: 90, step: 5, value: st.deg, digits: 0, unit: "°", onInput: (v) => { st.deg = v; update(); } });
    const tgF = toggle({ options: [{ value: "no", label: "as recorded" }, { value: "yes", label: "mirror" }], value: st.flip ? "yes" : "no",
      onChange: (v) => { st.flip = v === "yes"; update(); } });
    const tgC = toggle({ options: [{ value: "ramp", label: "against ramp" }, { value: "rot", label: "against rotation" }], value: mode, onChange: (v) => { mode = v; drawChart(); } });
    const reset = button("reset", () => { st = { ...DEF, model: st.model }; slA.set(st.a, false); slR.set(st.deg, false); tgF.set(st.flip ? "yes" : "no", false); update(); });
    slA.querySelector("input").style.width = "170px"; slR.querySelector("input").style.width = "130px";
    for (const sl of [slA, slR]) sl.querySelector(".xp-slider-value").style.minWidth = "3.6em";

    el.append(
      h("div", { class: "xp-controls", style: { gap: "12px 24px", flexWrap: "nowrap" } }, tgM, slA, slR, tgF, reset),
      row(
        h("div", { class: "xp-card" },
          row(h("div", { class: "xpe-pic" }, h("div", { class: "xp-imlabel" }, "the window as the network sees it (3.2 × 2.56 nm)"), cv1),
            h("div", { class: "xpe-pic" }, h("div", { class: "xp-imlabel" }, "prediction (fill) and true columns (rings)"), stack(PW, PH, cv2, svg2))),
          legend([[PIX[1].color, "substrate column"], [PIX[2].color, "film column"]]),
          status,
          caption("The ramp is added to the whole image B: u = −1 at the left edge, +1 at the right edge. Then the image is standardised again. No atom column moves.")),
        h("div", { class: "xp-side", style: { width: "580px" } },
          h("div", { class: "xp-card" }, tbl, info),
          h("div", { class: "xp-card xpe-chartcard" }, tgC, ch.el, h("div", { style: { marginTop: "4px" } }, legend(KEYS.map((k) => [MODELS[k].color, MODELS[k].label]))),
            h("div", { class: "xp-imlabel" }, "stored results for the whole image B; dot = this setting")))),
      src());
    update();
  });
});
