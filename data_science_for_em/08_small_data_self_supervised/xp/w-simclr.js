// SimCLR explainer (Week 8), on real unlabelled data (STEM-Bank-26). Weights: xp/prep/make_nets.py (nets.json: simclr, random).
//   simclr : find the partner. 8 candidates of the unlabelled pool, two random views each (rotation, mirror, shift, the views
//            of the training run). The encoder + projector run in the browser; the 16 x 16 matrix of cosine similarities of z;
//            for one view the softmax over the other 15 views and its loss -ln p(partner) (NT-Xent, temperature tau).
import { register, T, fmt, rng, h, s, controls, caption, readout, slider, toggle, button } from "./core.js";
import { src, waiting, loadNets, smoothed, cutPatch, pixCanvas, conv3, maxpool2, tensor } from "./w8-common.js";
import { loadData } from "./data.js";

if (!document.getElementById("xp-w-simclr-style")) {
  document.head.append(h("style", { id: "xp-w-simclr-style" }, `
.xps-views { display: grid; grid-template-columns: repeat(8, 54px); gap: 4px; }
.xps-views canvas { image-rendering: pixelated; border-radius: 5px; border: 3px solid #334155; box-sizing: content-box; display: block; cursor: pointer; }
.xps-views canvas.on { outline: 3px solid #fff; outline-offset: 2px; }
.xps-views .num { font-size: 20px; font-weight: 700; text-align: center; line-height: 1.1; }
.xps-rowlab { font-size: 20px; color: #94a3b8; margin: 8px 0 4px 0; }
.xps-mat text { font-size: 20px; font-variant-numeric: tabular-nums; }
.xps-mat .cell { cursor: pointer; }
.xps-bars text { font-size: 20px; font-variant-numeric: tabular-nums; }
.xps-thumbs { display: grid; gap: 2px; }
.xps-thumbs canvas { image-rendering: pixelated; border-radius: 3px; border: 2px solid #334155; box-sizing: content-box; display: block; }
.xps-thumbs .lb { font-size: 20px; text-align: center; line-height: 1.2; }
.xps-big { font-family: Outfit, sans-serif; font-size: 54px; font-weight: 800; line-height: 1.05; font-variant-numeric: tabular-nums; }
.xps-kv { display: grid; grid-template-columns: auto auto; gap: 2px 16px; font-size: 22px; line-height: 1.35; font-variant-numeric: tabular-nums; align-items: baseline; }
.xps-kv b { font-size: 28px; }
.xps-eq { font-size: 22px; line-height: 1.5; font-variant-numeric: tabular-nums; }
`));
}

const NC = 8, NV = 2 * NC, VPX = 48;                        // candidates, views, screen size of a view (3 x 16 px)
// one colour for each candidate (identity only; red is kept for the partner, the class colours are not used)
const CAND = ["#22d3ee", "#a3e635", "#facc15", "#f472b6", "#a78bfa", "#2dd4bf", "#fdba74", "#e2e8f0"];
const SRC_POOL = "Data: unlabelled ADF-STEM images of an Sr–Fe oxide film on LaAlO₃, GdScO₃ and LSAT; STEM-Bank-26 (Hollyer &amp; Stach 2026), CC BY 4.0.";
const vname = (i) => `${i < NC ? "a" : "b"}${(i % NC) + 1}`;
const partnerOf = (i) => (i + NC) % NV;
const f2 = (v) => fmt(v, 2).replace("-", "−");                     // a true minus sign

// Colour of a similarity t in [-1, 1]: negative = blue, 0 = dark, positive = the "heat" colours of the deck.
const simColor = (t) => {
  t = Math.max(-1, Math.min(1, t));
  const c = t >= 0 ? [15 + 240 * Math.min(1, 1.6 * t), 23 + 215 * t * t, 42 + 60 * t * t * t] : [15 + 44 * -t, 23 + 107 * -t, 42 + 204 * -t];
  return `rgb(${c.map(Math.round).join(",")})`;
};

// The pool crops (standardised and smoothed once for all mounts) and the list of all candidates [crop, row, col].
let poolP = null;
function loadPool() {
  if (!poolP) poolP = loadData("pool").then((P) => {
    const crops = P.crops.map((c) => {
      const n = c.n, x = new Float32Array(n * n);
      for (let i = 0; i < n * n; i++) x[i] = (c.img[i] - 127.5) / 127.5 * 4;
      const im = { n, x }; smoothed(im);
      return { n, xs: im.xs, pos: c.pos, specimen: c.specimen };
    });
    const all = [];
    crops.forEach((c, q) => { for (let k = 0; k < c.pos.length / 2; k++) all.push([q, c.pos[2 * k], c.pos[2 * k + 1]]); });
    return { crops, all, nImages: P.n_images, nCand: P.n_candidates };
  });
  return poolP;
}

// The encoder (conv 3x3 1->16, pool, conv 16->32, pool, conv 32->64, global average -> h, 64 numbers) and the projector
// z = l2(relu(l1(h))) (32 numbers), as Encoder and Projector in xp/prep/small8.py. Linear weights are (out, in), row-major.
function linear(L, x, relu) {
  const dout = L.b.length, din = x.length, o = new Float64Array(dout);
  for (let j = 0; j < dout; j++) { let v = L.b[j]; for (let i = 0; i < din; i++) v += L.W[j * din + i] * x[i]; o[j] = relu && v < 0 ? 0 : v; }
  return o;
}
function embed(net, z) {
  const x = tensor(1, 16, 16, Float32Array.from(z));
  const a3 = conv3(maxpool2(conv3(maxpool2(conv3(x, net.c1)), net.c2)), net.c3), hw = a3.h * a3.w;
  const hv = new Float64Array(a3.c);
  for (let c = 0; c < a3.c; c++) { let sum = 0; for (let p = 0; p < hw; p++) sum += a3.d[c * hw + p]; hv[c] = sum / hw; }
  return { h: hv, z: linear(net.l2, linear(net.l1, hv, true), false) };
}
const cosine = (a, b) => {
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
  return ab / (Math.sqrt(aa * bb) || 1);
};

// The NT-Xent numbers of a similarity matrix S (NV x NV) at temperature tau.
function ntxent(S, tau) {
  const rows = [];
  for (let i = 0; i < NV; i++) {
    let m = -Infinity;
    for (let k = 0; k < NV; k++) if (k !== i) m = Math.max(m, S[i][k] / tau);
    const p = new Array(NV).fill(0); let sum = 0;
    for (let k = 0; k < NV; k++) if (k !== i) { p[k] = Math.exp(S[i][k] / tau - m); sum += p[k]; }
    for (let k = 0; k < NV; k++) p[k] /= sum;
    const j = partnerOf(i);
    let best = -1, bs = -Infinity;
    for (let k = 0; k < NV; k++) if (k !== i && S[i][k] > bs) { bs = S[i][k]; best = k; }
    const rank = 1 + [...Array(NV).keys()].filter((k) => k !== i && S[i][k] > S[i][j]).length;
    rows.push({ p, loss: -Math.log(p[j]), best, rank });
  }
  let sp = 0, sn = 0, nn = 0;
  for (let i = 0; i < NV; i++) for (let k = 0; k < NV; k++) {
    if (k === i) continue;
    if (k === partnerOf(i)) sp += S[i][k]; else { sn += S[i][k]; nn++; }
  }
  return { rows, loss: rows.reduce((a, r) => a + r.loss, 0) / NV, hits: rows.filter((r, i) => r.best === partnerOf(i)).length,
    simP: sp / NV, simN: sn / nn };
}

register("simclr", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadPool(), loadNets()]).then(([P, N]) => {
    w0.remove();
    if (!N.random || !N.simclr || !P.all.length) {
      el.append(h("div", { class: "xp-missing" }, "simclr: nets.json needs the keys “simclr” and “random”, pool.json needs candidates."));
      return;
    }
    const NETS = { random: N.random, simclr: N.simclr };
    let enc = api.data.enc === "simclr" ? "simclr" : "random";
    let tau = Math.min(1, Math.max(0.05, +(api.data.tau ?? 0.2) || 0.2));
    let cSeed = Math.max(1, Math.round(+(api.data.seed ?? 1) || 1)), vSeed = 1;
    let sel = Math.min(NV - 1, Math.max(0, Math.round(+(api.data.sel ?? 0) || 0)));
    let cands = [], views = [], Z = {}, S = {};

    const drawCands = () => {
      const R = rng(7919 * cSeed + 17), picked = new Set();
      cands = [];
      while (cands.length < NC) {
        const q = Math.floor(R.u() * P.all.length);
        if (picked.has(q)) continue;
        picked.add(q); cands.push(P.all[q]);
      }
    };
    // two views of each candidate: rotation 0..360 degrees, mirror with p = 0.5, shift +-1 sample in y and x (as geo_params with
    // rot = 360, flip, shift = 1); cut from the smoothed crop and standardised (as Cutter.cut)
    const makeViews = () => {
      const R = rng(104729 * cSeed + 31 * vSeed + 5);
      views = new Array(NV);
      for (const half of [0, 1]) cands.forEach(([q, py, px], c) => {
        const deg = 360 * R.u(), flip = R.u() < 0.5, dy = 2 * R.u() - 1, dx = 2 * R.u() - 1, cr = P.crops[q];
        views[half * NC + c] = { z: cutPatch(cr.xs, cr.n, py, px, deg, dy, dx, flip), deg, flip, dy, dx, cand: c };
      });
      Z = {}; S = {};
    };
    const simOf = (e) => {
      if (!S[e]) {
        Z[e] = views.map((v) => embed(NETS[e], v.z).z);
        S[e] = Z[e].map((a) => Z[e].map((b) => cosine(a, b)));
      }
      return S[e];
    };

    // left: the 16 views
    const vcv = Array.from({ length: NV }, (_, i) => {
      const c = pixCanvas(16, 16, VPX, true);
      c.addEventListener("pointerenter", () => select(i));
      c.addEventListener("click", () => select(i));
      return c;
    });
    const nums = Array.from({ length: NC }, (_, c) => h("div", { class: "num", style: { color: CAND[c] } }, String(c + 1)));
    const viewsBox = h("div", {},
      h("div", { class: "xps-views" }, nums),
      h("div", { class: "xps-rowlab" }, "view a"), h("div", { class: "xps-views" }, vcv.slice(0, NC)),
      h("div", { class: "xps-rowlab" }, "view b"), h("div", { class: "xps-views" }, vcv.slice(NC)));
    const readL = h("div", {});

    // centre: the similarity matrix
    const CS = 28, ML = 40, MT = 30, MW = ML + NV * CS, CBX = MW + 16;
    const mat = s("svg", { class: "xps-mat", width: CBX + 72, height: MT + NV * CS + 8 });
    const cells = [], gOut = s("g"), gSel = s("g");
    const rowLab = [], colLab = [];
    for (let i = 0; i < NV; i++) {
      const cr = [];
      for (let k = 0; k < NV; k++) {
        const r = s("rect", { x: ML + k * CS, y: MT + i * CS, width: CS - 1, height: CS - 1, class: "cell" });
        r.addEventListener("pointerenter", () => select(i));
        r.addEventListener("click", () => select(i));
        mat.append(r); cr.push(r);
      }
      cells.push(cr);
      rowLab.push(s("text", { x: ML - 8, y: MT + i * CS + CS / 2 + 7, "text-anchor": "end", fill: CAND[i % NC] }, vname(i)));
      colLab.push(s("text", { x: ML + i * CS + CS / 2, y: MT - 8, "text-anchor": "middle", fill: CAND[i % NC] }, vname(i)));
    }
    mat.append(...rowLab, ...colLab, gOut, gSel);
    for (let i = 0; i < NV; i++) {                                  // the partner cells: two off-diagonals
      const k = partnerOf(i);
      gOut.append(s("rect", { x: ML + k * CS + 1, y: MT + i * CS + 1, width: CS - 3, height: CS - 3, fill: "none", stroke: T.thread, "stroke-width": 3, "pointer-events": "none" }));
    }
    const selRect = s("rect", { x: ML - 3, width: NV * CS + 5, height: CS + 5, fill: "none", stroke: "#fff", "stroke-width": 2.5, rx: 4, "pointer-events": "none" });
    gSel.append(selRect);
    // colour bar -1 .. 1
    const CBH = NV * CS, defs = s("defs"), gid = `xps-grad-${Math.random().toString(36).slice(2, 8)}`;
    const grad = s("linearGradient", { id: gid, x1: 0, y1: 1, x2: 0, y2: 0 });
    for (let q = 0; q <= 20; q++) grad.append(s("stop", { offset: q / 20, "stop-color": simColor(-1 + q / 10) }));
    defs.append(grad); mat.append(defs);
    mat.append(s("rect", { x: CBX, y: MT, width: 18, height: CBH, fill: `url(#${gid})`, rx: 3 }));
    for (const v of [-1, -0.5, 0, 0.5, 1]) {
      const y = MT + CBH * (1 - (v + 1) / 2);
      mat.append(s("text", { x: CBX + 26, y: y + 7, fill: T.muted }, v > 0 ? `+${v}` : v < 0 ? `−${-v}` : "0"));
    }

    // right: the softmax of the selected view
    const BW = 36, BX = 46, BH = 250, BT = 34, BAR = s("svg", { class: "xps-bars", width: BX + 15 * BW + 6, height: BT + BH + 6 });
    const thumbs = Array.from({ length: NV - 1 }, () => pixCanvas(16, 16, 30, true));
    const tlab = Array.from({ length: NV - 1 }, () => h("div", { class: "lb" }));
    const thumbBox = h("div", { class: "xps-thumbs", style: { gridTemplateColumns: `repeat(15, ${BW - 2}px)`, marginLeft: `${BX}px` } },
      thumbs.map((c, q) => h("div", {}, c)), tlab);
    const head = h("div", { class: "xp-imlabel", style: { color: T.ink } });
    const sub = h("div", { class: "xp-imlabel" }, "softmax p over the other 15 views (red = partner)");
    const eq = h("div", { class: "xps-eq" });

    const drawViews = () => {
      views.forEach((v, i) => {
        vcv[i].draw(v.z, 2.5, "gray");
        vcv[i].style.borderColor = CAND[v.cand];
        vcv[i].classList.toggle("on", i === sel);
      });
    };
    const drawMatrix = (Sm) => {
      for (let i = 0; i < NV; i++) for (let k = 0; k < NV; k++)
        cells[i][k].setAttribute("fill", i === k ? "#334155" : simColor(Sm[i][k]));
      selRect.setAttribute("y", MT + sel * CS - 3);
      rowLab.forEach((t, i) => t.setAttribute("font-weight", i === sel ? 800 : 400));
    };
    const drawBars = (Sm, X) => {
      const r = X.rows[sel], j = partnerOf(sel), others = [...Array(NV).keys()].filter((k) => k !== sel);
      BAR.replaceChildren();
      const yOf = (p) => BT + BH * (1 - p);
      for (const v of [0, 0.25, 0.5, 0.75, 1]) {
        BAR.append(s("line", { x1: BX, x2: BX + 15 * BW, y1: yOf(v), y2: yOf(v), stroke: T.grid }));
        if (v === 0 || v === 0.5 || v === 1) BAR.append(s("text", { x: BX - 8, y: yOf(v) + 7, "text-anchor": "end", fill: T.muted }, String(v)));
      }
      others.forEach((k, q) => {
        const p = r.p[k], x = BX + q * BW + 3, isP = k === j;
        BAR.append(s("rect", { x, y: yOf(p), width: BW - 6, height: Math.max(0.5, BH * p), rx: 2, fill: isP ? T.thread : "#94a3b8", opacity: isP ? 1 : 0.75 }));
        if (isP) BAR.append(s("text", { x: x + (BW - 6) / 2, y: Math.max(BT - 8, yOf(p) - 8), "text-anchor": p > 0.8 && q > 11 ? "end" : "middle", fill: T.thread, "font-weight": 700 }, fmt(p, 2)));
        thumbs[q].draw(views[k].z, 2.5, "gray");
        thumbs[q].style.borderColor = CAND[views[k].cand];
        tlab[q].textContent = vname(k);
        tlab[q].style.color = isP ? T.thread : CAND[views[k].cand];
        tlab[q].style.fontWeight = isP ? 800 : 400;
      });
      BAR.append(s("line", { x1: BX, x2: BX + 15 * BW, y1: yOf(0), y2: yOf(0), stroke: T.axis, "stroke-width": 1.5 }));
      head.innerHTML = `view <b style="color:${CAND[sel % NC]}">${vname(sel)}</b>: which of the other 15 views is its partner ` +
        `<b style="color:${T.thread}">${vname(j)}</b>?`;
      const ok = r.best === j;
      eq.innerHTML = `p<sub>k</sub> = exp(s<sub>ik</sub>/τ) / Σ<sub>k≠i</sub> exp(s<sub>ik</sub>/τ) &nbsp; with τ = ${fmt(tau, 2)}<br>` +
        `similarity to the partner s = <b>${f2(Sm[sel][j])}</b>; ` +
        (ok ? `<span style="color:${T.truth};font-weight:700">best match</span>` : `<span style="color:${T.warn};font-weight:700">rank ${r.rank} of 15</span>`) +
        `<br>loss of this view = −ln p<sub>partner</sub> = <b style="font-size:30px">${fmt(r.loss, 2)}</b>`;
    };
    const drawRead = (X) => {
      const chance = Math.log(NV - 1);
      readL.innerHTML =
        `<div class="xp-imlabel">mean loss over the 16 views</div>` +
        `<div><span class="xps-big">${fmt(X.loss, 2)}</span>` +
        ` <span style="font-size:22px;color:${T.muted}">chance level ln 15 = ${fmt(chance, 2)}</span></div>` +
        `<div class="xps-kv"><span>partner = best match</span><span><b>${X.hits}</b> of ${NV} views</span>` +
        `<span>mean similarity, partners</span><b style="color:${T.thread}">${fmt(X.simP, 2)}</b>` +
        `<span>mean similarity, other pairs</span><b>${f2(X.simN)}</b></div>`;
    };
    let X = null;
    const draw = () => {
      const Sm = simOf(enc);
      X = ntxent(Sm, tau);
      drawViews(); drawMatrix(Sm); drawBars(Sm, X); drawRead(X);
    };
    function select(i) { if (i === sel) return; sel = i; if (X) { drawViews(); drawMatrix(S[enc]); drawBars(S[enc], X); } }

    const tEnc = toggle({ label: "encoder", options: [{ value: "random", label: "random weights", color: T.warn }, { value: "simclr", label: "trained with SimCLR", color: T.truth }],
      value: enc, onChange: (v) => { enc = v; draw(); } });
    const sTau = slider({ label: "temperature τ", min: 0.05, max: 1, step: 0.01, value: tau, digits: 2, onInput: (v) => { tau = v; draw(); } });
    sTau.querySelector(".xp-slider-value").style.minWidth = "3em";
    sTau.querySelector("input").style.width = "240px";
    const bViews = button("new views", () => { vSeed++; makeViews(); draw(); });
    const bCands = button("new candidates", () => { cSeed++; vSeed = 1; drawCands(); makeViews(); draw(); });

    el.append(
      controls(tEnc, sTau, bViews, bCands),
      h("div", { class: "xp-row" },
        h("div", { class: "xp-card", style: { width: "500px" } },
          h("div", { class: "xp-imlabel" }, "8 candidates of the unlabelled pool, two random views each (rotation, mirror, shift)"),
          viewsBox, h("div", { style: { height: "14px" } }), readL),
        h("div", { class: "xp-card" },
          h("div", { class: "xp-imlabel" }, "cosine similarity s of the 16 views (z); red frame = partner"), mat),
        h("div", { class: "xp-card", style: { width: "632px" } }, head, sub, BAR, thumbBox, h("div", { style: { height: "8px" } }), eq)),
      caption("Each row is one classification with 15 choices: which view comes from the same patch? The loss is low only when the partner stands out."),
      src(SRC_POOL));
    drawCands(); makeViews(); draw();
    // for tests: the state of the widget
    el.__simclr = () => ({ enc, tau, cSeed, vSeed, cands, views: views.map((v) => Array.from(v.z)), z: Z, S, X });
  }).catch((err) => { console.error(err); el.append(h("div", { class: "xp-missing" }, `simclr: ${err.message}`)); });
});
