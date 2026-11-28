// U-Net group (segmentation), on real data (STEM-Bank-26). The weights and the stored maps come from xp/prep/make_nets.py.
//   unet    : one window of image B (the test image) through the U-Net in the browser: the blocks of the U, their feature
//             maps, the predicted classes against the true labels.
//   metrics : pixel accuracy, IoU and Dice of one class of image B against a threshold on the stored probabilities.
import { register, T, fmt, h, s, row, col, card, controls, readout, slider, toggle, button, legend, chart } from "./core.js";
import { PIX, src, waiting, loadImages, loadNets, loadSeg, unetForward, channel, pixCanvas, crop, argmax3 } from "./w7-common.js";

if (!document.getElementById("xp-w-unet-style")) {
  document.head.append(h("style", { id: "xp-w-unet-style" }, `
.xp-ublk { cursor: pointer; }
.xp-ublk rect { fill: rgba(30,41,59,0.95); stroke: rgba(255,255,255,0.18); stroke-width: 2; }
.xp-ublk:hover rect { fill: rgba(51,65,85,0.95); }
.xp-ublk.on rect { stroke: #f43f5e; stroke-width: 5; fill: rgba(244,63,94,0.14); }
.xp-ublk .n { fill: #fff; font-size: 22px; font-weight: 700; font-family: Outfit, sans-serif; }
.xp-ublk .d { fill: #cbd5e1; font-size: 18px; font-variant-numeric: tabular-nums; }
.xp-ublk .p { fill: #94a3b8; font-size: 18px; font-variant-numeric: tabular-nums; }
.xp-usvg .lab { fill: #94a3b8; font-size: 18px; }
.xp-usvg .copy { fill: #fbbf24; font-size: 18px; font-weight: 600; }
.xp-ugrid { display: grid; grid-template-columns: repeat(4, auto); gap: 6px; }
.xp-ugrid canvas { border-radius: 4px; display: block; }
.xp-ugrid .t { font-size: 18px; color: #94a3b8; text-align: center; margin-top: 2px; }
.xp-unums { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 22px; }
.xp-unums .l { font-size: 20px; color: #94a3b8; margin-bottom: 4px; }
.xp-unums .xp-big2 { font-size: 54px; }
.xp-mnums { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px 22px; }
.xp-mnums .l { font-size: 20px; color: #94a3b8; margin-bottom: 4px; }
.xp-mrule { display: inline-flex; gap: 10px; }
.xp-mrule .xp-button.on { background: #f43f5e; color: #fff; font-weight: 700; }
.xp-mcnt { display: flex; gap: 22px; font-size: 21px; font-variant-numeric: tabular-nums; flex-wrap: wrap; }
.xp-mcnt i { display: inline-block; width: 16px; height: 16px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }
.xp-mbar { display: grid; grid-template-columns: 240px 1fr 90px; gap: 6px 12px; align-items: center; font-size: 20px; }
.xp-mbar .bar { height: 18px; min-width: 2px; border-radius: 4px; }
.xp-mbar .v { font-variant-numeric: tabular-nums; text-align: right; }
`));
}

const grayRGB = (v) => 127.5 + 127.5 * Math.max(-1, Math.min(1, v / 2.5));

// ---------------------------------------------------------------------------------------------
// unet
// ---------------------------------------------------------------------------------------------
// Receptive field (px) and step (px) after each block of the two-level U-Net: conv 3x3 adds 2 steps, pool 2x2 adds 1 step
// and doubles the step, a transposed conv 2x2 / 2 halves the step (its output sees one input unit).
function receptive() {
  let r = 1, j = 1; const out = {}, conv2 = () => { r += 4 * j; };
  out.input = r;
  conv2(); out.e1 = r; r += j; j *= 2;
  conv2(); out.e2 = r; r += j; j *= 2;
  conv2(); out.b = r; j /= 2;
  conv2(); out.d2 = r; j /= 2;
  conv2(); out.d1 = r; out.output = r;
  return out;
}
const nPar = (L) => L.W.length + L.b.length;
const sumPar = (Ls) => Ls.reduce((a, L) => a + nPar(L), 0);
const nf = (v) => v.toLocaleString("en-US").replace(/,/g, " ");

register("unet", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadImages(), loadNets()]).then(([d, N]) => {
    w0.remove();
    const net = N.unet.w.plain, im = d.images[1], n = im.n;
    const R0 = 190, C0 = 232, H = 128, W = 160, PW = 352;
    const x = crop(im.x, n, R0, C0, H, W), mk = new Uint8Array(H * W);
    for (let y = 0; y < H; y++) for (let c = 0; c < W; c++) mk[y * W + c] = im.mask[(R0 + y) * n + C0 + c];
    const rf = receptive();
    const BL = {
      input: { ch: 1, f: 1, par: 0 },
      e1: { ch: net.e1[1].b.length, f: 1, par: sumPar(net.e1) },
      e2: { ch: net.e2[1].b.length, f: 2, par: sumPar(net.e2) },
      b: { ch: net.b[1].b.length, f: 4, par: sumPar(net.b) },
      d2: { ch: net.d2[1].b.length, f: 2, par: sumPar([net.u2, ...net.d2]) },
      d1: { ch: net.d1[1].b.length, f: 1, par: sumPar([net.u1, ...net.d1]) },
      output: { ch: net.out.b.length, f: 1, par: nPar(net.out) },
    };
    const total = Object.values(BL).reduce((a, b) => a + b.par, 0);
    let sel = api.data.block && BL[api.data.block] ? api.data.block : "e1", F = null;

    // --- the U as clickable blocks
    const BW = 156, BH = 88, Y = [18, 156, 294];
    const POS = { input: [0, 0], e1: [186, 0], e2: [186, 1], b: [362, 2], d2: [538, 1], d1: [538, 0], output: [724, 0] };
    const svg = s("svg", { class: "xp-usvg", width: 880, height: 392, viewBox: "0 0 880 392" });
    svg.append(s("defs", {}, s("marker", { id: "xp-uarr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" },
      s("path", { d: "M0,0 L10,5 L0,10 z", fill: "#94a3b8" })),
      s("marker", { id: "xp-uarr2", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" },
        s("path", { d: "M0,0 L10,5 L0,10 z", fill: "#fbbf24" }))));
    const ln = (d, cls = "") => svg.append(s("path", { d, fill: "none", stroke: cls ? "#fbbf24" : "#94a3b8", "stroke-width": 3,
      "stroke-dasharray": cls ? "9 7" : null, "marker-end": `url(#${cls ? "xp-uarr2" : "xp-uarr"})` }));
    const tx = (x0, y0, str, cls = "lab", anchor = "start") => svg.append(s("text", { x: x0, y: y0, class: cls, "text-anchor": anchor }, str));
    const cx = (k) => POS[k][0] + BW / 2, top = (k) => Y[POS[k][1]], mid = (k) => top(k) + BH / 2;
    ln(`M${BW},${mid("e1")} L${POS.e1[0] - 2},${mid("e1")}`);
    ln(`M${cx("e1")},${top("e1") + BH} L${cx("e2")},${top("e2") - 2}`); tx(cx("e1") - 10, top("e1") + BH + 32, "max-pool", "lab", "end");
    ln(`M${cx("e2")},${top("e2") + BH} L${cx("e2")},${mid("b")} L${POS.b[0] - 2},${mid("b")}`); tx(cx("e2") + 10, top("e2") + BH + 32, "max-pool");
    ln(`M${POS.b[0] + BW},${mid("b")} L${cx("d2")},${mid("b")} L${cx("d2")},${top("d2") + BH + 2}`); tx(cx("d2") + 10, top("d2") + BH + 32, "up ×2");
    ln(`M${cx("d2")},${top("d2")} L${cx("d1")},${top("d1") + BH + 2}`); tx(cx("d1") + 10, top("d1") + BH + 32, "up ×2");
    ln(`M${POS.d1[0] + BW},${mid("d1")} L${POS.output[0] - 2},${mid("d1")}`);
    for (const [a, b] of [["e1", "d1"], ["e2", "d2"]]) {
      ln(`M${POS[a][0] + BW + 4},${mid(a)} L${POS[b][0] - 4},${mid(b)}`, "copy");
      tx((POS[a][0] + BW + POS[b][0]) / 2, mid(a) - 10, "copy", "copy", "middle");
    }
    tx(0, 214, "max-pool: half the"); tx(0, 236, "resolution");
    tx(0, 268, "up ×2: transposed"); tx(0, 290, "conv, double the"); tx(0, 312, "resolution");
    tx(880, 330, "total", "lab", "end"); tx(880, 354, `${nf(total)} parameters`, "lab", "end");
    const blocks = {};
    for (const k of Object.keys(POS)) {
      const b = BL[k], [x0] = POS[k], y0 = top(k);
      const g = s("g", { class: "xp-ublk" },
        s("rect", { x: x0, y: y0, width: BW, height: BH, rx: 12 }),
        s("text", { x: x0 + BW / 2, y: y0 + 26, class: "n", "text-anchor": "middle" }, k),
        s("text", { x: x0 + BW / 2, y: y0 + 52, class: "d", "text-anchor": "middle" }, `${b.ch} × ${H / b.f} × ${W / b.f}`),
        s("text", { x: x0 + BW / 2, y: y0 + 76, class: "p", "text-anchor": "middle" }, `${nf(b.par)} par.`));
      g.addEventListener("click", () => { sel = k; drawSel(); });
      svg.append(g); blocks[k] = g;
    }

    // --- the three pictures of the window
    const cvImg = pixCanvas(W, H, PW), cvPred = pixCanvas(W, H, PW), cvTrue = pixCanvas(W, H, PW);
    [cvImg, cvPred, cvTrue].forEach((c) => { c.style.borderRadius = "8px"; c.style.display = "block"; });
    cvImg.draw(x, 2.5, "gray");
    cvTrue.rgba((i) => {
      const g = grayRGB(x[i]), m = mk[i];
      if (m === 255) { const hatch = ((i % W) + Math.floor(i / W)) % 6 < 2; const v = hatch ? 90 : 0.3 * g; return [v, v, v, 255]; }
      if (m === 0) return [g, g, g, 255];
      const c = PIX[m].rgb, a = 0.75; return [g * (1 - a) + a * c[0], g * (1 - a) + a * c[1], g * (1 - a) + a * c[2], 255];
    });
    cvPred.rgba((i) => { const g = 0.45 * grayRGB(x[i]); return [g, g, g, 255]; });
    const lbl = (t) => h("div", { class: "xp-imlabel" }, t);
    const predLbl = lbl("prediction: computing …");

    // --- feature map tiles
    const tiles = h("div", { class: "xp-ugrid" }), tHead = h("div", { class: "xp-imlabel", style: { color: "#e2e8f0" } });
    const nums = h("div", { class: "xp-unums" }), cap = readout("");
    const big = (label, val, color) => h("div", {}, h("div", { class: "l", html: label }), h("div", { class: "xp-big2", style: { color }, html: val }));
    const showNums = () => {
      if (!F) { nums.replaceChildren(big("pixel accuracy", "…", "#fff"), big("forward pass", "…", T.muted), big("IoU substrate", "…", PIX[1].color), big("IoU film", "…", PIX[2].color)); return; }
      nums.replaceChildren(big("pixel accuracy", `${fmt(100 * F.acc, 1)} %`, "#fff"), big("forward pass", `${nf(Math.round(F.ms))} ms`, T.muted),
        big("IoU substrate", fmt(F.iou[1], 2), PIX[1].color), big("IoU film", fmt(F.iou[2], 2), PIX[2].color));
    };
    const CAP = {
      input: () => `The window as the network gets it: one channel, ${W} × ${H} px of 20 pm (${fmt(W * 0.02, 1)} × ${fmt(H * 0.02, 2)} nm). Substrate on the left, film on the right.`,
      e1: () => `Full resolution. The filters respond to <b>edges and bright spots</b>. Each unit sees only ${rf.e1} × ${rf.e1} px (${rf.e1 * 20} pm).`,
      e2: () => `Max-pooling halves the resolution: 40 pm per px. Each unit sees ${rf.e2} × ${rf.e2} px (${rf.e2 * 20} pm): a column and its neighbours.`,
      b: () => `The bottom: ${BL.b.ch} maps on a <b>coarse grid</b> of ${W / 4} × ${H / 4} px. Each unit sees ${rf.b} × ${rf.b} px (${fmt(rf.b * 0.02, 2)} nm): the context, but not the exact position.`,
      d2: () => `The transposed convolution doubles the resolution. The <b style="color:#fbbf24">copy</b> of e2 brings back details of 40 pm.`,
      d1: () => `Full resolution and <b>sharp again</b>: the <b style="color:#fbbf24">copy</b> of e1 brings back the exact column positions. Each unit sees ${rf.d1} × ${rf.d1} px (${fmt(rf.d1 * 0.02, 2)} nm).`,
      output: () => `A 1 × 1 convolution and softmax give <b>three probabilities at every pixel</b>. At each pixel they add up to 1.`,
    };
    const drawSel = () => {
      for (const k in blocks) blocks[k].classList.toggle("on", k === sel);
      const b = BL[sel], hh = H / b.f, ww = W / b.f;
      tHead.innerHTML = `<b>${sel}</b>: ${b.ch} map${b.ch > 1 ? "s" : ""} of ${ww} × ${hh} px, ${20 * b.f} pm per px` +
        (b.ch > 8 && sel !== "output" ? ` · the 8 with the largest variance` : "");
      cap.set(CAP[sel]());
      if (sel === "input") {
        const c = pixCanvas(W, H, 344, false); c.draw(x, 2.5, "gray"); tiles.replaceChildren(h("div", {}, c, h("div", { class: "t" }, "the image (1 channel)")));
        return;
      }
      if (!F) { tiles.replaceChildren(h("div", { class: "xp-caption" }, "computing …")); return; }
      if (sel === "output") {
        tiles.replaceChildren(...[0, 1, 2].map((k) => {
          const c = pixCanvas(W, H, 170, true); c.draw(channel(F.p, k), 1, "heat");
          return h("div", {}, c, h("div", { class: "t", html: `<span style="color:${PIX[k].color}">p(${PIX[k].short})</span>` }));
        }));
        return;
      }
      const t = F[sel], hw = t.h * t.w, vars = [];
      for (let c = 0; c < t.c; c++) {
        const a = channel(t, c); let m = 0, q = 0; for (let i = 0; i < hw; i++) { m += a[i]; q += a[i] * a[i]; }
        m /= hw; vars.push([q / hw - m * m, c]);
      }
      vars.sort((u, v) => v[0] - u[0]);
      tiles.replaceChildren(...vars.slice(0, 8).map(([, c]) => {
        const a = channel(t, c); let mx = 0; for (let i = 0; i < hw; i++) mx = Math.max(mx, a[i]);
        const cv = pixCanvas(t.w, t.h, 170, true); cv.draw(a, mx || 1, "heat"); return cv;
      }));
    };

    el.append(
      row(card(svg),
        card(tHead, h("div", { style: { height: "8px" } }), tiles)),
      h("div", { style: { height: "14px" } }),
      row(card(row(h("div", {}, lbl("image B (test image), the window"), cvImg), h("div", {}, predLbl, cvPred), h("div", {}, lbl("true labels (hatched: no label)"), cvTrue)),
        legend([[PIX[1].color, "substrate column"], [PIX[2].color, "film column"], ["#94a3b8", "background (no colour)"]])),
      h("div", { class: "xp-side", style: { width: "560px" } }, card(nums), card(cap))),
      src());
    drawSel(); showNums();

    // --- forward pass after the first paint
    requestAnimationFrame(() => setTimeout(() => {
      const t0 = performance.now(), out = unetForward(net, x, H, W), ms = performance.now() - t0, hw = H * W, P = out.p.d;
      let ok = 0, nl = 0; const I = [0, 0, 0], U = [0, 0, 0];
      for (let i = 0; i < hw; i++) {
        if (mk[i] === 255) continue;
        const k = argmax3(P, i, hw), t = mk[i]; nl++; ok += k === t;
        for (const c of [1, 2]) { if (k === c && t === c) I[c]++; if (k === c || t === c) U[c]++; }
      }
      F = { ...out, ms, acc: ok / nl, iou: [0, I[1] / U[1], I[2] / U[2]] };
      cvPred.rgba((i) => {
        const g = grayRGB(x[i]), p1 = 0.85 * P[hw + i], p2 = 0.85 * P[2 * hw + i], a = p1 + p2;
        return [g * (1 - a) + p1 * PIX[1].rgb[0] + p2 * PIX[2].rgb[0], g * (1 - a) + p1 * PIX[1].rgb[1] + p2 * PIX[2].rgb[1],
          g * (1 - a) + p1 * PIX[1].rgb[2] + p2 * PIX[2].rgb[2], 255];
      });
      predLbl.textContent = "prediction (colour strength = probability)";
      drawSel(); showNums();
    }, 30));
  });
});

// ---------------------------------------------------------------------------------------------
// metrics
// ---------------------------------------------------------------------------------------------
register("metrics", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadImages(), loadNets(), loadSeg()]).then(([d, N, S]) => {
    w0.remove();
    const im = d.images[1], n = im.n, hw = n * n, P = S.prob_plain, mask = im.mask, ref = N.unet.w.plain.scores;
    const R0 = 123, C0 = 200, WN = 256, SZ = 540;
    let cls = api.data.cls === "substrate" ? 1 : 2, rule = "argmax", t = 0.5;
    // Labelled pixels; histograms of the stored probability (u1) of each class for the pixels with and without that class.
    const lab = []; for (let i = 0; i < hw; i++) if (mask[i] !== 255) lab.push(i);
    const NL = lab.length;
    const hist = [null, 0, 0].map((_, c) => {
      if (!c) return null;
      const pos = new Float64Array(256), neg = new Float64Array(256);
      for (const i of lab) (mask[i] === c ? pos : neg)[P[c * hw + i]]++;
      // cumulative from the top: count of pixels with u1 value >= v
      for (let v = 254; v >= 0; v--) { pos[v] += pos[v + 1]; neg[v] += neg[v + 1]; }
      return { pos, neg, npos: pos[0], nneg: neg[0] };
    });
    const am = new Uint8Array(hw); for (let i = 0; i < hw; i++) am[i] = mask[i] === 255 ? 255 : argmax3(P, i, hw);
    let acc3 = 0; for (const i of lab) acc3 += am[i] === mask[i]; acc3 /= NL;
    const level = (tt) => Math.ceil(tt * 255 - 1e-9);                           // p >= t  <=>  u1 >= ceil(255 t)
    const predOf = (c) => rule === "nothing" ? () => false : rule === "argmax" ? (i) => am[i] === c : ((L) => (i) => P[c * hw + i] >= L)(level(t));
    function counts(c, rl = rule, tt = t) {
      const H = hist[c];
      if (rl === "nothing") return { TP: 0, FP: 0, FN: H.npos, TN: H.nneg };
      if (rl === "thr") { const L = level(tt); const TP = H.pos[L], FP = H.neg[L]; return { TP, FP, FN: H.npos - TP, TN: H.nneg - FP }; }
      let TP = 0, FP = 0; for (const i of lab) if (am[i] === c) { if (mask[i] === c) TP++; else FP++; }
      return { TP, FP, FN: H.npos - TP, TN: H.nneg - FP };
    }
    const scoresOf = (k) => ({ ...k, acc: (k.TP + k.TN) / NL, iou: k.TP / (k.TP + k.FP + k.FN), dice: 2 * k.TP / (2 * k.TP + k.FP + k.FN),
      prec: k.TP + k.FP ? k.TP / (k.TP + k.FP) : NaN, rec: k.TP / (k.TP + k.FN) });
    const TS = Array.from({ length: 49 }, (_, q) => 0.02 + 0.02 * q);
    const curves = [null, 1, 2].map((c) => c && TS.map((tt) => scoresOf(counts(c, "thr", tt))));
    const CA = T.data, CI = T.violet, CD = T.pink;

    // --- the window
    const xw = crop(im.x, n, R0, C0, WN, WN), cv = pixCanvas(WN, WN, SZ);
    cv.style.borderRadius = "10px"; cv.style.display = "block";
    const COL = { TP: [52, 211, 153], FP: [244, 63, 94], FN: [251, 191, 36] };
    const drawImg = () => {
      const pr = predOf(cls);
      cv.rgba((q) => {
        const y = Math.floor(q / WN), xx = q % WN, i = (R0 + y) * n + C0 + xx, g = grayRGB(xw[q]), m = mask[i];
        if (m === 255) { const v = ((xx + y) % 6 < 2) ? 70 : 0.3 * g; return [v, v, v, 255]; }
        const p = pr(i), tr = m === cls, c = p && tr ? COL.TP : p ? COL.FP : tr ? COL.FN : null;
        if (!c) return [g, g, g, 255];
        return [0.15 * g + 0.85 * c[0], 0.15 * g + 0.85 * c[1], 0.15 * g + 0.85 * c[2], 255];
      });
    };

    // --- numbers
    const nums = h("div", { class: "xp-mnums" }), small = readout(""), cnt = h("div", { class: "xp-mcnt" }), bars = h("div", { class: "xp-mbar" });
    const big = (label, val, color) => h("div", {}, h("div", { class: "l", html: label }), h("div", { class: "xp-big2", style: { color }, html: val }));
    const ch = chart({ width: 1010, height: 255, x: { domain: [0, 1], label: "threshold t: a pixel gets the class when p(class) ≥ t", ticks: [0, 0.2, 0.4, 0.6, 0.8, 1] },
      y: { domain: [0, 1], label: "score", ticks: [0, 0.25, 0.5, 0.75, 1] }, margin: { t: 14, r: 150, b: 58 } });
    const ruleBtns = {};
    const sl = slider({ label: "threshold t", min: 0.02, max: 0.98, step: 0.01, value: t, digits: 2,
      onInput: (v) => { t = v; rule = "thr"; schedule(); } });
    let pend = false;
    const schedule = () => { if (pend) return; pend = true; requestAnimationFrame(() => { pend = false; draw(); }); };
    const draw = () => {
      for (const k in ruleBtns) ruleBtns[k].classList.toggle("on", k === rule);
      const sc = scoresOf(counts(cls)), nothing = scoresOf(counts(cls, "nothing")), C = PIX[cls];
      nums.replaceChildren(big("pixel accuracy", fmt(sc.acc, 3), CA), big("IoU", fmt(sc.iou, 3), CI), big("Dice", fmt(sc.dice, 3), CD));
      const ruleTxt = rule === "argmax" ? "rule: argmax (the class with the largest probability)" : rule === "nothing" ? "rule: predict nothing" : `rule: p(${C.short}) ≥ ${fmt(t, 2)}`;
      small.set(`<span style="color:${C.color}"><b style="color:${C.color}">${C.label}</b></span> · ${ruleTxt}<br>precision <b>${fmt(sc.prec, 3)}</b> · recall <b>${fmt(sc.rec, 3)}</b>` +
        (rule === "argmax" ? ` · <span style="color:#94a3b8">accuracy of all 3 classes: ${fmt(acc3, 3)}</span>` : ""));
      cnt.replaceChildren(...[["TP", T.truth], ["FP", T.thread], ["FN", T.warn], ["TN", "#475569"]].map(([k, c]) =>
        h("span", {}, h("i", { style: { background: c } }), `${k} ${nf(sc[k])}`)));
      const bar = (label, v, c) => [h("div", {}, label), h("div", {}, h("div", { class: "bar", style: { width: `${100 * v}%`, background: c } })), h("div", { class: "v" }, fmt(v, 3))];
      bars.replaceChildren(...bar("accuracy: this rule", sc.acc, CA), ...bar("predict nothing", nothing.acc, T.faint),
        ...bar("IoU: this rule", sc.iou, CI), ...bar("predict nothing", nothing.iou, T.faint));
      ch.clear();
      const cu = curves[cls];
      ch.line(TS.map((tt, q) => [tt, cu[q].acc]), { stroke: CA, width: 4 });
      ch.line(TS.map((tt, q) => [tt, cu[q].iou]), { stroke: CI, width: 4 });
      ch.line(TS.map((tt, q) => [tt, cu[q].dice]), { stroke: CD, width: 4 });
      const last = cu[cu.length - 1], X1 = ch.x(1) + 10;
      [["accuracy", last.acc, CA], ["IoU", last.iou, CI], ["Dice", last.dice, CD]].sort((a, b) => b[1] - a[1]).forEach(([nm, v, c], q, arr) => {
        let yy = ch.y(v); if (q > 0) yy = Math.max(yy, arr[q - 1].yy + 24); arr[q].yy = yy;
        ch.gTop.append(s("text", { x: X1, y: yy + 6, fill: c, "font-size": 20, class: "xp-ctext" }, nm));
      });
      if (rule === "thr") {
        ch.ruleX(t, { stroke: T.thread, width: 3, dash: null });
        ch.dots([[t, sc.acc], [t, sc.iou], [t, sc.dice]].map((p) => p), { r: 8, fill: T.thread, stroke: "#fff", strokeWidth: 2, top: true });
      } else {
        for (const [v, c] of [[sc.acc, CA], [sc.iou, CI], [sc.dice, CD]]) ch.ruleY(v, { stroke: c, width: 2, dash: "6 6" });
        ch.note(rule === "argmax" ? "dashed: argmax rule" : "dashed: predict nothing", { corner: "bl", fill: T.muted, size: 18 });
      }
      drawImg();
    };
    const rb = (key, label) => { const b = button(label, () => { rule = key; draw(); }); ruleBtns[key] = b; return b; };
    el.append(
      controls(
        toggle({ label: "class", options: [{ value: 2, label: "film column", color: PIX[2].color }, { value: 1, label: "substrate column", color: PIX[1].color }], value: cls,
          onChange: (v) => { cls = v; draw(); } }),
        sl, h("span", { class: "xp-mrule" }, rb("nothing", "predict nothing"), rb("argmax", "argmax"))),
      row(card(h("div", { class: "xp-imlabel" }, `image B (test image), window of ${WN} × ${WN} px (${fmt(WN * 0.02, 2)} nm)`), cv,
        legend([[T.truth, "true positive"], [T.thread, "false positive"], [T.warn, "false negative"]]),
        h("div", { class: "xp-imlabel", style: { marginTop: "2px" } }, "no colour: true negative · hatched: no label (not counted)")),
      col(card(nums, small, h("div", { style: { height: "6px" } }), cnt, h("div", { style: { height: "8px" } }), bars),
        card(ch.el, legend([[CA, "accuracy = (TP + TN) / all"], [CI, "IoU = TP / (TP + FP + FN)"], [CD, "Dice = 2 TP / (2 TP + FP + FN)"]])))),
      h("div", { class: "xp-caption", html: `The numbers count all ${nf(NL)} labelled pixels of image B; the picture shows only a window. Accuracy counts the true negatives (TN), IoU and Dice do not.` }),
      src());
    draw();
    // development check against the scores of xp/prep/make_nets.py
    const s1 = scoresOf(counts(1, "argmax")), s2 = scoresOf(counts(2, "argmax"));
    console.debug(`metrics check: acc ${acc3.toFixed(4)} / ${ref.acc.toFixed(4)}; IoU sub ${s1.iou.toFixed(4)} / ${ref.iou_sub.toFixed(4)}; IoU film ${s2.iou.toFixed(4)} / ${ref.iou_film.toFixed(4)}; ` +
      `nothing acc sub ${scoresOf(counts(1, "nothing")).acc.toFixed(4)}, film ${scoresOf(counts(2, "nothing")).acc.toFixed(4)}`);
  });
});
