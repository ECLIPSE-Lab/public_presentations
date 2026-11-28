// Convolution group (Act 1), on real data (STEM-Bank-26, image B).
//   conv : one small kernel slides over a window of image B. The middle card shows the arithmetic at the red frame
//          (image values x weights, sum + bias = output); the right card shows the output map of the whole window.
//   rf   : the receptive field of a stack of 3 x 3 convolutions, pooling and upsampling layers, drawn on image B, and
//          the effective receptive field of the trained U-Net (mean gradient saliency, xp/data/seg.json).
import { register, T, fmt, h, s, row, col, card, controls, caption, readout, slider, toggle, button } from "./core.js";
import { GRID, PIX, src, waiting, loadImages, loadNets, loadSeg, crop, pixCanvas, stack, unetForward } from "./w7-common.js";

if (!document.getElementById("xp-w-conv-style")) {
  document.head.append(h("style", { id: "xp-w-conv-style" }, `
.xp-cg { display: grid; grid-template-columns: repeat(3, 64px); gap: 3px; }
.xp-cg div { height: 52px; display: flex; align-items: center; justify-content: center; border-radius: 6px;
  font-size: 20px; font-variant-numeric: tabular-nums; color: #fff; font-weight: 600; }
.xp-cg div.pad { color: #64748b; font-weight: 400; border: 1px dashed #334155; }
.xp-op { font-size: 34px; color: #94a3b8; align-self: center; padding: 0 6px; }
.xp-sumtbl { font-size: 23px; font-variant-numeric: tabular-nums; border-collapse: collapse; }
.xp-sumtbl td { padding: 2px 8px; }
.xp-sumtbl td:last-child { text-align: right; color: #fff; font-weight: 600; }
.xp-sumtbl td:first-child { color: #94a3b8; }
.xp-dim { opacity: 0.4; }
.xp-layers { border-collapse: collapse; font-size: 20px; font-variant-numeric: tabular-nums; }
.xp-layers td, .xp-layers th { padding: 1px 10px; text-align: right; white-space: nowrap; }
.xp-layers th { color: #94a3b8; font-weight: 500; font-size: 18px; border-bottom: 1px solid rgba(255,255,255,0.12); }
.xp-layers td:first-child, .xp-layers th:first-child { text-align: left; }
.xp-layers tr.last td { color: #fff; font-weight: 700; }
.xp-lchip { display: inline-block; padding: 1px 12px; border-radius: 999px; font-size: 19px; color: #0b0f19; font-weight: 600; }
.xp-btnrow { display: flex; gap: 10px; flex-wrap: wrap; }
`));
}

// Format a count with a narrow no-break space between groups of three digits: 14 400.
const count = (n) => Math.round(n).toLocaleString("en-US").replace(/,/g, "\u202f");
// Blue - dark - red, as pixCanvas(..., "div") draws it.
function divRGB(v, lim) {
  const t = Math.max(-1, Math.min(1, v / (lim || 1)));
  return t >= 0 ? [15 + 229 * t, 23 + 40 * t, 42 + 52 * t] : [15 + 44 * -t, 23 + 107 * -t, 42 + 204 * -t];
}
const css = (c) => `rgb(${c.map((v) => Math.round(v)).join(",")})`;
const quantile = (a, q) => { const b = Float32Array.from(a).sort(); return b[Math.min(b.length - 1, Math.floor(q * (b.length - 1)))]; };
const unfocus = () => setTimeout(() => document.activeElement && document.activeElement.blur && document.activeElement.blur(), 0);

// Gray values of a window for display: the 1st..99th percentile mapped to black..white.
function grayOf(w) {
  const lo = quantile(w, 0.01), hi = quantile(w, 0.99), m = (lo + hi) / 2, out = new Float32Array(w.length);
  for (let i = 0; i < w.length; i++) out[i] = w[i] - m;
  return { v: out, lim: (hi - lo) / 2 };
}

// ---------------------------------------------------------------------------------------------
// conv
// ---------------------------------------------------------------------------------------------
function gaussTemplate(k = 9, sigma = 3.5) {
  const c = (k - 1) / 2, w = new Float64Array(k * k);
  for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) w[i * k + j] = Math.exp(-((i - c) ** 2 + (j - c) ** 2) / (2 * sigma * sigma));
  let m = 0; for (const v of w) m += v / w.length;
  let n2 = 0; for (let i = 0; i < w.length; i++) { w[i] -= m; n2 += w[i] * w[i]; }
  const nn = Math.sqrt(n2); for (let i = 0; i < w.length; i++) w[i] /= nn;
  return w;
}
const KERNELS = {
  mean: { label: "mean 3 × 3", k: 3, w: new Array(9).fill(1 / 9), b: 0,
    cap: "The mean kernel gives the same weight to all 9 pixels. The output is a smoothed copy of the image: less noise, softer columns." },
  sx: { label: "edge: left to right", k: 3, w: [-1, 0, 1, -2, 0, 2, -1, 0, 1], b: 0,
    cap: "The output is large (red) where the intensity rises from left to right, and negative (blue) where it falls. Each column gives a blue-red pair." },
  sy: { label: "edge: top to bottom", k: 3, w: [-1, -2, -1, 0, 0, 0, 1, 2, 1], b: 0,
    cap: "The output is large (red) where the intensity rises from top to bottom, and negative (blue) where it falls. Each column gives a blue-red pair on top of each other." },
  lap: { label: "spot: 3 × 3 Laplacian", k: 3, w: [-1, -1, -1, -1, 8, -1, -1, -1, -1].map((v) => v / 8), b: 0,
    cap: "The Laplacian is large where a pixel is brighter than its 8 neighbours: on the bright peak at the centre of each column." },
  tpl: { label: "column template 9 × 9", k: 9, w: Array.from(gaussTemplate()), b: 0,
    cap: "The 9 × 9 column template (the matched filter of Week 2) is large on every atom column. The same 81 weights find all columns." },
  learned: { label: "learned: U-Net layer 1", k: 3, w: null, b: 0, cap: "" },
};

register("conv", (el, api) => {
  const w0 = waiting(el);
  loadImages().then((d) => {
    w0.remove();
    const im = d.images[1], R0 = 190, C0 = 214, N = 120;            // image B, rows 190..309, columns 214..333
    const X = crop(im.x, im.n, R0, C0, N, N), G = grayOf(X);
    const SZ = 520, SO = 400, S = SZ / N;
    let kind = api.data.kernel || "tpl", kl = 1, relu = false, pr = 60, pc = 60, playing = false, acc = 0, unet = null;
    let out = null, outLim = 1;
    // start on a substrate column: the labelled candidate nearest to (row 60, column 30) of the window
    { let bd = Infinity; im.y.forEach((y, q) => { if (y !== 0) return; const r = Math.round(im.pos[q][0]) - R0, c = Math.round(im.pos[q][1]) - C0;
        const dd = Math.hypot(r - 60, c - 30); if (dd < bd && r >= 0 && c >= 0 && r < N && c < N) { bd = dd; pr = r; pc = c; } }); }

    // left: the window and the frame
    const base = pixCanvas(N, N, SZ); base.draw(G.v, G.lim, "gray"); base.style.borderRadius = "8px";
    const frame = s("rect", { fill: "none", stroke: T.thread, "stroke-width": 4 });
    const ov = s("svg", { width: SZ, height: SZ, style: "cursor: crosshair; touch-action: none" }, frame);
    const left = stack(SZ, SZ, base, ov);
    // right: the output map
    const omap = pixCanvas(N, N, SO); omap.style.borderRadius = "8px";
    const omark = s("rect", { fill: "none", stroke: T.thread, "stroke-width": 3 });
    const oov = s("svg", { width: SO, height: SO, style: "cursor: crosshair; touch-action: none" }, omark);
    const right = stack(SO, SO, omap, oov);

    const mid = h("div", { class: "xp-col", style: { gap: "8px", width: "520px" } });
    const big = h("div", { class: "xp-big2", style: { color: T.thread } });
    const params = readout("", ""), cap = caption(""), olab = h("div", { class: "xp-imlabel", style: { width: `${SO}px` } });

    const kern = () => {
      const K = KERNELS[kind];
      if (kind !== "learned") return K;
      const L = unet.e1[0];
      return { ...K, w: Array.from(L.W.subarray(9 * (kl - 1), 9 * kl)), b: L.b[kl - 1] };
    };
    const at = (r, c) => (r < 0 || c < 0 || r >= N || c >= N ? null : X[r * N + c]);
    const compute = () => {
      const K = kern(), k = K.k, hk = (k - 1) / 2;
      out = new Float32Array(N * N);
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
        let v = K.b;
        for (let i = 0; i < k; i++) { const rr = r + i - hk; if (rr < 0 || rr >= N) continue;
          for (let j = 0; j < k; j++) { const cc = c + j - hk; if (cc >= 0 && cc < N) v += K.w[i * k + j] * X[rr * N + cc]; } }
        out[r * N + c] = relu ? Math.max(0, v) : v;
      }
      const a = new Float32Array(N * N); for (let i = 0; i < N * N; i++) a[i] = Math.abs(out[i]);
      outLim = quantile(a, 0.99) || 1;
    };
    const drawMap = () => {
      const upto = playing ? pr * N + pc : N * N;
      if (!playing) { omap.draw(out, outLim, "div"); return; }
      const v = new Float32Array(N * N);
      for (let i = 0; i < N * N; i++) v[i] = i <= upto ? out[i] : 0;
      omap.rgba((i) => i <= upto ? [...divRGB(v[i], outLim), 255] : [30, 41, 59, 255]);
    };
    const grid = (vals, lim, pads) => h("div", { class: "xp-cg" }, vals.map((v, i) => pads && pads[i]
      ? h("div", { class: "pad" }, "0") : h("div", { style: { background: css(divRGB(v, lim)) } }, fmt(v, 2))));
    const pic = (vals, k, lim) => { const c = pixCanvas(k, k, 200, true); c.style.borderRadius = "6px"; c.draw(vals, lim || 1, "div"); return c; };
    const maxAbs = (a) => Math.max(1e-9, ...a.map(Math.abs));

    const drawMid = () => {
      const K = kern(), k = K.k, hk = (k - 1) / 2, iv = [], pads = [];
      for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) { const v = at(pr + i - hk, pc + j - hk); iv.push(v ?? 0); pads.push(v === null); }
      const pv = iv.map((v, q) => v * K.w[q]), sum = pv.reduce((a, v) => a + v, 0), o = sum + K.b, oo = relu ? Math.max(0, o) : o;
      const limI = Math.max(2.5, maxAbs(iv)), small = k === 3;
      const lab = (t) => h("div", { class: "xp-imlabel" }, t);
      const A = small ? grid(iv, limI, pads) : pic(iv, k, limI), B = small ? grid(K.w, maxAbs(K.w)) : pic(K.w, k, maxAbs(K.w));
      const P = small ? grid(pv, maxAbs(pv)) : pic(pv, k, maxAbs(pv));
      const tb = h("table", { class: "xp-sumtbl" },
        h("tr", {}, h("td", { style: { whiteSpace: "nowrap" } }, `sum of ${k * k} products`), h("td", {}, fmt(sum, 2))),
        h("tr", {}, h("td", {}, "+ bias"), h("td", {}, fmt(K.b, 2))),
        h("tr", {}, h("td", {}, "= output"), h("td", {}, fmt(o, 2))),
        relu ? h("tr", {}, h("td", {}, "after ReLU"), h("td", {}, fmt(oo, 2))) : null);
      mid.replaceChildren(
        row(col(lab(`image values (${k} × ${k} px)`), A), h("div", { class: "xp-op" }, "×"), col(lab(`kernel weights (${k} × ${k})`), B)),
        row(col(lab("products, cell by cell"), P), col(tb, h("div", { class: "xp-imlabel", style: { marginTop: "6px" } }, "output at the frame"), big)));
      for (const r of mid.querySelectorAll(".xp-row")) { r.style.justifyContent = "flex-start"; r.style.gap = "10px"; }
      big.textContent = fmt(oo, 2);
      params.set(`${k} × ${k} weights + 1 bias = <b>${k * k + 1} parameters</b>, used at <b>${count(N * N)} positions</b> (${N} × ${N} px).`);
      // the frame and the marker
      frame.setAttribute("x", (pc - hk) * S); frame.setAttribute("y", (pr - hk) * S); frame.setAttribute("width", k * S); frame.setAttribute("height", k * S);
      const so = SO / N, m = 2;
      omark.setAttribute("x", (pc - m) * so); omark.setAttribute("y", (pr - m) * so); omark.setAttribute("width", (2 * m + 1) * so); omark.setAttribute("height", (2 * m + 1) * so);
      let c = K.cap;
      if (kind === "learned") {
        const sw = K.w.reduce((a, v) => a + v, 0), sa = K.w.reduce((a, v) => a + Math.abs(v), 0);
        c = `Training chose these 9 weights, not a person. Kernel ${kl} of 16: the weights add up to ${fmt(sw, 2)} (sum of |w| = ${fmt(sa, 2)}). ` +
          (Math.abs(sw) < 0.3 * sa ? "Positive and negative weights cancel: the kernel reacts to changes, as an edge or spot detector does." :
            sw > 0 ? "Mostly positive weights: the output follows the brightness, as the mean kernel does." : "Mostly negative weights: the output is an inverted copy of the brightness.");
      }
      cap.innerHTML = c + (relu ? " ReLU sets all negative outputs to 0." : "");
      olab.innerHTML = `output of the whole window (zero padding, ${N} × ${N} px)`;
    };
    const redraw = (full = true) => { if (full) compute(); drawMap(); drawMid(); };

    const pick = (e, svgEl) => {
      const b = svgEl.getBoundingClientRect();                       // screen box: the deck may scale the slide
      pr = Math.max(0, Math.min(N - 1, Math.floor((e.clientY - b.top) / b.height * N)));
      pc = Math.max(0, Math.min(N - 1, Math.floor((e.clientX - b.left) / b.width * N)));
      redraw(false);
    };
    for (const svgEl of [ov, oov]) {
      let down = false;
      svgEl.addEventListener("pointerdown", (e) => { down = true; stop(); svgEl.setPointerCapture(e.pointerId); pick(e, svgEl); });
      svgEl.addEventListener("pointermove", (e) => { if (down) pick(e, svgEl); });
      const up = () => { down = false; unfocus(); };
      svgEl.addEventListener("pointerup", up); svgEl.addEventListener("pointercancel", up);
    }

    const RATE = 40;                                                 // positions per second while playing
    api.animate((dt) => {
      if (!playing) return;
      acc += dt * RATE; let moved = false;
      while (acc >= 1) { acc -= 1; moved = true; pc++; if (pc >= N) { pc = 0; pr++; } if (pr >= N) { pr = N - 1; pc = N - 1; stop(); break; } }
      if (moved) { drawMap(); drawMid(); }
    });
    const bPlay = button("&#9658; play", () => { if (playing) return; if (pr >= N - 1 && pc >= N - 1) { pr = 0; pc = 0; } playing = true; acc = 0; drawMap(); drawMid(); bPlay.classList.add("primary"); }, "");
    function stop() { if (!playing) return; playing = false; bPlay.classList.remove("primary"); drawMap(); }
    const bStop = button("■ stop", () => stop());

    const kOpts = Object.entries(KERNELS).map(([v, K]) => ({ value: v, label: K.label }));
    const tKind = toggle({ options: kOpts, value: kind, onChange: (v) => {
      if (v === "learned" && !unet) { tKind.set(kind, false); return; }
      kind = v; sK.classList.toggle("xp-dim", v !== "learned"); redraw(); } });
    const sK = slider({ label: "learned kernel k", min: 1, max: 16, step: 1, value: kl, digits: 0, onInput: (v) => {
      kl = Math.round(v); if (!unet) return; if (kind !== "learned") { kind = "learned"; tKind.set("learned", false); sK.classList.remove("xp-dim"); } redraw(); } });
    sK.querySelector("input").style.width = "220px";
    sK.querySelector(".xp-slider-value").style.minWidth = "2.5em";
    sK.classList.toggle("xp-dim", kind !== "learned");
    const tRelu = toggle({ label: "ReLU", options: ["off", "on"], value: "off", onChange: (v) => { relu = v === "on"; redraw(); } });
    const learnedBtn = tKind.querySelectorAll("button")[kOpts.length - 1];
    learnedBtn.classList.add("xp-dim"); learnedBtn.title = "loading the trained U-Net …";

    el.append(
      controls(tKind),
      controls(sK, tRelu, h("div", { class: "xp-btnrow" }, bPlay, bStop)),
      row(card(h("div", { class: "xp-imlabel", style: { width: `${SZ}px` } }, `image B, ${N} × ${N} px (${fmt(N * GRID, 1)} nm): substrate left, film right. Click or drag.`), left),
        h("div", { class: "xp-card", style: { width: "570px" } }, mid, params),
        card(olab, right, h("div", { class: "xp-imlabel", style: { marginTop: "6px", width: `${SO}px` } },
          "red = positive, blue = negative output; colour range ±99th percentile of |output|"))),
      cap, src());
    redraw();

    loadNets().then((nets) => {
      unet = nets.unet.w.plain;
      learnedBtn.classList.remove("xp-dim"); learnedBtn.title = "";
      if (kind === "learned") redraw();
      if (window.XP_DEV) devCheck(nets, d);
    }).catch((e) => { learnedBtn.title = "nets.json not available"; console.warn("conv: nets.json not available", e.message); });
  });
});

// Development check: the U-Net forward pass of w7-common.js against the PyTorch logits stored in nets.check.
function devCheck(nets, d) {
  {
    const ck = nets.check, [r0, c0, n] = ck.unet_window, im = d.images[1];
    const z = unetForward(nets.unet.w.plain, crop(im.x, im.n, r0, c0, n, n), n, n).z.d;
    let m = 0; for (let i = 0; i < z.length; i++) m = Math.max(m, Math.abs(z[i] - ck.unet_logits[i]));
    console.log(`conv dev check: max |U-Net logit (JS) - logit (PyTorch)| = ${m.toExponential(2)} over ${z.length} values`);
  }
}

// ---------------------------------------------------------------------------------------------
// rf
// ---------------------------------------------------------------------------------------------
const LAYER = {
  conv: { label: "conv 3 × 3", color: "#fda4af" },
  pool: { label: "pool 2 × 2", color: "#c4b5fd" },
  up: { label: "up 2 × (decoder)", color: "#5eead4" },
};
const PRESETS = {
  one: { label: "1 conv", L: ["conv"] },
  three: { label: "3 conv", L: ["conv", "conv", "conv"] },
  patch: { label: "patch CNN: conv pool conv pool conv", L: ["conv", "pool", "conv", "pool", "conv"] },
  unet: { label: "our U-Net", L: ["conv", "conv", "pool", "conv", "conv", "pool", "conv", "conv", "up", "conv", "conv", "up", "conv", "conv"] },
  vgg: { label: "VGG block × 3", L: ["conv", "conv", "pool", "conv", "conv", "pool", "conv", "conv", "pool"] },
};
// r_out = r_in + (k - 1) * jump for a convolution; a 2 x 2 pooling adds one jump and doubles the jump; an upsampling halves it.
function fields(L) {
  let r = 1, j = 1; const out = [{ type: "input", j, r }];
  for (const t of L) {
    if (t === "conv") r += 2 * j;
    else if (t === "pool") { r += j; j *= 2; }
    else if (t === "up") j /= 2;
    out.push({ type: t, j, r });
  }
  return out;
}
const MAXL = 14, C = 16, NEAR = 19;                                  // channels; nearest columns at 0.38 nm = 19 px

register("rf", (el, api) => {
  const w0 = waiting(el);
  loadImages().then((d) => {
    w0.remove();
    const im = d.images[1], n = im.n, W = 96, HW = 48, SZ = 600, S = SZ / W;
    // fixed centres: the labelled candidate of each class nearest to the middle of its zone, far from the border
    const centreOf = (cls, xnm) => {
      let best = -1, bd = Infinity;
      im.y.forEach((y, k) => { if (y !== cls) return; const [r, c] = im.pos[k];
        if (r < HW + 2 || c < HW + 2 || r > n - HW - 2 || c > n - HW - 2) return;
        const dd = Math.hypot(r - n / 2, c - xnm / GRID); if (dd < bd) { bd = dd; best = k; } });
      return im.pos[best].map(Math.round);
    };
    const Z = im.zones, CEN = { sub: centreOf(0, Z[0] / 2), film: centreOf(1, (Z[1] + Z[2]) / 2) };
    let L = (PRESETS[api.data.preset] || PRESETS.three).L.slice(), on = "sub", effOn = false, eff = null;

    const base = pixCanvas(W, W, SZ); base.style.borderRadius = "8px";
    const heat = pixCanvas(W, W, SZ); heat.style.display = "none";
    const g = s("g"), svg = s("svg", { width: SZ, height: SZ, style: "overflow: hidden; border-radius: 8px" }, g);
    const img = stack(SZ, SZ, base, heat, svg);
    const tbl = h("div", {}), big = h("div", { class: "xp-big2", style: { color: T.thread } }), out = readout(""), wts = readout(""), effTxt = readout("");
    const cap = caption(""), effCard = card(effTxt);
    effCard.style.borderColor = T.warn;

    const drawImage = () => {
      const [r, c] = CEN[on], w = crop(im.x, n, r - HW, c - HW, W, W), G = grayOf(w); base.draw(G.v, G.lim, "gray");
    };
    const drawHeat = () => {
      if (!eff) return;
      const o = HW - 32, mx = Math.max(...eff.mean);
      heat.rgba((i) => { const y = Math.floor(i / W) - o, x = (i % W) - o;
        if (y < 0 || x < 0 || y >= 64 || x >= 64) return [0, 0, 0, 0];
        const t = Math.sqrt(eff.mean[y * 64 + x] / mx);
        return [255, 200 + 55 * t, 40 + 120 * t * t, Math.round(225 * Math.min(1, 1.3 * t))]; });
    };
    const draw = () => {
      const F = fields(L), last = F[F.length - 1], r = last.r, cx = (HW + 0.5) * S, ok = r >= 2 * NEAR + 1;
      const pool = L.some((t) => t !== "conv");
      // image overlays
      g.replaceChildren(
        s("circle", { cx, cy: cx, r: NEAR * S, fill: "none", stroke: "#fff", "stroke-width": 3, "stroke-dasharray": "10 8" }),
        s("text", { x: cx, y: cx - Math.max(NEAR, r / 2) * S - 14, fill: "#fff", "font-size": 21, "text-anchor": "middle", class: "xp-ctext",
          style: "paint-order: stroke; stroke: rgba(11,15,25,0.8); stroke-width: 5px" }, "nearest columns, 0.38 nm"),
        effOn && eff ? s("circle", { cx, cy: cx, r: eff.r90 * S, fill: "none", stroke: T.warn, "stroke-width": 3, "stroke-dasharray": "4 6" }) : null,
        s("rect", { x: cx - r * S / 2, y: cx - r * S / 2, width: r * S, height: r * S, fill: "rgba(244,63,94,0.10)", stroke: T.thread, "stroke-width": 4 }),
        s("circle", { cx, cy: cx, r: 5, fill: T.thread }),
        // scale bar 0.5 nm
        s("rect", { x: 20, y: SZ - 34, width: 0.5 / GRID * S, height: 8, fill: "#fff" }),
        s("text", { x: 20 + 0.25 / GRID * S, y: SZ - 44, fill: "#fff", "font-size": 21, "text-anchor": "middle",
          style: "paint-order: stroke; stroke: rgba(11,15,25,0.8); stroke-width: 5px" }, "0.5 nm"),
        r > W ? s("text", { x: SZ - 16, y: 34, fill: T.thread, "font-size": 21, "text-anchor": "end",
          style: "paint-order: stroke; stroke: rgba(11,15,25,0.8); stroke-width: 5px" }, `field ${r} px: larger than this window`) : null);
      heat.style.display = effOn && eff ? "block" : "none";
      // the layer list
      tbl.replaceChildren(h("table", { class: "xp-layers" },
        h("tr", {}, h("th", {}, "layer"), h("th", {}, "jump (px)"), h("th", {}, "field (px)"), h("th", {}, "field (nm)")),
        F.map((f, q) => h("tr", { class: q === F.length - 1 ? "last" : "" },
          h("td", {}, f.type === "input" ? h("span", { style: { color: "#94a3b8" } }, "input pixel")
            : h("span", { class: "xp-lchip", style: { background: LAYER[f.type].color } }, LAYER[f.type].label)),
          h("td", {}, String(f.j)), h("td", {}, String(f.r)), h("td", {}, fmt(f.r * GRID, 2))))));
      // the readout
      big.innerHTML = `${r} px <span style="font-size:40px;color:#e2e8f0">= ${fmt(r * GRID, 2)} nm</span>`;
      out.set(`sees the nearest columns (field ≥ ${2 * NEAR + 1} px): ` + (ok ? `<span class="good">yes</span>` : `<span class="bad">no</span>`));
      const nc = L.length;
      wts.set(!pool && nc > 0
        ? `Weights with C = ${C} channels:<br>${nc} layer${nc > 1 ? "s" : ""} of 3 × 3: ${nc} · 9 · ${C}² = <b>${count(nc * 9 * C * C)}</b><br>` +
          `one ${r} × ${r} layer: ${r}² · ${C}² = <b>${count(r * r * C * C)}</b>`
        : `<span style="color:#94a3b8">Weight comparison: only for a stack of convolutions without pooling.</span>`);
      effTxt.set(effOn ? (eff
        ? `<span style="color:${T.warn}">Trained U-Net (field 44 px):</span> 90 % of the squared saliency is within <b>${fmt(eff.r90 * GRID * 1000, 0)} pm</b> (${fmt(eff.r90, 1)} px) of the centre. The network uses a smaller region than its field.`
        : "loading the saliency maps …") : "");
      effCard.style.display = effOn ? "" : "none";
      cap.innerHTML = `The unit at the red dot computes its output from the ${r} × ${r} pixels inside the red square only. It knows nothing about the pixels outside.`;
      tPre.set(Object.keys(PRESETS).find((k) => PRESETS[k].L.join() === L.join()) || "", false);
    };

    const tPre = toggle({ label: "preset", options: Object.entries(PRESETS).map(([v, P]) => ({ value: v, label: P.label })), value: "three",
      onChange: (v) => { if (PRESETS[v]) { L = PRESETS[v].L.slice(); draw(); } } });
    const tOn = toggle({ label: "centre on", options: [{ value: "sub", label: "substrate column", color: PIX[1].color }, { value: "film", label: "film column", color: PIX[2].color }],
      value: on, onChange: (v) => { on = v; drawImage(); } });
    const tEff = toggle({ label: "what the trained U-Net uses", options: ["off", "on"], value: "off",
      onChange: (v) => { effOn = v === "on"; if (effOn) L = PRESETS.unet.L.slice(); draw(); } });
    const add = (t) => { if (L.length < MAXL) { L.push(t); draw(); } };

    el.append(
      controls(tPre),
      controls(tOn, tEff),
      row(card(h("div", { class: "xp-imlabel" }, `image B, ${W} × ${W} px (${fmt(W * GRID, 2)} nm)`), img),
        card(h("div", { class: "xp-btnrow", style: { marginBottom: "10px" } },
          button("+ conv 3 × 3", () => add("conv")), button("+ pool 2 × 2", () => add("pool")),
          button("remove last", () => { L.pop(); draw(); })), tbl,
          h("div", { class: "xp-imlabel", style: { marginTop: "8px", fontSize: "18px" } }, "conv: field + 2 × jump · pool: field + jump, then jump × 2 · up: jump ÷ 2")),
        h("div", { class: "xp-side", style: { width: "450px" } },
          card(h("div", { class: "xp-imlabel" }, "receptive field of the last layer"), big, out), card(wts), effCard)),
      cap, src());
    drawImage(); draw();

    loadSeg().then((sg) => {
      const A = sg.sal_plain, M = A.shape[0], mean = new Float64Array(64 * 64), e2 = new Float64Array(64 * 64);
      for (let k = 0; k < M; k++) for (let i = 0; i < 4096; i++) { const v = A[k * 4096 + i] / 255; mean[i] += v / M; e2[i] += v * v / M; }
      // radius that holds 90 % of the squared saliency (mean over the maps), target at (32, 32)
      const idx = Array.from({ length: 4096 }, (_, i) => i), rad = idx.map((i) => Math.hypot(Math.floor(i / 64) - 32, (i % 64) - 32));
      idx.sort((a, b) => rad[a] - rad[b]);
      let tot = 0; for (const v of e2) tot += v;
      let cum = 0, r90 = 0; for (const i of idx) { cum += e2[i]; if (cum >= 0.9 * tot) { r90 = rad[i]; break; } }
      eff = { mean, r90 }; drawHeat(); draw();
    }).catch((e) => { effTxt.set("seg.json not available"); console.warn("rf: seg.json not available", e.message); });
  });
});
