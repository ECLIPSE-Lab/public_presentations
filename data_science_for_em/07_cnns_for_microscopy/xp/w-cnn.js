// CNN group (Week 7), on real data (STEM-Bank-26). The networks come from xp/prep/make_nets.py (nets.json).
//   cnn  : one 16 x 16 patch of image B through the patch CNN: the feature maps of each layer, the kernels of layer 1,
//          global average pooling (or flatten), the linear layer and the softmax.
//   equi : shift, rotate or mirror the 580 test patches of image B. The dense network of Week 6, the CNN with a flatten
//          head and the CNN with global pooling run in the browser on the transformed patches.
import { register, T, fmt, h, s, row, card, controls, readout, slider, toggle, button, legend, chart } from "./core.js";
import { CLS, src, waiting, loadImages, loadNets, loadPatches, cnnForward, mlpForward, smoothed, cutPatch, pixCanvas, channel } from "./w7-common.js";

if (!document.getElementById("xp-w-cnn-style")) {
  document.head.append(h("style", { id: "xp-w-cnn-style" }, `
.xp-pipe { display: flex; align-items: stretch; }
.xp-stage { display: flex; flex-direction: column; align-items: center; gap: 4px; }
.xp-stage .nm { font-size: 20px; color: #e2e8f0; font-weight: 600; height: 54px; text-align: center; line-height: 1.2; display: flex; align-items: flex-end; }
.xp-stage .area { height: 292px; display: flex; align-items: center; justify-content: center; }
.xp-stage .sh { font-size: 20px; color: #fff; font-variant-numeric: tabular-nums; white-space: nowrap; }
.xp-stage .pa { font-size: 19px; color: #fde68a; font-variant-numeric: tabular-nums; white-space: nowrap; min-height: 1.3em; }
.xp-arrow { width: 54px; display: flex; flex-direction: column; align-items: center; justify-content: center; color: #94a3b8; font-size: 18px; line-height: 1.15; text-align: center; padding-top: 58px; padding-bottom: 60px; }
.xp-arrow b { font-size: 34px; color: #94a3b8; font-weight: 400; line-height: 1; }
.xp-pipe canvas.flat { image-rendering: pixelated; border-radius: 4px; display: block; }
.xp-obar { display: grid; grid-template-columns: 1fr; gap: 10px; width: 186px; }
.xp-obar .lb { font-size: 20px; white-space: nowrap; }
.xp-obar .tr { height: 20px; background: rgba(148,163,184,0.15); border-radius: 4px; position: relative; }
.xp-obar .tr div { height: 100%; border-radius: 4px; }
.xp-obar .pc { font-size: 20px; font-variant-numeric: tabular-nums; color: #fff; font-weight: 700; }
.xp-kern { display: grid; grid-template-columns: repeat(3, 66px); gap: 3px; }
.xp-kern div { height: 66px; display: flex; align-items: center; justify-content: center; font-size: 19px; font-variant-numeric: tabular-nums; color: #fff; border-radius: 4px; text-shadow: 0 1px 3px #000; }
.xp-cimg svg { cursor: pointer; }
.xp-eqtbl td { padding: 2px 12px; vertical-align: middle; }
.xp-eqtbl .acc { font-family: Outfit, sans-serif; font-size: 46px; font-weight: 800; line-height: 1.05; }
.xp-eqp { display: grid; grid-template-columns: repeat(3, 158px); gap: 8px 10px; }
.xp-eqp > div { width: 158px; display: flex; flex-direction: column; align-items: center; }
.xp-eqp canvas { image-rendering: pixelated; border-radius: 8px; border: 4px solid #334155; display: block; }
.xp-eqp .lb { font-size: 20px; text-align: center; line-height: 1.25; margin-top: 2px; white-space: nowrap; }
`));
}

// 1168 -> "1 168" (narrow space as the thousands separator)
const nf = (v) => String(Math.round(v)).replace(/\B(?=(\d{3})+(?!\d))/g, " ");
const nPar = (L) => L.W.length + L.b.length;
const cnnParams = (net) => nPar(net.c1) + nPar(net.c2) + nPar(net.c3) + nPar(net.fc);
const mlpParams = (m) => m.sizes.slice(1).reduce((a, d, l) => a + m.sizes[l] * d + d, 0);
const argmax = (p) => p.indexOf(Math.max(...p));
// the diverging colour of pixCanvas "div" for a value t in [-1, 1]
const divColor = (t) => {
  t = Math.max(-1, Math.min(1, t));
  const c = t >= 0 ? [15 + 229 * t, 23 + 40 * t, 42 + 52 * t] : [15 + 44 * -t, 23 + 107 * -t, 42 + 204 * -t];
  return `rgb(${c.map(Math.round).join(",")})`;
};

// A fast forward pass of the patch CNN for the 580 test patches (same arithmetic as cnnForward, in float64, with
// zero-padded buffers that are allocated once). Returns z -> class probabilities [3].
function fastCnn(net) {
  const L = [net.c1, net.c2, net.c3].map((l) => ({ W: Float64Array.from(l.W), b: Float64Array.from(l.b), cout: l.b.length, cin: l.W.length / l.b.length / 9 }));
  const flat = net.head === "flat", fcW = Float64Array.from(net.fc.W), fcb = Float64Array.from(net.fc.b), D = fcW.length / 3;
  const pad = (c, n) => new Float64Array(c * (n + 2) * (n + 2));
  const p1 = pad(1, 16), o1 = new Float64Array(8 * 256), p2 = pad(8, 8), o2 = new Float64Array(16 * 64), p3 = pad(16, 4), o3 = new Float64Array(32 * 16), g = new Float64Array(32);
  const conv = (pin, n, l, out) => {
    const N2 = n + 2, S = N2 * N2, W = l.W, cin = l.cin;
    for (let o = 0; o < l.cout; o++) {
      const bo = l.b[o], ob = o * n * n;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        let acc = bo; const q0 = (y + 1) * N2 + x + 1;
        for (let i = 0; i < cin; i++) {
          const w = (o * cin + i) * 9, q = i * S + q0;
          acc += W[w] * pin[q - N2 - 1] + W[w + 1] * pin[q - N2] + W[w + 2] * pin[q - N2 + 1] + W[w + 3] * pin[q - 1] + W[w + 4] * pin[q] +
            W[w + 5] * pin[q + 1] + W[w + 6] * pin[q + N2 - 1] + W[w + 7] * pin[q + N2] + W[w + 8] * pin[q + N2 + 1];
        }
        out[ob + y * n + x] = acc > 0 ? acc : 0;
      }
    }
  };
  const pool = (a, c, n, pout) => {
    const m = n >> 1, M2 = m + 2, S = M2 * M2;
    for (let ch = 0; ch < c; ch++) for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) {
      const q = ch * n * n + 2 * y * n + 2 * x;
      pout[ch * S + (y + 1) * M2 + x + 1] = Math.max(a[q], a[q + 1], a[q + n], a[q + n + 1]);
    }
  };
  return (z) => {
    for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) p1[(y + 1) * 18 + x + 1] = z[y * 16 + x];
    conv(p1, 16, L[0], o1); pool(o1, 8, 16, p2); conv(p2, 8, L[1], o2); pool(o2, 16, 8, p3); conv(p3, 4, L[2], o3);
    let f = o3;
    if (!flat) { for (let c = 0; c < 32; c++) { let s0 = 0; for (let p = 0; p < 16; p++) s0 += o3[c * 16 + p]; g[c] = s0 / 16; } f = g; }
    const lg = [0, 1, 2].map((k) => { let v = fcb[k]; for (let j = 0; j < D; j++) v += fcW[k * D + j] * f[j]; return v; });
    const m = Math.max(...lg), e = lg.map((v) => Math.exp(v - m)), sum = e[0] + e[1] + e[2];
    return e.map((v) => v / sum);
  };
}

// Image B with the labelled candidates as dots. Click near a dot: onPick(k).
function candImage(im, P, size, onPick) {
  const n = im.n, cv = pixCanvas(n, n, size);
  cv.draw(im.x, 2.5, "gray"); cv.style.borderRadius = "10px";
  const sc = n / size;
  const svg = s("svg", { width: size, height: size, viewBox: `0 0 ${n} ${n}` }), gd = s("g"), gs = s("g");
  svg.append(gd, gs);
  P.pos.forEach(([r, c], k) => gd.append(s("circle", { cx: c, cy: r, r: 3.6 * sc, fill: CLS[P.y[k]].color, opacity: 0.9 })));
  svg.addEventListener("click", (e) => {
    const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * n, y = (e.clientY - b.top) / b.height * n;
    let best = -1, bd = (14 * sc) ** 2;
    P.pos.forEach(([r, c], k) => { const d = (r - y) ** 2 + (c - x) ** 2; if (d < bd) { bd = d; best = k; } });
    if (best >= 0) onPick(best);
    if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
  });
  const el = h("div", { class: "xp-stack xp-cimg" }, cv, svg);
  el.style.width = `${size}px`; el.style.height = `${size}px`;
  el.select = (k) => {
    const [r, c] = P.pos[k];
    gs.replaceChildren(s("circle", { cx: c, cy: r, r: 11 * sc, fill: "none", stroke: T.thread, "stroke-width": 3.5 * sc }),
      s("rect", { x: c - 24, y: r - 24, width: 48, height: 48, fill: "none", stroke: "#fff", "stroke-width": 1.2 * sc, "stroke-dasharray": `${4 * sc} ${3 * sc}`, opacity: 0.8 }));
  };
  return el;
}

// ---------------------------------------------------------------------------------------------
// cnn
// ---------------------------------------------------------------------------------------------
register("cnn", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadImages(), loadPatches(), loadNets()]).then(([D, P, N]) => {
    w0.remove();
    const im = D.images[1], n = P.n;
    let head = api.data.head === "flat" ? "flat" : "gap", sel = 0, ker = 0;
    // default: the film candidate closest to the middle of the film (zones in nm) and of the image height
    const z = im.zones, fc = (z[1] + z[2]) / 2 / D.grid_nm, fr = im.n / 2;
    let bd = Infinity;
    P.pos.forEach(([r, c], k) => { if (P.y[k] !== 1) return; const d = (c - fc) ** 2 + 0.3 * (r - fr) ** 2; if (d < bd) { bd = d; sel = k; } });
    if (api.data.pick !== undefined) sel = +api.data.pick;

    const img = candImage(im, P, 420, (k) => { sel = k; draw(); });
    // pipeline
    const tiles = (count, cols, size, pick, res) => {
      const box = h("div", { class: "xp-tiles", style: { gridTemplateColumns: `repeat(${cols}, ${size}px)` } });
      const cvs = Array.from({ length: count }, (_, q) => {
        const c = pixCanvas(res, res, size, true);
        if (pick) c.addEventListener("click", () => { ker = q; draw(); });
        else c.style.cursor = "default";
        box.append(c); return c;
      });
      box.cvs = cvs; return box;
    };
    const cin = pixCanvas(n, n, 112, true); cin.style.borderRadius = "6px";
    const t1 = tiles(8, 2, 64, true, 16), t2 = tiles(16, 4, 46, false, 8), t3 = tiles(32, 4, 32, false, 4);
    const fGap = pixCanvas(1, 32, 30, true), fFlat = pixCanvas(16, 32, 142, true);
    fGap.className = "flat"; fFlat.className = "flat"; fGap.style.height = "284px";
    const featBox = h("div", { class: "area" }), featNm = h("div", { class: "nm" }), featSh = h("div", { class: "sh" });
    const outNm = h("div", { class: "nm", html: "linear:<br>3 scores → softmax" }), outPa = h("div", { class: "pa" });
    const bars = CLS.map((c) => { const fill = h("div", { style: { background: c.color } }), pc = h("span", { class: "pc" });
      return { el: h("div", {}, h("div", { class: "lb", html: `<span style="color:${c.color}">${c.short}</span> ` }, pc), h("div", { class: "tr" }, fill)), fill, pc }; });
    const ob = h("div", { class: "xp-obar" }, bars.map((b) => b.el));
    const pa = (L) => `${nf(nPar(L))} parameters`;
    const nets = () => N.cnn[head];
    const stage = (nm, area, sh, par) => h("div", { class: "xp-stage" }, typeof nm === "string" ? h("div", { class: "nm", html: nm }) : nm,
      area instanceof Node && area.classList.contains("area") ? area : h("div", { class: "area" }, area), typeof sh === "string" ? h("div", { class: "sh", html: sh }) : sh,
      typeof par === "string" ? h("div", { class: "pa", html: par }) : par);
    const arrow = (...lines) => h("div", { class: "xp-arrow" }, lines.map((l) => h("div", { html: l })), h("b", {}, "→"));
    const pa1 = h("div", { class: "pa" }), pa2 = h("div", { class: "pa" }), pa3 = h("div", { class: "pa" });
    const pipe = h("div", { class: "xp-pipe" },
      stage("input<br>(the patch)", cin, "1 × 16 × 16", ""), arrow("conv", "ReLU"),
      stage("layer 1<br>(click a map)", t1, "8 × 16 × 16", pa1), arrow("pool", "conv"),
      stage("layer 2", t2, "16 × 8 × 8", pa2), arrow("pool", "conv"),
      stage("layer 3", t3, "32 × 4 × 4", pa3), arrow(""),
      stage(featNm, featBox, featSh, ""), arrow(""),
      stage(outNm, ob, h("div", { class: "sh" }, "3 classes"), outPa));
    // kernel panel
    const kern = h("div", { class: "xp-kern" }), kmap = pixCanvas(16, 16, 150, true), ktxt = readout("");
    kmap.style.borderRadius = "6px"; kmap.style.border = `3px solid ${T.thread}`;
    const kpanel = h("div", { style: { display: "flex", gap: "18px", alignItems: "center" } },
      h("div", {}, h("div", { class: "xp-imlabel", html: "its 3 × 3 kernel" }), kern),
      h("div", {}, h("div", { class: "xp-imlabel", html: "its map" }), kmap),
      h("div", { style: { width: "250px" } }, ktxt));
    const out = readout(""), par = readout("");
    const sideOut = h("div", { style: { width: "390px", display: "flex", flexDirection: "column", gap: "8px" } }, out, par);

    const draw = () => {
      const net = nets(), f = cnnForward(net, P.z[sel], n);
      img.select(sel);
      cin.draw(P.z[sel], 2.5, "gray");
      const lim = (t) => { let m = 0; for (const v of t.d) if (v > m) m = v; return m || 1; };
      [[f.a1, t1], [f.a2, t2], [f.a3, t3]].forEach(([a, t]) => {
        const L = lim(a);
        t.cvs.forEach((c, q) => c.draw(channel(a, q), L, "heat"));
      });
      t1.cvs.forEach((c, q) => c.classList.toggle("on", q === ker));
      pa1.textContent = pa(net.c1); pa2.textContent = pa(net.c2); pa3.textContent = pa(net.c3);
      const fl = Math.max(...f.feat) || 1;
      if (head === "gap") {
        fGap.draw(f.feat, fl, "heat"); featBox.replaceChildren(fGap);
        featNm.innerHTML = "global average:<br>32 numbers"; featSh.textContent = "32";
      } else {
        fFlat.draw(f.feat, fl, "heat"); featBox.replaceChildren(fFlat);
        featNm.innerHTML = "flatten:<br>512 numbers"; featSh.textContent = "32 × 16 = 512";
      }
      outPa.textContent = pa(net.fc);
      const k = argmax(f.p), yt = P.y[sel], ok = k === yt;
      bars.forEach((b, q) => { b.fill.style.width = `${100 * f.p[q]}%`; b.pc.textContent = `${fmt(100 * f.p[q], 1)} %`; });
      // kernel of the selected map of layer 1
      const W = Array.from(net.c1.W.subarray(9 * ker, 9 * ker + 9)), kl = Math.max(...W.map(Math.abs)) || 1;
      kern.replaceChildren(...W.map((v) => h("div", { style: { background: divColor(v / kl) } }, fmt(v, 2))));
      const a1 = channel(f.a1, ker); kmap.draw(a1, lim(f.a1), "heat");
      ktxt.set(`<b>Map ${ker + 1} of layer 1</b>, bias ${fmt(net.c1.b[ker], 2)}.<br>This map is large where the patch looks like this kernel.`);
      out.set(`<div class="xp-imlabel">prediction</div><span class="xp-big2" style="color:${CLS[k].color};font-size:46px">${CLS[k].short}</span> ` +
        `<b style="font-size:30px">${fmt(100 * f.p[k], 0)} %</b><br>true class: <span style="color:${CLS[yt].color}">${CLS[yt].short}</span> ` +
        (ok ? `<span class="good">✓ correct</span>` : `<span class="bad">✗ wrong</span>`));
      par.set(`parameters: this CNN <b>${nf(cnnParams(net))}</b>,<br>dense network of Week 6 <b>${nf(mlpParams(N.mlp))}</b>`);
    };
    el.append(
      controls(toggle({ label: "network", options: [{ value: "gap", label: "global average pooling" }, { value: "flat", label: "flatten" }], value: head,
        onChange: (v) => { head = v; draw(); } }),
        h("span", { class: "xp-caption", style: { marginTop: 0 }, html: "Click a dot in image B to choose a patch. Bright = large response (one colour range per layer)." })),
      row(card(h("div", { class: "xp-imlabel", html: `image B (test image), ${fmt(im.n * D.grid_nm, 1)} nm wide` }), img,
        legend(CLS.map((c) => [c.color, c.short]))),
        card(pipe, h("div", { style: { display: "flex", gap: "24px", alignItems: "center", marginTop: "10px", borderTop: "1px solid rgba(255,255,255,0.08)", paddingTop: "10px" } }, kpanel, sideOut))),
      src());
    draw();
  });
});

// ---------------------------------------------------------------------------------------------
// equi
// ---------------------------------------------------------------------------------------------
register("equi", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadImages(), loadPatches(), loadNets()]).then(([D, P, N]) => {
    w0.remove();
    const im = D.images[1], xs = smoothed(im), R = N.robust, NP = P.y.length;
    const MODELS = [
      { key: "mlp", name: "dense network (Week 6)", color: T.thread, params: mlpParams(N.mlp), run: (zz) => mlpForward(N.mlp, zz).p },
      { key: "flat", name: "CNN, flatten", color: T.warn, params: cnnParams(N.cnn.flat), run: fastCnn(N.cnn.flat) },
      { key: "gap", name: "CNN, global pooling", color: T.truth, params: cnnParams(N.cnn.gap), run: fastCnn(N.cnn.gap) },
      { key: "aug", name: "CNN, trained with rotations", color: T.gauss, params: cnnParams(N.cnn.aug), run: fastCnn(N.cnn.aug) },
    ];
    const cnt = [0, 0, 0]; P.y.forEach((v) => cnt[v]++);
    const kMaj = argmax(cnt), maj = 100 * cnt[kMaj] / NP;
    // nine fixed patches: three of each class, evenly spaced in the list of the class
    const show = [0, 1, 2].flatMap((k) => { const r = []; P.y.forEach((v, i) => { if (v === k) r.push(i); }); return [0.2, 0.5, 0.8].map((f) => r[Math.floor(f * r.length)]); });
    let deg = +(api.data.deg ?? 0), sh = +(api.data.shift ?? 2), flip = api.data.flip === "1", aug = api.data.aug === "1", pm = api.data.model || "mlp";
    const accNow = {}, cache = new Map();          // cache: "model|deg|shift|flip" -> accuracy (%)
    // patch grid
    const cvs = show.map(() => pixCanvas(16, 16, 128, true)), labs = show.map(() => h("div", { class: "lb" }));
    const grid = h("div", { class: "xp-eqp" }, show.map((_, q) => h("div", {}, cvs[q], labs[q])));
    const pmToggle = toggle({ label: "label by", options: MODELS.slice(0, 3).map((m) => ({ value: m.key, label: m.key === "mlp" ? "dense" : m.key === "flat" ? "CNN flatten" : "CNN pooling", color: m.color })),
      value: pm, onChange: (v) => { pm = v; drawPatches(); } });
    // table
    const tbody = h("tbody");
    const rowsT = MODELS.map((m) => {
      const acc = h("span", { class: "acc", style: { color: m.color } }), base = h("span", {});
      const tr = h("tr", {}, h("td", { html: `<span style="color:${m.color};font-size:30px">●</span> ${m.name}` }), h("td", {}, nf(m.params)),
        h("td", {}, base), h("td", {}, acc));
      tbody.append(tr); return { tr, acc, base };
    });
    const tbl = h("table", { class: "xp-tbl xp-eqtbl" }, h("thead", {}, h("tr", {}, h("th", {}, "model"), h("th", {}, "parameters"), h("th", {}, "untouched"), h("th", {}, "accuracy now"))), tbody);
    const status = h("div", { class: "xp-caption", style: { marginTop: "2px" } });
    // charts
    const mk = (xd, label, ticks) => chart({ width: 560, height: 300, x: { domain: xd, label, ticks }, y: { domain: [0, 100], label: "accuracy (%)", ticks: [0, 25, 50, 75, 100] }, margin: { t: 14, b: 58, l: 72 } });
    const chR = mk([0, 90], "rotation (degrees)", [0, 15, 30, 45, 60, 75, 90]);
    const chS = mk([0, 3], "shift (samples of 60 pm)", [0, 0.5, 1, 1.5, 2, 2.5, 3]);
    const leg = h("div", {});

    const drawPatches = () => {
      const m = MODELS.find((q) => q.key === pm);
      show.forEach((i, q) => {
        const [py, px] = P.pos[i], zz = cutPatch(xs, im.n, py, px, deg, 0, sh, flip);
        cvs[q].draw(zz, 2.5, "gray");
        const p = m.run(zz), k = argmax(p), ok = k === P.y[i];
        cvs[q].style.borderColor = ok ? T.truth : T.thread;
        labs[q].innerHTML = `<span style="color:${CLS[k].color}">${CLS[k].short}</span> ${fmt(100 * p[k], 0)} %`;
      });
    };
    const drawCharts = () => {
      const act = MODELS.filter((m) => m.key !== "aug" || aug);
      for (const [c, xsV, field, cur, liveOk] of [[chR, R.angles, "rot", deg, sh === 0 && !flip], [chS, R.shifts, "shift", sh, deg === 0 && !flip]]) {
        c.clear();
        c.ruleY(maj, { stroke: T.muted, width: 2, dash: "7 6" });
        c.text(c.x.invert(c.width - c.m.r) , maj, `always ${CLS[kMaj].short}`, { anchor: "end", dy: -8, dx: -6, fill: T.muted, size: 18 });
        for (const m of act) c.line(xsV.map((a, q) => [a, 100 * R[m.key][field][q]]), { stroke: m.color, width: 3.5 });
        c.ruleX(cur, { stroke: "#fff", width: 2, dash: null });
        if (liveOk) for (const m of act) if (accNow[m.key] !== undefined) c.dots([[cur, accNow[m.key]]], { r: 8, fill: m.color, stroke: "#fff", strokeWidth: 2.5, top: true });
      }
      leg.replaceChildren(legend([...MODELS.filter((m) => m.key !== "aug" || aug).map((m) => [m.color, m.name.replace(" (Week 6)", "").replace("CNN, ", "CNN ")])]));
    };
    const drawTable = () => {
      MODELS.forEach((m, q) => {
        rowsT[q].tr.style.display = m.key === "aug" && !aug ? "none" : "";
        rowsT[q].base.textContent = `${fmt(100 * R[m.key].rot[0], 1)} %`;
        rowsT[q].acc.textContent = accNow[m.key] === undefined ? "…" : `${fmt(accNow[m.key], 1)} %`;
      });
    };
    // Work queue: each task scores one model on all 580 patches for one transformation, in slices of 25 ms, so that the
    // deck never blocks. The current state goes first; in idle time the queue fills the states along both chart axes.
    const tagOf = (d, dx, fl) => `|${d}|${dx}|${fl ? 1 : 0}`;
    const Zs = new Map();                                          // tag -> the 580 transformed patches
    let queue = [], busy = false, tStart = 0;
    const curTag = () => tagOf(deg, sh, flip);
    const active = () => MODELS.filter((m) => m.key !== "aug" || aug);
    const refresh = () => {
      const tag = curTag();
      for (const m of MODELS) accNow[m.key] = cache.get(m.key + tag);
      const missing = active().some((m) => accNow[m.key] === undefined);
      status.textContent = missing ? "computing …" : `Accuracy now: all ${NP} labelled candidates of image B, computed in your browser on the transformed patches.`;
      if (!missing && tStart) { el.__ms = performance.now() - tStart; tStart = 0; }
      drawTable(); drawCharts();
    };
    const step = () => {
      const t0 = performance.now();
      while (performance.now() - t0 < 25) {
        const k = queue.findIndex((q) => !cache.has(q.m.key + q.tag));
        if (k < 0) { queue = []; busy = false; return; }
        if (k > 0) queue.splice(0, k);
        const q = queue[0];
        if (q.bg && !api.isActive()) { busy = false; return; }
        if (!Zs.has(q.tag)) { if (Zs.size > 6) Zs.delete(Zs.keys().next().value); Zs.set(q.tag, P.pos.map(([py, px]) => cutPatch(xs, im.n, py, px, q.d, 0, q.dx, q.fl))); }
        const Z = Zs.get(q.tag), end = Math.min(NP, q.i + 40);
        for (; q.i < end; q.i++) if (argmax(q.m.run(Z[q.i])) === P.y[q.i]) q.c++;
        if (q.i === NP) { cache.set(q.m.key + q.tag, 100 * q.c / NP); queue.shift(); if (q.tag === curTag()) refresh(); }
      }
      setTimeout(step, 0);
    };
    const pump = () => { if (!busy) { busy = true; setTimeout(step, 0); } };
    const task = (m, d, dx, fl, bg = false) => ({ m, d, dx, fl, tag: tagOf(d, dx, fl), i: 0, c: 0, bg });
    const prefill = () => {
      const t = [];
      for (const m of active()) { R.angles.forEach((a) => t.push(task(m, a, 0, false, true))); R.shifts.forEach((v) => t.push(task(m, 0, v, false, true))); }
      queue.push(...t); pump();
    };
    const update = () => {
      drawPatches();
      tStart = performance.now();
      queue = queue.filter((q) => q.bg);                           // drop old foreground tasks, keep the idle work
      queue.unshift(...active().map((m) => task(m, deg, sh, flip)));
      refresh(); pump();
    };
    const fmtShift = (v) => `${fmt(v, 1)} samples = ${fmt(60 * v, 0)} pm`;
    const sDeg = slider({ label: "rotation", min: 0, max: 90, step: 5, value: deg, digits: 0, unit: "°", onInput: (v) => { deg = v; update(); } });
    const sSh = slider({ label: "shift along x", min: 0, max: 3, step: 0.5, value: sh, format: fmtShift, onInput: (v) => { sh = v; update(); } });
    sSh.querySelector(".xp-slider-value").style.minWidth = "9.5em";
    const tFlip = toggle({ label: "mirror", options: [{ value: "no", label: "off" }, { value: "yes", label: "left-right" }], value: flip ? "yes" : "no", onChange: (v) => { flip = v === "yes"; update(); } });
    const tAug = toggle({ options: [{ value: "no", label: "hide" }, { value: "yes", label: "show the CNN trained with rotations", color: T.gauss }], value: aug ? "yes" : "no",
      onChange: (v) => { aug = v === "yes"; update(); if (aug) prefill(); } });
    const reset = button("reset", () => { sDeg.set(0, false); sSh.set(0, false); tFlip.set("no", false); tAug.set("no", false); deg = 0; sh = 0; flip = false; aug = false; update(); });
    el.append(
      controls(sDeg, sSh, tFlip, tAug, reset),
      row(card(h("div", { class: "xp-imlabel", style: { marginBottom: "6px" }, html: "nine test patches of image B (rows: substrate, film, no column)" }), pmToggle,
        h("div", { style: { height: "10px" } }), grid,
        h("div", { class: "xp-imlabel", style: { marginTop: "6px" }, html: `frame: <span style="color:${T.truth}">correct</span> / <span style="color:${T.thread}">wrong</span>` })),
      card(tbl, status, row(chR.el, chS.el), leg)),
      src());
    update();
    setTimeout(prefill, 1500);
    api.onShow(() => { drawCharts(); prefill(); });
  });
});
