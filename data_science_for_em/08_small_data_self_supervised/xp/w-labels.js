// Week 8, "How few are six labels?" (xp/data/small.json, written by xp/prep/make_figs.py).
//   labels : a network trained on N labelled columns of the training images A, C, D classifies the 580 candidates of the
//            test image B. Image B shows where it is right and wrong (draw 0 of the labels); the small pictures show which
//            columns of A, C, D carry a label in that draw; the chart shows the accuracy on B against N for all draws.
import { register, T, fmt, clamp, h, s, row, card, controls, caption, readout, slider, toggle, chart } from "./core.js";
import { loadData } from "./data.js";
import { CLS, src, waiting, loadImages, pixCanvas, stack } from "./w8-common.js";

if (!document.getElementById("xp-w-labels-style")) {
  document.head.append(h("style", { id: "xp-w-labels-style" }, `
.xpl-pics { display: flex; flex-direction: column; gap: 6px; }
.xpl-pics .t { font-size: 20px; color: #e2e8f0; line-height: 1.2; margin-bottom: 3px; font-variant-numeric: tabular-nums; }
.xpl-pics canvas, .xpl-b canvas { border-radius: 8px; }
.xpl-ro { font-size: 22px; line-height: 1.5; font-variant-numeric: tabular-nums; margin-top: 4px; }
.xpl-ro .num { font-family: Outfit, sans-serif; font-size: 54px; font-weight: 800; line-height: 1.1; }
.xpl-ro .m { color: #94a3b8; }
.xpl-keys { display: flex; flex-wrap: wrap; gap: 0 14px; font-size: 20px; margin-top: 6px; width: 180px; }
`));
}

// The networks of the chart and the buttons. A button appears only if small.predsB has the predictions of that network.
const METHODS = [
  { key: "scratch", label: "from scratch", name: "CNN from scratch" },
  { key: "aug", label: "+ augmentation", name: "CNN from scratch + augmentation" },
  { key: "simclr", label: "SimCLR + probe", name: "SimCLR encoder + linear probe" },
  { key: "random", label: "random CNN + probe", name: "random CNN + linear probe" },
];
const pct = (v, d = 1) => `${fmt(100 * v, d)} %`;
const nf = (v) => String(Math.round(v)).replace(/\B(?=(\d{3})+(?!\d))/g, " ");
const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : NaN);

register("labels", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadImages(), loadData("small")]).then(([D, S]) => {
    w0.remove();
    const avail = METHODS.filter((m) => S.predsB && S.predsB[m.key]);
    if (!avail.length || !S.posB || !S.yB) { el.append(h("div", { class: "xp-missing" }, "labels: small.json has no predictions for image B")); return; }
    const NS = S.ns, NI = NS.length, B = D.images[1], nB = B.n, yB = S.yB, posB = S.posB, NB = yB.length;
    const isAll = (i) => NS[i] === "all";
    const nText = (i) => (isAll(i) ? (Number.isFinite(num(S.n_all)) ? `all (${nf(S.n_all)})` : "all") : String(NS[i]));
    let iN = clamp(Math.round(parseFloat(api.data.n)) || 0, 0, NI - 1);
    let method = avail.some((m) => m.key === api.data.method) ? api.data.method : (avail.find((m) => m.key === "scratch") || avail[0]).key;

    // left: image B with the 580 candidates
    const SZ = 600, cvB = pixCanvas(nB, nB, SZ);
    cvB.draw(B.x, 2.5, "gray");
    const gB = s("g"), svgB = s("svg", { width: SZ, height: SZ, viewBox: `0 0 ${nB} ${nB}` }, gB);

    // middle: the training images A, C, D with the labelled columns of draw 0
    const PS = 150, TRAIN = [0, 2, 3];
    const pics = TRAIN.map((gi) => {
      const im = D.images[gi], cv = pixCanvas(im.n, im.n, PS);
      cv.draw(im.x, 2.5, "gray");
      const g = s("g"), txt = h("div", { class: "t" });
      return { gi, im, g, txt, el: h("div", {}, txt, stack(PS, PS, cv, s("svg", { width: PS, height: PS, viewBox: `0 0 ${PS} ${PS}` }, g))) };
    });
    // "all": every labelled candidate of A, C, D, as [image, row, column, class] like the entries of draw0
    const allMarks = [];
    for (const gi of TRAIN) { const im = D.images[gi]; (im.pos || []).forEach(([r, c], k) => { if (im.y[k] >= 0) allMarks.push([gi, r, c, im.y[k]]); }); }
    const dotR = (i) => (isAll(i) ? 1.8 : [8, 8, 7, 6, 4.5, 3.6, 2.8][i] ?? 2.8);

    // right: accuracy on B against N
    const effM = METHODS.filter((m) => S.eff && S.eff[m.key] && Array.isArray(S.eff[m.key].mean));
    let lo = Number.isFinite(num(S.majority)) ? S.majority : 1;
    for (const m of effM) for (const d of S.eff[m.key].draws || []) for (const v of d || []) if (Number.isFinite(num(v))) lo = Math.min(lo, v);
    const yLo = Number.isFinite(lo) ? clamp(Math.floor(100 * lo / 10) * 10, 0, 90) : 50;
    const ch = chart({ width: 846, height: 420,
      x: { domain: [-0.45, NI - 0.55], ticks: NS.map((_, i) => i), tickFormat: (i) => String(NS[i] ?? ""), label: "labelled columns N (a third of each class)" },
      y: { domain: [yLo - 1.5, 100.5], label: "accuracy on image B (%)" }, margin: { t: 14, r: 208, l: 76, b: 62 } });
    const ro = readout("", "xpl-ro");

    const draw = () => {
      const P = S.predsB[method], off = iN * NB, ok = new Uint8Array(NB), wrongBy = [0, 0, 0], have = P.length >= off + NB;
      let right = 0;
      if (have) for (let k = 0; k < NB; k++) { if (P[off + k] === yB[k]) { ok[k] = 1; right++; } else wrongBy[yB[k]]++; }
      // image B: right = small green dots, wrong = larger red dots on top
      const rs = [], ws = [];
      for (let k = 0; k < NB && have; k++) {
        const cy = posB[2 * k] + 0.5, cx = posB[2 * k + 1] + 0.5;
        if (ok[k]) rs.push(s("circle", { cx, cy, r: 2.3, fill: T.truth, opacity: 0.85 }));
        else ws.push(s("circle", { cx, cy, r: 4.6, fill: T.thread, stroke: "#0b0f19", "stroke-width": 1 }));
      }
      gB.replaceChildren(...rs, ...ws);
      // A, C, D: the labelled columns
      const marks = isAll(iN) ? allMarks : (S.draw0 && S.draw0[iN]) || [], rr = dotR(iN);
      for (const p of pics) {
        const sc = PS / p.im.n, mine = marks.filter((e) => e[0] === p.gi);
        p.g.replaceChildren(...mine.map(([, r, c, y]) => s("circle", { cx: (c + 0.5) * sc, cy: (r + 0.5) * sc, r: rr, fill: CLS[y] ? CLS[y].color : T.muted,
          stroke: rr > 3 ? "#fff" : "none", "stroke-width": 1.6 })));
        p.txt.innerHTML = `<b>${p.im.name}</b>: ${nf(mine.length)} label${mine.length === 1 ? "" : "s"}`;
      }
      // chart
      ch.clear();
      const xs = NS.map((_, i) => i), labs = [];
      ch.rect(iN - 0.4, yLo - 1.5, iN + 0.4, 100.5, { fill: "#e2e8f0", opacity: 0.09 });             // the current N
      if (Number.isFinite(num(S.majority))) {
        ch.ruleY(100 * S.majority, { stroke: T.muted, width: 2.5, dash: "2 7" });
        const left = iN >= 4;                                        // the label goes to the side away from the current N
        ch.text(left ? -0.4 : NI - 0.6, 100 * S.majority, `always the largest class: ${pct(S.majority)}`, { fill: T.muted, size: 20, dy: -10, anchor: left ? "start" : "end" });
      }
      for (const m of effM) if (m.key !== method) {
        const E = S.eff[m.key];
        ch.line(xs.map((i) => [i, 100 * num(E.mean[i])]), { stroke: "#64748b", width: 2.5 });
        labs.push({ v: 100 * num(E.mean[NI - 1]), txt: m.label, fill: T.muted });
      }
      const E = S.eff[method], mm = METHODS.find((m) => m.key === method);
      if (E && Array.isArray(E.mean)) {
        const up = xs.map((i) => [i, 100 * (num(E.mean[i]) + num(E.sd[i]))]), dn = xs.map((i) => [i, 100 * (num(E.mean[i]) - num(E.sd[i]))]);
        if (up.every((p) => Number.isFinite(p[1])) && dn.every((p) => Number.isFinite(p[1]))) ch.area(up, dn, { fill: T.thread, opacity: 0.2 });
        ch.line(xs.map((i) => [i, 100 * num(E.mean[i])]), { stroke: T.thread, width: 4 });
        const pts = [], first = [];
        xs.forEach((i) => {
          const d = (E.draws && E.draws[i]) || [], K = d.length;
          d.forEach((v, q) => { const p = [i + (K > 1 ? (q - (K - 1) / 2) * 0.034 : 0), 100 * num(v)]; pts.push(p); if (q === 0) first.push(p); });
        });
        ch.dots(pts, { r: 4, fill: T.thread, opacity: 0.85 });
        ch.dots(first, { r: 6.5, fill: "none", stroke: "#fff", strokeWidth: 2 });
        labs.push({ v: 100 * num(E.mean[NI - 1]), txt: mm.label, fill: T.thread, weight: 700 });
      }
      // labels at the right end of the lines, pushed apart so that they do not overlap
      const L = labs.filter((l) => Number.isFinite(l.v)).map((l) => ({ ...l, Y: ch.y(l.v) })).sort((a, b) => a.Y - b.Y);
      for (let q = 1; q < L.length; q++) L[q].Y = Math.max(L[q].Y, L[q - 1].Y + 24);
      const over = L.length ? L[L.length - 1].Y - (ch.height - ch.m.b - 4) : 0;
      if (over > 0) L.forEach((l) => { l.Y -= over; });
      for (const l of L) ch.gTop.append(s("text", { x: ch.x(NI - 0.55) + 12, y: l.Y + 7, fill: l.fill, "font-size": 20, "font-weight": l.weight, class: "xp-ctext" }, l.txt));
      // readout
      const d = (E && E.draws && E.draws[iN]) || [], K = d.length, vals = d.map(num).filter(Number.isFinite);
      const of = isAll(iN) ? `${K} training runs` : `${K} draws`;
      const spread = !E || !vals.length ? `<span class="m">no stored results of other draws for this network</span>`
        : vals.length === 1 ? `<span class="m">one stored run for this N, so no spread</span>`
        : `mean of ${of}: <b>${fmt(100 * num(E.mean[iN]), 1)} ± ${fmt(100 * num(E.sd[iN]), 1)} %</b> · worst <b>${pct(Math.min(...vals))}</b> · best <b>${pct(Math.max(...vals))}</b>`;
      ro.set(`<span class="m">${mm.name}, N = ${nText(iN)}, this draw (ringed dot):</span><br>` +
        (have ? `<span class="num" style="color:${T.truth}">${right}</span> of ${NB} right = <span class="num">${pct(right / NB)}</span>`
          : `<span class="m">no stored predictions for this N</span>`) + `<br>${spread}<br>` +
        `wrong in this draw: ${CLS.map((c, q) => `<span style="color:${c.color}">${c.short}</span> <b>${wrongBy[q]}</b>`).join(" · ")}`);
    };

    const sN = slider({ label: "labelled columns N", min: 0, max: NI - 1, step: 1, value: iN, format: (v) => nText(Math.round(v)),
      onInput: (v) => { iN = Math.round(v); draw(); } });
    sN.querySelector("input").style.width = "340px";
    const tM = toggle({ label: "network", options: avail.map((m) => ({ value: m.key, label: m.label })), value: method,
      onChange: (v) => { method = v; draw(); } });
    el.append(
      controls(sN, tM),
      row(
        card(h("div", { class: "xp-imlabel", html: `image B (test image), ${NB} candidates: <span style="color:${T.truth}">● right</span> &nbsp;<span style="color:${T.thread}">● wrong</span>` }),
          h("div", { class: "xpl-b" }, stack(SZ, SZ, cvB, svgB))),
        card(h("div", { class: "xp-imlabel", html: "training images" }), h("div", { class: "xpl-pics" }, pics.map((p) => p.el)),
          h("div", { class: "xpl-keys" }, CLS.map((c) => h("span", { html: `<span style="color:${c.color}">●</span> ${c.short}` })))),
        card(ch.el, ro)),
      caption("With few labels the dots of one N spread widely: the accuracy depends on <b>which</b> columns carry a label. The red dots on image B show where this network fails."),
      src());
    draw();
  }).catch((err) => { console.error(err); el.append(h("pre", { class: "xp-missing" }, `labels: ${err.message}`)); });
});
