// Retrieval explainer (Week 8), on real data (STEM-Bank-26). Neighbours: xp/prep/make_nets.py (retrieve.json).
//   retrieve : pick a candidate of image B (the query). For each embedding, the 10 nearest training patches of images A, C, D;
//              a neighbour of another class than the query is marked. precision@10 for this query and the mean over image B.
import { register, T, fmt, rng, h, s, controls, caption, readout, button, legend } from "./core.js";
import { CLS, src, waiting, loadImages, pixCanvas } from "./w8-common.js";
import { loadData } from "./data.js";

if (!document.getElementById("xp-w-retrieve-style")) {
  document.head.append(h("style", { id: "xp-w-retrieve-style" }, `
.xpr-img svg { cursor: crosshair; }
.xpr-grid { display: grid; grid-template-columns: 318px auto 96px 108px; gap: 8px 16px; align-items: center; }
.xpr-grid .hd { font-size: 20px; color: #94a3b8; line-height: 1.2; }
.xpr-name { font-size: 21px; line-height: 1.2; }
.xpr-name small { display: block; font-size: 20px; color: #94a3b8; }
.xpr-nn { display: flex; gap: 6px; }
.xpr-th { position: relative; line-height: 0; }
.xpr-th canvas { image-rendering: pixelated; border-radius: 5px; border: 3px solid #334155; box-sizing: content-box; display: block; }
.xpr-th.bad canvas { opacity: 0.42; }
.xpr-th .x { position: absolute; right: -2px; top: -2px; width: 22px; height: 22px; border-radius: 0 6px 0 8px; background: #f43f5e;
  color: #fff; font-size: 18px; font-weight: 800; line-height: 22px; text-align: center; display: none; }
.xpr-th.bad .x { display: block; }
.xpr-k { font-family: Outfit, sans-serif; font-size: 34px; font-weight: 800; font-variant-numeric: tabular-nums; white-space: nowrap; }
.xpr-k small { font-size: 22px; font-weight: 600; color: #94a3b8; }
.xpr-p { font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums; white-space: nowrap; text-align: right; }
.xpr-q { display: flex; gap: 22px; align-items: center; }
.xpr-q canvas { image-rendering: pixelated; border-radius: 8px; border: 4px solid #334155; box-sizing: content-box; display: block; }
.xpr-rd { font-size: 22px; line-height: 1.45; }
.xpr-sep { grid-column: 1 / -1; height: 1px; background: rgba(255,255,255,0.08); }
`));
}

// The embeddings in the order of the slide; a name missing in retrieve.json is left out.
const EMB = [
  ["pixels", "the 256 pixels", "pixels"], ["random", "random CNN", "random CNN"], ["simclr", "SimCLR on the pool", "SimCLR"],
  ["imagenet", "ImageNet ResNet-18", "ImageNet"], ["dino", "DINOv2", "DINOv2"], ["sim", "CNN trained on simulations", "simulations"],
  ["supervised", "CNN trained with all labels", "all labels"],
];
const K = 10, TH = 48;                                       // neighbours per query, screen size of a thumbnail (3 x 16 px)
const std = (u8, off, n = 256) => { const z = new Float32Array(n); for (let i = 0; i < n; i++) z[i] = (u8[off + i] - 127.5) / 127.5 * 4; return z; };

let retP = null;
const loadRetrieve = () => (retP = retP || loadData("retrieve"));

register("retrieve", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadImages(), loadRetrieve()]).then(([D, R]) => {
    w0.remove();
    const im = D.images[1], n = im.n, NQ = R.yB.length, emb = R.emb || {};
    const rows = EMB.filter(([key]) => emb[key] && emb[key].nn && emb[key].nn.length >= NQ * K).map(([key, label, short]) => ({ key, label, short, E: emb[key] }));
    // precision@10 of every query in every embedding, computed here from the neighbour lists
    for (const r of rows) {
      r.prec = new Float32Array(NQ);
      let sum = 0;
      for (let q = 0; q < NQ; q++) {
        let c = 0;
        for (let j = 0; j < K; j++) if (R.y[r.E.nn[q * K + j]] === R.yB[q]) c++;
        r.prec[q] = c / K; sum += c / K;
      }
      r.mean = sum / NQ;
    }
    // the "hard" queries: where the embeddings disagree most (spread of the precision between the rows)
    const spread = Array.from({ length: NQ }, (_, q) => {
      let lo = 1, hi = 0, m = 0, v = 0;
      for (const r of rows) { lo = Math.min(lo, r.prec[q]); hi = Math.max(hi, r.prec[q]); m += r.prec[q]; }
      m /= rows.length || 1;
      for (const r of rows) v += (r.prec[q] - m) ** 2;
      return { q, d: hi - lo, v };
    });
    const hard = spread.filter((e) => e.d > 0).sort((a, b) => b.d - a.d || b.v - a.v || a.q - b.q).map((e) => e.q);
    let hardAt = -1;

    // default query: the film candidate nearest to the middle of the film and of the image height
    const zc = im.zones ? (im.zones[1] + im.zones[2]) / 2 / D.grid_nm : n / 2, rc = n / 2;
    let sel = 0, bd = Infinity;
    for (let q = 0; q < NQ; q++) {
      if (R.yB[q] !== 1) continue;
      const d = (R.posB[2 * q + 1] - zc) ** 2 + 0.3 * (R.posB[2 * q] - rc) ** 2;
      if (d < bd) { bd = d; sel = q; }
    }
    if (api.data.k !== undefined && Number.isFinite(+api.data.k)) sel = Math.min(NQ - 1, Math.max(0, Math.round(+api.data.k)));
    const R0 = rng(+(api.data.seed ?? 8) || 8);

    // left: image B with the 580 candidates
    const SZ = 520, sc = n / SZ, cv = pixCanvas(n, n, SZ);
    cv.draw(im.x, 2.5, "gray"); cv.style.borderRadius = "10px";
    const svg = s("svg", { width: SZ, height: SZ, viewBox: `0 0 ${n} ${n}` }), gd = s("g"), gs = s("g");
    svg.append(gd, gs);
    for (let q = 0; q < NQ; q++) gd.append(s("circle", { cx: R.posB[2 * q + 1], cy: R.posB[2 * q], r: 3.6 * sc, fill: CLS[R.yB[q]].color, opacity: 0.9 }));
    svg.addEventListener("click", (e) => {
      const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * n, y = (e.clientY - b.top) / b.height * n;
      let best = 0, dd = Infinity;
      for (let q = 0; q < NQ; q++) { const d = (R.posB[2 * q] - y) ** 2 + (R.posB[2 * q + 1] - x) ** 2; if (d < dd) { dd = d; best = q; } }
      sel = best; draw();
      if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
    });
    const imgBox = h("div", { class: "xp-stack xpr-img", style: { width: `${SZ}px`, height: `${SZ}px` } }, cv, svg);

    // right: the query and one row of neighbours for each embedding
    const qcv = pixCanvas(16, 16, 96, true);
    const rd = h("div", { class: "xpr-rd" });
    const grid = h("div", { class: "xpr-grid" },
      h("div", { class: "hd" }, "embedding"), h("div", { class: "hd" }, "the 10 nearest training patches (images A, C, D)"),
      h("div", { class: "hd" }, "this query"), h("div", { class: "hd", style: { textAlign: "right" } }, "mean over image B"));
    for (const r of rows) {
      r.th = Array.from({ length: K }, () => {
        const c = pixCanvas(16, 16, TH, true), box = h("div", { class: "xpr-th" }, c, h("span", { class: "x" }, "×"));
        return { c, box };
      });
      r.k = h("div", { class: "xpr-k" });
      grid.append(h("div", { class: "xpr-name" }, r.label, h("small", {}, `${r.E.dim ?? "?"} numbers`)),
        h("div", { class: "xpr-nn" }, r.th.map((t) => t.box)), r.k,
        h("div", { class: "xpr-p" }, `${fmt(100 * (r.E.p10 ?? r.mean), 1)} %`));
    }
    if (!rows.length) grid.append(h("div", { class: "xp-missing", style: { gridColumn: "1 / -1" } }, "No embeddings in retrieve.json."));

    const draw = () => {
      const yq = R.yB[sel], py = R.posB[2 * sel], px = R.posB[2 * sel + 1];
      gs.replaceChildren(s("circle", { cx: px, cy: py, r: 11 * sc, fill: "none", stroke: T.thread, "stroke-width": 3.5 * sc }),
        s("rect", { x: px - 24, y: py - 24, width: 48, height: 48, fill: "none", stroke: "#fff", "stroke-width": 1.2 * sc, "stroke-dasharray": `${4 * sc} ${3 * sc}`, opacity: 0.85 }));
      qcv.draw(std(R.patchesB, sel * 256), 2.5, "gray");
      qcv.style.borderColor = CLS[yq].color;
      const perfect = [];
      for (const r of rows) {
        let c = 0;
        r.th.forEach((t, j) => {
          const m = r.E.nn[sel * K + j], ym = R.y[m], ok = ym === yq;
          if (ok) c++;
          t.c.draw(std(R.patches, m * 256), 2.5, "gray");
          t.c.style.borderColor = CLS[ym].color;
          t.box.classList.toggle("bad", !ok);
        });
        r.k.innerHTML = `<span style="color:${c === K ? T.truth : c <= K / 2 ? T.thread : "#fff"}">${c}</span><small> / ${K}</small>`;
        if (c === K) perfect.push(r.short);
      }
      rd.innerHTML = `query: <b style="color:${CLS[yq].color}">${CLS[yq].label}</b><br>` +
        `all 10 neighbours right: ${perfect.length === rows.length ? `<b style="color:${T.truth}">every embedding</b>` : perfect.length ? perfect.map((p) => `<b>${p}</b>`).join(", ") : `<b style="color:${T.thread}">none</b>`}<br>` +
        `<span style="color:${T.muted}">precision@10 = (neighbours with the class of the query) / 10</span>`;
    };

    const pickClass = (c) => {
      const pool = [];
      for (let q = 0; q < NQ; q++) if (R.yB[q] === c && q !== sel) pool.push(q);
      if (pool.length) { sel = pool[Math.floor(R0.u() * pool.length)]; draw(); }
    };
    const nextHard = () => {
      if (!hard.length) return;
      hardAt = (hardAt + 1) % hard.length;
      if (hard[hardAt] === sel) hardAt = (hardAt + 1) % hard.length;
      sel = hard[hardAt]; draw();
    };
    const clsBtn = (c) => { const b = button(CLS[c].short, () => pickClass(c)); b.style.borderColor = CLS[c].color; b.style.color = CLS[c].color; return b; };

    el.append(
      controls(h("span", { class: "xp-slider-label" }, "random query:"), clsBtn(0), clsBtn(1), clsBtn(2), button("next hard query", nextHard),
        h("span", { class: "xp-caption", style: { marginTop: 0 } }, "or click a dot in image B")),
      h("div", { class: "xp-row" },
        h("div", { class: "xp-card" }, h("div", { class: "xp-imlabel" }, `image B (test image), ${NQ} labelled candidates`), imgBox,
          legend(CLS.map((c) => [c.color, c.short]))),
        h("div", { class: "xp-card", style: { width: "1220px" } },
          h("div", { class: "xpr-q" }, h("div", {}, h("div", { class: "xp-imlabel" }, "query"), qcv), rd),
          h("div", { style: { height: "10px" } }), grid)),
      caption("What does an embedding call “similar”? Its nearest neighbours show it. Red corner = a neighbour of another class than the query."),
      src());
    draw();
    // for tests: precision@10 computed here against the stored values
    el.__retrieve = () => ({ sel, rows: rows.map((r) => ({ key: r.key, mean: r.mean, stored: r.E.p10, prec: r.prec[sel] })), hard: hard.slice(0, 5) });
  }).catch((err) => { console.error(err); el.append(h("div", { class: "xp-missing" }, `retrieve: ${err.message}`)); });
});
