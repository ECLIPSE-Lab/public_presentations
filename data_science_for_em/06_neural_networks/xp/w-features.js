// Validate and features group (Acts 5 and 6), on real data (STEM-Bank-26). All networks come from xp/prep/make_nets.py.
//   errors   : the baseline ladder (random folds against a new image) and the errors of each model on image B.
//   features : the 64 hidden units of the first layer of the patch network: the weights as 16 x 16 pictures, where a
//              unit is active in image B, and the patches that activate it most.
//   robust   : rotate, shift or mirror the test patches of image B. The network runs in the browser; the accuracy
//              falls. A second network, trained with augmentation, for comparison.
import { register, T, fmt, h, row, col, card, controls, readout, slider, toggle, legend, chart } from "./core.js";
import { CLS, src, waiting, loadCols, loadPatches, loadNets, colImage, netFrom, forward, score, stack, transformPatch, patchCanvas } from "./w6-common.js";

if (!document.getElementById("xp-feat-style")) {
  document.head.append(h("style", { id: "xp-feat-style" }, `
.xp-ladder { display: grid; grid-template-columns: 250px 190px 1fr; gap: 5px 14px; align-items: center; font-size: 20px; }
.xp-ladder .m { cursor: pointer; padding: 3px 10px; border-radius: 8px; border: 1px solid transparent; }
.xp-ladder .m.on { border-color: #f43f5e; background: rgba(244,63,94,0.12); color: #fff; font-weight: 600; }
.xp-ladder .in { color: #94a3b8; }
.xp-ladder .bars { display: flex; flex-direction: column; gap: 3px; }
.xp-ladder .bar { height: 15px; border-radius: 3px; position: relative; }
.xp-ladder .bar span { position: absolute; left: calc(100% + 8px); top: -5px; font-size: 18px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.xp-ladder .hd { color: #94a3b8; font-size: 18px; }
`));
}
const netOf = (N, aug) => netFrom(N.net.sizes, aug ? N.net.W_aug : N.net.W, aug ? N.net.b_aug : N.net.b);

// ---------------------------------------------------------------------------------------------
// errors
// ---------------------------------------------------------------------------------------------
register("errors", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadCols(), loadNets()]).then(([d, N]) => {
    w0.remove();
    const L = N.ladder, idx = Array.from(N.idx), K = 1;
    let sel = +(api.data.model ?? 5);
    const im = colImage(d, K, 640); im.zones(true);
    const lad = h("div", { class: "xp-ladder" }), out = readout("", "big");
    const draw = () => {
      const m = L[sel], pred = m.pred, rowsB = [];
      idx.forEach((i, r) => { if (d.g[i] === K) rowsB.push([i, r]); });
      const P = new Map(rowsB);
      im.marks(rowsB.map(([i]) => i), (i) => {
        const p = pred[P.get(i)], ok = p === d.y[i];
        return ok ? { r: 4, fill: CLS[d.y[i]].color, opacity: 0.5 } : { r: 8, fill: CLS[p].color, stroke: "#f43f5e", sw: 3.5, opacity: 1 };
      });
      const wrong = [0, 0, 0], tot = [0, 0, 0];
      rowsB.forEach(([i, r]) => { tot[d.y[i]]++; wrong[d.y[i]] += pred[r] !== d.y[i]; });
      out.set(`Image B as the new image: <b>${fmt(100 * m.per_image[K], 1)} %</b> correct. Errors: ` + CLS.map((c, k) => `<span style="color:${c.color}">${wrong[k]} of ${tot[k]} ${c.short}</span>`).join(", ") + ".");
      lad.replaceChildren(h("div", { class: "hd" }, "model"), h("div", { class: "hd" }, "input"), h("div", { class: "hd", html: `accuracy: <span style="color:${T.data}">random folds</span> · <span style="color:${T.thread}">new image</span>` }),
        ...L.flatMap((r, q) => [
          h("div", { class: `m ${q === sel ? "on" : ""}`, onclick: () => { sel = q; draw(); } }, r.model),
          h("div", { class: "in" }, r.input),
          h("div", { class: "bars" },
            h("div", { class: "bar", style: { width: `${r.random * 62}%`, background: T.data, opacity: 0.6 } }, h("span", {}, `${fmt(100 * r.random, 1)} %`)),
            h("div", { class: "bar", style: { width: `${r.image * 62}%`, background: T.thread } }, h("span", { style: { color: "#fff", fontWeight: 700 } }, `${fmt(100 * r.image, 1)} %`)))]));
    };
    el.append(row(
      card(im, legend([...CLS.map((c) => [c.color, c.short]), [T.thread, "red ring: wrong (fill = predicted class)"]])),
      h("div", { class: "xp-side", style: { width: "1010px" } }, card(lad), card(out),
        card(readout("Click a model. Same folds for every model: leave one image out (four folds). Networks: mean of three random starts.")))),
      src());
    draw();
  });
});

// ---------------------------------------------------------------------------------------------
// features
// ---------------------------------------------------------------------------------------------
register("features", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadCols(), loadPatches(), loadNets()]).then(([d, P, N]) => {
    w0.remove();
    const K = 1, n = P.n, M = P.M, H = N.net.sizes[1];
    const rows = []; for (let i = 0; i < d.N; i++) if (d.g[i] === K) rows.push(i);
    const X = stack(rows.map((i) => P.z[i]));
    let aug = api.data.net === "aug", u = 0, net = null, A = null, nDead = 0;
    const tiles = h("div", { class: "xp-tiles", style: { gridTemplateColumns: "repeat(8, 62px)" } });
    let order = Array.from({ length: H }, (_, q) => q);                 // tile -> hidden unit, largest weights first
    const cvs = Array.from({ length: H }, (_, q) => { const c = patchCanvas(n, 58); c.addEventListener("click", () => { u = order[q]; draw(); }); tiles.append(c); return c; });
    const big = patchCanvas(n, 232); big.style.borderRadius = "10px"; big.style.imageRendering = "pixelated";
    const im = colImage(d, K, 560); im.zones(true);
    const top = h("div", { class: "xp-patches" }), out = readout(""), tbl = h("div", {});
    const wOf = (q) => { const w = new Float64Array(M), W = net.W[0]; for (let i = 0; i < M; i++) w[i] = W[i * H + q]; return w; };
    const build = () => {
      net = netOf(N, aug); A = forward(net, X, rows.length).A[1];
      const norm = order.map((_, q) => wOf(q).reduce((a, v) => a + v * v, 0)), top = Math.max(...norm);
      order = norm.map((_, q) => q).sort((a, b) => norm[b] - norm[a]); u = order[0];
      cvs.forEach((c, q) => { const w = wOf(order[q]); c.draw(w, norm[order[q]] < 1e-4 * top ? 1 : Math.max(...w.map(Math.abs)), "div"); });
      const l1 = norm.map((_, q) => wOf(q).reduce((a, v) => a + Math.abs(v), 0)), l1max = Math.max(...l1);
      nDead = l1.filter((v) => v < 1e-3 * l1max).length;      // the criterion of xp/prep/make_nets.py
    };
    const draw = () => {
      cvs.forEach((c, q) => c.classList.toggle("on", order[q] === u));
      const w = wOf(u); big.draw(w, Math.max(...w.map(Math.abs)) || 1, "div");
      const a = rows.map((_, r) => A[r * H + u]), amax = Math.max(...a, 1e-9);
      im.marks(rows, (i) => { const v = a[rows.indexOf(i)] / amax; return v > 0.02 ? { r: 3 + 6 * v, fill: "#fde047", opacity: 0.25 + 0.75 * v } : { r: 2.5, fill: "#64748b", opacity: 0.5 }; });
      const mean = [0, 0, 0], cnt = [0, 0, 0];
      rows.forEach((i, r) => { if (d.y[i] >= 0) { mean[d.y[i]] += a[r]; cnt[d.y[i]]++; } });
      const mm = mean.map((v, k) => v / cnt[k]), best = mm.indexOf(Math.max(...mm));
      tbl.replaceChildren(h("table", { class: "xp-tbl" }, h("tr", {}, h("th", {}, "class"), h("th", {}, "mean activation")),
        CLS.map((c, k) => h("tr", {}, h("td", { html: `<span style="color:${c.color}">●</span> ${c.short}` }), h("td", {}, fmt(mm[k], 2))))));
      const best6 = rows.map((_, r) => r).sort((p, q) => a[q] - a[p]).slice(0, 6);
      top.replaceChildren(...best6.map((r) => { const c = patchCanvas(n, 76); c.draw(P.z[rows[r]], 2.5); c.style.borderColor = d.y[rows[r]] >= 0 ? CLS[d.y[rows[r]]].color : "#64748b"; return c; }));
      out.set((amax < 1e-6 ? `This hidden unit is never active in image B.` :
        `Red = positive weight, blue = negative weight. This unit is most active for <b style="color:${CLS[best].color}">${CLS[best].short}</b>.`) +
        ` Units are sorted by the size of their weights; <b>${nDead}</b> of 64 have weights of zero.`);
    };
    el.append(
      controls(toggle({ label: "network", options: [{ value: "plain", label: "trained on the patches as they are" }, { value: "aug", label: "trained with rotations, flips, shifts" }], value: aug ? "aug" : "plain",
        onChange: (v) => { aug = v === "aug"; build(); draw(); } })),
      row(card(h("div", { class: "xp-imlabel" }, "first-layer weights of the 64 hidden units (click one)"), tiles),
        h("div", { class: "xp-side", style: { width: "560px" } }, card(row(big, tbl)), card(h("div", { class: "xp-imlabel" }, "the six patches of image B with the highest activation"), top), card(out)),
        card(h("div", { class: "xp-imlabel" }, "image B: yellow = this unit is active"), im)),
      src());
    build(); draw();
  });
});

// ---------------------------------------------------------------------------------------------
// robust
// ---------------------------------------------------------------------------------------------
register("robust", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadCols(), loadPatches(), loadNets()]).then(([d, P, N]) => {
    w0.remove();
    const K = 1, n = P.n, R = N.robust;
    const rows = d.lab.filter((i) => d.g[i] === K), y = rows.map((i) => d.y[i]);
    // three typical patches of each class: evenly spaced rows of the class
    const show = [0, 1, 2].flatMap((k) => { const r = rows.filter((i) => d.y[i] === k); return [0.2, 0.5, 0.8].map((f) => r[Math.floor(f * r.length)]); });
    let deg = +(api.data.deg ?? 0), sh = 0, flip = false, aug = false, net = netOf(N, false);
    const cvs = show.map(() => patchCanvas(n, 118)), labs = show.map(() => h("div", { style: { fontSize: "18px", textAlign: "center", marginTop: "2px", lineHeight: "1.25" } }));
    const grid = h("div", { style: { display: "grid", gridTemplateColumns: "repeat(3, 124px)", gap: "10px 14px" } }, show.map((_, q) => h("div", {}, cvs[q], labs[q])));
    cvs.forEach((c) => { c.style.imageRendering = "pixelated"; c.style.borderRadius = "8px"; c.style.border = "4px solid #334155"; });
    const ch = chart({ width: 820, height: 560, x: { domain: [0, 90], label: "rotation of the test patches (degrees)", ticks: [0, 15, 30, 45, 60, 75, 90] },
      y: { domain: [0, 100], label: "accuracy on image B (%)" }, margin: { t: 16 } });
    const out = readout("", "big"), info = readout("");
    const draw = () => {
      const X = stack(rows.map((i) => transformPatch(P.z[i], n, deg, 0, sh, flip))), sc = score(forward(net, X, rows.length).P, y, 3);
      const Xs = stack(show.map((i) => transformPatch(P.z[i], n, deg, 0, sh, flip))), Ps = forward(net, Xs, show.length).P;
      show.forEach((i, q) => {
        cvs[q].draw(Xs.subarray(q * P.M, (q + 1) * P.M), 2.5);
        const p = [Ps[3 * q], Ps[3 * q + 1], Ps[3 * q + 2]], k = p.indexOf(Math.max(...p)), ok = k === d.y[i];
        cvs[q].style.borderColor = ok ? T.truth : T.thread;
        labs[q].innerHTML = `<span style="color:${CLS[k].color}">${CLS[k].short}</span><br>${fmt(100 * p[k], 0)} %`;
      });
      ch.clear(); ch.ruleY(100 * N.ladder[0].per_image[K], { stroke: T.faint });
      ch.text(90, 100 * N.ladder[0].per_image[K], "majority class", { anchor: "end", dy: -8, fill: T.muted, size: 18 });
      ch.line(R.angles.map((a, q) => [a, 100 * R.rot[q]]), { stroke: aug ? T.faint : T.thread, width: aug ? 3 : 4 });
      ch.line(R.angles.map((a, q) => [a, 100 * R.rot_aug[q]]), { stroke: aug ? T.truth : T.faint, width: aug ? 4 : 3 });
      ch.ruleX(deg, { stroke: "#fff", width: 2 });
      ch.dots([[deg, 100 * sc.acc]], { r: 10, fill: aug ? T.truth : T.thread, stroke: "#fff", strokeWidth: 3, top: true });
      out.set(`accuracy on image B: <span class="${sc.acc > 0.85 ? "good" : sc.acc > 0.6 ? "warn" : "bad"}">${fmt(100 * sc.acc, 1)} %</span>` +
        `<br><span style="color:#94a3b8;font-size:22px">rotation ${fmt(deg, 0)}°, shift ${fmt(sh * P.step * 1000, 0)} pm${flip ? ", mirrored" : ""}</span>`);
      info.set(sh || flip ? "The curves show the rotation only. The dot is the network in your browser with all three changes." : "Curves: stored results. Dot: the network in your browser on the transformed patches.");
    };
    el.append(
      controls(
        slider({ label: "rotate", min: 0, max: 90, step: 1, value: deg, digits: 0, unit: "°", onInput: (v) => { deg = v; draw(); } }),
        slider({ label: "shift", min: 0, max: 3, step: 0.25, value: 0, digits: 2, unit: "px (60 pm each)", onInput: (v) => { sh = v; draw(); } }),
        toggle({ options: [{ value: "no", label: "as recorded" }, { value: "yes", label: "mirrored" }], value: "no", onChange: (v) => { flip = v === "yes"; draw(); } }),
        toggle({ label: "network", options: [{ value: "plain", label: "plain", color: T.thread }, { value: "aug", label: "trained with augmentation", color: T.truth }], value: "plain",
          onChange: (v) => { aug = v === "aug"; net = netOf(N, aug); draw(); } })),
      row(card(h("div", { class: "xp-imlabel", html: "nine test patches (rows: substrate, film, no column)<br>frame: <span style='color:#34d399'>correct</span> / <span style='color:#f43f5e'>wrong</span>" }), grid),
        card(ch.el, legend([[T.thread, "plain network"], [T.truth, "trained with rotations, flips and shifts of ±1 px"]])),
        h("div", { class: "xp-side", style: { width: "470px" } }, card(out), card(info),
          card(readout(`Network 256 → 64 → 32 → 3, trained on images A, C, D. Each patch is 0.9 nm wide, 16 × 16 samples.`)))),
      src());
    draw();
  });
});
