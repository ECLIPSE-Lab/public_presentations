// Backprop group (Act 3):
//   backprop : a network 2 - 2 - 1 (ReLU, sigmoid, cross-entropy) on one real candidate. Step forward through the graph,
//              then backward: every node gets its value and then its gradient. The last steps compare one gradient
//              with a finite difference and apply one gradient-descent step.
import { register, T, fmt, h, s, row, card, controls, readout, slider, toggle, button } from "./core.js";
import { CLS, src, waiting, loadCols, standardiser } from "./w6-common.js";

if (!document.getElementById("xp-bp-style")) {
  document.head.append(h("style", { id: "xp-bp-style" }, `
.xp-bp text { font-family: Inter, sans-serif; }
.xp-bp .nt { fill: #94a3b8; font-size: 19px; }
.xp-bp .nv { fill: #f8fafc; font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }
.xp-bp .ng { fill: #fb7185; font-size: 21px; font-weight: 700; font-variant-numeric: tabular-nums; }
.xp-bp .ew { fill: #cbd5e1; font-size: 19px; font-variant-numeric: tabular-nums; paint-order: stroke; stroke: #0b0f19; stroke-width: 5px; }
.xp-bp .eg { fill: #fb7185; font-size: 19px; font-weight: 700; font-variant-numeric: tabular-nums; paint-order: stroke; stroke: #0b0f19; stroke-width: 5px; }
.xp-steps { font-size: 20px; line-height: 1.4; }
.xp-steps .st { padding: 5px 12px; border-left: 4px solid transparent; color: #64748b; }
.xp-steps .st.done { color: #cbd5e1; }
.xp-steps .st.cur { border-left-color: #f43f5e; background: rgba(244,63,94,0.10); color: #fff; }
.xp-steps .st b { color: inherit; }
.xp-steps .num { font-variant-numeric: tabular-nums; color: #fde68a; }
`));
}
const sig = (z) => 1 / (1 + Math.exp(-z));
const f2 = (v) => (v < 0 ? "−" : "") + fmt(Math.abs(v), 3);

register("backprop", (el) => {
  const w0 = waiting(el);
  loadCols().then((d) => {
    w0.remove();
    const J = [d.f("d4"), d.f("d_spread")], S = standardiser(d.X, J, d.lab);
    // one typical candidate of each class from image B: the row that is closest to the class median
    const pick = (k) => {
      const rows = d.lab.filter((i) => d.g[i] === 1 && d.y[i] === k), med = J.map((j) => rows.map((i) => d.X[i][j]).sort((a, b) => a - b)[rows.length >> 1]);
      return rows.reduce((best, i) => { const e = J.reduce((a, j, q) => a + ((d.X[i][j] - med[q]) / S.sd[q]) ** 2, 0); return e < best[1] ? [i, e] : best; }, [-1, Infinity])[0];
    };
    const EX = [0, 1, 2].map(pick);
    const P0 = { w: [[-2.0, 1.0], [1.5, 0.5]], b: [0.5, -1.0], v: [1.2, -0.8], c: 0.3 };
    let ex = 1, stepNo = 0, eps = 0.001;
    const run = (P, z, t) => {
      const zh = [0, 1].map((j) => P.w[j][0] * z[0] + P.w[j][1] * z[1] + P.b[j]), a = zh.map((v) => Math.max(0, v));
      const z3 = P.v[0] * a[0] + P.v[1] * a[1] + P.c, yh = sig(z3), L = -(t ? Math.log(yh) : Math.log(1 - yh));
      const d3 = yh - t, gv = a.map((v) => d3 * v), da = P.v.map((v) => v * d3), dh = da.map((v, j) => (zh[j] > 0 ? v : 0));
      return { zh, a, z3, yh, L, d3, gv, gc: d3, da, dh, gw: dh.map((v) => [v * z[0], v * z[1]]), gb: dh };
    };
    const W = 1260, H = 560, svg = s("svg", { class: "xp-chart xp-bp", width: W, height: H, viewBox: `0 0 ${W} ${H}` });
    const NX = [110, 500, 880, 1175], NY = [150, 410];
    const steps = h("div", { class: "xp-steps" }), out = readout("", "big");
    const sl = slider({ label: "ε of the finite difference", min: 1e-4, max: 1, value: eps, log: true, digits: 4, onInput: (v) => { eps = v; draw(); } });
    const node = (x, y, title, val, grad, w = 190, hgt = 112, hi = false) => {
      const g = s("g", { transform: `translate(${x - w / 2} ${y - hgt / 2})` });
      g.append(s("rect", { width: w, height: hgt, rx: 14, fill: "#0f172a", stroke: hi ? T.thread : "rgba(255,255,255,0.22)", "stroke-width": hi ? 4 : 2 }));
      g.append(s("text", { x: w / 2, y: 26, "text-anchor": "middle", class: "nt" }, title));
      if (val !== null) g.append(s("text", { x: w / 2, y: 60, "text-anchor": "middle", class: "nv" }, val));
      if (grad !== null) g.append(s("text", { x: w / 2, y: 94, "text-anchor": "middle", class: "ng" }, grad));
      return g;
    };
    // An edge with its weight and (after the backward pass) its gradient. The label sits at (tx, ty).
    const edge = (x1, y1, x2, y2, wt, gr, tx, ty, anchor = "middle") => {
      const g = s("g");
      g.append(s("line", { x1, y1, x2, y2, stroke: "rgba(148,163,184,0.55)", "stroke-width": 2.5 }));
      g.append(s("text", { x: tx, y: ty, "text-anchor": anchor, class: "ew" }, wt));
      if (gr !== null) g.append(s("text", { x: tx, y: ty + 25, "text-anchor": anchor, class: "eg" }, gr));
      return g;
    };
    const draw = () => {
      const i = EX[ex], z = Array.from(S.row(i)), t = d.y[i] === 1 ? 1 : 0, r = run(P0, z, t), k = stepNo;
      svg.replaceChildren();
      // edges: input -> hidden (weights w_ji), hidden -> output (v_j)
      const YM = (NY[0] + NY[1]) / 2, xa = NX[0] + 100, xb = NX[1] - 135, xc = NX[1] + 135, xd = NX[2] - 135;
      for (let j = 0; j < 2; j++) for (let q = 0; q < 2; q++) {
        const straight = j === q, tx = straight ? (xa + xb) / 2 - 8 : xa + 70, ty = straight ? NY[q] + (q ? 34 : -44) : NY[q] + (q ? -96 : 74);
        svg.append(edge(xa, NY[q], xb, NY[j], `w${j + 1}${q + 1} = ${f2(P0.w[j][q])}`, k >= 7 ? `∂L/∂w = ${f2(r.gw[j][q])}` : null, tx, ty));
      }
      for (let j = 0; j < 2; j++) svg.append(edge(xc, NY[j], xd, YM, `v${j + 1} = ${f2(P0.v[j])}`, k >= 5 ? `∂L/∂v = ${f2(r.gv[j])}` : null, xc + 30, NY[j] + (j ? 52 : -76), "start"));
      svg.append(s("line", { x1: NX[2] + 135, y1: YM, x2: NX[3] - 75, y2: YM, stroke: "rgba(148,163,184,0.55)", "stroke-width": 2.5 }));
      for (let q = 0; q < 2; q++) svg.append(node(NX[0], NY[q], q ? "z₂ = d_spread" : "z₁ = d4", f2(z[q]), null, 200, 80));
      for (let j = 0; j < 2; j++) svg.append(node(NX[1], NY[j], `hidden ${j + 1} · ReLU · b = ${f2(P0.b[j])}`,
        k >= 1 ? `z = ${f2(r.zh[j])} → a = ${f2(r.a[j])}` : null, k >= 6 ? `δ = ${f2(r.dh[j])}${r.zh[j] <= 0 ? " (unit is off)" : ""}` : null, 270, 112, k === 1 || k === 6));
      svg.append(node(NX[2], YM, `output · sigmoid · c = ${f2(P0.c)}`, k >= 2 ? `z₃ = ${f2(r.z3)} → ŷ = ${f2(r.yh)}` : null, k >= 4 ? `δ₃ = ŷ − t = ${f2(r.d3)}` : null, 270, 112, k === 2 || k === 4));
      svg.append(node(NX[3], YM, `loss, t = ${t}`, k >= 3 ? `L = ${f2(r.L)}` : null, k >= 4 ? "∂L/∂L = 1" : null, 150, 112, k === 3));
      svg.append(s("text", { x: 20, y: 34, fill: "#93c5fd", "font-size": 22 }, k < 4 ? "forward pass: values, from the input to the loss →" : ""));
      svg.append(s("text", { x: W - 20, y: H - 14, "text-anchor": "end", fill: "#fb7185", "font-size": 22 }, k >= 4 ? "← backward pass: gradients, from the loss to the input" : ""));
      // finite difference for w11 and one gradient step
      const Pp = JSON.parse(JSON.stringify(P0)), Pm = JSON.parse(JSON.stringify(P0)); Pp.w[0][0] += eps; Pm.w[0][0] -= eps;
      const num = (run(Pp, z, t).L - run(Pm, z, t).L) / (2 * eps), eta = 0.5;
      const P1 = { w: P0.w.map((ww, j) => ww.map((v, q) => v - eta * r.gw[j][q])), b: P0.b.map((v, j) => v - eta * r.gb[j]), v: P0.v.map((v, j) => v - eta * r.gv[j]), c: P0.c - eta * r.gc };
      const L1 = run(P1, z, t).L;
      const ST = [
        ["Input", `one candidate of image B (two descriptors, standardised): <span class="num">z = (${f2(z[0])}, ${f2(z[1])})</span>, target t = ${t} (“film column”: ${t ? "yes" : "no"})`],
        ["Forward 1", `hidden layer: z<sub>j</sub> = Σ w<sub>ji</sub> z<sub>i</sub> + b<sub>j</sub>, a<sub>j</sub> = max(0, z<sub>j</sub>) → <span class="num">a = (${f2(r.a[0])}, ${f2(r.a[1])})</span>`],
        ["Forward 2", `output: z₃ = v·a + c, ŷ = σ(z₃) → <span class="num">ŷ = ${f2(r.yh)}</span>`],
        ["Forward 3", `loss: L = −t ln ŷ − (1 − t) ln(1 − ŷ) → <span class="num">L = ${f2(r.L)}</span>`],
        ["Backward 1", `sigmoid + cross-entropy: δ₃ = ∂L/∂z₃ = ŷ − t → <span class="num">${f2(r.d3)}</span>`],
        ["Backward 2", `output weights: ∂L/∂v<sub>j</sub> = δ₃ · a<sub>j</sub> → <span class="num">(${f2(r.gv[0])}, ${f2(r.gv[1])})</span>; ∂L/∂c = δ₃`],
        ["Backward 3", `to the hidden layer: δ<sub>j</sub> = v<sub>j</sub> δ₃ · [z<sub>j</sub> &gt; 0] → <span class="num">(${f2(r.dh[0])}, ${f2(r.dh[1])})</span>`],
        ["Backward 4", `first-layer weights: ∂L/∂w<sub>ji</sub> = δ<sub>j</sub> · z<sub>i</sub>. All 9 gradients from one backward pass.`],
        ["Check", `finite difference for w₁₁: [L(w₁₁ + ε) − L(w₁₁ − ε)] / 2ε = <span class="num">${fmt(num, 5)}</span>; backprop: <span class="num">${fmt(r.gw[0][0], 5)}</span>`],
        ["Step", `gradient descent, η = ${eta}: θ ← θ − η ∇L. Loss <span class="num">${f2(r.L)} → ${f2(L1)}</span>`],
      ];
      steps.replaceChildren(...ST.map(([a, b], q) => h("div", { class: `st ${q === k ? "cur" : q < k ? "done" : ""}`, html: q <= k ? `<b>${a}.</b> ${b}` : `<b>${a}.</b>` })));
      sl.style.visibility = k === 8 ? "visible" : "hidden";
      out.set(k < 4 ? `Forward pass: ${Math.min(k, 3)} of 3 steps.` : k < 8 ? `Backward pass: ${k - 3} of 4 steps. Each step uses the gradient to its right.` :
        k === 8 ? (Math.abs(num - r.gw[0][0]) < 1e-3 * (Math.abs(num) + 1e-9) + 1e-6 ? `<span class="good">Backprop and the finite difference agree.</span>` :
          `<span class="warn">ε is too large: the difference quotient is not the derivative.</span>`) : `<span class="good">One step, and the loss is ${L1 < r.L ? "lower" : "not lower"}.</span>`);
    };
    const go = (n) => { stepNo = Math.max(0, Math.min(9, n)); draw(); };
    el.append(
      controls(toggle({ label: "candidate", options: CLS.map((cl, k) => ({ value: k, label: cl.short, color: cl.color })), value: ex, onChange: (v) => { ex = v; draw(); } }),
        button("next step →", () => go(stepNo + 1), "primary"), button("← back", () => go(stepNo - 1)), button("reset", () => go(0)), sl),
      row(card(svg), h("div", { class: "xp-side", style: { width: "470px" } }, card(steps), card(out))),
      src());
    draw();
  });
});
