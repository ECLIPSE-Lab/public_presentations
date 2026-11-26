// Neuron and network group (Acts 1 and 2), on the column table of four real HAADF-STEM images (STEM-Bank-26):
//   neuron : one sigmoid neuron on two descriptors (d4, d_spread). Sliders for w1, w2, b; gradient descent; one class against the rest.
//   hidden : a network 2 - H - 3 on the same two descriptors, trained in the browser. The number of hidden units and
//            the activation set the shape of the class regions. Training images A, C, D; test image B.
import { register, T, fmt, rng, h, row, col, card, controls, readout, slider, toggle, button, legend, chart } from "./core.js";
import { CLS, src, waiting, loadCols, standardiser, stack, heatChart, makeNet, forward, backward, step, score, nParams } from "./w6-common.js";

const AX = { x: { name: "d4", domain: [0.22, 0.5], label: "d4: mean distance to the 4 nearest candidates (nm)" },
  y: { name: "d_spread", domain: [0, 0.32], label: "d_spread: std / mean of the 4 distances" } };
const sig = (z) => 1 / (1 + Math.exp(-z));

// Every q-th labelled row as dots, coloured by the class.
function classDots(c, d, rows, jx, jy, q = 2) {
  CLS.forEach((cl, k) => c.dots(rows.filter((i, n) => n % q === 0 && d.y[i] === k).map((i) => [d.X[i][jx], d.X[i][jy]]),
    { r: 4.5, fill: cl.color, stroke: "#0b0f19", strokeWidth: 1, opacity: 0.9 }));
}
// The line w1 z1 + w2 z2 + b = 0 of standardised inputs, as two points in the units of the axes.
function boundary(w1, w2, b, S) {
  const [x0, x1] = AX.x.domain, [y0, y1] = AX.y.domain;
  if (Math.abs(w2) < 1e-9 && Math.abs(w1) < 1e-9) return null;
  if (Math.abs(w2) * (x1 - x0) / S.sd[0] > Math.abs(w1) * (y1 - y0) / S.sd[1] * 0.02) {
    const yAt = (x) => S.mu[1] + S.sd[1] * (-(w1 * (x - S.mu[0]) / S.sd[0] + b) / w2);
    return [[x0, yAt(x0)], [x1, yAt(x1)]];
  }
  const xAt = (y) => S.mu[0] + S.sd[0] * (-(w2 * (y - S.mu[1]) / S.sd[1] + b) / w1);
  return [[xAt(y0), y0], [xAt(y1), y1]];
}

// ---------------------------------------------------------------------------------------------
// neuron
// ---------------------------------------------------------------------------------------------
register("neuron", (el, api) => {
  const w0 = waiting(el);
  loadCols().then((d) => {
    w0.remove();
    const jx = d.f(AX.x.name), jy = d.f(AX.y.name), rows = d.lab, S = standardiser(d.X, [jx, jy], rows);
    const Z = rows.map(S.row), y = rows.map((i) => d.y[i]), N = rows.length;
    let task = +(api.data.task ?? 0), left = 0, lineEl = null;
    const hc = heatChart({ width: 900, height: 640, x: { ...AX.x }, y: { ...AX.y }, margin: { t: 14 } }), c = hc.chart;
    classDots(c, d, rows, jx, jy);
    const eq = h("div", { class: "xp-eq" }), out = readout("", "big"), per = h("div", {}), hint = readout("");
    const lossCh = chart({ width: 560, height: 230, x: { domain: [0, 300], label: "gradient-descent step" }, y: { domain: [0, 1], label: "cross-entropy" }, margin: { t: 12, b: 56 } });
    let trace = [];
    const evalNow = () => {
      const [w1, w2, b] = [sw1.value, sw2.value, sb.value];
      let loss = 0, ok = 0; const hit = [0, 0, 0], tot = [0, 0, 0], g = [0, 0, 0];
      for (let r = 0; r < N; r++) {
        const p = sig(w1 * Z[r][0] + w2 * Z[r][1] + b), t = y[r] === task ? 1 : 0;
        loss -= t ? Math.log(p + 1e-12) : Math.log(1 - p + 1e-12);
        const good = (p > 0.5) === (t === 1); ok += good; hit[y[r]] += good; tot[y[r]]++;
        g[0] += (p - t) * Z[r][0]; g[1] += (p - t) * Z[r][1]; g[2] += p - t;
      }
      return { loss: loss / N, acc: ok / N, hit, tot, g: g.map((v) => v / N) };
    };
    const draw = () => {
      const [w1, w2, b] = [sw1.value, sw2.value, sb.value], col = CLS[task].rgb, e = evalNow();
      hc.paint((x, yy) => { const p = sig(w1 * (x - S.mu[0]) / S.sd[0] + w2 * (yy - S.mu[1]) / S.sd[1] + b); return [col[0], col[1], col[2], 0.6 * p]; });
      if (lineEl) lineEl.remove();
      const bd = boundary(w1, w2, b, S);
      lineEl = bd ? c.line(bd, { stroke: "#fff", width: 4 }) : null;
      eq.innerHTML = `ŷ = σ(w₁·z₁ + w₂·z₂ + b) = σ(${fmt(w1, 2)}·z₁ ${w2 < 0 ? "−" : "+"} ${fmt(Math.abs(w2), 2)}·z₂ ${b < 0 ? "−" : "+"} ${fmt(Math.abs(b), 2)})<br>` +
        `<span style="color:#94a3b8;font-size:20px">z₁, z₂: the two descriptors, standardised. White line: ŷ = 0.5.</span>`;
      out.set(`accuracy <span class="${e.acc > 0.9 ? "good" : e.acc > 0.75 ? "warn" : "bad"}">${fmt(100 * e.acc, 1)} %</span> &nbsp; cross-entropy <b>${fmt(e.loss, 3)}</b>`);
      per.replaceChildren(h("table", { class: "xp-tbl" },
        h("tr", {}, h("th", {}, "true class"), h("th", {}, "rows"), h("th", {}, "correct")),
        CLS.map((cl, k) => h("tr", {}, h("td", { html: `<span style="color:${cl.color}">●</span> ${cl.short}` }), h("td", {}, e.tot[k]), h("td", {}, `${fmt(100 * e.hit[k] / e.tot[k], 0)} %`)))));
      lossCh.clear(); lossCh.ruleY(Math.log(2), { stroke: T.faint }); lossCh.note("ln 2: the neuron knows nothing", { corner: "tr", fill: T.muted, size: 18 });
      if (trace.length > 1) lossCh.line(trace.map((v, i) => [i, v]), { stroke: T.thread, width: 3 });
      return e;
    };
    const mk = (label, v) => slider({ label, min: -8, max: 8, value: v, digits: 2, onInput: () => { left = 0; draw(); } });
    const sw1 = mk("w₁ (d4)", 1), sw2 = mk("w₂ (d_spread)", 0), sb = mk("b", 0);
    const tg = toggle({ label: "positive class", options: CLS.map((cl, k) => ({ value: k, label: cl.short, color: cl.color })), value: task,
      onChange: (v) => { task = v; left = 0; trace = []; draw(); } });
    const reset = () => { left = 0; trace = []; sw1.set(1, false); sw2.set(0, false); sb.set(0, false); draw(); };
    api.animate(() => {
      if (left <= 0) return;
      for (let q = 0; q < 4 && left > 0; q++, left--) {
        const e = evalNow(), eta = 1.0;
        sw1.set(Math.max(-8, Math.min(8, sw1.value - eta * e.g[0])), false); sw2.set(Math.max(-8, Math.min(8, sw2.value - eta * e.g[1])), false);
        sb.set(Math.max(-8, Math.min(8, sb.value - eta * e.g[2])), false); trace.push(e.loss);
      }
      const e = draw();
      if (left <= 0) {
        const pos = y.filter((k) => k === task).length / N, base = Math.max(pos, 1 - pos);
        hint.set(e.acc - base > 0.1 ? `<span class="good">One line: ${fmt(100 * e.acc, 0)} %.</span> “Always no” gives ${fmt(100 * base, 0)} %. The rest is overlap of the classes.` :
          `<span class="bad">One line: ${fmt(100 * e.acc, 0)} %.</span> “Always no” gives ${fmt(100 * base, 0)} %. This class is not on one side of a line.`);
      }
    });
    el.append(
      controls(tg, button("gradient descent, 300 steps", () => { trace = []; left = 300; hint.set(""); }, "primary"), button("reset", reset)),
      row(card(hc.el, legend(CLS.map((cl) => [cl.color, cl.label]))),
        h("div", { class: "xp-side", style: { width: "640px" } }, card(sw1, h("br"), sw2, h("br"), sb), card(eq, out, hint), card(per), card(lossCh.el))),
      src());
    api.onShow(draw);
    draw();
  });
});

// ---------------------------------------------------------------------------------------------
// hidden
// ---------------------------------------------------------------------------------------------
register("hidden", (el, api) => {
  const w0 = waiting(el);
  loadCols().then((d) => {
    w0.remove();
    const jx = d.f(AX.x.name), jy = d.f(AX.y.name);
    const trR = d.lab.filter((i) => d.g[i] !== 1), teR = d.lab.filter((i) => d.g[i] === 1), S = standardiser(d.X, [jx, jy], trR);
    const Xtr = stack(trR.map(S.row)), ytr = trR.map((i) => d.y[i]), Xte = stack(teR.map(S.row)), yte = teR.map((i) => d.y[i]);
    const hc = heatChart({ width: 900, height: 640, x: { ...AX.x }, y: { ...AX.y }, margin: { t: 14 } }, 96), c = hc.chart;
    classDots(c, d, trR, jx, jy);
    // the grid of the background, in standardised units
    const G = new Float64Array(hc.nx * hc.ny * 2), [x0, x1] = AX.x.domain, [y0, y1] = AX.y.domain;
    for (let j = 0; j < hc.ny; j++) for (let i = 0; i < hc.nx; i++) {
      G[2 * (j * hc.nx + i)] = (x0 + (i + 0.5) / hc.nx * (x1 - x0) - S.mu[0]) / S.sd[0];
      G[2 * (j * hc.nx + i) + 1] = (y1 - (j + 0.5) / hc.ny * (y1 - y0) - S.mu[1]) / S.sd[1];
    }
    let H = +(api.data.hidden ?? 4), act = api.data.act || "relu", seed = 1, net = null, left = 0, trace = [], lines = [];
    const lossCh = chart({ width: 560, height: 250, x: { domain: [0, 1000], label: "step (Adam, all training rows)" }, y: { domain: [0.2, 1.2], label: "cross-entropy" }, margin: { t: 12, b: 56 } });
    const out = readout("", "big"), info = readout("");
    const start = () => {
      net = makeNet(H ? [2, H, 3] : [2, 3], { act, rand: rng(seed) }); trace = []; left = 0; draw();
    };
    const draw = () => {
      const P = forward(net, G, hc.nx * hc.ny).P;
      let q = 0;
      hc.paint(() => {
        const a = P[3 * q], b = P[3 * q + 1], cc = P[3 * q + 2]; q++;
        const k = a >= b && a >= cc ? 0 : b >= cc ? 1 : 2, pm = Math.max(a, b, cc), col = CLS[k].rgb;
        return [col[0], col[1], col[2], 0.12 + 0.5 * (pm - 1 / 3) * 1.5];
      });
      lines.forEach((l) => l.remove()); lines = [];
      if (H && act !== "linear") for (let u = 0; u < H; u++) {
        const bd = boundary(net.W[0][u], net.W[0][H + u], net.b[0][u], S);
        if (bd) lines.push(c.line(bd, { stroke: "#fff", width: 1.6, opacity: 0.45 }));
      }
      const a = score(forward(net, Xtr, ytr.length).P, ytr, 3), b = score(forward(net, Xte, yte.length).P, yte, 3);
      out.set(`training images A, C, D: <b>${fmt(100 * a.acc, 1)} %</b> &nbsp; new image B: <span class="${b.acc > 0.8 ? "good" : "warn"}">${fmt(100 * b.acc, 1)} %</span>`);
      info.set(`${H ? `2 → ${H} → 3` : "2 → 3 (no hidden layer)"}: <b>${nParams(net.sizes)}</b> parameters. ` +
        (H && act === "linear" ? `<span class="warn">Without a non-linearity the regions stay straight: the layers collapse to one.</span>` :
          H ? "Thin white lines: where each hidden unit switches on." : "One linear layer: three half-planes."));
      lossCh.clear(); lossCh.ruleY(Math.log(3), { stroke: T.faint }); lossCh.note("ln 3", { corner: "tr", fill: T.muted, size: 18 });
      if (trace.length > 1) lossCh.line(trace.map((v, i) => [i, v]), { stroke: T.thread, width: 3 });
      return a;
    };
    api.animate(() => {
      if (left <= 0) return;
      for (let q = 0; q < 8 && left > 0; q++, left--) {
        const fw = forward(net, Xtr, ytr.length); trace.push(score(fw.P, ytr, 3).loss);
        step(net, backward(net, fw, ytr, ytr.length), 0.05, "adam");
      }
      draw();
    });
    const sh = slider({ label: "hidden units H", min: 0, max: 16, step: 1, value: H, digits: 0, onInput: (v) => { H = v; start(); } });
    const ta = toggle({ label: "activation", options: [{ value: "relu", label: "ReLU" }, { value: "tanh", label: "tanh" }, { value: "linear", label: "none (linear)" }], value: act,
      onChange: (v) => { act = v; start(); } });
    el.append(
      controls(sh, ta, button("train, 1000 steps", () => { if (trace.length >= 1000) start(); left = 1000 - trace.length; }, "primary"), button("new random start", () => { seed++; start(); })),
      row(card(hc.el, legend(CLS.map((cl) => [cl.color, cl.label]))),
        h("div", { class: "xp-side", style: { width: "640px" } }, card(out, info), card(lossCh.el),
          card(readout("Background: the class with the highest probability; a strong colour is a confident prediction. Dots: the training rows (every second one)."))))  ,
      src());
    start();
  });
});
