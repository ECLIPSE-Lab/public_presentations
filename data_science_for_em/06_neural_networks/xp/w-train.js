// Train and validate group (Acts 4 and 5), on real data (STEM-Bank-26):
//   train   : a network 6 - 32 - 3 on the six descriptors, trained in the browser. Learning rate, optimiser, batch size and
//             input standardisation set the loss curve. Training images A, C, D; new image B.
//   init    : the signal through 12 hidden layers at the start of the training: activation scale and gradient size for
//             every layer, as a function of the weight scale and of the activation.
//   overfit : stored loss curves (xp/prep/make_nets.py) for three network sizes and three weight decays: where the
//             loss on the new image turns up, and where early stopping stops.
import { register, T, fmt, rng, h, row, card, controls, readout, slider, toggle, button, legend, chart } from "./core.js";
import { GEOM, src, waiting, loadCols, loadPatches, loadNets, standardiser, stack, makeNet, forward, backward, step, score, nParams } from "./w6-common.js";

// ---------------------------------------------------------------------------------------------
// train
// ---------------------------------------------------------------------------------------------
register("train", (el, api) => {
  const w0 = waiting(el);
  loadCols().then((d) => {
    w0.remove();
    const cols = GEOM.map(d.f), trR = d.lab.filter((i) => d.g[i] !== 1), teR = d.lab.filter((i) => d.g[i] === 1);
    const S = standardiser(d.X, cols, trR), raw = (i) => Float64Array.from(cols, (j) => d.X[i][j]);
    const ytr = trR.map((i) => d.y[i]), yte = teR.map((i) => d.y[i]), n = ytr.length, EPOCHS = 100;
    const DATA = { yes: [stack(trR.map(S.row)), stack(teR.map(S.row))], no: [stack(trR.map(raw)), stack(teR.map(raw))] };
    let lr = +(api.data.lr ?? 0.1), opt = api.data.opt || "sgd", std = "yes", bs = 32, cur = null, old = [], seed = 1;
    const ch = chart({ width: 1080, height: 640, x: { domain: [0, EPOCHS], label: "epoch (one pass through the 1 354 training rows)" },
      y: { domain: [0.2, 6], type: "log", label: "cross-entropy", ticks: [0.2, 0.3, 0.5, 1, 2, 5], tickFormat: (v) => String(v) }, margin: { t: 16 } });
    const out = readout("", "big"), info = readout("");
    const label = (r) => `${r.opt}, η = ${fmt(r.lr, r.lr < 0.01 ? 4 : r.lr < 1 ? 3 : 1)}, batch ${r.bs >= n ? "all" : r.bs}${r.std === "no" ? ", not standardised" : ""}`;
    const clip = (v) => (Number.isFinite(v) ? Math.min(v, 5.9) : 5.9);
    const draw = () => {
      ch.clear(); ch.ruleY(Math.log(3), { stroke: T.faint }); ch.text(EPOCHS, Math.log(3), "ln 3 = 1.10: uniform guess", { anchor: "end", dy: -8, fill: T.muted, size: 18 });
      old.forEach((r, q) => ch.line(r.tr.map((v, i) => [i, clip(v)]), { stroke: T.faint, width: 2.5, opacity: 0.9 - 0.25 * q }));
      if (cur) {
        ch.line(cur.tr.map((v, i) => [i, clip(v)]), { stroke: T.data, width: 4 });
        ch.line(cur.te.map((v, i) => [i, clip(v)]), { stroke: T.thread, width: 4 });
        const k = cur.tr.length - 1, bad = cur.dead;
        out.set(bad ? `<span class="bad">Diverged after ${k} epoch${k === 1 ? "" : "s"}: the loss is not a number.</span>` :
          `epoch ${k}: training <b>${fmt(cur.tr[k], 3)}</b>, new image <b>${fmt(cur.te[k], 3)}</b>, accuracy on the new image <span class="${cur.acc > 0.82 ? "good" : "warn"}">${fmt(100 * cur.acc, 1)} %</span>`);
      }
      info.set(old.length ? `Grey: earlier runs (training loss). The run before this one: ${label(old[0])}.` : "Each run starts from the same random weights (He initialisation).");
    };
    const start = () => {
      if (cur && cur.tr.length > 2) old = [cur, ...old].slice(0, 3);
      const net = makeNet([6, 32, 3], { act: "relu", rand: rng(seed) }), [A, B] = DATA[std];
      const s0 = score(forward(net, A, n).P, ytr, 3), s1 = score(forward(net, B, yte.length).P, yte, 3);
      cur = { net, lr, opt, std, bs, A, B, tr: [s0.loss], te: [s1.loss], acc: s1.acc, r: rng(7), dead: false, on: true };
      draw();
    };
    api.animate(() => {
      if (!cur || !cur.on) return;
      const { net, A, B } = cur, o = Array.from({ length: n }, (_, i) => i), m = Math.min(cur.bs, n);
      for (let i = n - 1; i > 0; i--) { const j = Math.floor(cur.r.u() * (i + 1)); [o[i], o[j]] = [o[j], o[i]]; }
      for (let a = 0; a + (m === n ? n : 1) <= n; a += m) {
        const k = o.slice(a, a + m), Xb = new Float64Array(k.length * 6), yb = k.map((i) => ytr[i]);
        k.forEach((i, q) => Xb.set(A.subarray(6 * i, 6 * i + 6), 6 * q));
        step(net, backward(net, forward(net, Xb, k.length), yb, k.length), cur.lr, cur.opt);
      }
      const s0 = score(forward(net, A, n).P, ytr, 3), s1 = score(forward(net, B, yte.length).P, yte, 3);
      cur.tr.push(s0.loss); cur.te.push(s1.loss); cur.acc = s1.acc;
      if (!Number.isFinite(s0.loss) || s0.loss > 50) { cur.dead = true; cur.on = false; }
      if (cur.tr.length > EPOCHS) cur.on = false;
      draw();
    });
    el.append(
      controls(
        slider({ label: "learning rate η", min: 1e-4, max: 30, value: lr, log: true, format: (v) => (v < 0.01 ? v.toExponential(1) : fmt(v, v < 1 ? 3 : 1)), onInput: (v) => { lr = v; } }),
        toggle({ label: "optimiser", options: [{ value: "sgd", label: "SGD" }, { value: "momentum", label: "momentum" }, { value: "adam", label: "Adam" }], value: opt, onChange: (v) => { opt = v; } }),
        toggle({ label: "batch", options: [{ value: 8, label: "8" }, { value: 32, label: "32" }, { value: 1e9, label: "all" }], value: bs, onChange: (v) => { bs = v; } }),
        toggle({ label: "inputs", options: [{ value: "yes", label: "standardised" }, { value: "no", label: "as measured" }], value: std, onChange: (v) => { std = v; } }),
        button("run 100 epochs", start, "primary"), button("clear", () => { old = []; cur = null; out.set(""); draw(); })),
      row(card(ch.el, legend([[T.data, "training images A, C, D"], [T.thread, "new image B"], [T.faint, "earlier runs"]])),
        h("div", { class: "xp-side", style: { width: "560px" } }, card(out, info),
          card(readout(`Network 6 → 32 → 3, ReLU, <b>${nParams([6, 32, 3])}</b> parameters.<br>Six descriptors of Week 5: ${GEOM.join(", ")}.<br>Try η = 0.003, 0.1, 3 and 30 with SGD. Then Adam with η = 0.003.`)))),
      src());
    draw();
  });
});

// ---------------------------------------------------------------------------------------------
// init
// ---------------------------------------------------------------------------------------------
register("init", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadCols(), loadPatches()]).then(([d, P]) => {
    w0.remove();
    const rows = d.lab.filter((i, q) => d.g[i] === 1 && q % 3 === 0).slice(0, 160), X = stack(rows.map((i) => P.z[i])), y = rows.map((i) => d.y[i]), n = rows.length;
    const DEPTH = 12, sizes = [P.M, ...new Array(DEPTH).fill(64), 3];
    let act = api.data.act || "tanh", sc = +(api.data.scale ?? 1);
    const xs = { domain: [0.5, DEPTH + 0.5], label: "hidden layer", ticks: Array.from({ length: DEPTH }, (_, i) => i + 1) };
    const lf = (v) => (v >= 1e-3 && v < 1e4 ? String(+v.toPrecision(1)) : `10${String(Math.round(Math.log10(v))).replace("-", "⁻").replace(/\d/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c])}`);
    const c1 = chart({ width: 860, height: 600, x: xs, y: { domain: [1e-8, 1e4], type: "log", label: "spread (std) of the activations", tickFormat: lf, ticks: [1e-8, 1e-6, 1e-4, 1e-2, 1, 1e2, 1e4] }, title: "forward: activations", margin: { t: 46, l: 104 } });
    const c2 = chart({ width: 860, height: 600, x: xs, y: { domain: [1e-12, 1e6], type: "log", label: "size of the gradient ‖∂L/∂W‖", tickFormat: lf, ticks: [1e-12, 1e-9, 1e-6, 1e-3, 1, 1e3, 1e6] }, title: "backward: gradients", margin: { t: 46, l: 104 } });
    const out = readout("", "big");
    const draw = () => {
      const net = makeNet(sizes, { act: "tanh", rand: rng(3), scale: sc }); net.act = act;       // Var(w) = scale² / D_in for every activation
      const fw = forward(net, X, n), g = backward(net, fw, y, n);
      const sd = [], gn = [];
      for (let l = 1; l <= DEPTH; l++) {
        const a = fw.A[l]; let m = 0, q = 0;
        for (const v of a) m += v; m /= a.length;
        for (const v of a) q += (v - m) ** 2;
        sd.push(Math.sqrt(q / a.length));
        gn.push(Math.sqrt(g.gW[l - 1].reduce((s2, v) => s2 + v * v, 0)));
      }
      const cl = (v, lo, hi) => Math.max(lo * 1.0001, Math.min(hi, v || 0));
      c1.clear(); c1.ruleY(1, { stroke: T.truth, dash: "6 6" });
      c1.bars(sd.map((v, l) => [l + 0.6, l + 1.4, cl(v, 1e-8, 1e4)]), { fill: T.gauss, opacity: 0.85 });
      c2.clear();
      c2.bars(gn.map((v, l) => [l + 0.6, l + 1.4, cl(v, 1e-12, 1e6)]), { fill: T.thread, opacity: 0.85 });
      const ratio = gn[0] / gn[DEPTH - 1], sig = sd[DEPTH - 1] / sd[0];
      const f = (v) => (v > 1e4 || v < 1e-2 ? `10<sup>${Math.round(Math.log10(v))}</sup>` : fmt(v, 2));
      const gOk = ratio > 0.05 && ratio < 20, sOk = sig > 0.2 && sig < 5 && !(act !== "relu" && sd[DEPTH - 1] > 0.8 && act === "tanh");
      out.set(`Var(w) = ${fmt(sc * sc, 2)} / D<sub>in</sub>. Activation spread: layer 1 <b>${f(sd[0])}</b> → layer ${DEPTH} <span class="${sOk ? "good" : "bad"}">${f(sd[DEPTH - 1])}</span>. ` +
        `Gradient of layer 1 / layer ${DEPTH}: <span class="${gOk ? "good" : "bad"}">${f(ratio)}</span>. ` +
        (ratio < 0.05 ? "The gradient vanishes: the first layers do not learn." : ratio > 20 ? "The gradient explodes: the first steps overshoot." :
          sig < 0.2 ? "The signal dies on the way up: the output does not depend on the input." : !sOk ? "The units saturate at ±1." : "Signal and gradient keep their size: all layers learn."));
    };
    const ss = slider({ label: "weight scale s, Var(w) = s² / D<sub>in</sub>", min: 0.2, max: 4, value: sc, log: true, digits: 2, onInput: (v) => { sc = v; draw(); } });
    el.append(
      controls(toggle({ label: "activation", options: [{ value: "tanh", label: "tanh" }, { value: "relu", label: "ReLU" }, { value: "sigmoid", label: "sigmoid" }], value: act, onChange: (v) => { act = v; draw(); } }),
        ss, button("Xavier: s = 1", () => ss.set(1)), button("He: s = √2", () => ss.set(Math.SQRT2))),
      row(card(c1.el), card(c2.el)),
      out,
      src(`A network 256 → 12 × 64 → 3 at the start of the training, before any step. Input: 160 real patches of image B. ${"Data: STEM-Bank-26 (Hollyer &amp; Stach 2026), CC BY 4.0."}`));
    draw();
  });
});

// ---------------------------------------------------------------------------------------------
// overfit
// ---------------------------------------------------------------------------------------------
register("overfit", (el, api) => {
  const w0 = waiting(el);
  loadNets().then((N) => {
    w0.remove();
    const SZ = { descriptors: ["6-8-3", "6-32-3", "6-256-256-3"], patches: ["256-8-3", "256-64-32-3", "256-256-256-3"] };
    let inp = api.data.input || "descriptors", si = +(api.data.size ?? 2), wd = "0";
    const yax = { domain: [0.02, 3], type: "log", label: "cross-entropy", ticks: [0.03, 0.1, 0.3, 1, 3], tickFormat: (v) => String(v) };
    const ch = chart({ width: 1080, height: 640, x: { domain: [1, 600], type: "log", label: "epoch", ticks: [1, 3, 10, 30, 100, 300, 600], tickFormat: (v) => String(v) },
      y: yax, margin: { t: 16 } });
    const out = readout("", "big"), info = readout("");
    const tsize = toggle({ label: "network", options: [0, 1, 2].map((q) => ({ value: q, label: "" })), value: si, onChange: (v) => { si = v; draw(); } });
    const relabel = () => tsize.querySelectorAll("button").forEach((b, q) => { b.textContent = SZ[inp][q].replace(/-/g, " → "); });
    const draw = () => {
      const c = N.curves[`${inp}|${SZ[inp][si]}|${wd}`], n = c.train.length, k = c.best;
      const lo = inp === "patches" ? 1e-4 : 0.02;
      yax.ticks = inp === "patches" ? [1e-4, 1e-3, 0.01, 0.1, 1] : [0.03, 0.1, 0.3, 1, 3];
      ch.setDomain([1, n], [lo, 3]); ch.clear();
      const cl = (v) => Math.max(lo * 1.02, Math.min(2.9, v));
      ch.line(c.train.map((v, i) => [i + 1, cl(v)]), { stroke: T.data, width: 4 });
      ch.line(c.val.map((v, i) => [i + 1, cl(v)]), { stroke: T.thread, width: 4 });
      ch.ruleX(k + 1, { stroke: T.truth, width: 3 }); ch.dots([[k + 1, cl(c.val[k])]], { r: 9, fill: T.truth, stroke: "#fff" });
      ch.text(k + 1, 2.9, `stop: epoch ${k + 1}`, { dx: k + 1 > n / 3 ? -10 : 10, dy: 24, anchor: k + 1 > n / 3 ? "end" : "start", fill: T.truth, size: 21, weight: 700 });
      const gap = c.val[n - 1] / c.val[k];
      out.set(`<b>${c.params.toLocaleString("en-US").replace(/,/g, " ")}</b> parameters, 1 354 training rows. New image B: best loss <span class="good">${fmt(c.val[k], 3)}</span> at epoch ${k + 1} ` +
        `(${fmt(100 * c.acc[k], 1)} %); last epoch <span class="${gap > 1.5 ? "bad" : "warn"}">${fmt(c.val[n - 1], 3)}</span> (${fmt(100 * c.acc[n - 1], 1)} %).`);
      info.set(`Training loss at the last epoch: <b>${c.train[n - 1] < 1e-3 ? c.train[n - 1].toExponential(0) : fmt(c.train[n - 1], 3)}</b>. ` +
        (gap > 1.5 ? "The network learns the training rows by heart; the loss on the new image rises." : "The two curves stay together: no strong overfitting in this run."));
    };
    el.append(
      controls(toggle({ label: "input", options: [{ value: "descriptors", label: "6 descriptors" }, { value: "patches", label: "256 pixels" }], value: inp, onChange: (v) => { inp = v; relabel(); draw(); } }),
        tsize,
        toggle({ label: "weight decay λ", options: [{ value: "0", label: "0" }, { value: "0.001", label: "0.001" }, { value: "0.01", label: "0.01" }], value: wd, onChange: (v) => { wd = v; draw(); } })),
      row(card(ch.el, legend([[T.data, "training images A, C, D"], [T.thread, "new image B"], [T.truth, "early stopping"]])),
        h("div", { class: "xp-side", style: { width: "560px" } }, card(out), card(info),
          card(readout("Adam, batch 64. Weight decay adds λ·w to every weight gradient.<br>In practice the stopping epoch comes from a <b>validation image</b>, not from the test image.")))),
      src());
    relabel(); draw();
  });
});
