// The red line of Week 8: six stations on the way from a handful of labels to a model that you can trust:
// more data from the same labels, knowledge from other images, labels from a simulator, features from unlabelled images.
//   rail      : small progress rail, added to every <section data-station="k">
//   redline   : large SVG of the six stations (outline, act dividers, summary)
//               data-focus="k" highlights station k; data-mode="summary" shows the results.
import { register, h, s, T } from "./core.js";

export const STATIONS = [
  { key: "few", label: "Few labels", q: "How many labels does a network need?",
    sum: ["6 labels: 86 ± 7 %", "all labels, rotated: 43 %"] },
  { key: "augment", label: "Augment", q: "Which changes keep the label?",
    sum: ["6 labels, rotated: 93 %", "split first, then augment"] },
  { key: "transfer", label: "Transfer", q: "Can a network trained on photographs help?",
    sum: ["keep the backbone, new head", "two learning rates: 35 → 96.5 %"] },
  { key: "simulate", label: "Simulate", q: "Can we make the labels ourselves?",
    sum: ["0 real labels: 96 %", "one feature left out: 64 %"] },
  { key: "ssl", label: "Self-supervise", q: "Can the unlabelled images teach?",
    sum: ["12 labels: 89 → 96 %", "the views are the labels"] },
  { key: "probe", label: "Probe", q: "How good is an embedding?",
    sum: ["6 labels: 79 to 96 %", "state the protocol and N"] },
];

// ---------------------------------------------------------------------------------------------
// Icons, drawn in a 100 x 100 box centred on (0, 0)
// ---------------------------------------------------------------------------------------------
function icon(key, col) {
  const st = { stroke: col, "stroke-width": 5, fill: "none", "stroke-linecap": "round", "stroke-linejoin": "round" };
  const g = s("g");
  if (key === "few") {
    const on = new Set([1, 7, 14]);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      const k = 4 * i + j;
      g.append(s("circle", { cx: -30 + 20 * j, cy: -30 + 20 * i, r: on.has(k) ? 8 : 6, fill: on.has(k) ? col : "none", stroke: col, "stroke-width": 2.5, opacity: on.has(k) ? 1 : 0.4 }));
    }
  } else if (key === "augment") {
    g.append(s("rect", { x: -24, y: -24, width: 48, height: 48, rx: 5, ...st, "stroke-width": 3.5, opacity: 0.4 }));
    g.append(s("rect", { x: -24, y: -24, width: 48, height: 48, rx: 5, ...st, "stroke-width": 4.5, transform: "rotate(28)" }));
    g.append(s("circle", { cx: -9, cy: -9, r: 6, fill: col, transform: "rotate(28)" }));
    g.append(s("circle", { cx: -9, cy: -9, r: 6, fill: col, opacity: 0.4 }));
  } else if (key === "transfer") {
    g.append(s("rect", { x: -38, y: -26, width: 34, height: 52, rx: 5, ...st, "stroke-width": 4 }));
    for (const yy of [-12, 2, 16]) g.append(s("line", { x1: -30, x2: -12, y1: yy, y2: yy, stroke: col, "stroke-width": 3.5, opacity: 0.6 }));
    g.append(s("path", { d: "M2 0 H22 M15 -8 L23 0 L15 8", ...st, "stroke-width": 4.5 }));
    g.append(s("rect", { x: 28, y: -12, width: 12, height: 24, rx: 3, fill: col }));
  } else if (key === "simulate") {
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
      g.append(s("circle", { cx: -24 + 24 * j, cy: -24 + 24 * i, r: j < 2 ? 7.5 : 4.5, fill: col, opacity: j < 2 ? 1 : 0.55 }));
    g.append(s("rect", { x: -40, y: -40, width: 80, height: 80, rx: 6, ...st, "stroke-width": 3, "stroke-dasharray": "7 7", opacity: 0.7 }));
  } else if (key === "ssl") {
    g.append(s("rect", { x: -40, y: -18, width: 30, height: 30, rx: 4, ...st, "stroke-width": 4 }));
    g.append(s("rect", { x: 10, y: -18, width: 30, height: 30, rx: 4, ...st, "stroke-width": 4, transform: "rotate(18 25 -3)" }));
    g.append(s("path", { d: "M-25 20 C-25 40 25 40 25 22", ...st, "stroke-width": 3.5 }));
    g.append(s("path", { d: "M-31 27 L-25 19 L-18 27 M19 30 L25 21 L32 28", ...st, "stroke-width": 3.5 }));
  } else if (key === "probe") {
    for (const [x, y] of [[-26, -22], [-12, -30], [-30, -4], [-10, -10]]) g.append(s("circle", { cx: x, cy: y, r: 6.5, fill: col }));
    for (const [x, y] of [[14, 12], [28, 2], [10, 30], [30, 26]]) g.append(s("circle", { cx: x, cy: y, r: 6.5, fill: "none", stroke: col, "stroke-width": 3 }));
    g.append(s("line", { x1: -36, y1: 28, x2: 36, y2: -30, ...st, "stroke-width": 4.5 }));
  }
  return g;
}

// ---------------------------------------------------------------------------------------------
// Rail: the six stations as a thin red line at the top right of every slide
// ---------------------------------------------------------------------------------------------
function rail(k) {
  const W = 760, x0 = 40, dx = (W - 2 * x0) / 5, y = 15;
  const svg = s("svg", { class: "xp-rail", viewBox: `0 0 ${W} 46`, width: W, height: 46 });
  svg.append(s("line", { x1: x0, x2: x0 + 5 * dx, y1: y, y2: y, stroke: T.faint, "stroke-width": 3 }));
  if (k > 1) svg.append(s("line", { x1: x0, x2: x0 + (k - 1) * dx, y1: y, y2: y, stroke: T.thread, "stroke-width": 4 }));
  STATIONS.forEach((st, i) => {
    const x = x0 + i * dx, n = i + 1, cur = n === k, done = n < k;
    svg.append(s("circle", { cx: x, cy: y, r: cur ? 10 : 6.5, fill: cur || done ? T.thread : "#1e293b",
      stroke: cur ? "#fff" : done ? T.thread : T.faint, "stroke-width": cur ? 3 : 2 }));
    svg.append(s("text", { x, y: 42, "text-anchor": "middle", "font-size": 17, "font-family": "Inter, sans-serif",
      fill: cur ? "#fff" : done ? "#fda4af" : T.muted, "font-weight": cur ? 700 : 400 }, st.label));
  });
  return svg;
}

function addRails() {
  for (const sec of document.querySelectorAll("section[data-station]")) {
    if (sec.querySelector(":scope > .xp-rail")) continue;
    const k = +sec.dataset.station;
    if (k >= 1 && k <= 6) sec.prepend(rail(k));
  }
}
addRails();

// ---------------------------------------------------------------------------------------------
// The large red line
// ---------------------------------------------------------------------------------------------
register("redline", (el, api) => {
  const focus = +(api.data.focus || 0), summary = api.data.mode === "summary";
  const W = 1760, H = summary ? 660 : 600, x0 = 150, dx = (W - 2 * x0) / 5;
  const pos = STATIONS.map((_, i) => [x0 + i * dx, 310 + (i % 2 ? 40 : -40)]);
  const svg = s("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "xp-chart" });
  svg.append(s("defs", {},
    s("filter", { id: "xpglow", x: "-50%", y: "-50%", width: "200%", height: "200%" },
      s("feGaussianBlur", { stdDeviation: 6, result: "b" }),
      s("feMerge", {}, s("feMergeNode", { in: "b" }), s("feMergeNode", { in: "SourceGraphic" }))),
    s("marker", { id: "xparrow", viewBox: "0 0 10 10", refX: 6, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" },
      s("path", { d: "M0 0 L10 5 L0 10 Z", fill: T.thread }))));

  // smooth path through the station centres
  let d = `M${pos[0][0] - 110},${pos[0][1] + 40} C${pos[0][0] - 60},${pos[0][1] + 10} ${pos[0][0] - 50},${pos[0][1]} ${pos[0][0]},${pos[0][1]}`;
  for (let i = 1; i < pos.length; i++) {
    const [ax, ay] = pos[i - 1], [bx, by] = pos[i];
    d += ` C${ax + dx * 0.45},${ay} ${bx - dx * 0.45},${by} ${bx},${by}`;
  }
  const [lx, ly] = pos[5];
  d += ` C${lx + 50},${ly} ${lx + 60},${ly - 10} ${lx + 110},${ly - 40}`;
  const base = s("path", { d, fill: "none", stroke: T.faint, "stroke-width": 5, opacity: 0.6 });
  const thread = s("path", { d, fill: "none", stroke: T.thread, "stroke-width": 7, "stroke-linecap": "round", filter: "url(#xpglow)" });
  // the loop: every station needs labelled test data
  const [p1x, p1y] = pos[0], [p6x, p6y] = pos[5];
  const loop = s("path", { d: `M${p6x - 10},${p6y - 72} C${p6x - 260},${p6y - 300} ${p1x + 260},${p1y - 300} ${p1x + 10},${p1y - 72}`,
    fill: "none", stroke: T.thread, "stroke-width": 3, "stroke-dasharray": "10 9", "marker-end": "url(#xparrow)", opacity: 0.8 });
  const loopLabel = s("text", { x: W / 2, y: 46, "text-anchor": "middle", fill: "#fda4af", "font-size": 24, "font-style": "italic" },
    "every method needs labels for one thing: an honest test on a new image");
  svg.append(base, thread, loop, loopLabel);

  const nodes = STATIONS.map((st, i) => {
    const [x, y] = pos[i], n = i + 1, on = !focus || focus === n, cur = focus === n;
    const g = s("g", { transform: `translate(${x} ${y})`, opacity: on ? 1 : 0.38 });
    g.append(s("circle", { r: cur ? 74 : 62, fill: "#0f172a", stroke: on ? T.thread : T.faint, "stroke-width": cur ? 6 : 4 }));
    g.append(icon(st.key, on ? "#f8fafc" : T.muted));
    g.append(s("text", { y: (cur ? 74 : 62) + 44, "text-anchor": "middle", fill: on ? "#fff" : T.muted,
      "font-size": cur ? 38 : 32, "font-weight": 700, "font-family": "Outfit, sans-serif" }, `${n} · ${st.label}`));
    const lines = summary ? st.sum : focus ? [] : wrap(st.q, 22);
    lines.forEach((t, j) => g.append(s("text", { class: "xp-rl-sub", y: (cur ? 74 : 62) + 84 + j * 32, "text-anchor": "middle",
      fill: summary ? "#fda4af" : cur ? "#fde68a" : T.muted, "font-size": summary ? 23 : cur ? 28 : 22, "font-weight": summary ? 600 : 400 }, t)));
    svg.append(g);
    return g;
  });

  const electron = s("circle", { r: 11, fill: "#fff", stroke: T.thread, "stroke-width": 4, filter: "url(#xpglow)" });
  svg.append(electron);
  el.append(svg);

  // Draw the thread up to the focus station, then let a marker run along it.
  let L = 0, stops = [], t0 = 0;
  const measure = () => {
    L = thread.getTotalLength();
    stops = pos.map(([px]) => { let lo = 0, hi = L; for (let k = 0; k < 30; k++) { const m = (lo + hi) / 2; if (thread.getPointAtLength(m).x < px) lo = m; else hi = m; } return lo; });
  };
  const target = () => (focus ? stops[focus - 1] : L);
  api.onShow(() => {
    if (!L) measure();
    t0 = performance.now() / 1000;
    thread.setAttribute("stroke-dasharray", `${L} ${L}`);
    nodes.forEach((g) => g.querySelectorAll(".xp-rl-sub").forEach((t) => { t.style.transition = "none"; t.style.opacity = summary ? 0 : 1; }));
  });
  api.animate((dt, t) => {
    if (!L) return;
    const age = t - t0, end = target(), draw = Math.min(end, end * Math.min(1, age / 2.2));
    thread.setAttribute("stroke-dashoffset", L - draw);
    // the electron follows the drawing front, then keeps cycling along the drawn part
    const run = age < 2.2 ? draw : (((age - 2.2) * 260) % (end + 1));
    const p = thread.getPointAtLength(Math.max(0, run));
    electron.setAttribute("cx", p.x); electron.setAttribute("cy", p.y);
    if (summary) nodes.forEach((g, i) => { if (age > 0.5 + 0.45 * i) g.querySelectorAll(".xp-rl-sub").forEach((x) => { x.style.transition = "opacity .5s"; x.style.opacity = 1; }); });
  });
});

function wrap(text, n) {
  const out = [];
  let line = "";
  for (const w of text.split(" ")) {
    if ((line + " " + w).trim().length > n && line) { out.push(line); line = w; } else line = (line + " " + w).trim();
  }
  if (line) out.push(line);
  return out;
}

