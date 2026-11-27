// The red line of Part II (4D-STEM and ptychography): six stations from one diffraction pattern per
// probe position to light and heavy atoms in 3D.
//   rail      : small progress rail, added to every <section data-station="k">
//   redline   : large SVG of the six stations (outline, summary)
//               data-focus="k" highlights station k; data-mode="summary" shows the results.
import { register, h, s, T } from "./core.js";

export const STATIONS = [
  { key: "measure", label: "Measure", q: "One diffraction pattern at every probe position",
    sum: ["4 dimensions: 2 scan × 2 detector", "~10⁹ numbers per data set"] },
  { key: "model", label: "Model", q: "I = |F[P · O]|²: the detector loses the phase",
    sum: ["I = |F[P · O]|²", "nonlinear forward model"] },
  { key: "reduce", label: "Reduce", q: "Virtual detectors and centre of mass: direct images",
    sum: ["virtual detectors, centre of mass", "ADF uses a few % of the electrons"] },
  { key: "invert", label: "Invert", q: "Ptychography: overlap makes the phase recoverable",
    sum: ["overlap gives back the phase", "phase image beyond the aperture limit"] },
  { key: "limits", label: "Limits", q: "Dose and thickness: multiple scattering needs multislice",
    sum: ["noise sets the precision", "thin model fails above a few nm"] },
  { key: "apply", label: "Apply", q: "3D: ptychographic tomography and the scattering matrix",
    sum: ["multislice + tomography", "light and heavy atoms in 3D"] },
];

// ---------------------------------------------------------------------------------------------
// Icons, drawn in a 100 x 100 box centred on (0, 0)
// ---------------------------------------------------------------------------------------------
function icon(key, col) {
  const st = { stroke: col, "stroke-width": 5, fill: "none", "stroke-linecap": "round", "stroke-linejoin": "round" };
  const g = s("g");
  if (key === "measure") {
    // a converged beam onto a grid of small diffraction disks (one per probe position)
    g.append(s("path", { d: "M-16 -44 L0 -22 L16 -44 Z", fill: col, opacity: 0.45, stroke: "none" }));
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++)
      g.append(s("circle", { cx: 16 * j, cy: 8 + 15 * i, r: 5.5, fill: col, opacity: i === 0 && j === 0 ? 1 : 0.5 }));
    g.append(s("rect", { x: -30, y: -15, width: 60, height: 46, rx: 4, ...st, "stroke-width": 3 }));
  } else if (key === "model") {
    g.append(s("rect", { x: -24, y: -18, width: 48, height: 36, rx: 4, ...st, "stroke-width": 4 }));
    g.append(s("text", { x: 0, y: 8, "text-anchor": "middle", fill: col, "font-size": 21, "font-style": "italic", "font-family": "serif" }, "|F|²"));
    g.append(s("path", { d: "M-44 0 H-28 M-35 -7 L-28 0 L-35 7 M28 0 H44 M37 -7 L44 0 L37 7", ...st, "stroke-width": 4 }));
  } else if (key === "reduce") {
    // a pattern with a bright disk and an annular (ADF) detector around it
    g.append(s("circle", { r: 12, fill: col, opacity: 0.9 }));
    g.append(s("circle", { r: 29, ...st, "stroke-width": 11, opacity: 0.45 }));
    g.append(s("path", { d: "M0 0 L9 -6", ...st, stroke: "#0f172a", "stroke-width": 3 }));
  } else if (key === "invert") {
    // ptychography: overlapping probe circles
    for (const [x, y] of [[-12, -8], [8, -8], [-2, 10]]) g.append(s("circle", { cx: x, cy: y, r: 20, ...st, "stroke-width": 4, fill: col, "fill-opacity": 0.12 }));
  } else if (key === "limits") {
    // slices of a thick sample and a beam that bends from slice to slice
    for (const y of [-24, -8, 8, 24]) g.append(s("path", { d: `M-32 ${y} H32`, ...st, "stroke-width": 3, opacity: 0.55 }));
    g.append(s("path", { d: "M-4 -40 L2 -24 L-6 -8 L4 8 L-4 24 L2 40", ...st, "stroke-width": 4 }));
  } else if (key === "apply") {
    const cols = ["#34d399", "#60a5fa", "#fb923c"];
    let k = 0;
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
      const x = 22 * j + (i % 2 ? 11 : 0), y = 20 * i;
      if (Math.abs(x) > 34) continue;
      g.append(s("circle", { cx: x, cy: y, r: 10, fill: col === T.muted ? col : cols[k++ % 3], opacity: 0.95 }));
    }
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
  // the loop: a wrong result (station 5, the thin model fails) sends you back to the forward model (station 2)
  const [p4x, p4y] = pos[1], [p6x, p6y] = pos[4];
  const loop = s("path", { d: `M${p6x - 10},${p6y - 72} C${p6x - 160},${p6y - 250} ${p4x + 160},${p4y - 250} ${p4x + 10},${p4y - 72}`,
    fill: "none", stroke: T.thread, "stroke-width": 3, "stroke-dasharray": "10 9", "marker-end": "url(#xparrow)", opacity: 0.8 });
  const loopLabel = s("text", { x: W - 20, y: 52, "text-anchor": "end", fill: "#fda4af", "font-size": 24, "font-style": "italic" },
    "when the model fails, improve the forward model: multislice");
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

