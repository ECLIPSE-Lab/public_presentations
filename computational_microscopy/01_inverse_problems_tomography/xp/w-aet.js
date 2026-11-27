// Atomic electron tomography of one real nanoparticle (NiPdPt, "MEA-1", Moniri, Yang et al. 2023):
//   tiltseries : the 44 measured ADF-STEM images, the tilt geometry and the sinogram of one row.
//   volume     : two slice views of the published 3D reconstruction (the missing wedge stretches atoms).
//   atoms      : the 2 436 traced atoms in 3D, coloured by element, with a cut plane.
//   puzzle     : the tomography puzzle with numbers: a 3 x 3 grid from its row, column and diagonal sums.
import { register, T, h, s, row, col, card, controls, readout, slider, toggle, button, imageCanvas, fmt, rng } from "./core.js";
import { loadData } from "./data.js";

const SRC = "Data: Moniri, Yang et al., Nature 624, 564 (2023), particle MEA-1 (NiPdPt)";
const src = () => h("div", { style: { fontSize: "17px", color: "#64748b", marginTop: "6px" } }, SRC);
const waiting = (el) => { const w = h("div", { class: "xp-caption" }, "loading data …"); el.append(w); return w; };
const fail = (el, w, name) => (err) => { console.error(err); w.textContent = `${name}: ${err.message}`; };

const IMG = {};
function image(name) {
  if (!IMG[name]) IMG[name] = new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = () => rej(new Error(`image ${name}.png did not load`));
    im.src = new URL(`../img/${name}.png`, import.meta.url).href;
  });
  return IMG[name];
}

// Draw tile i of a montage into the whole canvas.
function drawTile(ctx, im, desc, i, W, H) {
  const t = desc.tile, sx = (i % desc.cols) * t, sy = Math.floor(i / desc.cols) * t;
  ctx.imageSmoothingEnabled = true;
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, W, H);
  ctx.drawImage(im, sx, sy, t, t, 0, 0, W, H);
}

// Scale bar of 1 nm at the bottom left of a canvas that shows n original pixels over W canvas pixels.
function scaleBar(ctx, W, H, n, px) {
  const L = (10 / px) * (W / n), x = 24, y = H - 28;
  ctx.fillStyle = "#fff"; ctx.fillRect(x, y, L, 8);
  ctx.font = "600 22px Inter, sans-serif"; ctx.textAlign = "center";
  ctx.lineWidth = 4; ctx.strokeStyle = "rgba(0,0,0,0.7)"; ctx.strokeText("1 nm", x + L / 2, y - 10);
  ctx.fillText("1 nm", x + L / 2, y - 10);
}

function canvas(W, H) {
  const cv = h("canvas", { width: W, height: H, class: "xp-image" });
  cv.style.width = `${W}px`; cv.style.height = `${H}px`;
  return cv;
}

// ---------------------------------------------------------------------------------------------
// tiltseries
// ---------------------------------------------------------------------------------------------
register("tiltseries", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadData("tomo"), image("tilt_montage")]).then(([d, im]) => {
    w0.remove();
    const nT = d.theta.length, n = d.n, S = 590;
    const cv = canvas(S, S), ctx = cv.getContext("2d");

    // schematic: the beam from the top, the holder tilted by theta
    const SW = 520, SH = 250, cx = SW / 2, cy = 140;
    const svg = s("svg", { width: SW, height: SH, viewBox: `0 0 ${SW} ${SH}`, class: "xp-chart" });
    const tmin = d.theta[0], tmax = d.theta[nT - 1], R = 100;
    const arc = (a0, a1, r) => {
      const p = (a) => [cx + r * Math.sin((a * Math.PI) / 180), cy - r * Math.cos((a * Math.PI) / 180)];
      const [x0, y0] = p(a0), [x1, y1] = p(a1);
      return `M${cx},${cy} L${x0},${y0} A${r},${r} 0 0 1 ${x1},${y1} Z`;
    };
    svg.append(
      s("path", { d: arc(tmin, tmax, R), fill: T.truth, opacity: 0.14 }),
      s("path", { d: arc(tmax, 90, R), fill: T.thread, opacity: 0.12 }),
      s("path", { d: arc(-90, tmin, R), fill: T.thread, opacity: 0.12 }),
      s("text", { x: cx + 118, y: cy - 40, fill: "#fda4af", "font-size": 19 }, "not measured"),
      s("text", { x: cx - 118, y: cy - 40, fill: "#fda4af", "font-size": 19, "text-anchor": "end" }, "not measured"),
      s("line", { x1: cx, x2: cx, y1: 6, y2: cy - 30, stroke: T.warn, "stroke-width": 5 }),
      s("path", { d: `M${cx - 10},${cy - 46} L${cx},${cy - 28} L${cx + 10},${cy - 46}`, fill: "none", stroke: T.warn, "stroke-width": 5, "stroke-linejoin": "round" }),
      s("text", { x: cx + 14, y: 26, fill: T.warn, "font-size": 20 }, "electron beam"),
      s("line", { x1: cx, x2: cx, y1: cy + 30, y2: SH - 22, stroke: T.warn, "stroke-width": 3, "stroke-dasharray": "6 6", opacity: 0.7 }),
      s("line", { x1: cx - 90, x2: cx + 90, y1: SH - 14, y2: SH - 14, stroke: T.muted, "stroke-width": 5 }),
      s("text", { x: cx + 100, y: SH - 8, fill: T.muted, "font-size": 18 }, "detector"),
    );
    const holder = s("g", {},
      s("rect", { x: -150, y: -7, width: 300, height: 14, rx: 4, fill: "#334155", stroke: T.muted, "stroke-width": 2 }),
      s("circle", { r: 18, fill: T.pois, stroke: "#fff", "stroke-width": 2 }));
    const angText = s("text", { x: 14, y: SH - 50, fill: "#fff", "font-size": 26, "font-weight": 700 }, "");
    svg.append(holder, angText);

    // sinogram of row y0 (one line per tilt)
    const sn = d.sino, SWs = 560, rowH = 6;
    let lo = Infinity, hi = -Infinity;
    for (const v of sn) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const sino = imageCanvas({ n, ny: nT, size: SWs, height: nT * rowH });
    sino.draw(sn, Math.max(0, lo), hi * 0.85, "magma");
    const mark = h("div", { style: { position: "absolute", left: "-6px", width: `${SWs + 12}px`, height: `${rowH + 4}px`,
      border: `3px solid ${T.thread}`, borderRadius: "4px", pointerEvents: "none" } });
    const sinoBox = h("div", { style: { position: "relative", width: `${SWs}px` } }, sino, mark);

    const info = readout("", "big");
    let i = d.theta.findIndex((t) => t > 0) - 1;
    if (i < 0) i = 0;
    let playing = false, acc = 0;
    const draw = () => {
      const th = d.theta[i];
      drawTile(ctx, im, d.tilt, i, S, S);
      const yr = ((d.y0 + 0.5) / n) * S;
      ctx.strokeStyle = T.thread; ctx.lineWidth = 3; ctx.setLineDash([12, 8]);
      ctx.beginPath(); ctx.moveTo(0, yr); ctx.lineTo(S, yr); ctx.stroke(); ctx.setLineDash([]);
      scaleBar(ctx, S, S, n, d.px);
      holder.setAttribute("transform", `translate(${cx} ${cy}) rotate(${th})`);
      angText.textContent = `θ = ${fmt(th, 1)}°`;
      mark.style.top = `${i * rowH - 5}px`;
      info.set(`image ${i + 1} of ${nT} · tilt θ = <b>${fmt(th, 1)}°</b>`);
    };
    const sl = slider({ label: "tilt", min: 0, max: nT - 1, step: 1, value: i, digits: 0,
      format: (v) => `${fmt(d.theta[Math.round(v)], 1)}°`, onInput: (v) => { i = Math.round(v); draw(); } });
    const play = button("▶ play", () => { playing = !playing; play.innerHTML = playing ? "❚❚ pause" : "▶ play"; }, "primary");
    api.animate((dt) => {
      if (!playing) return;
      acc += dt;
      if (acc > 0.18) { acc = 0; i = (i + 1) % nT; sl.set(i, false); draw(); }
    });

    el.append(
      controls(sl, play, info),
      row(
        card(cv, h("div", { class: "xp-caption" }, "One measured image. The dashed red row goes into the sinogram.")),
        col(
          card(h("div", { class: "xp-imlabel" }, "Geometry: the holder tilts, the beam stays vertical"), svg),
          card(h("div", { class: "xp-imlabel" }, "Sinogram of the red row: one line per tilt (−56° top, +63° bottom)"), sinoBox,
            h("div", { class: "xp-caption" }, "A pixel = a sum along the beam. Each atom column draws a curve.")),
        )),
      src());
    draw();
  }).catch(fail(el, w0, "tiltseries"));
});

// ---------------------------------------------------------------------------------------------
// volume
// ---------------------------------------------------------------------------------------------
register("volume", (el, api) => {
  const w0 = waiting(el);
  Promise.all([loadData("tomo"), image("vol_xy"), image("vol_xz")]).then(([d, imXY, imXZ]) => {
    w0.remove();
    const n = d.n, S = 560, XY = d.xy, XZ = d.xz;
    const cvA = canvas(S, S), cA = cvA.getContext("2d"), cvB = canvas(S, S), cB = cvB.getContext("2d");
    let iz = Math.floor(XY.count / 2), iy = Math.floor(XZ.count / 2);
    const zOf = (k) => XY.first + XY.step * k, yOf = (k) => XZ.first + XZ.step * k;
    const dashed = (ctx, yrow, color) => {
      const y = ((yrow + 0.5) / n) * S;
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash([10, 8]);
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(S, y); ctx.stroke(); ctx.setLineDash([]);
    };
    const draw = () => {
      drawTile(cA, imXY, XY, iz, S, S);
      dashed(cA, yOf(iy), T.gauss);
      scaleBar(cA, S, S, n, d.px);
      drawTile(cB, imXZ, XZ, iy, S, S);
      dashed(cB, zOf(iz), T.truth);
      scaleBar(cB, S, S, n, d.px);
      // beam arrow at the right edge of the second view (the beam runs along z = vertical)
      const x = S - 34;
      cB.strokeStyle = T.warn; cB.fillStyle = T.warn; cB.lineWidth = 5;
      cB.beginPath(); cB.moveTo(x, 40); cB.lineTo(x, 170); cB.stroke();
      cB.beginPath(); cB.moveTo(x - 12, 160); cB.lineTo(x, 186); cB.lineTo(x + 12, 160); cB.fill();
      cB.save(); cB.translate(x - 18, 112); cB.rotate(-Math.PI / 2);
      cB.font = "600 22px Inter, sans-serif"; cB.textAlign = "center"; cB.fillText("beam", 0, 0); cB.restore();
    };
    const slA = slider({ label: "depth z", min: 0, max: XY.count - 1, step: 1, value: iz,
      format: (v) => `${fmt((zOf(Math.round(v)) - n / 2) * d.px / 10, 1)} nm`, onInput: (v) => { iz = Math.round(v); draw(); } });
    const slB = slider({ label: "position y", min: 0, max: XZ.count - 1, step: 1, value: iy,
      format: (v) => `${fmt((yOf(Math.round(v)) - n / 2) * d.px / 10, 1)} nm`, onInput: (v) => { iy = Math.round(v); draw(); } });
    el.append(
      row(
        card(h("div", { class: "xp-imlabel", html: "<b>perpendicular to the beam</b> (slice at fixed z)" }), cvA, controls(slA),
          h("div", { class: "xp-caption", html: `The <span style="color:${T.gauss}">blue line</span> is the slice on the right.` })),
        card(h("div", { class: "xp-imlabel", html: "<b>contains the beam direction</b> (slice at fixed y)" }), cvB, controls(slB),
          h("div", { class: "xp-caption", html: `The <span style="color:${T.truth}">green line</span> is the slice on the left.` }))),
      h("div", { class: "xp-readout big", style: { textAlign: "center" }, html:
        `Atoms are stretched along the beam: <span style="color:${T.thread}">the missing wedge</span>.` }),
      src());
    draw();
  }).catch(fail(el, w0, "volume"));
});

// ---------------------------------------------------------------------------------------------
// atoms
// ---------------------------------------------------------------------------------------------
const ELEM = [
  { name: "Ni", color: "#34d399", rgb: [52, 211, 153] },
  { name: "Pd", color: "#60a5fa", rgb: [96, 165, 250] },
  { name: "Pt", color: "#fb923c", rgb: [251, 146, 60] },
];
const LEVELS = 12;

// Pre-rendered shaded spheres: ELEM x LEVELS sprites, dark (far) to bright (near).
function sprites() {
  return ELEM.map((e) => Array.from({ length: LEVELS }, (_, k) => {
    const N = 64, c = document.createElement("canvas"); c.width = c.height = N;
    const g = c.getContext("2d"), f = 0.35 + 0.65 * (k / (LEVELS - 1));
    const [r, gg, b] = e.rgb.map((v) => Math.round(v * f));
    const grad = g.createRadialGradient(N * 0.38, N * 0.36, N * 0.04, N / 2, N / 2, N / 2);
    grad.addColorStop(0, `rgb(${Math.min(255, r + 90)},${Math.min(255, gg + 90)},${Math.min(255, b + 90)})`);
    grad.addColorStop(0.55, `rgb(${r},${gg},${b})`);
    grad.addColorStop(1, `rgb(${Math.round(r * 0.45)},${Math.round(gg * 0.45)},${Math.round(b * 0.45)})`);
    g.fillStyle = grad; g.beginPath(); g.arc(N / 2, N / 2, N / 2 - 1, 0, 2 * Math.PI); g.fill();
    return c;
  }));
}

const matMul = (A, B) => {
  const C = new Array(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) C[3 * i + j] += A[3 * i + k] * B[3 * k + j];
  return C;
};
const rotY = (a) => [Math.cos(a), 0, Math.sin(a), 0, 1, 0, -Math.sin(a), 0, Math.cos(a)];
const rotX = (a) => [1, 0, 0, 0, Math.cos(a), -Math.sin(a), 0, Math.sin(a), Math.cos(a)];

register("atoms", (el, api) => {
  const w0 = waiting(el);
  loadData("atoms").then((d) => {
    w0.remove();
    const xyz = d.xyz, typ = d.typ, N = typ.length;
    let rmax = 0;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let a = 0; a < N; a++) {
      rmax = Math.max(rmax, Math.hypot(xyz[3 * a], xyz[3 * a + 1], xyz[3 * a + 2]));
      for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], xyz[3 * a + c]); hi[c] = Math.max(hi[c], xyz[3 * a + c]); }
    }
    const size = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 10;
    // median nearest-neighbour distance (brute force, about 3 million pairs)
    const nn = new Float64Array(N).fill(Infinity);
    for (let a = 0; a < N; a++) for (let b = a + 1; b < N; b++) {
      const dx = xyz[3 * a] - xyz[3 * b], dy = xyz[3 * a + 1] - xyz[3 * b + 1], dz = xyz[3 * a + 2] - xyz[3 * b + 2];
      const q = dx * dx + dy * dy + dz * dz;
      if (q < nn[a]) nn[a] = q;
      if (q < nn[b]) nn[b] = q;
    }
    const nnMed = Math.sqrt([...nn].sort((p, q) => p - q)[N >> 1]);

    const S = 740, cv = h("canvas", { width: S, height: S, class: "xp-image" });
    cv.style.width = `${S}px`; cv.style.height = `${S}px`; cv.style.cursor = "grab"; cv.style.touchAction = "none";
    const ctx = cv.getContext("2d"), SP = sprites(), sc = (S / 2 - 24) / rmax, rad = 1.25 * sc;
    const show = [true, true, true];
    let R = matMul(rotX(-0.35), rotY(0.6)), cut = 0, dragged = false, drag = null, dirty = true;
    const P = new Float32Array(3 * N), order = new Uint32Array(N);

    const draw = () => {
      ctx.fillStyle = "#05070d"; ctx.fillRect(0, 0, S, S);
      for (let a = 0; a < N; a++) {
        const x = xyz[3 * a], y = xyz[3 * a + 1], z = xyz[3 * a + 2];
        P[3 * a] = R[0] * x + R[1] * y + R[2] * z;
        P[3 * a + 1] = R[3] * x + R[4] * y + R[5] * z;
        P[3 * a + 2] = R[6] * x + R[7] * y + R[8] * z;
        order[a] = a;
      }
      order.sort((p, q) => P[3 * p + 2] - P[3 * q + 2]);
      const zcut = rmax - cut;
      for (let k = 0; k < N; k++) {
        const a = order[k], e = typ[a] - 1, pz = P[3 * a + 2];
        if (!show[e] || pz > zcut) continue;
        const lev = Math.max(0, Math.min(LEVELS - 1, Math.round(((pz + rmax) / (2 * rmax)) * (LEVELS - 1))));
        ctx.drawImage(SP[e][lev], S / 2 + P[3 * a] * sc - rad, S / 2 - P[3 * a + 1] * sc - rad, 2 * rad, 2 * rad);
      }
      ctx.fillStyle = T.muted; ctx.font = "20px Inter, sans-serif"; ctx.textAlign = "left";
      ctx.fillText(dragged ? "drag to rotate" : "drag to rotate (turns by itself until then)", 16, S - 16);
    };

    cv.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY]; dragged = true; cv.setPointerCapture(e.pointerId); cv.style.cursor = "grabbing"; });
    cv.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag[0], dy = e.clientY - drag[1];
      drag = [e.clientX, e.clientY];
      R = matMul(rotX(dy * 0.008), matMul(rotY(dx * 0.008), R));
      dirty = true;
    });
    const up = () => { drag = null; cv.style.cursor = "grab"; };
    cv.addEventListener("pointerup", up);
    cv.addEventListener("pointercancel", up);
    api.animate((dt) => {
      if (!dragged) { R = matMul(rotY(0.25 * dt), R); dirty = true; }
      if (dirty) { dirty = false; draw(); }
    });

    const elBtn = ELEM.map((e, k) => {
      const b = button(e.name, () => {
        show[k] = !show[k];
        b.style.background = show[k] ? e.color : "";
        b.style.color = show[k] ? "#0b0f19" : "";
        dirty = true;
      });
      b.style.background = e.color; b.style.color = "#0b0f19"; b.style.fontWeight = "700"; b.style.minWidth = "84px";
      return b;
    });
    const slCut = slider({ label: "cut", min: 0, max: Math.round(1.8 * rmax), step: 0.5, value: 0, digits: 1, unit: "Å",
      onInput: (v) => { cut = v; dirty = true; } });
    const dot = (c) => `<span style="display:inline-block;width:18px;height:18px;border-radius:50%;background:${c};margin-right:10px;vertical-align:-2px"></span>`;
    const cnt = d.count;
    const stats = h("div", { style: { fontSize: "25px", lineHeight: "1.75" }, html:
      `${dot(ELEM[0].color)}<b>${cnt.Ni}</b> Ni<br>${dot(ELEM[1].color)}<b>${cnt.Pd}</b> Pd<br>${dot(ELEM[2].color)}<b>${cnt.Pt}</b> Pt<br>` +
      `<span style="color:${T.muted}">total</span> <b>${N.toLocaleString("en-US").replace(",", " ")}</b> atoms<br>` +
      `<span style="color:${T.muted}">size</span> about <b>${fmt(size, 1)} nm</b><br>` +
      `<span style="color:${T.muted}">median nearest-neighbour distance</span> <b>${fmt(nnMed, 2)} Å</b>` });

    el.append(
      row(
        card(cv),
        col(
          card(h("div", { class: "xp-imlabel" }, "show the elements"), h("div", { style: { display: "flex", gap: "12px", margin: "8px 0 14px" } }, elBtn),
            h("div", { class: "xp-imlabel" }, "remove atoms in front of a plane"), slCut,
            h("div", { class: "xp-caption" }, "Cut into the particle to see its inside.")),
          card(stats),
          h("div", { class: "xp-caption", style: { maxWidth: "520px" } },
            "Each sphere is one atom. Tomography found its position and its element from 44 images."),
          src())));
    draw();
  }).catch(fail(el, w0, "atoms"));
});

// ---------------------------------------------------------------------------------------------
// puzzle
// ---------------------------------------------------------------------------------------------
const NV = 6; // values 0..5

// The rays: rows, columns, and (optional) the two diagonal directions with their short diagonals.
function rays(diagA, diagB) {
  const out = [];
  for (let i = 0; i < 3; i++) out.push({ dir: "row", cells: [0, 1, 2].map((j) => 3 * i + j) });
  for (let j = 0; j < 3; j++) out.push({ dir: "col", cells: [0, 1, 2].map((i) => 3 * i + j) });
  if (diagA) for (let k = -2; k <= 2; k++) {
    const c = []; for (let i = 0; i < 3; i++) { const j = i - k; if (j >= 0 && j < 3) c.push(3 * i + j); }
    out.push({ dir: "dA", cells: c });
  }
  if (diagB) for (let k = 0; k <= 4; k++) {
    const c = []; for (let i = 0; i < 3; i++) { const j = k - i; if (j >= 0 && j < 3) c.push(3 * i + j); }
    out.push({ dir: "dB", cells: c });
  }
  return out;
}

// Number of integer grids (0..5) that fit all sums of the rays: enumerate rows that fit the row sums.
function countFits(R, b) {
  const rowsOk = [0, 1, 2].map((i) => {
    const list = [];
    for (let a = 0; a < NV; a++) for (let c = 0; c < NV; c++) for (let e = 0; e < NV; e++) if (a + c + e === b[i]) list.push([a, c, e]);
    return list;
  });
  const rest = R.map((r, k) => [r, k]).filter(([r]) => r.dir !== "row");
  let count = 0;
  const g = new Array(9);
  for (const r0 of rowsOk[0]) for (const r1 of rowsOk[1]) for (const r2 of rowsOk[2]) {
    g[0] = r0[0]; g[1] = r0[1]; g[2] = r0[2]; g[3] = r1[0]; g[4] = r1[1]; g[5] = r1[2]; g[6] = r2[0]; g[7] = r2[1]; g[8] = r2[2];
    let ok = true;
    for (const [r, k] of rest) { let sm = 0; for (const c of r.cells) sm += g[c]; if (sm !== b[k]) { ok = false; break; } }
    if (ok) count++;
  }
  return count;
}

register("puzzle", (el, api) => {
  let seed = +(api.data.seed || 8), hidden = [], guess = new Array(9).fill(0), diagA = false, diagB = false, reveal = false;
  let solving = 0, acc = 0;
  const newHidden = () => { const r = rng(seed); hidden = Array.from({ length: 9 }, () => Math.floor(r.u() * NV)); };
  newHidden();

  const C = 112, ox = 150, oy = 24, LANE = 3.75, LEFT = 0.95; // cell size, position of cell (0, 0)'s corner
  const W = ox + 4.4 * C, H = oy + 4.35 * C + 100;
  const svg = s("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "xp-chart" });
  const at = (i, j) => [ox + (j + 0.5) * C, oy + (i + 0.5) * C];
  const COL = { row: T.data, col: T.data, dA: T.violet, dB: T.pink };

  const sumsNow = (R, x) => R.map((r) => r.cells.reduce((a, c) => a + x[c], 0));
  const show1 = (v) => (Math.abs(v - Math.round(v)) < 0.05 ? String(Math.round(v)) : fmt(v, 1));

  const draw = () => {
    svg.replaceChildren();
    const R = rays(diagA, diagB), b = sumsNow(R, hidden), g = sumsNow(R, guess);
    // diagonal guide lines first, below the cells
    R.forEach((r, k) => {
      if (r.dir === "row" || r.dir === "col") return;
      const [i0, j0] = [Math.floor(r.cells[0] / 3), r.cells[0] % 3];
      const last = r.cells[r.cells.length - 1], [i1, j1] = [Math.floor(last / 3), last % 3];
      const dj = r.dir === "dA" ? 1 : -1;
      const t = r.dir === "dA" ? Math.min(LANE - i1, LANE - j1) : Math.min(LANE - i1, j1 + LEFT);
      const [ax, ay] = at(i0, j0), [bx, by] = at(i1 + t, j1 + dj * t);
      svg.append(s("line", { x1: ax, y1: ay, x2: bx, y2: by, stroke: COL[r.dir], "stroke-width": 2, "stroke-dasharray": "5 7", opacity: 0.55 }));
      r.pos = [i1 + t, j1 + dj * t];
    });
    // cells
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
      const c = 3 * i + j, v = guess[c];
      const cell = s("g", { style: "cursor:pointer" },
        s("rect", { x: ox + j * C + 3, y: oy + i * C + 3, width: C - 6, height: C - 6, rx: 12,
          fill: `rgba(96,165,250,${0.1 + 0.16 * Math.min(5, v)})`, stroke: "rgba(255,255,255,0.25)", "stroke-width": 2 }),
        s("text", { x: ox + (j + 0.5) * C, y: oy + (i + 0.5) * C + 16, "text-anchor": "middle", fill: "#fff", "font-size": 46, "font-weight": 700 }, show1(v)));
      if (reveal) cell.append(s("text", { x: ox + (j + 1) * C - 14, y: oy + i * C + 30, "text-anchor": "end", fill: T.warn, "font-size": 22, "font-weight": 700 }, String(hidden[c])));
      cell.addEventListener("click", () => { solving = 0; guess[c] = (Math.round(guess[c]) + 1) % NV; draw(); });
      svg.append(cell);
    }
    // the sums
    R.forEach((r, k) => {
      let pos;
      if (r.dir === "row") pos = [Math.floor(r.cells[0] / 3), 3.05];
      else if (r.dir === "col") pos = [3.05, r.cells[0] % 3];
      else pos = r.pos;
      const [x, y] = at(pos[0], pos[1]), ok = Math.abs(g[k] - b[k]) < 0.05;
      svg.append(
        s("rect", { x: x - 32, y: y - 30, width: 64, height: 60, rx: 10, fill: ok ? "rgba(52,211,153,0.25)" : "#0f172a",
          stroke: ok ? T.truth : COL[r.dir], "stroke-width": ok ? 3.5 : 2 }),
        s("text", { x, y: y + 4, "text-anchor": "middle", fill: ok ? T.truth : "#fff", "font-size": 30, "font-weight": 700 }, String(b[k])),
        s("text", { x, y: y + 25, "text-anchor": "middle", fill: T.muted, "font-size": 15 }, show1(g[k])));
    });
    svg.append(s("text", { x: 10, y: H - 40, fill: T.muted, "font-size": 20 }, "Big number: measured sum. Small number: sum of your grid."),
      s("text", { x: 10, y: H - 12, fill: T.muted, "font-size": 20 }, "Click a cell to change your guess. A green box fits."));

    // readouts
    const nfit = countFits(R, b), nd = 2 + diagA + diagB, nray = R.length;
    let mis = 0; for (let k = 0; k < nray; k++) mis += (g[k] - b[k]) ** 2;
    const allOk = R.every((r, k) => Math.abs(g[k] - b[k]) < 0.05);
    const same = guess.every((v, c) => Math.abs(v - hidden[c]) < 0.05);
    rCount.set(`${nd} directions, ${nray} sums: <b>${nfit.toLocaleString("en-US")}</b> ${nfit === 1 ? "integer grid fits" : "integer grids fit"} all sums.`);
    rFit.set(`misfit (sum of squared differences): <b>${fmt(mis, 1)}</b><br>` + (allOk
      ? (same ? `<span class="good">Your grid fits all sums and is the hidden object.</span>`
        : `<span class="warn">Your grid fits all sums, but it is not the hidden object.</span>`)
      : `<span style="color:${T.muted}">Not all sums fit yet.</span>`));
    hiddenBox.replaceChildren(...(reveal ? [mini(hidden)] : [h("div", { class: "xp-caption" }, "hidden")]));
  };

  const mini = (x) => {
    const m = 46, sv = s("svg", { width: 3 * m, height: 3 * m });
    x.forEach((v, c) => sv.append(
      s("rect", { x: (c % 3) * m + 2, y: Math.floor(c / 3) * m + 2, width: m - 4, height: m - 4, rx: 6, fill: `rgba(251,191,36,${0.1 + 0.15 * v})` }),
      s("text", { x: (c % 3 + 0.5) * m, y: (Math.floor(c / 3) + 0.5) * m + 9, "text-anchor": "middle", fill: "#fff", "font-size": 24, "font-weight": 700 }, String(v))));
    return sv;
  };

  // One SIRT step: every ray sends its residual, spread over its cells; each cell takes the mean of its rays.
  const step = () => {
    const R = rays(diagA, diagB), b = sumsNow(R, hidden), g = sumsNow(R, guess);
    const corr = new Array(9).fill(0), hits = new Array(9).fill(0);
    R.forEach((r, k) => { const d = (b[k] - g[k]) / r.cells.length; for (const c of r.cells) { corr[c] += d; hits[c]++; } });
    let change = 0;
    for (let c = 0; c < 9; c++) {
      const v = Math.min(NV - 1, Math.max(0, guess[c] + corr[c] / hits[c]));
      change += Math.abs(v - guess[c]); guess[c] = v;
    }
    return change;
  };

  const rCount = readout("", "big"), rFit = readout(""), hiddenBox = h("div", {});
  const tA = toggle({ label: "╲ diagonals", options: [{ value: false, label: "off" }, { value: true, label: "on", color: T.violet }], value: false,
    onChange: (v) => { diagA = v; draw(); } });
  const tB = toggle({ label: "╱ diagonals", options: [{ value: false, label: "off" }, { value: true, label: "on", color: T.pink }], value: false,
    onChange: (v) => { diagB = v; draw(); } });
  const bStep = button("one correction step", () => { solving = 0; step(); draw(); });
  const bSolve = button("solve by iteration", () => { solving = 60; acc = 0; }, "primary");
  const bReveal = button("show the hidden object", () => { reveal = !reveal; bReveal.innerHTML = reveal ? "hide the hidden object" : "show the hidden object"; draw(); });
  const bReset = button("guess = 0", () => { solving = 0; guess = new Array(9).fill(0); draw(); });
  const bNew = button("new puzzle", () => { seed += 1; newHidden(); solving = 0; guess = new Array(9).fill(0); reveal = false; bReveal.innerHTML = "show the hidden object"; draw(); });
  api.animate((dt) => {
    if (solving <= 0) return;
    acc += dt;
    if (acc < 0.12) return;
    acc = 0; solving--;
    if (step() < 1e-3) solving = 0;
    draw();
  });

  const bar = (...c) => h("div", { style: { display: "flex", flexWrap: "wrap", gap: "12px", margin: "6px 0" } }, ...c);
  el.append(row(
    card(svg),
    col(
      card(h("div", { class: "xp-imlabel" }, "Which sums do we measure?"), h("div", { style: { display: "flex", flexDirection: "column", gap: "10px", margin: "8px 0" } }, tA, tB)),
      card(bar(bStep, bSolve), bar(bReset, bNew, bReveal)),
      card(rCount, rFit),
      card(h("div", { class: "xp-imlabel" }, "the hidden object"), hiddenBox)),
  ));
  draw();
});
