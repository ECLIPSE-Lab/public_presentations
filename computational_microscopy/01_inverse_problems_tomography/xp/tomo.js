// Engine of the tomography explainers: a 2D parallel-beam projector and its adjoint, the ramp filter,
// filtered back-projection, the total-variation gradient and SIRT. The formulas are the same as in
// xp/prep/aet.py (project, backproject, ramp, fbp) and xp/prep/make_figs.py (tvgrad, sirt).
// A slice is stored as f[z * n + x]; a sinogram as p[k * n + j] (tilt k, detector pixel j).
import { loadData } from "./data.js";
import { fft1 } from "./core.js";

export const DEG = Math.PI / 180;
export const SRC = "Data: Moniri, Yang et al., Nature 624, 564 (2023), particle MEA-1 (NiPdPt)";

// Load xp/data/tomo.json once: n, px, theta (deg), thr (rad), sino, pub, obj, and the computed sinogram y.
let tomoP = null;
export function loadTomo() {
  if (!tomoP) tomoP = loadData("tomo").then((d) => {
    const n = d.n, thr = Float64Array.from(d.theta, (t) => t * DEG);
    const obj = Float64Array.from(d.obj), pub = Float64Array.from(d.pub), sino = Float64Array.from(d.sino);
    return { ...d, n, K: thr.length, thr, obj, pub, sino, y: project(obj, thr, n), fov: n * d.px / 10 };
  });
  return tomoP;
}

// Parallel projection: p[k, j] = sum over s of f at x = c + t cos a + s sin a, z = c - t sin a + s cos a (bilinear).
export function project(f, th, n, out) {
  const K = th.length, c = n / 2, p = out || new Float64Array(K * n), N = n + 2;
  // zero border of one pixel: the bilinear taps outside the slice read zeros, without branches
  const g = new Float64Array(N * N);
  for (let z = 0; z < n; z++) g.set(f.subarray ? f.subarray(z * n, z * n + n) : f.slice(z * n, z * n + n), (z + 1) * N + 1);
  for (let k = 0; k < K; k++) {
    const ca = Math.cos(th[k]), sa = Math.sin(th[k]);
    for (let j = 0; j < n; j++) {
      const t = j - c;
      let x = c + t * ca - c * sa + 1, z = c - t * sa - c * ca + 1, acc = 0;   // s = -c at the start; +1 for the border
      for (let i = 0; i < n; i++, x += sa, z += ca) {
        if (x < 0 || x >= N - 1 || z < 0 || z >= N - 1) continue;
        const x0 = x | 0, z0 = z | 0, fx = x - x0, fz = z - z0, r0 = z0 * N + x0;
        const a = g[r0] + fx * (g[r0 + 1] - g[r0]), b = g[r0 + N] + fx * (g[r0 + N + 1] - g[r0 + N]);
        acc += a + fz * (b - a);
      }
      p[k * n + j] = acc;
    }
  }
  return p;
}

// Back-projection (adjoint up to interpolation): b[z, x] = sum over k of p[k] at t = x cos a - z sin a + c (linear).
export function backproject(p, th, n, out) {
  const K = th.length, c = n / 2, b = out || new Float64Array(n * n);
  if (out) b.fill(0);
  for (let k = 0; k < K; k++) {
    const ca = Math.cos(th[k]), sa = Math.sin(th[k]), off = k * n;
    for (let zi = 0; zi < n; zi++) {
      const z = zi - c, row = zi * n;
      let t = -c * ca - z * sa + c;
      for (let xi = 0; xi < n; xi++, t += ca) {
        const t0 = Math.floor(t), ft = t - t0;
        let v = 0;
        if (t0 >= 0 && t0 < n) v += p[off + t0] * (1 - ft);
        if (t0 + 1 >= 0 && t0 + 1 < n) v += p[off + t0 + 1] * ft;
        b[row + xi] += v;
      }
    }
  }
  return b;
}

// Ramp filter of each projection: zero-pad to m = 2^ceil(log2(2n)), multiply by |fftfreq(m)|, keep the first n.
export function ramp(p, K, n) {
  const m = 1 << Math.ceil(Math.log2(2 * n)), re = new Float64Array(m), im = new Float64Array(m), out = new Float64Array(K * n);
  for (let k = 0; k < K; k++) {
    re.fill(0); im.fill(0);
    for (let j = 0; j < n; j++) re[j] = p[k * n + j];
    fft1(re, im);
    for (let q = 0; q < m; q++) { const w = Math.min(q, m - q) / m; re[q] *= w; im[q] *= w; }
    fft1(re, im, true);
    for (let j = 0; j < n; j++) out[k * n + j] = re[j];
  }
  return out;
}

// Filtered back-projection; the weight of each tilt is its angular spacing (numpy.gradient of the sorted angles).
export function fbp(p, th, n) {
  const K = th.length, o = Array.from({ length: K }, (_, i) => i).sort((a, b) => th[a] - th[b]);
  const ts = Float64Array.from(o, (i) => th[i]), ps = new Float64Array(K * n);
  o.forEach((i, r) => ps.set(p.subarray(i * n, i * n + n), r * n));
  const w = new Float64Array(K);
  if (K === 1) w[0] = Math.PI;
  else for (let k = 0; k < K; k++)
    w[k] = k === 0 ? ts[1] - ts[0] : k === K - 1 ? ts[K - 1] - ts[K - 2] : (ts[k + 1] - ts[k - 1]) / 2;
  const q = ramp(ps, K, n);
  for (let k = 0; k < K; k++) for (let j = 0; j < n; j++) q[k * n + j] *= w[k];
  return backproject(q, ts, n);
}

// Gradient of the smoothed total variation (eps = 0.02), as tvgrad in make_figs.py (periodic divergence).
export function tvgrad(x, n, eps = 0.02, out) {
  const px = new Float64Array(n * n), pz = new Float64Array(n * n), g = out || new Float64Array(n * n), e2 = eps * eps;
  for (let z = 0; z < n; z++) for (let xi = 0; xi < n; xi++) {
    const i = z * n + xi, gx = xi < n - 1 ? x[i + 1] - x[i] : 0, gz = z < n - 1 ? x[i + n] - x[i] : 0;
    const m = Math.sqrt(gx * gx + gz * gz + e2);
    px[i] = gx / m; pz[i] = gz / m;
  }
  for (let z = 0; z < n; z++) for (let xi = 0; xi < n; xi++) {
    const i = z * n + xi, il = z * n + (xi + n - 1) % n, iu = ((z + n - 1) % n) * n + xi;
    g[i] = -(px[i] - px[il] + pz[i] - pz[iu]);
  }
  return g;
}

// Pearson correlation of two arrays.
export function corr(a, b) {
  const N = a.length;
  let ma = 0, mb = 0;
  for (let i = 0; i < N; i++) { ma += a[i]; mb += b[i]; }
  ma /= N; mb /= N;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < N; i++) { const u = a[i] - ma, v = b[i] - mb; sab += u * v; saa += u * u; sbb += v * v; }
  return sab / Math.sqrt(saa * sbb);
}

export const maxOf = (a) => { let m = -Infinity; for (const v of a) if (v > m) m = v; return m; };
export const minOf = (a) => { let m = Infinity; for (const v of a) if (v < m) m = v; return m; };
export const absMax = (a) => { let m = 0; for (const v of a) { const w = Math.abs(v); if (w > m) m = w; } return m; };

// Rows `idx` of a sinogram (K x n) as a new sinogram, with their angles.
export function pick(p, th, idx, n) {
  const q = new Float64Array(idx.length * n);
  idx.forEach((i, r) => q.set(p.subarray(i * n, i * n + n), r * n));
  return { p: q, th: Float64Array.from(idx, (i) => th[i]) };
}

// SIRT state: x += eta * (backproject(y - Ax) / (n K) - lam * tvgrad(x)); optional positivity after the step.
export function sirt(y, th, n) {
  const K = th.length, st = { x: new Float64Array(n * n), r: new Float64Array(K * n), it: 0, misfit: [], yy: 0 };
  for (const v of y) st.yy += v * v;
  const Ax = new Float64Array(K * n), b = new Float64Array(n * n), g = new Float64Array(n * n);
  st.step = ({ eta = 1.5, pos = false, lam = 0 } = {}) => {
    project(st.x, th, n, Ax);
    let rr = 0;
    for (let i = 0; i < K * n; i++) { const v = y[i] - Ax[i]; st.r[i] = v; rr += v * v; }
    st.misfit.push(Math.sqrt(rr / st.yy));
    backproject(st.r, th, n, b);
    if (lam > 0) tvgrad(st.x, n, 0.02, g);
    const s = 1 / (n * K), x = st.x;
    for (let i = 0; i < n * n; i++) {
      let v = x[i] + eta * (b[i] * s - (lam > 0 ? lam * g[i] : 0));
      if (pos && v < 0) v = 0;
      x[i] = v;
    }
    st.it++;
  };
  return st;
}

// log10 |FFT| of an n x n image with a Hann window, zero-padded to m (power of 2), centred; crop the central c x c.
export function logSpectrum(img, n, m = 256, crop = 160) {
  const re = new Float64Array(m * m), im = new Float64Array(m * m), o = (m - n) >> 1;
  const hw = Float64Array.from({ length: n }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (n - 1)));
  let mu = 0;
  for (let i = 0; i < n * n; i++) mu += img[i];
  mu /= n * n;
  for (let z = 0; z < n; z++) for (let x = 0; x < n; x++) re[(z + o) * m + x + o] = (img[z * n + x] - mu) * hw[z] * hw[x];
  const r = new Float64Array(m), c = new Float64Array(m);
  for (let y = 0; y < m; y++) {
    for (let x = 0; x < m; x++) { r[x] = re[y * m + x]; c[x] = im[y * m + x]; }
    fft1(r, c);
    for (let x = 0; x < m; x++) { re[y * m + x] = r[x]; im[y * m + x] = c[x]; }
  }
  for (let x = 0; x < m; x++) {
    for (let y = 0; y < m; y++) { r[y] = re[y * m + x]; c[y] = im[y * m + x]; }
    fft1(r, c);
    for (let y = 0; y < m; y++) { re[y * m + x] = r[y]; im[y * m + x] = c[y]; }
  }
  const out = new Float64Array(crop * crop), h = m >> 1, a = h - (crop >> 1);
  for (let y = 0; y < crop; y++) for (let x = 0; x < crop; x++) {
    const yy = (y + a + h) % m, xx = (x + a + h) % m;
    out[y * crop + x] = Math.log10(Math.hypot(re[yy * m + xx], im[yy * m + xx]) + 1e-3);
  }
  return out;
}
