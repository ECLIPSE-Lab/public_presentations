// 4D-STEM simulation of the explainers: a thin sample (phase object), a focused probe, a far-field detector.
// All images are square, n x n pixels, n a power of two, stored row by row: index = y * n + x.
// Complex images are two Float32Arrays {re, im}.
//
// Model (the forward model of the lecture):
//   transmission  O(r) = exp(i * phase(r))                       (thin sample, no absorption)
//   exit wave     psi(r) = P(r - r_p) * O(r)                     (probe at scan position r_p)
//   measurement   I(k) = |FFT[psi](k)|^2                         (the detector records intensity only)
// Units: lengths in Angstrom, angles in mrad. One detector pixel is `mradPerPixel(n, px, wavelength)`.

// In-place 2D FFT of a complex n x n image. inverse = true divides by n * n.
export function fft2(re, im, n, inverse = false) {
  const tr = new Float32Array(n), ti = new Float32Array(n);
  for (let y = 0; y < n; y++) fft1(re, im, y * n, 1, n, inverse);
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) { tr[y] = re[y * n + x]; ti[y] = im[y * n + x]; }
    fft1(tr, ti, 0, 1, n, inverse);
    for (let y = 0; y < n; y++) { re[y * n + x] = tr[y]; im[y * n + x] = ti[y]; }
  }
}

const TW = new Map();
function twiddle(n) {
  if (!TW.has(n)) {
    const c = new Float32Array(n / 2), s = new Float32Array(n / 2);
    for (let i = 0; i < n / 2; i++) { c[i] = Math.cos(2 * Math.PI * i / n); s[i] = Math.sin(2 * Math.PI * i / n); }
    TW.set(n, { c, s });
  }
  return TW.get(n);
}

// 1D radix-2 FFT of n values that start at `off` (stride 1).
function fft1(re, im, off, _stride, n, inverse) {
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const a = off + i, b = off + j;
      let t = re[a]; re[a] = re[b]; re[b] = t;
      t = im[a]; im[a] = im[b]; im[b] = t;
    }
  }
  const { c, s } = twiddle(n), sg = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1, step = n / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < half; k++) {
        const wr = c[k * step], wi = sg * s[k * step];
        const a = off + i + k, b = a + half;
        const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { re[off + i] /= n; im[off + i] /= n; }
}

// Move the zero frequency from the corner to the centre (n / 2, n / 2), or back (n even: the same operation).
export function fftshift(a, n) {
  const out = new a.constructor(a.length), h = n >> 1;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) out[((y + h) % n) * n + ((x + h) % n)] = a[y * n + x];
  return out;
}

export const mradPerPixel = (n, px, wavelength) => 1000 * wavelength / (n * px);

// Focused probe in real space, centred on pixel (n / 2, n / 2), with sum |P|^2 = 1.
//   alpha   : convergence semi-angle (mrad), the radius of the aperture
//   defocus : Angstrom, positive = the probe focuses before the sample (overfocus); 0 = in focus
//   cs      : spherical aberration (Angstrom); 0 for a corrected microscope
// Returns {re, im, aperture}: aperture is the bright-field disk on the detector (centred, 0..1).
export function makeProbe({ n, px, wavelength, alpha, defocus = 0, cs = 0 }) {
  const re = new Float32Array(n * n), im = new Float32Array(n * n), aperture = new Float32Array(n * n);
  const dk = 1 / (n * px), kmax = alpha / 1000 / wavelength;
  for (let y = 0; y < n; y++) {
    const ky = (y < n / 2 ? y : y - n) * dk;
    for (let x = 0; x < n; x++) {
      const kx = (x < n / 2 ? x : x - n) * dk, k = Math.hypot(kx, ky);
      const a = Math.min(1, Math.max(0, (kmax - k) / dk + 0.5));          // soft edge of one pixel
      if (a <= 0) continue;
      const th2 = (wavelength * k) ** 2;
      const chi = (2 * Math.PI / wavelength) * (0.5 * defocus * th2 + 0.25 * cs * th2 * th2);
      re[y * n + x] = a * Math.cos(-chi); im[y * n + x] = a * Math.sin(-chi);
      aperture[((y + n / 2) % n) * n + ((x + n / 2) % n)] = a;
    }
  }
  fft2(re, im, n, true);
  let s = 0;
  for (let i = 0; i < n * n; i++) s += re[i] * re[i] + im[i] * im[i];
  s = 1 / Math.sqrt(s);
  const pr = new Float32Array(n * n), pi = new Float32Array(n * n), h = n >> 1;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const j = ((y + h) % n) * n + ((x + h) % n);
    pr[j] = re[y * n + x] * s; pi[j] = im[y * n + x] * s;
  }
  return { re: pr, im: pi, aperture };
}

// Transmission function exp(i * phase) of a phase image.
export function transmission(phase) {
  const re = new Float32Array(phase.length), im = new Float32Array(phase.length);
  for (let i = 0; i < phase.length; i++) { re[i] = Math.cos(phase[i]); im[i] = Math.sin(phase[i]); }
  return { re, im };
}

// Exit wave of the probe window: the n x n part of the object (size N x N) whose top left pixel is (x0, y0),
// multiplied by the probe. Pixels outside the object are vacuum. Writes into out = {re, im}.
export function exitWave(probe, obj, N, x0, y0, n, out) {
  for (let y = 0; y < n; y++) {
    const oy = y0 + y;
    for (let x = 0; x < n; x++) {
      const ox = x0 + x, j = y * n + x;
      let tr = 1, ti = 0;
      if (ox >= 0 && ox < N && oy >= 0 && oy < N) { tr = obj.re[oy * N + ox]; ti = obj.im[oy * N + ox]; }
      out.re[j] = probe.re[j] * tr - probe.im[j] * ti;
      out.im[j] = probe.re[j] * ti + probe.im[j] * tr;
    }
  }
  return out;
}

// Diffraction pattern of an exit wave: intensity on the detector, zero angle at the centre, sum = 1 for a
// normalised probe. The exit wave is overwritten.
export function diffract(wave, n, out = new Float32Array(n * n)) {
  fft2(wave.re, wave.im, n, false);
  const h = n >> 1, s = 1 / (n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const i = y * n + x;
    out[((y + h) % n) * n + ((x + h) % n)] = (wave.re[i] * wave.re[i] + wave.im[i] * wave.im[i]) * s;
  }
  return out;
}

// A complete 4D-STEM data set: nx * ny diffraction patterns of n x n pixels.
//   scan position (ix, iy) puts the probe centre on object pixel (x0 + ix * step, y0 + iy * step)
// Returns {data, nx, ny, n}: data[(iy * nx + ix) * n * n + ky * n + kx].
export function simulate4D(probe, obj, N, { n, nx, ny, step, x0, y0 }) {
  const data = new Float32Array(nx * ny * n * n), w = { re: new Float32Array(n * n), im: new Float32Array(n * n) };
  for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
    exitWave(probe, obj, N, x0 + ix * step - n / 2, y0 + iy * step - n / 2, n, w);
    diffract(w, n, data.subarray((iy * nx + ix) * n * n, (iy * nx + ix + 1) * n * n));
  }
  return { data, nx, ny, n };
}

// Poisson random number with mean lam (rand: function that returns uniform numbers in [0, 1)).
export function poisson(lam, rand) {
  if (lam <= 0) return 0;
  if (lam > 30) {                                           // normal approximation
    const u = Math.max(rand(), 1e-12), v = rand();
    return Math.max(0, Math.round(lam + Math.sqrt(lam) * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)));
  }
  const L = Math.exp(-lam);
  let k = 0, p = 1;
  do { k++; p *= rand(); } while (p > L);
  return k - 1;
}
