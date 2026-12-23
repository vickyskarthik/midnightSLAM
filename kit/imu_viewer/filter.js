// Error-state Kalman filter for phone attitude from raw gyro (rad/s) and accelerometer (m/s^2).
//
// Nominal state: q = unit quaternion [x, y, z, w], device -> world (world z up); b = gyro bias (rad/s).
// Error state:   6 values, [attitude error in device axes (rad), bias error (rad/s)], covariance P.
//   predict      the gyro turns q; P grows with gyro noise and bias walk
//   accelerometer its direction is "up" when the phone isn't accelerating. It is trusted less the more
//                |a| has departed from gravity over the last second (walking, shaking), and a sample
//                far from gravity is ignored. A single sample isn't enough to judge: |a| passes
//                through g twice per step, and sideways acceleration barely changes it
//   stationary   when the phone lies still the true rate is zero, so the gyro reads its own bias.
//                This is the only thing that makes the bias about the vertical observable
// Heading has no absolute reference (no compass), so it starts at zero and drifts slowly.
(function (root) {
  'use strict';
  const G = 9.80665;
  const norm = v => Math.hypot(...v);
  const qmul = (a, b) => [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  const qnorm = q => { const n = norm(q); return q.map(v => v / n); };
  const qexp = r => {                                        // rotation vector -> quaternion
    const a = norm(r), k = a < 1e-8 ? 0.5 : Math.sin(a / 2) / a;
    return [r[0] * k, r[1] * k, r[2] * k, Math.cos(a / 2)];
  };
  const qmat = ([x, y, z, w]) => [
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]];
  const skew = v => [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]];
  const mul = (A, B) => A.map(r => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
  const T = A => A[0].map((_, j) => A.map(r => r[j]));

  class AttitudeFilter {
    constructor(opt = {}) {
      this.o = Object.assign({
        gyroNoise: 2e-3,     // rad/s/sqrt(Hz), as in midnightslam/default.yaml
        biasWalk: 4e-5,      // rad/s^2/sqrt(Hz)
        accSigma: 0.03,      // direction noise when |a| = g
        accSlope: 5.0,     // extra direction noise per unit of recent RMS of |a|/g - 1
        accWindow: 1.0,      // s over which that RMS is taken
        accGate: 0.3,        // ignore the accelerometer beyond this departure from g
        initBias: 0.05,      // rad/s, 1 sigma
        maxGap: 0.5,         // s without gyro data before starting again
        stillTime: 0.5,      // s the phone must be still before the gyro is read as pure bias
        stillGyro: 0.01,     // rad/s, largest spread of any gyro axis while still
        stillAcc: 0.15,      // m/s^2, the same for the accelerometer
        stillMaxBias: 0.1    // rad/s, a steady rate above this is motion, not bias
      }, opt);
      this.reset();
    }
    reset() {
      this.q = null; this.b = [0, 0, 0]; this.P = null; this.t = null;
      this.gw = []; this.aw = []; this.dw = []; this.lastStill = null; this.still = false;
    }
    get ready() { return this.q !== null; }

    // t in seconds, w in rad/s
    gyro(t, w) {
      if (!this.ready) return;
      if (this.t === null) { this.t = t; this.w = w; return; }
      const dt = t - this.t;
      if (dt <= 0) return;                                    // repeated or late sample
      if (dt > this.o.maxGap) { this.reset(); return; }       // the next accelerometer sample restarts it
      this.t = t;
      const r = w.map((v, i) => ((v + this.w[i]) / 2 - this.b[i]) * dt);   // trapezoid between samples
      this.w = w;
      this.q = qnorm(qmul(this.q, qexp(r)));
      const D = T(qmat(qexp(r)));                             // dtheta' = Exp(-w dt) dtheta - dt db
      const F = [0, 1, 2, 3, 4, 5].map(i => [0, 1, 2, 3, 4, 5].map(j =>
        i < 3 ? (j < 3 ? D[i][j] : (j - 3 === i ? -dt : 0)) : (i === j ? 1 : 0)));
      this.P = mul(mul(F, this.P), T(F));
      for (let i = 0; i < 3; i++) {
        this.P[i][i] += this.o.gyroNoise ** 2 * dt;
        this.P[i + 3][i + 3] += this.o.biasWalk ** 2 * dt;
      }
      this.push(this.gw, t, w);
      this.stationary(t);
    }

    accel(t, a) {
      const n = norm(a);
      if (!(n > 0)) return;
      const dev = Math.abs(n / G - 1), m = a.map(v => v / n);
      this.push(this.aw, t, a);
      this.dw.push([t, (n / G - 1) ** 2]);
      while (t - this.dw[0][0] > this.o.accWindow || t < this.dw[0][0]) this.dw.shift();
      const rms = Math.sqrt(this.dw.reduce((s, d) => s + d[1], 0) / this.dw.length);
      if (!this.ready) { if (dev < 0.1) this.init(m); return; }
      if (dev > this.o.accGate) return;
      let q = this.q;                                         // attitude at this sample's own time
      if (this.t !== null && Math.abs(t - this.t) < 0.05)
        q = qmul(q, qexp(this.w.map((v, i) => (v - this.b[i]) * (t - this.t))));
      const u = qmat(q)[2];                                   // world up, in device axes
      const H = skew(u).map(r => [...r, 0, 0, 0]);            // up = u + u x dtheta
      this.update(H, m.map((v, i) => v - u[i]), (this.o.accSigma + this.o.accSlope * rms) ** 2);
    }

    init(up) {                                                // shortest rotation taking 'up' to world z
      const [x, y, z] = up;
      this.q = z < -0.9999 ? [1, 0, 0, 0] : qnorm([y, -x, 0, 1 + z]);
      this.t = null;
      const s = [0.1, 0.1, 0.1, this.o.initBias, this.o.initBias, this.o.initBias];
      this.P = s.map((v, i) => s.map((_, j) => i === j ? v * v : 0));
    }

    push(buf, t, v) {
      buf.push([t, v]);
      while (buf.length && (t - buf[0][0] > this.o.stillTime * 1.2 || t < buf[0][0])) buf.shift();
    }
    // mean of the window, or null if it is short or any axis moved more than 'spread'
    quiet(buf, spread) {
      if (buf.length < 5 || buf[buf.length - 1][0] - buf[0][0] < this.o.stillTime * 0.8) return null;
      const mean = [0, 0, 0];
      for (let k = 0; k < 3; k++) {
        const c = buf.map(s => s[1][k]), m = c.reduce((p, v) => p + v, 0) / c.length;
        if (Math.sqrt(c.reduce((p, v) => p + (v - m) ** 2, 0) / c.length) > spread) return null;
        mean[k] = m;
      }
      return mean;
    }
    stationary(t) {
      const w = this.quiet(this.gw, this.o.stillGyro), a = this.quiet(this.aw, this.o.stillAcc);
      this.still = !!(w && a && norm(w) < this.o.stillMaxBias);
      if (!this.still || (this.lastStill !== null && t - this.lastStill < this.o.stillTime)) return;
      this.lastStill = t;                                     // once per window: samples aren't reused
      const H = [0, 1, 2].map(i => [0, 1, 2, 3, 4, 5].map(j => j === i + 3 ? 1 : 0));
      this.update(H, w.map((v, i) => v - this.b[i]), 2e-3 ** 2);
    }

    // Kalman update, one scalar row at a time (equal, independent noise), then fold the error into q and b
    update(H, res, R) {
      const dx = [0, 0, 0, 0, 0, 0];
      H.forEach((h, i) => {
        const PH = this.P.map(r => r.reduce((s, v, k) => s + v * h[k], 0));
        const S = h.reduce((s, v, k) => s + v * PH[k], 0) + R;
        const e = res[i] - h.reduce((s, v, k) => s + v * dx[k], 0);
        for (let r = 0; r < 6; r++) dx[r] += PH[r] / S * e;
        this.P = this.P.map((row, r) => row.map((v, c) => v - PH[r] * PH[c] / S));
      });
      this.q = qnorm(qmul(this.q, qexp(dx.slice(0, 3))));
      this.b = this.b.map((v, i) => v + dx[i + 3]);
    }
  }

  const api = { AttitudeFilter, qmul, qnorm, qexp, qmat, G };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Attitude = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
