// Simulated IMU with known truth, noise and bias. Prints errors as JSON; tests/test_imu_viewer.py checks them.
const { AttitudeFilter, qmul, qnorm, qexp, qmat, G } = require('../kit/imu_viewer/filter.js');
let seed = 1;
const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
const randn = () => Math.sqrt(-2 * Math.log(rnd())) * Math.cos(2 * Math.PI * rnd());
const DEG = 180 / Math.PI, HZ = 100, BIAS = [0.02, -0.015, 0.025];

function errors(q, qt) {
  const R = qmat(q), Rt = qmat(qt);
  const c = R[2].reduce((s, v, k) => s + v * Rt[2][k], 0);
  const tilt = Math.acos(Math.min(1, c)) * DEG;
  const D = qmat(qmul(q, [-qt[0], -qt[1], -qt[2], qt[3]]));   // world-frame error
  return { tilt, heading: Math.atan2(D[1][0], D[0][0]) * DEG };
}

// rate(t): true body rate; push(t): linear acceleration in device axes; start: true initial attitude
function simulate({ T, rate, push = () => [0, 0, 0], start = [0, 0, 0, 1], opt, from = 5, s = 1 }) {
  seed = s;
  const f = new AttitudeFilter(opt), dt = 1 / HZ; let qt = start, h0 = null, tilts = [], last;
  for (let i = 0; i < T * HZ; i++) {
    const t = 1e6 + i * dt, w = rate(i * dt), up = qmat(qt)[2], p = push(i * dt);
    f.accel(t, up.map((v, k) => v * G + p[k] + 0.03 * randn()));
    f.gyro(t, w.map((v, k) => v + BIAS[k] + 0.003 * randn()));
    if (f.ready) { last = errors(f.q, qt); if (h0 === null) h0 = last.heading; if (i * dt > from) tilts.push(last.tilt); }
    qt = qnorm(qmul(qt, qexp(rate((i + 0.5) * dt).map(v => v * dt))));       // truth: midpoint rule
  }
  const drift = ((last.heading - h0 + 540) % 360) - 180;
  return { tiltMax: Math.max(...tilts), drift: Math.abs(drift), biasErr: Math.hypot(...f.b.map((v, k) => v - BIAS[k])), still: f.still };
}
const none = () => [0, 0, 0];
const wave = t => t < 3 ? [0, 0, 0] : [1.5 * Math.sin(1.1 * t), 1.2 * Math.sin(0.8 * t + 1), 1.0 * Math.sin(0.5 * t + 2)];
const walk = t => t < 3 ? [0, 0, 0] : [2.5 * Math.sin(2 * Math.PI * 1.9 * t), 1.0 * Math.sin(2 * Math.PI * 0.95 * t), 3 * Math.sin(2 * Math.PI * 1.9 * t + 1)];
// a different gait, phone held steadier, stepping mostly sideways: not used to choose the settings
const wave2 = t => t < 3 ? [0, 0, 0] : [0.4 * Math.sin(2.3 * t), 0.5 * Math.sin(1.7 * t + 1), 0.6 * Math.sin(0.3 * t)];
const walk2 = t => t < 3 ? [0, 0, 0] : [1.5 * Math.sin(2 * Math.PI * 0.8 * t), 2.5 * Math.sin(2 * Math.PI * 1.6 * t + 0.5), 1.5 * Math.sin(2 * Math.PI * 1.6 * t)];
const off = { accGate: -1, stillMaxBias: 0 };                 // gyro only
const tilted = qnorm(qexp([0.9, -0.4, 0]));
const seeds = [1, 2, 3, 4, 5];
const worst = o => seeds.map(s => simulate({ ...o, s })).reduce((a, r) => ({
  tiltMax: Math.max(a.tiltMax, r.tiltMax), drift: Math.max(a.drift, r.drift), biasErr: Math.max(a.biasErr, r.biasErr), still: a.still && r.still }));

const out = {
  still: worst({ T: 20, rate: none, start: tilted }),
  waving: worst({ T: 60, rate: wave }),
  walking: worst({ T: 60, rate: wave, push: walk }),
  walking2: worst({ T: 60, rate: wave2, push: walk2 }),
  gyroOnly: worst({ T: 60, rate: wave, opt: off }),
  slowTurn: worst({ T: 20, rate: t => t < 3 ? [0, 0, 0] : [0, 0, 0.3] }),
};
// upside-down start, repeated timestamps, a data gap, and zero acceleration must not produce NaN
const f = new AttitudeFilter();
f.accel(0, [0, 0, -G]); f.gyro(0, [0, 0, 0]); f.gyro(0, [1, 1, 1]); f.gyro(0.01, [0.1, 0, 0]); f.accel(0.01, [0, 0, 0]);
out.upsideDown = qmat(f.q)[2][2];
f.gyro(5, [0, 0, 0]); out.gapRestarts = !f.ready; f.accel(5.01, [0, G, 0]);
out.afterGapUp = qmat(f.q)[2][1]; out.finite = f.q.every(Number.isFinite);
console.log(JSON.stringify(out));
