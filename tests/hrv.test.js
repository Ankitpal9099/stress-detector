// Tests for the heart maths of the "Heart band" tab. Run from the repository root:  node --test tests/
const test = require("node:test");
const assert = require("node:assert/strict");
const Hrv = require("../frontend/hrv.js");

const dv = (...bytes) => new DataView(Uint8Array.from(bytes).buffer);
const near = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `${a} is not within ${tol} of ${b}`);

// ---------------------------------------------------------------- Bluetooth packet
test("parses an 8-bit heart rate with no beat intervals", () => {
  assert.deepEqual(Hrv.parseHeartRate(dv(0x00, 72)), { hr: 72, rr: [], contact: null });
});

test("parses a 16-bit heart rate", () => {
  assert.equal(Hrv.parseHeartRate(dv(0x01, 0x2c, 0x01)).hr, 300);  // 0x012c little-endian
});

test("parses beat intervals and converts 1/1024 s to milliseconds", () => {
  // flags 0x10 = intervals present; 1024 -> 1000 ms, 512 -> 500 ms
  const p = Hrv.parseHeartRate(dv(0x10, 60, 0x00, 0x04, 0x00, 0x02));
  assert.equal(p.hr, 60);
  assert.deepEqual(p.rr, [1000, 500]);
});

test("skips the energy-expended field before the intervals", () => {
  // flags 0x18 = energy (2 bytes) + intervals
  const p = Hrv.parseHeartRate(dv(0x18, 70, 0xaa, 0xbb, 0x00, 0x04));
  assert.deepEqual(p.rr, [1000]);
});

test("a 16-bit heart rate together with intervals", () => {
  const p = Hrv.parseHeartRate(dv(0x11, 0x50, 0x00, 0x00, 0x03));  // 80 bpm, 0x0300 = 768 -> 750 ms
  assert.equal(p.hr, 80);
  assert.deepEqual(p.rr, [750]);
});

test("reads the skin-contact bits", () => {
  assert.equal(Hrv.parseHeartRate(dv(0x06, 70)).contact, true);   // supported, detected
  assert.equal(Hrv.parseHeartRate(dv(0x04, 70)).contact, false);  // supported, not detected
  assert.equal(Hrv.parseHeartRate(dv(0x00, 70)).contact, null);   // not supported
});

test("a half interval at the end is ignored and short packets give null", () => {
  assert.deepEqual(Hrv.parseHeartRate(dv(0x10, 60, 0x00, 0x04, 0x00)).rr, [1000]);
  assert.equal(Hrv.parseHeartRate(dv(0x00)), null);
  assert.equal(Hrv.parseHeartRate(dv(0x01, 0x50)), null);
  assert.equal(Hrv.parseHeartRate(null), null);
});

// ---------------------------------------------------------------- cleaning and features
test("cleaning drops impossible intervals and beats far from the typical one", () => {
  const rr = [800, 810, 790, 200, 1800, NaN, 805, 1200, 795, 400];
  assert.deepEqual(Hrv.cleanIntervals(rr), [800, 810, 790, 805, 795]);
});

const REF = [800, 820, 790, 850, 810, 780, 830, 800, 840, 795, 815, 805, 860, 770, 825, 810, 790, 845, 800, 835, 812, 788];

test("features match the training code (numpy, wesad_loader._pulse_features) on the same beats", () => {
  const f = Hrv.features(REF);
  near(f.hr_mean, 73.92658638640326);
  near(f.hr_std, 2.095204403601405);
  near(f.rmssd, 42.02040320742152);
  near(f.sdnn, 23.183422404385514);
  assert.equal(f.n, 22);
});

test("a steady heart has no variability", () => {
  const f = Hrv.features(new Array(25).fill(800));
  near(f.hr_mean, 75);
  near(f.hr_std, 0);
  near(f.rmssd, 0);
  near(f.sdnn, 0);
});

test("too few usable beats give no features", () => {
  assert.equal(Hrv.features(REF.slice(0, 10)), null);
  assert.ok(Hrv.features(REF.slice(0, 10), 8));
});

// ---------------------------------------------------------------- the one-minute window
function beatsAt(rrs, endT = 1e6) {  // timestamps counted back from endT
  const out = [];
  let t = endT;
  for (let i = rrs.length - 1; i >= 0; i--) { out.unshift({ t, rr: rrs[i] }); t -= rrs[i]; }
  return out;
}

test("no reading until 30 seconds and 20 beats are in", () => {
  const early = Hrv.analyze(beatsAt(new Array(25).fill(800).map((v, i) => v + (i % 3) * 5)));  // 20 s
  assert.equal(early.ready, false);
  assert.ok(early.spanS < 30);
  const later = Hrv.analyze(beatsAt(new Array(45).fill(800).map((v, i) => v + (i % 3) * 5)));  // 36 s
  assert.equal(later.ready, true);
  assert.ok(later.spanS >= 30);
});

test("only the last 60 seconds count", () => {
  const old = new Array(40).fill(600);       // fast beats, long ago
  const recent = new Array(75).fill(1000).map((v, i) => v + (i % 2 ? 10 : -10));
  const a = Hrv.analyze(beatsAt([...old, ...recent]));
  near(a.features.hr_mean, 60, 0.2);         // 1000 ms beats = 60 bpm; the 600 ms beats are outside the window
  assert.ok(a.spanS <= 60);
});

test("no beats means nothing to read yet", () => {
  const a = Hrv.analyze([]);
  assert.equal(a.ready, false);
  assert.equal(a.count, 0);
});

test("the window reports how many beats it holds", () => {
  const a = Hrv.analyze(beatsAt(new Array(30).fill(800)));
  assert.equal(a.count, 30);
});

// ---------------------------------------------------------------- simulated band
function simMinute(state, seed) {
  const sim = Hrv.makeSim(seed, state);
  const beats = [];
  let t = 0;
  while (t < 90000) { const rr = sim.next(); t += rr; beats.push({ t, rr }); }
  return Hrv.analyze(beats);
}

test("the simulator is repeatable for a given seed", () => {
  const a = Hrv.makeSim(5), b = Hrv.makeSim(5);
  for (let i = 0; i < 30; i++) assert.equal(a.next(), b.next());
});

test("simulated states are ordered like real stress: faster heart, less variability", () => {
  const med = (xs) => xs.sort((x, y) => x - y)[xs.length >> 1];
  const stats = {};
  for (const state of Object.keys(Hrv.SIM_STATES)) {
    const runs = Array.from({ length: 30 }, (_, i) => simMinute(state, i + 1));
    assert.ok(runs.every((r) => r.ready), `${state}: every run is ready after 90 s`);
    stats[state] = { hr: med(runs.map((r) => r.features.hr_mean)), rmssd: med(runs.map((r) => r.features.rmssd)) };
  }
  assert.ok(stats["Calm"].hr < stats["In between"].hr && stats["In between"].hr < stats["Stressed"].hr);
  assert.ok(stats["Calm"].rmssd > stats["In between"].rmssd && stats["In between"].rmssd > stats["Stressed"].rmssd);
  near(stats["Calm"].hr, 67, 3);
  near(stats["Stressed"].hr, 88, 3);
});

test("switching the simulated state moves the heart toward the new pattern within about a minute", () => {
  const sim = Hrv.makeSim(3, "Calm");
  for (let i = 0; i < 40; i++) sim.next();
  sim.setState("Stressed");
  const rr = Array.from({ length: 90 }, () => sim.next());
  const late = rr.slice(60);
  const bpm = 60000 / (late.reduce((s, v) => s + v, 0) / late.length);
  assert.ok(bpm > 82, `late heart rate ${bpm.toFixed(1)} should be near 88`);
});

test("simulated intervals are always physiologically possible", () => {
  for (const state of Object.keys(Hrv.SIM_STATES)) {
    const sim = Hrv.makeSim(9, state);
    for (let i = 0; i < 500; i++) { const r = sim.next(); assert.ok(r > 300 && r < 1500); }
  }
});
