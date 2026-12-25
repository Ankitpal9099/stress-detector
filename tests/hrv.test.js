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

// ---------------------------------------------------------------- "my calm": a personal baseline
const beatsOf = (rrs, t0 = 0) => { let t = t0; return rrs.map((rr) => ({ t: (t += rr), rr })); };
const pattern = (ms, a = 800, b = 840) => Array.from({ length: Math.ceil(ms / ((a + b) / 2)) }, (_, i) => (i % 2 ? b : a));
const simBeats = (state, seed, seconds) => {
  const sim = Hrv.makeSim(seed, state), rrs = [];
  let t = 0;
  while (t < seconds * 1000) { const rr = sim.next(); rrs.push(rr); t += rr; }
  return beatsOf(rrs);
};
const LOW = { hr_mean: 69.33, hr_std: 2.76, rmssd: 50.19, sdnn: 56.95 };   // the demo data's typical Low window (backend/models/meta.json)

test("a steady calm recording gives its exact numbers and uses many windows", () => {
  const r = Hrv.baselineFrom(beatsOf(pattern(130000)));
  assert.equal(r.ok, true);
  assert.ok(r.windows >= 6, `${r.windows} windows`);
  near(r.features.hr_mean, 73.21, 0.4);   // mean of 75 and 71.43 bpm
  near(r.features.rmssd, 40, 0.6);        // every interval differs from the next by 40 ms
  near(r.features.sdnn, 20, 0.6);         // two values 40 ms apart
  assert.equal(r.steady, true);
  assert.ok(Hrv.baselineValid(r.features));
});

test("the calm agrees with what the live window would show for the same steady heart", () => {
  const beats = simBeats("Calm", 3, 130);
  const calm = Hrv.baselineFrom(beats);
  assert.equal(calm.ok, true);
  const live = Hrv.analyze(beats).features;
  near(calm.features.hr_mean, live.hr_mean, 3);
  near(calm.features.rmssd / live.rmssd, 1, 0.3);
});

test("one restless moment at the start does not move the calm (it is a median over windows)", () => {
  const calm = pattern(130000);
  const restless = [...Array.from({ length: 14 }, (_, i) => (i % 2 ? 520 : 480)), ...calm];   // about 7 s of fast, jumpy beats first
  const r = Hrv.baselineFrom(beatsOf(restless));
  assert.equal(r.ok, true);
  near(r.features.hr_mean, 73.21, 0.5);
  near(r.features.rmssd, 40, 1);
});

test("a recording that is too short is refused, and says why", () => {
  assert.equal(Hrv.baselineFrom([]).reason, "no-beats");
  assert.equal(Hrv.baselineFrom(beatsOf(pattern(20000))).reason, "few-beats");
  const short = Hrv.baselineFrom(beatsOf(pattern(50000)));
  assert.equal(short.ok, false);
  assert.equal(short.reason, "short");
  assert.equal(short.features, null);
});

test("a long silence in the beats (band lost the skin) spoils the windows around it", () => {
  const all = beatsOf(pattern(125000));   // about the length of a real recording (120 s)
  const holed = all.filter((b) => b.t < 60000 || b.t > 72000);   // 12 s hole in the middle: every window touches it
  const r = Hrv.baselineFrom(holed);
  assert.equal(r.ok, false);
  assert.equal(r.reason, "gaps");
  const brief = all.filter((b) => b.t < 60000 || b.t > 63000);   // a 3 s dropout is tolerated
  assert.equal(Hrv.baselineFrom(brief).ok, true);
  // in a much longer recording the clean stretches on either side are still enough
  const longer = beatsOf(pattern(150000)).filter((b) => b.t < 60000 || b.t > 72000);
  assert.equal(Hrv.baselineFrom(longer).ok, true);
});

test("a heart that drifts a lot during the recording is flagged as not steady", () => {
  const drift = [...pattern(65000, 1000, 1040), ...pattern(65000, 700, 740)];   // about 59 bpm, then about 83 bpm
  const r = Hrv.baselineFrom(beatsOf(drift));
  assert.equal(r.ok, true);
  assert.equal(r.steady, false);
  assert.ok(r.hrRange > Hrv.STEADY_RANGE_BPM);
});

test("baselineValid accepts a real calm and rejects anything odd (it also guards what was saved earlier)", () => {
  const good = { hr_mean: 62, hr_std: 3, rmssd: 48, sdnn: 52 };
  assert.equal(Hrv.baselineValid(good), true);
  assert.equal(Hrv.baselineValid({ ...good, extra: "ignored" }), true);
  for (const bad of [null, undefined, {}, "x", 5,
    { ...good, hr_mean: NaN }, { ...good, rmssd: Infinity }, { ...good, sdnn: "52" }, { ...good, hr_std: null },
    { ...good, hr_mean: 20 }, { ...good, hr_mean: 200 }, { ...good, rmssd: 0 }, { ...good, rmssd: 1000 }, { hr_mean: 62, hr_std: 3, rmssd: 48 }]) {
    assert.equal(Hrv.baselineValid(bad), false, JSON.stringify(bad));
  }
});

test("adjust puts a person's own calm exactly on the model's typical Low window", () => {
  for (const base of [{ hr_mean: 52, hr_std: 2.0, rmssd: 85, sdnn: 90 }, { hr_mean: 86, hr_std: 5.0, rmssd: 18, sdnn: 30 }, LOW]) {
    const a = Hrv.adjust(base, base, LOW);
    for (const k of Hrv.FEATURES) near(a[k], LOW[k], 1e-9);
  }
});

test("adjust keeps the direction and size of a change: heart rate by difference, HRV by ratio", () => {
  const base = { hr_mean: 58, hr_std: 2.2, rmssd: 70, sdnn: 80 };
  const now = { hr_mean: 68, hr_std: 2.2, rmssd: 35, sdnn: 40 };   // 10 bpm faster, HRV halved
  const a = Hrv.adjust(now, base, LOW);
  near(a.hr_mean, LOW.hr_mean + 10, 1e-9);
  near(a.rmssd, LOW.rmssd / 2, 1e-9);
  near(a.sdnn, LOW.sdnn / 2, 1e-9);
  const calmer = Hrv.adjust({ hr_mean: 54, hr_std: 2.2, rmssd: 105, sdnn: 120 }, base, LOW);
  assert.ok(calmer.hr_mean < LOW.hr_mean && calmer.rmssd > LOW.rmssd);
});

test("adjust caps the scaling so an odd calm cannot blow a reading up, and keeps heart rate possible", () => {
  const tiny = { hr_mean: 60, hr_std: 0.3, rmssd: 3, sdnn: 3 };
  assert.equal(Hrv.adjust({ hr_mean: 60, hr_std: 1, rmssd: 3, sdnn: 3 }, tiny, LOW).rmssd, 3 * 4);       // 50.19 / 3 is capped at 4
  const huge = { hr_mean: 60, hr_std: 20, rmssd: 300, sdnn: 300 };
  near(Hrv.adjust({ hr_mean: 60, hr_std: 20, rmssd: 300, sdnn: 300 }, huge, LOW).rmssd, 75, 1e-9);        // 50.19 / 300 is capped at 0.25
  const extreme = Hrv.adjust({ hr_mean: 400, hr_std: 1, rmssd: 1, sdnn: 1 }, { hr_mean: 40, hr_std: 1, rmssd: 10, sdnn: 10 }, LOW);
  assert.ok(extreme.hr_mean <= 220);
  assert.ok(Hrv.adjust({ hr_mean: 10, hr_std: 1, rmssd: 1, sdnn: 1 }, { hr_mean: 140, hr_std: 1, rmssd: 10, sdnn: 10 }, LOW).hr_mean >= 30);
});

test("change reports beats per minute and percent of HRV", () => {
  const c = Hrv.change({ hr_mean: 71, rmssd: 30 }, { hr_mean: 62, rmssd: 48 });
  near(c.bpm, 9, 1e-9);
  near(c.rmssdPct, -37.5, 1e-9);
  const same = Hrv.change({ hr_mean: 62, rmssd: 48 }, { hr_mean: 62, rmssd: 48 });
  assert.equal(same.bpm, 0);
  assert.equal(same.rmssdPct, 0);
});

test("with the person's own calm, the same heart reads very differently from a heart that is calmer or more strained than it", () => {
  // someone whose calm already looks like the demo data's Stressed window
  const base = Hrv.baselineFrom(simBeats("Stressed", 5, 130)).features;
  const sameHeart = Hrv.adjust(Hrv.analyze(simBeats("Stressed", 6, 70)).features, base, LOW);
  near(sameHeart.hr_mean, LOW.hr_mean, 4);                  // their calm now counts as Low (raw it would sit near 88 bpm)
  assert.ok(sameHeart.hr_mean < 76);
  // someone whose calm is the demo's Calm window, then strained
  const calmBase = Hrv.baselineFrom(simBeats("Calm", 5, 130)).features;
  const strained = Hrv.adjust(Hrv.analyze(simBeats("Stressed", 7, 70)).features, calmBase, LOW);
  assert.ok(strained.hr_mean > LOW.hr_mean + 12, `heart rate ${strained.hr_mean.toFixed(1)}`);
  assert.ok(strained.rmssd < LOW.rmssd * 0.7, `rmssd ${strained.rmssd.toFixed(1)}`);
});
