"use strict";
// Heart maths for the "Heart band" tab. No page code in here, so plain Node can test it (tests/hrv.test.js).
//   parseHeartRate  reads one Bluetooth "Heart Rate Measurement" packet
//   analyze         turns the last minute of beats into the four numbers the heart-only model expects
//   makeSim         a simulated band, for demos and for people without one
//   baselineFrom    turns a 2-minute calm recording into the person's own calm numbers ("my calm")
//   adjust          shifts a reading so that the person's calm lines up with the model's typical Low window
// The feature definitions match backend/src/wesad_loader.py (_pulse_features), so a live minute is
// measured the same way as the training minutes.

const Hrv = (() => {
  const WINDOW_S = 60;    // the model was trained on 60-second windows
  const MIN_SPAN_S = 30;  // first reading once this much data is in...
  const MIN_BEATS = 20;   // ...and at least this many usable beats

  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const std = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) * (v - m)))); };  // population std, like numpy
  const median = (a) => {
    const s = [...a].sort((x, y) => x - y), k = s.length >> 1;
    return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2;
  };

  // Bluetooth Heart Rate Measurement (characteristic 0x2A37), given as a DataView. Returns null for a packet too short to read.
  //   byte 0 flags: bit0 heart rate is 16-bit, bits1-2 skin contact, bit3 energy field present, bit4 beat intervals present
  function parseHeartRate(dv) {
    if (!dv || dv.byteLength < 2) return null;
    const flags = dv.getUint8(0);
    let i = 1;
    let hr;
    if (flags & 0x01) {
      if (dv.byteLength < 3) return null;
      hr = dv.getUint16(i, true); i += 2;
    } else {
      hr = dv.getUint8(i); i += 1;
    }
    const c = (flags >> 1) & 3;                      // 2 = supported, no contact; 3 = supported, contact
    const contact = c === 3 ? true : c === 2 ? false : null;
    if (flags & 0x08) i += 2;                        // energy expended, not used
    const rr = [];
    if (flags & 0x10) {
      for (; i + 1 < dv.byteLength; i += 2) rr.push(dv.getUint16(i, true) * 1000 / 1024);  // units of 1/1024 s -> ms
    }
    return { hr, rr, contact };
  }

  // Keep intervals a heart can really make (same 0.3-1.5 s limits as the training code), then drop beats far from the
  // typical one: an extra or missed beat from a loose strap would otherwise blow up the HRV numbers.
  function cleanIntervals(rr) {
    const ok = rr.filter((r) => Number.isFinite(r) && r > 300 && r < 1500);
    if (ok.length < 3) return ok;
    const m = median(ok);
    return ok.filter((r) => Math.abs(r - m) <= 0.3 * m);
  }

  // The four features of a list of beat intervals (ms), or null if there are too few usable beats.
  function features(rr, minBeats = MIN_BEATS) {
    const x = cleanIntervals(rr);
    if (x.length < minBeats) return null;
    const hr = x.map((r) => 60000 / r);
    const d = x.slice(1).map((r, i) => r - x[i]);
    return { hr_mean: mean(hr), hr_std: std(hr), rmssd: Math.sqrt(mean(d.map((v) => v * v))), sdnn: std(x), n: x.length };
  }

  // beats: [{t: ms timestamp, rr: ms}] oldest first. Looks at the last WINDOW_S seconds before the newest beat.
  // count = beats in that window, n = beats left after cleaning, spanS = seconds of data in the window.
  function analyze(beats) {
    if (!beats.length) return { spanS: 0, count: 0, n: 0, features: null, ready: false };
    const end = beats[beats.length - 1].t;
    const win = beats.filter((b) => b.t > end - WINDOW_S * 1000);
    const spanS = (end - win[0].t) / 1000;
    const f = features(win.map((b) => b.rr));
    return { spanS, count: win.length, n: f ? f.n : 0, features: f, ready: !!f && spanS >= MIN_SPAN_S && f.n >= MIN_BEATS };
  }

  // ---- "my calm": a personal baseline -------------------------------------------------------------------------------------
  // The model learned what Low, Medium and High look like on made-up demo people. A real person's calm can sit far from that
  // (a fit person rests at 52 bpm, someone else at 85), so a reading can say "High" for a perfectly calm minute. A calm
  // recording fixes the starting point: the reading is moved so that the person's own calm counts as the model's typical Low.
  const FEATURES = ["hr_mean", "hr_std", "rmssd", "sdnn"];
  const BASELINE_STEP_S = 10;        // 60-second windows that slide by 10 s
  const BASELINE_MIN_BEATS = 40;     // a calm minute holds 50 to 90 beats; fewer means the recording was poor
  const BASELINE_MAX_GAP_MS = 4000;  // a longer silence inside a window (lost skin contact, lost signal) spoils that window
  const BASELINE_LIMITS = { hr_mean: [35, 140], hr_std: [0.2, 30], rmssd: [3, 300], sdnn: [3, 300] };  // what a heart can plausibly show
  const STEADY_RANGE_BPM = 8;        // the calm recording's average heart rate should stay within this

  // Are these four numbers a usable calm? (Also used on whatever was saved earlier, which may have been tampered with.)
  function baselineValid(b) {
    return !!b && FEATURES.every((k) => typeof b[k] === "number" && Number.isFinite(b[k]) && b[k] >= BASELINE_LIMITS[k][0] && b[k] <= BASELINE_LIMITS[k][1]);
  }

  // beats: [{t, rr}] oldest first, covering the recording. Returns {ok, reason, features, windows, spanS, steady, hrRange}.
  // The calm is the median of each feature over the good windows, so one restless moment does not move it.
  function baselineFrom(beats, { windowS = WINDOW_S, stepS = BASELINE_STEP_S, minWindows = 4 } = {}) {
    const none = (reason, spanS = 0) => ({ ok: false, reason, features: null, windows: 0, spanS, steady: false, hrRange: 0 });
    if (!beats.length) return none("no-beats");
    const t0 = beats[0].t, tEnd = beats[beats.length - 1].t, spanS = (tEnd - t0) / 1000;
    if (beats.length < BASELINE_MIN_BEATS) return none("few-beats", spanS);
    const winMs = windowS * 1000;
    const all = [];
    for (let start = t0; start + winMs <= tEnd + 1000; start += stepS * 1000) {
      const win = beats.filter((b) => b.t >= start && b.t < start + winMs);
      if (win.length < BASELINE_MIN_BEATS) continue;
      let gap = Math.max(win[0].t - start, start + winMs - win[win.length - 1].t);
      for (let i = 1; i < win.length; i++) gap = Math.max(gap, win[i].t - win[i - 1].t);
      if (gap > BASELINE_MAX_GAP_MS) continue;
      const f = features(win.map((b) => b.rr), BASELINE_MIN_BEATS);
      if (f) all.push(f);
    }
    if (all.length < minWindows) return none(spanS < windowS + (minWindows - 1) * stepS - 1 ? "short" : "gaps", spanS);
    const out = {};
    FEATURES.forEach((k) => { out[k] = median(all.map((f) => f[k])); });
    const hrs = all.map((f) => f.hr_mean);
    const hrRange = Math.max(...hrs) - Math.min(...hrs);
    return { ok: true, reason: "", features: out, windows: all.length, spanS, steady: hrRange <= STEADY_RANGE_BPM, hrRange };
  }

  // Move a reading f so that the person's calm (base) lands exactly on the model's typical Low window (ref):
  // heart rate is shifted by the difference, the three variability numbers are scaled by the ratio (they live on a ratio scale:
  // "half as variable" means the same thing for everybody). The scale is capped so a very odd calm cannot blow a reading up.
  function adjust(f, base, ref) {
    const scale = (b, r) => Math.min(4, Math.max(0.25, r / b));
    return {
      hr_mean: Math.min(220, Math.max(30, f.hr_mean - base.hr_mean + ref.hr_mean)),
      hr_std: f.hr_std * scale(base.hr_std, ref.hr_std),
      rmssd: f.rmssd * scale(base.rmssd, ref.rmssd),
      sdnn: f.sdnn * scale(base.sdnn, ref.sdnn),
    };
  }

  // How far a reading is from the calm, for showing to people: beats per minute, and percent for HRV.
  function change(f, base) {
    return { bpm: f.hr_mean - base.hr_mean, rmssdPct: (f.rmssd / base.rmssd - 1) * 100 };
  }

  // ---- simulated band: beat intervals made of a base rate, two slow rhythms (about 6 and 16 per minute) and random wobble.
  // hr = beats per minute, sd = beat-to-beat wobble (ms), slow = size of the slow rhythms (ms). Tuned in tests/hrv.test.js
  // so that Calm / In between / Stressed land near the typical Low / Medium / High windows of the demo data.
  const SIM_STATES = {
    "Calm": { hr: 67, sd: 24, slow: 78 },
    "In between": { hr: 76, sd: 19, slow: 58 },
    "Stressed": { hr: 88, sd: 12, slow: 36 },
  };

  function makeSim(seed = 1, start = "Calm") {
    let s = (seed >>> 0) || 1;
    const rand = () => {  // mulberry32: small, seedable, good enough for a demo
      s = (s + 0x6D2B79F5) >>> 0;
      let t = s;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
    const p1 = rand() * 6.28, p2 = rand() * 6.28;
    let target = SIM_STATES[start], cur = { ...target }, t = 0;
    return {
      setState(name) { if (SIM_STATES[name]) target = SIM_STATES[name]; },
      next() {  // the next beat interval in ms; the pattern eases toward the chosen state over about 20 beats
        for (const k of Object.keys(cur)) cur[k] += (target[k] - cur[k]) * 0.05;
        const rr = 60000 / cur.hr
          + cur.slow * (0.6 * Math.sin(2 * Math.PI * 0.1 * t + p1) + 0.4 * Math.sin(2 * Math.PI * 0.27 * t + p2))
          + cur.sd * gauss();
        const out = Math.min(Math.max(rr, 330), 1400);
        t += out / 1000;
        return out;
      },
    };
  }

  return {
    WINDOW_S, MIN_SPAN_S, MIN_BEATS, SIM_STATES, FEATURES, BASELINE_LIMITS, STEADY_RANGE_BPM,
    parseHeartRate, cleanIntervals, features, analyze, makeSim, baselineValid, baselineFrom, adjust, change,
  };
})();

if (typeof module !== "undefined" && module.exports) module.exports = Hrv;
