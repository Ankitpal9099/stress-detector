"use strict";
// Heart maths for the "Heart band" tab. No page code in here, so plain Node can test it (tests/hrv.test.js).
//   parseHeartRate  reads one Bluetooth "Heart Rate Measurement" packet
//   analyze         turns the last minute of beats into the four numbers the heart-only model expects
//   makeSim         a simulated band, for demos and for people without one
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

  return { WINDOW_S, MIN_SPAN_S, MIN_BEATS, SIM_STATES, parseHeartRate, cleanIntervals, features, analyze, makeSim };
})();

if (typeof module !== "undefined" && module.exports) module.exports = Hrv;
