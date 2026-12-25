"use strict";
// "Heart band" tab: live heartbeats from a Bluetooth heart-rate band (or a simulated one) -> the last minute is turned into
// four heart numbers (hrv.js) -> the server's /predict_heart answers with the stress reading.
// Loaded after app.js: it uses its helpers ($, el, svgEl, postJSON, toneOf, levelOf, pct, clamp, sleep, cssVar, ...).
// Heartbeats stay in this page. Only the four summary numbers go to the server, every few seconds.

const PREDICT_EVERY_MS = 5000;   // how often a new reading is asked for
const STALE_AFTER_MS = 10000;    // no packet from the band for this long: say so
const NO_INTERVALS_MS = 8000;    // heart rate but no beat intervals for this long: the band cannot give HRV
const HR_CHART_MS = 3 * 60 * 1000;
const LEVEL_CHART_MS = 5 * 60 * 1000;

const band = {
  mode: null,            // null, "ble" or "sim"
  built: false, bleOk: false, connecting: false, reconnecting: false, stopping: false,
  device: null, char: null, deviceName: "", wake: null,
  sim: null, simTimer: 0, simState: "Calm", simLast: [],
  timer: 0,
  beats: [],             // {t, rr} newest last, about the last minute
  hrPts: [],             // {t, hr} for the chart, last 3 minutes
  levels: [],            // {t, level, tone} the meter over time, last 5 minutes
  smooth: null, lastHr: null, contact: null, sawRR: false, firstSampleAt: 0, lastDataAt: 0,
  status: null,          // a message that outranks the usual ones (for example "reconnecting")
  noModel: false, predicting: false, predSeq: 0, lastPredictAt: 0, lastAnnounced: null,
};
const bandProbRows = {};
let bandGaugeP = 0, bandGaugeRaf = 0;

const CALM_S = 120;                  // how long the calm recording runs
const CALM_KEY = "stress.calm.v1";   // where the calm is kept in this browser
const CALM_BAD_CONTACT_MS = 8000;    // off the skin for this long cancels a recording
const calm = {
  real: null,    // {features, at, windows, steady}: recorded with a real band, kept in localStorage
  sim: null,     // the same, recorded with the simulated band: memory only
  rec: null,     // a recording in progress: {t0, mode, beats, bad}
  use: true,     // compare readings with the calm
  note: null,    // {kind, text}: the last thing worth telling the person
};

const heartModelOk = () => !!(meta && meta.heart && meta.heart.available);

// ---------------------------------------------------------------- messages and buttons
function bandMsg(kind, text) {
  const m = $("band-msg");
  if (m.dataset.kind !== kind) m.dataset.kind = kind;
  if (m.textContent !== text) m.textContent = text;
}

function bandUi() {
  const on = !!band.mode;
  $("band-connect").hidden = on;
  $("band-sim").hidden = on;
  $("band-connect").disabled = band.connecting || !band.bleOk;
  $("band-sim").disabled = band.connecting;
  $("band-all").hidden = on || !band.bleOk;
  $("band-all").disabled = band.connecting;
  $("band-stop").hidden = !on;
  $("band-stop").textContent = band.mode === "sim" ? "Stop simulation" : "Disconnect";
  $("band-simbox").hidden = band.mode !== "sim";
  const badge = $("band-badge");
  badge.hidden = !on;
  badge.textContent = band.mode === "sim" ? "Simulated, not you" : band.deviceName ? `Live: ${band.deviceName}` : "Live";
  badge.dataset.kind = band.mode === "sim" ? "sim" : "live";
  calmUi();
}

function bleSupportText() {
  if (!("bluetooth" in navigator)) {
    return "This browser cannot talk to Bluetooth devices (Safari, Firefox and iPhones do not support it). Use Chrome or Edge on a computer or an Android phone, or try the simulated band.";
  }
  if (!window.isSecureContext) return "Bluetooth only works on a secure (https) page.";
  return "";
}

function bleErrorText(e) {
  switch (e && e.name) {
    case "NotFoundError": return "No band was chosen. Make sure it is on, worn, and not connected to another app, then try again.";
    case "SecurityError":
    case "NotAllowedError": return "Bluetooth was blocked. Allow it for this page and try again.";
    case "NetworkError": return "Could not connect to the band. Move it closer and close other apps that use it; a band usually talks to one app at a time.";
    case "NotSupportedError": return "This device does not offer a heart-rate service.";
    default: return `Could not connect: ${e && e.message ? e.message : "unknown error"}`;
  }
}

// ---------------------------------------------------------------- one run: start, stop
function bandBegin(mode) {
  Object.assign(band, {
    mode, beats: [], hrPts: [], levels: [], smooth: null, lastHr: null, contact: null, sawRR: false,
    firstSampleAt: 0, lastDataAt: 0, status: null, predicting: false, lastPredictAt: 0, lastAnnounced: null,
    noModel: !heartModelOk(), stopping: false, reconnecting: false, simLast: [],
  });
  band.predSeq++;    // an answer still on its way from an earlier run must not land in this one
  calm.note = null;  // what the calm block said about an earlier run is old news
  clearError("band");
  bandNeutral("Waiting");
  bandUi();
  clearInterval(band.timer);
  band.timer = setInterval(bandTick, 1000);
  takeWake();
  bandTick();
}

function bandStop(text, kind = "info") {
  const had = band.mode;
  band.stopping = true;
  band.mode = null;
  clearInterval(band.timer);
  clearTimeout(band.simTimer);
  if (band.char) band.char.removeEventListener("characteristicvaluechanged", onBleValue);
  if (band.device) {
    band.device.removeEventListener("gattserverdisconnected", onBleLost);
    try { if (band.device.gatt && band.device.gatt.connected) band.device.gatt.disconnect(); } catch (_) { /* already gone */ }
  }
  band.char = null; band.device = null; band.sim = null;
  band.status = null; band.reconnecting = false; band.connecting = false; band.predicting = false;
  band.predSeq++;
  releaseWake();
  if (calm.rec) { calm.rec = null; calm.note = { kind: "warn", text: "Recording stopped because the band was disconnected. Nothing was saved." }; }
  $("b-hr").textContent = "--";
  $("b-hr").classList.add("empty");
  bandUi();
  bandMsg(kind, text || "Stopped.");
  if (had) $("b-basis").textContent = band.levels.length ? "Stopped. This is the last reading." : "No reading yet.";
  bandRedraw();
}

async function takeWake() {  // keep the screen on while measuring; optional, so failures are ignored
  try {
    if ("wakeLock" in navigator && !band.wake) {
      band.wake = await navigator.wakeLock.request("screen");
      band.wake.addEventListener("release", () => { band.wake = null; });
    }
  } catch (_) { /* not allowed or not supported */ }
}
function releaseWake() {
  try { if (band.wake) band.wake.release(); } catch (_) { /* ignore */ }
  band.wake = null;
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && band.mode) takeWake(); });

// ---------------------------------------------------------------- Bluetooth
async function bleConnect(showAll) {
  if (band.mode || band.connecting) return;
  const why = bleSupportText();
  if (why) { bandMsg("warn", why); return; }
  band.connecting = true;
  bandUi();
  bandMsg("info", "Choose your band in the window your browser shows...");
  let device;
  try {
    // must be the first await: the browser only opens its chooser right after a click
    device = await navigator.bluetooth.requestDevice(showAll
      ? { acceptAllDevices: true, optionalServices: ["heart_rate"] }
      : { filters: [{ services: ["heart_rate"] }] });
  } catch (e) {
    band.connecting = false;
    bandUi();
    bandMsg("warn", bleErrorText(e));
    return;
  }
  band.device = device;
  band.deviceName = device.name || "your band";
  device.addEventListener("gattserverdisconnected", onBleLost);
  bandBegin("ble");
  band.connecting = false;
  band.status = { kind: "info", text: `Connecting to ${band.deviceName}...` };
  bandMsg(band.status.kind, band.status.text);
  try {
    await bleOpen(device);
    if (band.mode === "ble") { band.status = null; bandTick(); }
  } catch (e) {
    bandStop(bleErrorText(e), "warn");
  }
}

async function bleOpen(device) {
  const server = await device.gatt.connect();
  const service = await server.getPrimaryService("heart_rate");
  const ch = await service.getCharacteristic("heart_rate_measurement");
  if (band.char) band.char.removeEventListener("characteristicvaluechanged", onBleValue);
  band.char = ch;
  ch.addEventListener("characteristicvaluechanged", onBleValue);
  await ch.startNotifications();
}

function onBleValue(ev) {
  const s = Hrv.parseHeartRate(ev.target.value);
  if (s && band.mode === "ble") bandIngest(s, Date.now());
}

async function onBleLost() {
  if (band.mode !== "ble" || band.stopping || band.reconnecting) return;
  band.reconnecting = true;
  for (let i = 1; i <= 3 && band.mode === "ble"; i++) {
    band.status = { kind: "warn", text: `Connection lost. Reconnecting (try ${i} of 3)...` };
    bandMsg(band.status.kind, band.status.text);
    await sleep(2000);
    if (band.mode !== "ble") break;
    try {
      await bleOpen(band.device);
      band.status = null;
      band.reconnecting = false;
      return;
    } catch (_) { /* try again */ }
  }
  band.reconnecting = false;
  if (band.mode === "ble") bandStop("The connection to the band was lost. Press Connect to try again.", "warn");
}

// ---------------------------------------------------------------- simulated band
function simStart() {
  if (band.mode || band.connecting) return;
  bandBegin("sim");
  band.sim = Hrv.makeSim((Math.random() * 2147483647) | 0, band.simState);
  const beat = () => {
    if (band.mode !== "sim" || !band.sim) return;
    const rr = band.sim.next();
    band.simLast.push(rr);
    if (band.simLast.length > 3) band.simLast.shift();
    const avg = band.simLast.reduce((s, v) => s + v, 0) / band.simLast.length;
    bandIngest({ hr: Math.round(60000 / avg), rr: [rr], contact: true }, Date.now());
    band.simTimer = setTimeout(beat, rr);
  };
  band.simTimer = setTimeout(beat, 400);
}

// ---------------------------------------------------------------- incoming heartbeats
// s = {hr, rr: [ms...], contact}; tMs = when the packet arrived. A packet can hold several beats: the newest is stamped tMs
// and the older ones are placed before it.
function bandIngest(s, tMs) {
  const now = Date.now();
  band.lastDataAt = now;
  if (!band.firstSampleAt) band.firstSampleAt = now;
  band.contact = s.contact;
  if (s.contact === false) return;   // off the skin: whatever it reports is noise
  if (s.hr > 0) { band.lastHr = s.hr; band.hrPts.push({ t: tMs, hr: s.hr }); }
  if (s.rr.length) band.sawRR = true;
  const stamped = [];
  let t = tMs;
  for (let i = s.rr.length - 1; i >= 0; i--) { stamped.unshift({ t, rr: s.rr[i] }); t -= s.rr[i]; }
  let lastT = band.beats.length ? band.beats[band.beats.length - 1].t : -Infinity;
  for (const b of stamped) {
    b.t = Math.max(b.t, lastT + 1);   // keep them in order
    lastT = b.t;
    band.beats.push(b);
    if (calm.rec) calm.rec.beats.push(b);
  }
  const end = band.beats.length ? band.beats[band.beats.length - 1].t : tMs;
  while (band.beats.length && band.beats[0].t < end - (Hrv.WINDOW_S + 10) * 1000) band.beats.shift();
  while (band.hrPts.length && band.hrPts[0].t < tMs - HR_CHART_MS - 5000) band.hrPts.shift();
  if (stamped.length) pulse();
}

function pulse() {
  if (REDUCED) return;
  const p = $("band-pulse");
  p.classList.remove("beat");
  void p.getBoundingClientRect();   // restart the animation
  p.classList.add("beat");
}

// ---------------------------------------------------------------- once a second: numbers, message, and when due a new reading
function bandTick() {
  if (!band.mode) return;
  const now = Date.now();
  const a = Hrv.analyze(band.beats);
  const stale = band.lastDataAt > 0 && now - band.lastDataAt > STALE_AFTER_MS;
  if (calm.rec) calmTick(now, stale);

  const hrText = band.lastHr && !stale && band.contact !== false ? String(band.lastHr) : "--";
  $("b-hr").textContent = hrText;
  $("b-hr").classList.toggle("empty", hrText === "--");
  $("b-rmssd").textContent = a.features ? String(Math.round(a.features.rmssd)) : "--";
  $("b-beats").textContent = String(a.count);
  $("b-span").textContent = `${Math.round(a.spanS)} s`;
  $("b-span-sub").textContent = a.spanS < Hrv.MIN_SPAN_S ? `${Hrv.MIN_SPAN_S} s needed for the first reading` : "Using the last minute";

  let kind = "info", text;
  if (band.status) { kind = band.status.kind; text = band.status.text; }
  else if (band.contact === false) { kind = "warn"; text = "The band does not seem to touch your skin. Moisten the strap's electrodes or tighten it."; }
  else if (stale) { kind = "bad"; text = "No data from the band for more than 10 seconds. Check that it is on and close to this device."; }
  else if (band.mode === "ble" && !band.sawRR && band.firstSampleAt && now - band.firstSampleAt > NO_INTERVALS_MS) {
    kind = "warn";
    text = "This band sends your heart rate but not the time between beats, so HRV cannot be measured and there is no stress reading.";
  } else if (!band.firstSampleAt) text = band.mode === "ble" ? `Connected to ${band.deviceName}. Waiting for the first heartbeat...` : "Starting...";
  else if (band.noModel) { kind = "warn"; text = "Heart rate only: this server has no heart-band model yet, so there is no stress reading."; }
  else if (!a.ready) text = "Collecting your first 30 seconds. The first reading appears then.";
  else {
    kind = "ok";
    text = band.mode === "sim"
      ? "Simulated band: these heartbeats are made up, not yours. Each reading uses the last 60 seconds."
      : `Live from ${band.deviceName}. Each reading uses your last 60 seconds.`;
  }
  bandMsg(kind, text);

  if (a.ready && !band.noModel && !band.predicting && !stale && band.contact !== false
      && now - band.lastPredictAt >= PREDICT_EVERY_MS) {
    band.lastPredictAt = now;
    bandPredict(a);
  }
  bandRedraw();
}

async function bandPredict(a) {
  const seq = ++band.predSeq;
  band.predicting = true;
  const base = calmActive();   // the person's own calm, if there is one and it is switched on
  const f = base ? Hrv.adjust(a.features, base, calmRef()) : a.features;
  try {
    const r = await postJSON("/predict_heart", { features: { hr_mean: f.hr_mean, hr_std: f.hr_std, rmssd: f.rmssd, sdnn: f.sdnn } });
    if (seq !== band.predSeq || !band.mode) return;
    clearError("band");
    renderBand(smoothBand(r), a, base);
  } catch (e) {
    if (seq !== band.predSeq) return;
    if (/^(404|405|501)\b/.test(e.message)) band.noModel = true;   // an older server without the heart-band model
    else showError(e.message, "band");
  } finally {
    if (seq === band.predSeq) band.predicting = false;
  }
}

// Blend each answer with the one before, so one odd minute does not make the meter jump.
function smoothBand(r) {
  const names = meta.class_names, prev = band.smooth, probs = {};
  names.forEach((n) => { probs[n] = prev ? 0.5 * r.probabilities[n] + 0.5 * prev[n] : r.probabilities[n]; });
  band.smooth = probs;
  const best = names.reduce((b, n) => (probs[n] > probs[b] ? n : b), names[0]);
  return { predicted: best, confidence: probs[best], probabilities: probs, stress_probability: probs[meta.stress_class] };
}

// ---------------------------------------------------------------- the result card
function drawBandGauge(p) {
  bandGaugeP = p;
  $("bg-val").style.strokeDasharray = `${GAUGE_LEN * p} ${GAUGE_LEN}`;
  const th = Math.PI * (1 - p);
  $("bg-knob").setAttribute("cx", (100 + GAUGE_R * Math.cos(th)).toFixed(2));
  $("bg-knob").setAttribute("cy", (100 - GAUGE_R * Math.sin(th)).toFixed(2));
}
function tweenBandGauge(target) {
  cancelAnimationFrame(bandGaugeRaf);
  const from = bandGaugeP, t0 = performance.now(), dur = REDUCED ? 0 : 600;
  const frame = (now) => {
    const k = dur ? Math.min((now - t0) / dur, 1) : 1;
    drawBandGauge(from + (target - from) * (1 - Math.pow(1 - k, 3)));
    if (k < 1) bandGaugeRaf = requestAnimationFrame(frame);
  };
  bandGaugeRaf = requestAnimationFrame(frame);
}

function bandNeutral(word) {
  $("band-result").dataset.tone = "neutral";
  $("b-state").textContent = word;
  $("b-state").classList.add("is-idle");
  $("b-conf").textContent = "";
  $("b-gauge").removeAttribute("data-level");
  $("b-gauge").setAttribute("aria-label", "Stress meter from the band: no reading yet");
  $("b-basis").textContent = "Your reading appears after 30 seconds of heartbeats.";
  $("b-vs").hidden = true;
  $("b-advice").textContent = "Wear the band snugly and sit still for the first minute.";
  Object.values(bandProbRows).forEach((r) => { r.fill.style.width = "0%"; r.num.textContent = "-"; });
  cancelAnimationFrame(bandGaugeRaf);
  drawBandGauge(0);
  renderBandSpark();
}

function renderBand(r, a, base) {
  const tone = toneOf(r.predicted);
  $("band-result").dataset.tone = tone;
  $("b-state").textContent = r.predicted;
  $("b-state").classList.remove("is-idle");
  $("b-conf").textContent = `Model confidence ${pct(r.confidence)}`;
  const level = clamp(levelOf(r), 0, 1);
  $("b-gauge").dataset.level = level.toFixed(3);
  $("b-gauge").setAttribute("aria-label", `Stress meter from the band: ${r.predicted}. Confidence ${pct(r.confidence)}.`);
  tweenBandGauge(level);
  meta.class_names.forEach((n) => {
    const p = r.probabilities[n] || 0;
    bandProbRows[n].fill.style.width = (p < 0.005 ? 0 : p * 100) + "%";
    bandProbRows[n].num.textContent = pct(p);
  });
  $("b-basis").textContent = a.spanS < Hrv.WINDOW_S - 2
    ? `Early estimate: based on the first ${Math.round(a.spanS)} seconds.`
    : "Based on the last 60 seconds.";
  const vs = $("b-vs");
  vs.hidden = !base;
  if (base) {
    const c = Hrv.change(a.features, base);
    vs.textContent = `Compared with your own calm: heart rate ${signed(c.bpm)} bpm, RMSSD ${signed(c.rmssdPct)}%.`;
  }
  $("b-advice").textContent = r.predicted === meta.stress_class
    ? "Stress pattern in your last minute. Try two minutes of slow breathing (in for 4 s, hold 7 s, out for 8 s) and watch the meter and your HRV."
    : tone === "mid"
      ? "In between: no strong stress pattern, but not fully calm either."
      : "No stress pattern in your last minute.";
  if (r.predicted !== band.lastAnnounced) {
    band.lastAnnounced = r.predicted;
    $("sr-live").textContent = `Heart band reading: ${r.predicted}. Confidence ${pct(r.confidence)}.`;
  }
  band.levels.push({ t: Date.now(), level, tone });
  const cutoff = Date.now() - LEVEL_CHART_MS;
  while (band.levels.length && band.levels[0].t < cutoff) band.levels.shift();
  renderBandSpark();
}

// ---------------------------------------------------------------- charts
function renderBandSpark() {
  const svg = $("b-spark");
  svg.replaceChildren();
  const W = 240, top = 8, h = 32;
  svg.append(svgEl("line", { class: "sp-base", x1: 4, x2: W - 4, y1: top + h, y2: top + h }));
  if (band.levels.length < 2) {
    const t = svgEl("text", { x: W / 2, y: top + h / 2 + 4, "text-anchor": "middle" });
    t.textContent = "Readings will build up here";
    svg.append(t);
    return;
  }
  const now = Date.now();
  const span = clamp(now - band.levels[0].t, 60000, LEVEL_CHART_MS);
  const pts = band.levels.map((e) => [4 + (1 - (now - e.t) / span) * (W - 8), top + (1 - e.level) * h]);
  svg.append(svgEl("polyline", { class: "sp-line", points: pts.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ") }));
  const [x, y] = pts[pts.length - 1];
  const dot = svgEl("circle", { class: "sp-dot", cx: x.toFixed(1), cy: y.toFixed(1), r: 4 });
  dot.dataset.tone = band.levels[band.levels.length - 1].tone;
  svg.append(dot);
}

const bandChart = { ctx: null, w: 0, dpr: 0, h: 150 };
function drawBandHr() {
  const c = $("band-hr");
  if (!c.offsetParent) return;   // tab is hidden
  const w = c.clientWidth;
  if (!w) return;
  const dpr = window.devicePixelRatio || 1;
  if (bandChart.w !== w || bandChart.dpr !== dpr || !bandChart.ctx) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(bandChart.h * dpr);
    bandChart.ctx = c.getContext("2d");
    bandChart.w = w; bandChart.dpr = dpr;
  }
  const g = bandChart.ctx, H = bandChart.h;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, H);
  const muted = cssVar("--muted"), grid = cssVar("--grid"), line = cssVar("--accent");
  const now = Date.now(), t0 = now - HR_CHART_MS;
  const pts = band.hrPts.filter((p) => p.t >= t0);
  let lo = 50, hi = 110;
  if (pts.length) {
    const hrs = pts.map((p) => p.hr);
    lo = Math.min(lo, Math.floor((Math.min(...hrs) - 5) / 10) * 10);
    hi = Math.max(hi, Math.ceil((Math.max(...hrs) + 5) / 10) * 10);
  }
  const L = 34, R = 8, T = 8, B = 22;
  const X = (t) => L + ((t - t0) / HR_CHART_MS) * (w - L - R);
  const Y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  g.font = "11px system-ui, -apple-system, 'Segoe UI', sans-serif";
  g.textBaseline = "middle";
  g.lineWidth = 1;
  const step = hi - lo > 80 ? 20 : 10;
  for (let v = lo; v <= hi; v += step) {
    g.strokeStyle = grid;
    g.beginPath(); g.moveTo(L, Y(v) + 0.5); g.lineTo(w - R, Y(v) + 0.5); g.stroke();
    g.fillStyle = muted; g.textAlign = "right";
    g.fillText(String(v), L - 6, Y(v));
  }
  g.textBaseline = "alphabetic";
  g.fillStyle = muted;
  g.textAlign = "left"; g.fillText("3 min ago", L, H - 5);
  g.textAlign = "right"; g.fillText("now", w - R, H - 5);
  if (!pts.length) {
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(band.mode ? "Waiting for heartbeats..." : "Your heart rate will be drawn here", (L + w - R) / 2, (T + H - B) / 2);
    return;
  }
  g.strokeStyle = line; g.lineWidth = 2; g.lineJoin = "round"; g.lineCap = "round";
  g.beginPath();
  pts.forEach((p, i) => {
    const gap = i > 0 && p.t - pts[i - 1].t > 5000;   // a break in the data is a break in the line
    if (i === 0 || gap) g.moveTo(X(p.t), Y(p.hr)); else g.lineTo(X(p.t), Y(p.hr));
  });
  g.stroke();
}

function bandRedraw() {
  drawBandHr();
  if (band.mode) renderBandSpark();
}

// ---------------------------------------------------------------- my calm (a personal baseline)
// Two calm minutes are recorded once. Every later reading is moved so that this calm counts as the model's typical Low window
// (Hrv.adjust), and the page shows how far the reading is from it. The calm is kept only in this browser (localStorage) and never
// goes to the server, which still gets just the four (shifted) numbers per reading. A calm recorded with the simulated band lives
// in memory only and is used only by simulated runs, so a made-up calm can never end up steering a real band.
const calmRef = () => {
  const m = meta && meta.class_medians && meta.class_medians[meta.class_names[0]];   // the demo data's typical Low window
  return m && Hrv.FEATURES.every((k) => Number.isFinite(m[k])) ? m : null;
};
const calmSlot = () => (band.mode === "sim" ? calm.sim : calm.real);
const calmActive = () => { const s = calmSlot(); return s && calm.use && calmRef() ? s.features : null; };
const signed = (v) => { const n = Math.round(v); return n === 0 ? "0" : (n > 0 ? "+" : "\u2212") + Math.abs(n); };

function calmLoad() {
  try {
    const raw = localStorage.getItem(CALM_KEY);
    if (!raw) return;
    const o = JSON.parse(raw);
    if (o && o.v === 1 && Number.isFinite(o.at) && Hrv.baselineValid(o.features)) {
      calm.real = { features: Object.fromEntries(Hrv.FEATURES.map((k) => [k, o.features[k]])), at: o.at, windows: Number(o.windows) || 0, steady: o.steady !== false };
      calm.use = o.use !== false;
    } else localStorage.removeItem(CALM_KEY);
  } catch (_) {
    try { localStorage.removeItem(CALM_KEY); } catch (__) { /* storage is blocked: start without a calm */ }
  }
}

function calmSave() {
  try {
    if (calm.real) {
      localStorage.setItem(CALM_KEY, JSON.stringify({ v: 1, at: calm.real.at, features: calm.real.features, windows: calm.real.windows, steady: calm.real.steady, use: calm.use }));
    } else localStorage.removeItem(CALM_KEY);
    return true;
  } catch (_) { return false; }
}

// Something changed in which calm is used (or whether): start the meter's memory fresh, so readings from before do not mix in.
function calmChanged() {
  band.smooth = null; band.levels = []; band.lastPredictAt = 0; band.predicting = false;
  band.predSeq++;   // an answer on its way was worked out with the old setting
  if (!calmActive()) $("b-vs").hidden = true;
  renderBandSpark();
  calmUi();
}

function calmBlocker() {
  if (!band.mode) return "Connect your band (or the simulated one) first, then record.";
  if (!heartModelOk() || !calmRef()) return "This server has no heart-band model, so there is nothing to compare with.";
  if (!band.lastDataAt || Date.now() - band.lastDataAt > STALE_AFTER_MS || band.contact === false) {
    return "No clean heartbeats are coming in yet. Wait until your heart rate shows, then try again.";
  }
  if (band.mode === "ble" && !band.sawRR) return "This band sends no time between beats, so your calm cannot be measured.";
  return "";
}

function calmStart() {
  if (calm.rec) return;
  const why = calmBlocker();
  if (why) { calm.note = { kind: "warn", text: why }; calmUi(); return; }
  calm.rec = { t0: Date.now(), mode: band.mode, beats: [], bad: 0 };
  calm.note = null;
  calmUi();
}

function calmCancel(text, kind = "warn") {
  calm.rec = null;
  calm.note = text ? { kind, text } : null;
  calmUi();
}

// Once a second while recording (from bandTick).
function calmTick(now, stale) {
  const rec = calm.rec;
  if (band.contact === false) rec.bad = rec.bad || now; else rec.bad = 0;
  if (stale || (rec.bad && now - rec.bad > CALM_BAD_CONTACT_MS)) {
    calmCancel("Recording stopped: the band stopped sending clean heartbeats. Check that it touches your skin, then try again.");
    return;
  }
  const left = CALM_S - (now - rec.t0) / 1000;
  if (left <= 0) calmFinish(); else calmProgress(left);
}

function calmFinish() {
  const rec = calm.rec;
  calm.rec = null;
  const r = Hrv.baselineFrom(rec.beats);
  if (!r.ok || !Hrv.baselineValid(r.features)) {
    calm.note = { kind: "warn", text: r.reason === "gaps"
      ? "There were too many gaps in the heartbeats (the band lost contact or signal). Nothing was saved. Please try again."
      : "Not enough clean heartbeats were collected. Nothing was saved. Check the band and try again." };
    calmUi();
    return;
  }
  const f = {};
  Hrv.FEATURES.forEach((k) => { f[k] = Number(r.features[k].toFixed(3)); });
  const item = { features: f, at: Date.now(), windows: r.windows, steady: r.steady };
  calm.use = true;
  let kept;
  if (rec.mode === "sim") { calm.sim = item; kept = "Simulated: used only for the simulated band, and forgotten when you close this page."; }
  else { calm.real = item; kept = calmSave() ? "Saved on this device only." : "This browser would not save it, so it is kept only until you close this page."; }
  let text = kept;   // the numbers are already shown above the note
  let kind = "ok";
  if (!r.steady) { kind = "warn"; text += " Your heart rate moved a lot while recording, so this may not be your true calm. You can record again."; }
  else if (f.hr_mean > 100) { kind = "warn"; text += " That is a fast heart rate for resting, so you may want to record again when fully at rest."; }
  calm.note = { kind, text };
  calmChanged();
}

function calmProgress(left) {
  const s = Math.max(0, Math.ceil(left));
  $("calm-left").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")} left`;
  const p = clamp(100 * (1 - left / CALM_S), 0, 100);
  $("calm-fill").style.width = p.toFixed(1) + "%";
  $("calm-fill").parentElement.setAttribute("aria-valuenow", String(Math.round(p)));
}

function calmUi() {
  const rec = calm.rec, slot = calmSlot();
  const ready = heartModelOk() && !!calmRef();
  $("calm-prog").hidden = !rec;
  $("calm-record").hidden = !!rec;
  $("calm-cancel").hidden = !rec;
  $("calm-use-label").hidden = !!rec || !slot;
  $("calm-delete").hidden = !!rec || !slot;
  $("calm-record").textContent = slot ? "Record again (2 min)" : "Record my calm (2 min)";
  $("calm-record").disabled = !band.mode || !ready;
  $("calm-use").checked = calm.use;

  const text = $("calm-text");
  text.replaceChildren();
  const fine = (t) => text.append(el("span", "fine", t));
  if (rec) {
    text.append("Recording your calm. Sit still, breathe normally, and do not talk or move your arm.");
    calmProgress(CALM_S - (Date.now() - rec.t0) / 1000);
  } else if (!ready) {
    text.append("Needs the heart-band model on the server.");
  } else if (slot) {
    const f = slot.features;
    text.append(`Your calm: ${Math.round(f.hr_mean)} bpm heart rate, RMSSD ${Math.round(f.rmssd)} ms.`);
    const when = new Date(slot.at).toLocaleString(undefined, { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
    fine(band.mode === "sim" ? `Recorded ${when} with the simulated band. Forgotten when you close this page.` : `Recorded ${when}. Kept only on this device, never sent to the server.`);
  } else if (band.mode === "sim" && calm.real) {
    text.append("No calm recorded for the simulated band yet.");
    fine("Your saved calm is for your real band, so it is not used here.");
  } else {
    text.append("Not recorded yet. Sit still for 2 minutes once, and the meter will compare you with your own calm instead of with the made-up demo data.");
    fine(`${band.mode ? "" : "Connect a band first. "}Kept only on this device, never sent to the server.`);
  }

  const note = $("calm-note");
  note.hidden = !calm.note;
  if (calm.note) { note.dataset.kind = calm.note.kind; if (note.textContent !== calm.note.text) note.textContent = calm.note.text; }
}

// ---------------------------------------------------------------- tab setup (first time it is opened)
function buildBandSim() {
  const tones = { "Calm": "calm", "In between": "mid", "Stressed": "high" };
  Object.keys(Hrv.SIM_STATES).forEach((name) => {
    const b = el("button");
    b.type = "button";
    b.dataset.name = name;
    b.dataset.tone = tones[name];
    b.setAttribute("aria-pressed", String(name === band.simState));
    b.append(el("i"), document.createTextNode(name));
    b.addEventListener("click", () => {
      band.simState = name;
      if (band.sim) band.sim.setState(name);
      [...$("band-sim-states").children].forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    });
    $("band-sim-states").append(b);
  });
}

function initBand() {
  if (band.built) { bandRedraw(); return; }
  band.built = true;
  calmLoad();
  buildBandSim();
  meta.class_names.forEach((n) => {
    const row = el("div", "prob-row");
    row.dataset.tone = toneOf(n);
    const bar = el("div", "bar");
    const fill = el("div", "fill");
    bar.append(fill);
    const num = el("span", "", "-");
    row.append(el("span", "", n), bar, num);
    $("b-probs").append(row);
    bandProbRows[n] = { fill, num };
  });
  [meta.class_names[0], meta.class_names[meta.class_names.length - 1]].forEach((n) => $("b-zones").append(el("span", "", n)));

  const why = bleSupportText();
  band.bleOk = !why;
  $("band-support").hidden = !why;
  $("band-support").textContent = why;

  const note = $("band-model-note");
  if (heartModelOk()) {
    const h = meta.heart;
    note.textContent = `Model: ${h.model}. It reads only heart rate and HRV, and scored ${(h.cv_accuracy * 100).toFixed(0)}% on people it had not seen ` +
      `(the full 11-signal model: ${(meta.cv_accuracy * 100).toFixed(0)}%).` +
      (meta.dataset === "synthetic" ? " Both learned from made-up demo data." : "");
  } else {
    note.textContent = "This server has no heart-band model yet, so this tab can show your heart rate but not a stress reading.";
  }
  bandNeutral("No reading");
  bandUi();
  bandRedraw();
}

$("band-connect").addEventListener("click", () => bleConnect(false));
$("band-all").addEventListener("click", () => bleConnect(true));
$("band-sim").addEventListener("click", simStart);
$("calm-record").addEventListener("click", calmStart);
$("calm-cancel").addEventListener("click", () => calmCancel("Recording cancelled. Nothing was saved.", "info"));
$("calm-use").addEventListener("change", (e) => {
  calm.use = e.target.checked;
  if (calm.real) calmSave();
  calm.note = null;
  calmChanged();
});
$("calm-delete").addEventListener("click", () => {
  if (band.mode === "sim") calm.sim = null; else { calm.real = null; calmSave(); }
  calm.note = { kind: "info", text: "Your calm was deleted." };
  calmChanged();
});
$("band-stop").addEventListener("click", () => bandStop(band.mode === "sim" ? "Simulation stopped." : "Disconnected."));
$("theme").addEventListener("click", bandRedraw);   // runs after app.js has switched the theme
if ("ResizeObserver" in window) new ResizeObserver(() => { bandChart.w = 0; drawBandHr(); }).observe($("band-hr"));
