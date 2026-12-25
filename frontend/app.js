"use strict";
// Frontend for the stress level detector. It only talks to the backend API (see config.js).
// Plain JavaScript, no build step. Everything that comes from the server is put on the page with textContent.

const API = (window.API_URL || "http://localhost:8000").replace(/\/$/, "");
const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const cssVar = (name, node = document.documentElement) => getComputedStyle(node).getPropertyValue(name).trim();

// How the 11 sliders are grouped, and what each one means in plain words.
const GROUPS = [
  { title: "Heart and HRV", icon: "M12 20s-7-4.4-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.6-7 10-7 10z",
    names: ["hr_mean", "hr_std", "rmssd", "sdnn"] },
  { title: "Skin conductance (sweat)", icon: "M12 3s6 6.4 6 11a6 6 0 0 1-12 0c0-4.6 6-11 6-11z",
    names: ["eda_mean", "eda_std", "eda_peaks", "eda_slope"] },
  { title: "Temperature and movement", icon: "M3 9c3-3 6 3 9 0s6 3 9 0M3 16c3-3 6 3 9 0s6 3 9 0",
    names: ["temp_mean", "temp_slope", "movement"] },
];
const HINTS = {
  hr_mean: "Average heartbeats per minute in the 60-second window. It rises with stress, but also with exercise and caffeine.",
  hr_std: "How much the heart rate moves around inside the window.",
  rmssd: "Heart rate variability (HRV): beat-to-beat changes. Lower HRV usually goes with stress.",
  sdnn: "Overall HRV across the window. Lower usually means more stress.",
  eda_mean: "Average skin conductance, a measure of sweat. Higher usually means more arousal.",
  eda_std: "How much skin conductance varies in the window.",
  eda_peaks: "Number of small sweat responses (skin conductance peaks) in the window.",
  eda_slope: "Whether skin conductance is trending up or down.",
  temp_mean: "Average skin temperature. It often drops a little under stress.",
  temp_slope: "Whether skin temperature is rising or falling.",
  movement: "Wrist movement. Strong movement can make a heart rate look higher than it is.",
};

let meta = null;      // from GET /meta
let replay = null;    // from GET /replay/{subject}
let step = 1;         // how many replay windows are shown
let playTimer = null;
let speed = 1;
let hoverIdx = null;
let activeScenario = null;  // name of the typical window the sliders match, or null for custom values
let lastAnnounced = null;
const values = {};    // current slider values, sent to /predict and /explain
const recent = [];   // recent predictions, for the small chart
const probRows = {};
const dotsOf = {};   // feature name -> its typical-value dots, used for the "closest" ring

// ---------------------------------------------------------------- helpers
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function svgEl(tag, attrs = {}) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}
const debounce = (fn, ms) => { let h; return (...a) => { clearTimeout(h); h = setTimeout(() => fn(...a), ms); }; };
const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
const pct = (p) => Math.round(p * 100) + "%";

// Calm / in-between / stress colour of a class. The stress class is always the warm one.
function toneOf(name) {
  if (name === meta.stress_class) return "high";
  return meta.class_names.indexOf(name) === 0 ? "calm" : "mid";
}

function setStatus(state) {
  const s = $("status");
  if (s.dataset.state === state) return;
  s.dataset.state = state;
  $("status-text").textContent =
    { connecting: "Connecting", waking: "Waking up", online: "Backend online", offline: "Backend offline", nonet: "No internet" }[state];
}

// One error per source (predict, the SHAP image, replay...), so a call that works cannot hide another one's failure.
const errors = {};
function renderError() {
  const msg = Object.values(errors)[0];
  $("error").textContent = msg || "";
  $("error").hidden = !msg;
}
const showError = (msg, key = "general") => { errors[key] = msg; renderError(); };
const clearError = (key = "general") => { delete errors[key]; renderError(); };

async function api(path, options = {}, timeoutMs = 30000) {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  let res;
  try {
    res = await fetch(API + path, { ...options, signal: ctl.signal });
  } catch (e) {
    setStatus("offline");
    throw new Error(e.name === "AbortError"
      ? "The server took too long to answer."
      : `Cannot reach the API at ${API}. Is the backend running?`);
  } finally {
    clearTimeout(timer);
  }
  setStatus("online");
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) { /* not JSON */ }
    throw new Error(`${res.status} ${detail}`);
  }
  return res;
}
const getJSON = async (path, timeoutMs) => (await api(path, {}, timeoutMs)).json();
const postJSON = async (path, body) =>
  (await api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();
const getImage = async (path) => URL.createObjectURL(await (await api(path)).blob());
const postImage = async (path, body) =>
  URL.createObjectURL(await (await api(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).blob());

// Load an image from the API into <img>, ignoring answers that arrive out of order.
async function showImage(img, fetcher) {
  const mine = (img._seq = (img._seq || 0) + 1);
  img.classList.add("loading");
  img.parentElement.classList.add("is-loading");
  try {
    const url = await fetcher();
    if (mine !== img._seq) { URL.revokeObjectURL(url); return; }
    if (img.dataset.url) URL.revokeObjectURL(img.dataset.url);
    img.dataset.url = url;
    img.src = url;
    clearError(img.id);
  } catch (e) {
    if (mine === img._seq) showError(e.message, img.id);
  }
  if (mine === img._seq) { img.classList.remove("loading"); img.parentElement.classList.remove("is-loading"); }
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (_) {  // clipboard API blocked (for example on plain http): fall back to a hidden textarea
    const t = document.createElement("textarea");
    t.value = text; t.setAttribute("readonly", ""); t.className = "sr-only";
    document.body.append(t); t.select();
    try { document.execCommand("copy"); } finally { t.remove(); }
  }
}
let toastTimer;
function toast(msg) {
  $("toast").textContent = msg;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("toast").textContent = ""; }, 2600);
}

// ---------------------------------------------------------------- theme
function syncThemeButton() {
  const dark = document.documentElement.dataset.theme === "dark";
  $("theme").setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
}
$("theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch (_) { /* storage blocked */ }
  syncThemeButton();
  drawChart();
  ecgColor();
  ecgDraw();
  renderSpark();
});
syncThemeButton();

// ---------------------------------------------------------------- tabs
const tabButtons = [...document.querySelectorAll(".tab")];
function selectTab(name, focus) {
  tabButtons.forEach((b) => {
    const on = b.dataset.tab === name;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", String(on));
    b.tabIndex = on ? 0 : -1;
    if (on && focus) b.focus();
  });
  document.querySelectorAll(".panel").forEach((p) => {
    const on = p.id === "tab-" + name;
    p.classList.toggle("active", on);
    p.hidden = !on;
  });
  if (!meta) return;
  if (name === "live") { ecgDraw(); }
  if (name === "band") initBand();
  if (name === "replay") initReplay();
  if (name === "model") initModel();
}
tabButtons.forEach((btn, i) => {
  btn.addEventListener("click", () => selectTab(btn.dataset.tab));
  btn.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    const j = e.key === "Home" ? 0 : e.key === "End" ? tabButtons.length - 1
      : (i + (e.key === "ArrowRight" ? 1 : -1) + tabButtons.length) % tabButtons.length;
    selectTab(tabButtons[j].dataset.tab, true);
  });
});

// ---------------------------------------------------------------- picture viewer
const lightbox = $("lightbox");
document.addEventListener("click", (e) => {
  const btn = e.target.closest(".zoomable");
  if (!btn) return;
  const img = btn.querySelector("img");
  if (!img || !img.src) return;
  $("lb-img").src = img.src;
  $("lb-img").alt = img.alt;
  $("lb-cap").textContent = img.alt;
  lightbox.showModal();
});
$("lb-close").addEventListener("click", () => lightbox.close());
lightbox.addEventListener("click", (e) => { if (e.target === lightbox) lightbox.close(); });

// ---------------------------------------------------------------- live check: sliders
function setValue(f, v) {
  v = Number(v);
  values[f.name] = v;
  const num = $("num-" + f.name);
  if (document.activeElement !== num) num.value = fmt(v);  // do not rewrite what the person is typing
  const input = $("in-" + f.name);
  input.style.setProperty("--fill", ((v - f.min) / (f.max - f.min)) * 100 + "%");
  input.setAttribute("aria-valuetext", fmt(v));
  markNearest(f);
  updateCue();
}

// Which typical window (Low, Medium or High) is this value closest to? A plain description of the sliders, not the model's answer.
function nearestClass(f, v) {
  let best = null, bd = Infinity;
  for (const d of dotsOf[f.name] || []) {
    const dist = Math.abs(v - d.m);
    if (dist < bd) { bd = dist; best = d.name; }
  }
  return best;
}
function markNearest(f) {
  const near = nearestClass(f, values[f.name]);
  (dotsOf[f.name] || []).forEach((d) => d.el.classList.toggle("near", d.name === near));
}
function updateCue() {
  if (!meta) return;
  const counts = {};
  let total = 0;
  meta.features.forEach((f) => {
    if (!Number.isFinite(values[f.name])) return;
    const n = nearestClass(f, values[f.name]);
    if (n) { counts[n] = (counts[n] || 0) + 1; total++; }
  });
  const box = $("cue-text");
  box.replaceChildren();
  if (!total) return;
  const top = Object.entries(counts).sort((x, y) => y[1] - x[1]);
  if (top.length > 1 && top[0][1] === top[1][1]) {
    box.textContent = `Your signals are split between typical ${top[0][0]} and ${top[1][0]} windows.`;
    return;
  }
  const b = el("b", "", top[0][0]);
  b.dataset.tone = toneOf(top[0][0]);
  box.append(`${top[0][1]} of ${total} signals are closest to a typical `, b, " window.");
}
function buildKey() {
  meta.class_names.forEach((n) => {
    const s = el("span");
    s.dataset.tone = toneOf(n);
    s.append(el("i"), document.createTextNode(n));
    $("key").append(s);
  });
}

function groupIcon(path) {
  const svg = svgEl("svg", { viewBox: "0 0 24 24", "aria-hidden": "true", focusable: "false" });
  svg.append(svgEl("path", { d: path }));
  return svg;
}

function buildSlider(f) {
  const wrap = el("div", "slider");
  const top = el("div", "s-top");
  const left = el("div", "s-left");
  const right = el("div", "s-right");   // the info button and the typed value stay together, so a long label can wrap on its own
  const label = el("label", "", f.label);
  label.htmlFor = "in-" + f.name;
  left.append(label);
  // the number can be typed as well as dragged: sliders are hard to set to an exact value, especially on a phone
  const num = document.createElement("input");
  num.type = "number";
  num.id = "num-" + f.name;
  num.className = "num-in";
  num.min = f.min; num.max = f.max; num.step = f.step;
  num.inputMode = "decimal";
  num.setAttribute("aria-label", `${f.label}, exact value`);
  num.addEventListener("change", () => {
    const typed = parseFloat(num.value);
    if (!Number.isFinite(typed)) { num.value = fmt(values[f.name]); return; }
    const range = $("in-" + f.name);
    range.value = clamp(typed, f.min, f.max);  // the slider keeps it inside its range and on its step
    setScenario(null);
    setValue(f, range.value);
    num.value = fmt(values[f.name]);           // show what was really used (Enter keeps the box focused)
    refreshLive();
  });
  const hintText = HINTS[f.name];
  if (hintText) {
    const info = el("button", "info", "i");
    info.type = "button";
    info.setAttribute("aria-label", `What is "${f.label}"?`);
    info.setAttribute("aria-expanded", "false");
    info.setAttribute("aria-controls", "hint-" + f.name);
    info.addEventListener("click", () => {
      const hint = $("hint-" + f.name);
      hint.hidden = !hint.hidden;
      info.setAttribute("aria-expanded", String(!hint.hidden));
    });
    right.append(info);
  }
  right.append(num);
  top.append(left, right);

  const track = el("div", "track");
  const input = document.createElement("input");
  input.type = "range";
  input.id = "in-" + f.name;
  input.min = f.min; input.max = f.max; input.step = f.step; input.value = f.median;
  input.addEventListener("input", () => {
    setScenario(null);
    setValue(f, input.value);
    refreshLive();
  });
  const dots = el("div", "dots");
  dots.setAttribute("aria-hidden", "true");
  dotsOf[f.name] = [];
  meta.class_names.forEach((n) => {
    const m = meta.class_medians[n] && meta.class_medians[n][f.name];
    if (!Number.isFinite(m)) return;
    const d = el("i");
    d.dataset.tone = toneOf(n);
    d.title = `Typical ${n}: ${fmt(m)}`;
    d.style.setProperty("--p", clamp((m - f.min) / (f.max - f.min), 0, 1));
    dots.append(d);
    d.dataset.cls = n;
    dotsOf[f.name].push({ el: d, name: n, m });
  });
  track.append(input, dots);
  wrap.append(top);
  if (hintText) {
    const hint = el("p", "s-hint", hintText);
    hint.id = "hint-" + f.name;
    hint.hidden = true;
    wrap.append(hint);
  }
  wrap.append(track);
  return wrap;
}

function buildSliders() {
  const byName = Object.fromEntries(meta.features.map((f) => [f.name, f]));
  const used = new Set();
  const groups = GROUPS.map((g) => ({ ...g, feats: g.names.map((n) => byName[n]).filter(Boolean) }));
  groups.forEach((g) => g.feats.forEach((f) => used.add(f.name)));
  const rest = meta.features.filter((f) => !used.has(f.name));
  if (rest.length) groups.push({ title: "Other signals", icon: GROUPS[0].icon, feats: rest });

  groups.filter((g) => g.feats.length).forEach((g) => {
    const section = el("section", "group");
    const h = el("h3");
    h.append(groupIcon(g.icon), document.createTextNode(g.title));
    const grid = el("div", "group-grid");
    g.feats.forEach((f) => grid.append(buildSlider(f)));
    section.append(h, grid);
    $("sliders").append(section);
  });
  meta.features.forEach((f) => setValue(f, $("in-" + f.name).value));
}

function applyValues(obj) {
  meta.features.forEach((f) => {
    const v = obj[f.name];
    if (!Number.isFinite(v)) return;
    const input = $("in-" + f.name);
    input.value = clamp(v, f.min, f.max);
    setValue(f, input.value);  // read back the value the slider actually snapped to
  });
  refreshLive();
}

function setScenario(name) {
  activeScenario = name;
  [...$("scenarios").children].forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.name === name)));
  $("scenario-note").textContent = name ? `Showing a typical ${name} window.` : "Custom values.";
}

function buildScenarios() {
  meta.class_names.forEach((n) => {
    const b = el("button");
    b.type = "button";
    b.dataset.name = n;
    b.dataset.tone = toneOf(n);
    b.setAttribute("aria-pressed", "false");
    b.append(el("i"), document.createTextNode(n));
    b.addEventListener("click", () => {
      const typical = meta.class_medians[n];
      if (!typical) return;
      applyValues(typical);
      setScenario(n);
    });
    $("scenarios").append(b);
  });
}

function randomWindow() {
  // Pick a class, then wander around its typical window, so the answer is varied but realistic.
  const name = meta.class_names[Math.floor(Math.random() * meta.class_names.length)];
  const base = meta.class_medians[name];
  const out = {};
  meta.features.forEach((f) => {
    const wander = (Math.random() + Math.random() + Math.random() - 1.5) / 1.5;  // roughly -1..1, centred
    out[f.name] = clamp(base[f.name] + wander * 0.18 * (f.max - f.min), f.min, f.max);
  });
  applyValues(out);
  setScenario(null);
}
function resetWindow() {
  const out = {};
  meta.features.forEach((f) => { out[f.name] = f.median; });
  applyValues(out);
  setScenario(null);
}
$("mini").addEventListener("click", () => $("result").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" }));
$("randomize").addEventListener("click", () => meta && randomWindow());
$("reset").addEventListener("click", () => meta && resetWindow());

// A link that reopens the page with exactly these slider values.
function windowLink() {
  const w = meta.features.map((f) => Number(Number(values[f.name]).toFixed(4))).join(",");
  return `${location.origin}${location.pathname}#w=${w}`;
}
function readHash() {
  const m = /^#w=([-0-9.,eE]+)$/.exec(location.hash);
  if (!m) return null;
  const parts = m[1].split(",").map(Number);
  if (parts.length !== meta.features.length || parts.some((v) => !Number.isFinite(v))) return null;
  const out = {};
  meta.features.forEach((f, i) => { out[f.name] = parts[i]; });
  return out;
}
$("copy-link").addEventListener("click", async () => {
  if (!meta) return;
  await copyText(windowLink());
  toast("Link copied. It reopens this exact window.");
});
$("copy-result").addEventListener("click", async () => {
  if (!meta || !lastResult) return;
  const r = lastResult;
  const probs = meta.class_names.map((n) => `${n} ${pct(r.probabilities[n] || 0)}`).join(", ");
  const lines = meta.features.map((f) => `${f.label}: ${fmt(values[f.name])}`);
  await copyText(`Stress Level Detector (demo data)\nPredicted state: ${r.predicted} (confidence ${pct(r.confidence)})\n` +
    `${probs}\n\n${lines.join("\n")}`);
  toast("Result copied.");
});

// ---------------------------------------------------------------- live check: result
let lastResult = null;

function buildResult() {
  const box = $("proba-bars");
  meta.class_names.forEach((n) => {
    const row = el("div", "prob-row");
    row.dataset.tone = toneOf(n);
    const bar = el("div", "bar");
    const fill = el("div", "fill");
    bar.append(fill);
    const num = el("span", "", "0%");
    row.append(el("span", "", n), bar, num);
    box.append(row);
    probRows[n] = { fill, num };
  });
  // only the two ends: the middle label would sit right under the confidence text
  [meta.class_names[0], meta.class_names[meta.class_names.length - 1]].forEach((n) => $("zones").append(el("span", "", n)));
}

// Where on the meter: the three class probabilities blended into one position (first class = left end, last class = right end).
function levelOf(r) {
  const k = meta.class_names.length - 1;
  return k > 0 ? meta.class_names.reduce((sum, n, i) => sum + (r.probabilities[n] || 0) * (i / k), 0) : 0;
}

// Meter: a half circle whose arc grows from the Low end to the High end.
const GAUGE_R = 86;
const GAUGE_LEN = Math.PI * GAUGE_R;  // length of the half-circle arc
let gaugeP = 0, gaugeRaf = 0;
function drawGauge(p) {
  gaugeP = p;
  const len = GAUGE_LEN;
  $("g-val").style.strokeDasharray = `${len * p} ${len}`;
  const th = Math.PI * (1 - p);
  $("g-knob").setAttribute("cx", (100 + GAUGE_R * Math.cos(th)).toFixed(2));
  $("g-knob").setAttribute("cy", (100 - GAUGE_R * Math.sin(th)).toFixed(2));
}
function tweenGauge(target) {
  cancelAnimationFrame(gaugeRaf);
  const from = gaugeP, t0 = performance.now(), dur = REDUCED ? 0 : 450;
  const frame = (now) => {
    const k = dur ? Math.min((now - t0) / dur, 1) : 1;
    drawGauge(from + (target - from) * (1 - Math.pow(1 - k, 3)));
    if (k < 1) gaugeRaf = requestAnimationFrame(frame);
  };
  gaugeRaf = requestAnimationFrame(frame);
}

function renderPrediction(r) {
  lastResult = r;
  const tone = toneOf(r.predicted);
  $("result").dataset.tone = tone;
  $("pred-name").textContent = r.predicted;
  $("pred-conf").textContent = `Model confidence ${pct(r.confidence)}`;
  $("mini").dataset.tone = tone;
  $("mini-state").textContent = r.predicted;
  $("mini-pct").textContent = `Confidence ${pct(r.confidence)}`;
  const level = clamp(levelOf(r), 0, 1);
  $("gauge").dataset.level = level.toFixed(3);
  $("gauge").setAttribute("aria-label", `Stress meter: ${r.predicted}. Confidence ${pct(r.confidence)}.`);
  tweenGauge(level);
  meta.class_names.forEach((n) => {
    const p = r.probabilities[n] || 0;
    probRows[n].fill.style.width = (p < 0.005 ? 0 : p * 100) + "%";  // no hairline sliver for a 0% bar
    probRows[n].num.textContent = pct(p);
  });
  const advice = $("advice");
  if (r.predicted === meta.stress_class) {
    advice.textContent = "Stress pattern detected. Try 2 minutes of slow breathing (inhale 4 s, hold 7 s, exhale 8 s), a short walk, or a glass of water.";
  } else if (tone === "mid") {
    advice.textContent = "In between: no strong stress pattern, but not fully calm either.";
  } else {
    advice.textContent = "No stress pattern detected in this window.";
  }
  $("why-title").textContent = `Why '${r.predicted}'?`;
  if (r.predicted !== lastAnnounced) {
    lastAnnounced = r.predicted;
    $("sr-live").textContent = `Predicted state: ${r.predicted}. Confidence ${pct(r.confidence)}.`;
  }
  ecgSet(values.hr_mean, values.rmssd);
  ecgColor();
  pushHistory(r);
}

let predictSeq = 0;
const refreshPrediction = debounce(async () => {
  const seq = ++predictSeq;
  const slow = setTimeout(() => $("result").classList.add("busy"), 250);  // only if the answer is slow
  try {
    const r = await postJSON("/predict", { features: values });
    if (seq === predictSeq) { renderPrediction(r); clearError("predict"); }
  } catch (e) { if (seq === predictSeq) showError(e.message, "predict"); }
  finally {
    clearTimeout(slow);
    if (seq === predictSeq) $("result").classList.remove("busy");
  }
}, 150);
const refreshExplanation = debounce(
  () => showImage($("shap-img"), () => postImage("/explain", { features: values })), 500);
const refreshLive = () => { refreshPrediction(); refreshExplanation(); };

// ---------------------------------------------------------------- live check: recent checks chart
function pushHistory(r) {
  const last = recent[recent.length - 1];
  if (!last || last.predicted !== r.predicted || Math.abs(last.p - r.stress_probability) > 0.01) {
    recent.push({ p: r.stress_probability, predicted: r.predicted });
    if (recent.length > 24) recent.shift();
  }
  renderSpark();
}
function renderSpark() {
  const svg = $("spark");
  svg.replaceChildren();
  const W = 240, top = 8, h = 32;
  svg.append(svgEl("line", { class: "sp-base", x1: 4, x2: W - 4, y1: top + h, y2: top + h }));
  if (recent.length < 2) {
    const t = svgEl("text", { x: W / 2, y: top + h / 2 + 4, "text-anchor": "middle" });
    t.textContent = "Move a slider to build a history";
    svg.append(t);
    return;
  }
  const pts = recent.map((e, i) => [4 + (i / (recent.length - 1)) * (W - 8), top + (1 - e.p) * h]);
  svg.append(svgEl("polyline", { class: "sp-line", points: pts.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ") }));
  const [x, y] = pts[pts.length - 1];
  const dot = svgEl("circle", { class: "sp-dot", cx: x.toFixed(1), cy: y.toFixed(1), r: 4 });
  dot.dataset.tone = toneOf(recent[recent.length - 1].predicted);
  svg.append(dot);
}
$("clear-hist").addEventListener("click", () => { recent.length = 0; renderSpark(); });

// ---------------------------------------------------------------- live check: heart trace (an illustration)
// Beats come at the heart rate from the slider, and their spacing wobbles by about the HRV (RMSSD) slider.
const ecg = { c: $("ecg"), ctx: null, w: 0, h: 52, bpm: 76, rmssd: 40, beats: [], t0: performance.now(), seed: 7, color: "#0b5f66" };
const ECG_PPS = 90;  // pixels per second
function ecgRand() { ecg.seed = (ecg.seed * 16807) % 2147483647; return ecg.seed / 2147483647; }
const ecgNow = () => (REDUCED ? 6 : (performance.now() - ecg.t0) / 1000);
function ecgSet(bpm, rmssd) {
  if (!Number.isFinite(bpm) || !Number.isFinite(rmssd)) return;
  ecg.bpm = clamp(bpm, 35, 200);
  ecg.rmssd = clamp(rmssd, 0, 150);
  const now = ecgNow();
  ecg.beats = ecg.beats.filter((b) => b < now + 0.05);  // new settings apply to beats that have not happened yet
  if (REDUCED) { ecg.beats = []; ecg.seed = 7; }
  ecgDraw();
}
function ecgColor() { ecg.color = cssVar("--tone-fill", $("result")) || ecg.color; }
function ecgBeats(now) {
  const b = ecg.beats;
  if (!b.length) b.push(now - ecg.w / ECG_PPS - 0.5);
  while (b[b.length - 1] < now + 0.6) {
    const gap = 60 / ecg.bpm + (ecgRand() * 2 - 1) * (ecg.rmssd / 1000);
    b.push(b[b.length - 1] + Math.max(0.28, gap));
  }
  while (b.length > 2 && b[1] < now - ecg.w / ECG_PPS - 1) b.shift();
}
const gauss = (x, a, s) => a * Math.exp(-(x * x) / (2 * s * s));
function ecgValue(t) {
  let v = 0.02 * Math.sin(t * 2.1);
  for (const b of ecg.beats) {
    const dt = t - b;
    if (dt < -0.35 || dt > 0.6) continue;
    v += gauss(dt + 0.18, 0.13, 0.035)    // P wave
       + gauss(dt + 0.035, -0.12, 0.010)  // Q
       + gauss(dt, 1, 0.011)              // R peak
       + gauss(dt - 0.032, -0.25, 0.012)  // S
       + gauss(dt - 0.27, 0.28, 0.055);   // T wave
  }
  return v;
}
function ecgResize() {
  const w = ecg.c.clientWidth;
  if (!w) return;
  const dpr = window.devicePixelRatio || 1;
  ecg.w = w;
  ecg.c.width = Math.round(w * dpr);
  ecg.c.height = Math.round(ecg.h * dpr);
  ecg.ctx = ecg.c.getContext("2d");
  ecg.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
function ecgDraw() {
  if (!ecg.c.offsetParent) return;  // live tab is hidden
  if (!ecg.w || ecg.w !== ecg.c.clientWidth) ecgResize();
  if (!ecg.ctx) return;
  const now = ecgNow();
  ecgBeats(now);
  const g = ecg.ctx;
  g.clearRect(0, 0, ecg.w, ecg.h);
  g.strokeStyle = ecg.color;
  g.lineWidth = 2;
  g.lineJoin = "round";
  g.beginPath();
  for (let x = 0; x <= ecg.w; x += 1) {
    const y = ecg.h * 0.74 - ecgValue(now - (ecg.w - x) / ECG_PPS) * ecg.h * 0.6;
    if (x === 0) g.moveTo(x, y); else g.lineTo(x, y);
  }
  g.stroke();
}
function ecgLoop() {
  if (!document.hidden) ecgDraw();
  requestAnimationFrame(ecgLoop);
}
if ("ResizeObserver" in window) new ResizeObserver(() => { ecg.w = 0; ecgDraw(); }).observe(ecg.c);
if (!REDUCED) requestAnimationFrame(ecgLoop);

// ---------------------------------------------------------------- session replay
let replayReady = false;
const SPEEDS = [0.5, 1, 2, 4];

async function initReplay() {
  if (replayReady) { drawChart(); return; }  // coming back to the tab: the window may have been resized meanwhile
  replayReady = true;
  try {
    const sel = $("subject");
    (await getJSON("/subjects")).forEach((s) => sel.add(new Option(s, s)));
    sel.addEventListener("change", () => loadSubject().catch((e) => showError(e.message, "replay")));
    $("step").addEventListener("input", () => { stopPlay(); setStep(Number($("step").value)); });
    $("play").addEventListener("click", () => (playTimer ? stopPlay() : startPlay()));
    $("restart").addEventListener("click", () => { if (!replay) return; stopPlay(); $("step").value = 1; setStep(1); startPlay(); });
    SPEEDS.forEach((s) => {
      const b = el("button", "", s + "x");
      b.type = "button";
      b.setAttribute("aria-pressed", String(s === speed));
      b.addEventListener("click", () => {
        speed = s;
        [...$("speeds").children].forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        if (playTimer) { stopPlay(); startPlay(); }
      });
      $("speeds").append(b);
    });
    $("cam-class").add(new Option("Model's prediction", ""));
    meta.class_names.forEach((n) => $("cam-class").add(new Option(n, n)));
    $("cam-class").addEventListener("change", refreshCam);
    $("gradcam-box").hidden = !meta.deep.available;

    const c = $("chart");
    c.addEventListener("pointermove", (e) => { hoverIdx = indexAt(e); scheduleChart(); });
    c.addEventListener("pointerleave", () => { hoverIdx = null; scheduleChart(); });
    c.addEventListener("click", (e) => {
      const i = indexAt(e);
      if (i === null) return;
      stopPlay();
      $("step").value = i + 1;
      setStep(i + 1);
    });
    window.addEventListener("resize", drawChart);
    await loadSubject();
  } catch (e) {
    replayReady = false;
    showError(e.message, "replay");
  }
}

async function loadSubject() {
  stopPlay();
  replay = await getJSON("/replay/" + encodeURIComponent($("subject").value));
  const n = replay.t.length;
  $("step").max = n;
  $("step").value = n;
  buildLegend();
  replayStats();
  setStep(n);
  clearError("replay");
}

function allSeries() {
  const s = [
    { name: `P(${meta.stress_class}) predicted`, color: "--high", data: replay.stress_probability },
    { name: `Recorded ${meta.stress_class} (0/1)`, color: "--muted", data: replay.actual_stress, dashed: true },
  ];
  if (replay.deep_stress_probability) {
    s.splice(1, 0, { name: `P(${meta.stress_class}) deep model (raw signal)`, color: "--deep",
                     data: replay.deep_stress_probability });
  }
  return s;
}

function buildLegend() {
  const box = $("legend");
  box.replaceChildren();
  allSeries().forEach((s) => {
    const item = el("span");
    const sw = el("i");
    sw.style.background = `var(${s.color})`;
    item.append(sw, s.name);
    box.append(item);
  });
  const band = el("span");
  const sw = el("i", "band");
  sw.style.background = "var(--high)";
  band.append(sw, `Recorded ${meta.stress_class} period`);
  box.append(band);
}

function replayStats() {
  const n = replay.t.length, act = replay.actual_stress, p = replay.stress_probability;
  const stressN = act.reduce((a, v) => a + (v ? 1 : 0), 0);
  let match = 0;
  for (let i = 0; i < n; i++) if ((p[i] >= 0.5) === Boolean(act[i])) match++;
  $("rp-windows").textContent = String(n);
  $("rp-stress").textContent = `${stressN} (${Math.round((stressN / n) * 100)}%)`;
  $("rp-match").textContent = `${Math.round((match / n) * 100)}%`;
}

function setStep(k) {
  step = k;
  const i = k - 1;
  $("step-label").textContent = `window ${replay.t[i]} (${k} of ${replay.t.length})`;
  $("rp-now").textContent = pct(replay.stress_probability[i]);
  $("rp-now-sub").textContent = `chance of ${meta.stress_class}, recorded: ` +
    (replay.actual_stress[i] ? meta.stress_class : "not " + meta.stress_class);
  drawChart();
  refreshCam();
}

let chartFrame = 0;
function scheduleChart() {  // at most one redraw per animation frame while the pointer moves
  if (!chartFrame) chartFrame = requestAnimationFrame(() => { chartFrame = 0; drawChart(); });
}

function indexAt(e) {
  if (!replay) return null;
  const c = $("chart"), r = c.getBoundingClientRect();
  const L = 40, R = 14, n = replay.t.length;
  const f = (e.clientX - r.left - L) / (r.width - L - R);
  if (f < -0.02 || f > 1.02) return null;
  return clamp(Math.round(f * (n - 1)), 0, n - 1);
}

function drawChart() {
  if (!replay) return;
  const c = $("chart");
  if (!c.clientWidth) return;  // tab is hidden (width 0): it is drawn again when the tab is shown
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = w < 520 ? 240 : 300;
  c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); c.style.height = h + "px";
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const col = Object.fromEntries(["--grid", "--muted", "--high", "--deep", "--text", "--surface", "--line"].map((k) => [k, cssVar(k)]));
  const m = { l: 40, r: 14, t: 14, b: 28 };
  const n = replay.t.length;
  const x = (i) => m.l + (n > 1 ? i / (n - 1) : 0) * (w - m.l - m.r);
  const y = (v) => m.t + (1 - v) * (h - m.t - m.b);

  g.font = "12px system-ui, sans-serif";
  g.lineWidth = 1;
  g.textAlign = "right";
  for (let v = 0; v <= 1.0001; v += 0.2) {
    g.strokeStyle = col["--grid"]; g.fillStyle = col["--muted"];
    g.beginPath(); g.moveTo(m.l, y(v)); g.lineTo(w - m.r, y(v)); g.stroke();
    g.fillText(v.toFixed(1), m.l - 6, y(v) + 4);
  }
  g.textAlign = "center";
  g.fillStyle = col["--muted"];
  const ticks = Math.min(n, w < 520 ? 6 : 10);
  for (let k = 0; k < ticks; k++) {
    const i = Math.round((k * (n - 1)) / Math.max(ticks - 1, 1));
    g.fillText(replay.t[i], x(i), h - 8);
  }

  // shaded band where the recording says "stress", only up to the current window
  g.save();
  g.beginPath(); g.rect(m.l, m.t, w - m.l - m.r, h - m.t - m.b); g.clip();
  g.globalAlpha = 0.14; g.fillStyle = col["--high"];
  const half = n > 1 ? (w - m.l - m.r) / (n - 1) / 2 : 0;
  for (let i = 0; i < step; i++) {
    if (!replay.actual_stress[i]) continue;
    let j = i;
    while (j + 1 < step && replay.actual_stress[j + 1]) j++;
    g.fillRect(x(i) - half, m.t, x(j) - x(i) + 2 * half, h - m.t - m.b);
    i = j;
  }
  g.restore();

  allSeries().forEach((s) => {
    g.strokeStyle = col[s.color]; g.lineWidth = 2.2; g.setLineDash(s.dashed ? [5, 4] : []);
    g.beginPath();
    let pen = false;
    for (let i = 0; i < step; i++) {
      const v = s.data[i];
      if (v === null) { pen = false; continue; }  // a gap where the deep model has no window
      if (pen) g.lineTo(x(i), y(v)); else g.moveTo(x(i), y(v));
      pen = true;
    }
    g.stroke();
  });
  g.setLineDash([]);

  // playhead
  g.strokeStyle = col["--muted"]; g.globalAlpha = 0.6; g.lineWidth = 1;
  g.beginPath(); g.moveTo(x(step - 1), m.t); g.lineTo(x(step - 1), h - m.b); g.stroke();
  g.globalAlpha = 1;
  g.fillStyle = col["--high"];
  g.beginPath(); g.arc(x(step - 1), y(replay.stress_probability[step - 1]), 4, 0, 2 * Math.PI); g.fill();

  // hover readout
  if (hoverIdx !== null && hoverIdx < step) {
    const i = hoverIdx, hx = x(i);
    g.strokeStyle = col["--text"]; g.globalAlpha = 0.35;
    g.beginPath(); g.moveTo(hx, m.t); g.lineTo(hx, h - m.b); g.stroke();
    g.globalAlpha = 1;
    const lines = [`Window ${replay.t[i]}`, `P(${meta.stress_class}) ${pct(replay.stress_probability[i])}`,
      `Recorded: ${replay.actual_stress[i] ? meta.stress_class : "not " + meta.stress_class}`];
    if (replay.deep_stress_probability && replay.deep_stress_probability[i] !== null) {
      lines.push(`Deep model: ${pct(replay.deep_stress_probability[i])}`);
    }
    g.font = "12px system-ui, sans-serif"; g.textAlign = "left";
    const bw = Math.max(...lines.map((t) => g.measureText(t).width)) + 18, bh = lines.length * 17 + 10;
    const bx = hx + 12 + bw > w - 4 ? hx - 12 - bw : hx + 12, by = m.t + 6;
    g.fillStyle = col["--surface"]; g.strokeStyle = col["--line"]; g.lineWidth = 1;
    g.beginPath();
    if (g.roundRect) g.roundRect(bx, by, bw, bh, 8); else g.rect(bx, by, bw, bh);
    g.fill(); g.stroke();
    g.fillStyle = col["--text"];
    lines.forEach((t, k) => g.fillText(t, bx + 9, by + 18 + k * 17));
  }
}

function startPlay() {
  if (!replay) return;
  const n = replay.t.length;
  if (step >= n) { $("step").value = 1; setStep(1); }
  $("play").textContent = "Pause";
  playTimer = setInterval(() => {
    if (step >= n) { stopPlay(); return; }
    $("step").value = step + 1;
    setStep(step + 1);
  }, 120 / speed);
}
function stopPlay() {
  clearInterval(playTimer);
  playTimer = null;
  $("play").textContent = "Play";
}

const refreshCam = debounce(() => {
  if (!meta.deep.available || !replay) return;
  const q = new URLSearchParams({ subject: $("subject").value, t: replay.t[step - 1] });
  if ($("cam-class").value) q.set("class_name", $("cam-class").value);
  showImage($("cam-img"), () => getImage("/gradcam?" + q));
}, 400);

// ---------------------------------------------------------------- model and data
let modelReady = false;

async function initModel() {
  if (modelReady) return;
  modelReady = true;
  try {
    const box = $("metrics");
    [["Best model", meta.best_model],
     ["Accuracy (unseen subjects)", (meta.cv_accuracy * 100).toFixed(1) + "%"],
     ["Macro F1", meta.cv_macro_f1.toFixed(3)]].forEach(([k, v]) => {
      const card = el("div", "metric");
      card.append(el("span", "label", k), el("b", "", v));
      box.append(card);
    });
    $("dataset-line").textContent = `Dataset: ${meta.dataset} - ${meta.n_windows} windows from ${meta.n_subjects} subjects.`;

    const { models } = await getJSON("/results");
    const body = $("results-table").querySelector("tbody");
    models.forEach((r) => {
      const tr = el("tr");
      if (r.model === meta.best_model) tr.className = "best";
      else if (/baseline|majority/i.test(r.model)) tr.className = "base";
      const acc = el("div", "acc-cell");
      const bar = el("div", "minibar");
      const fill = el("i");
      fill.style.width = r.accuracy * 100 + "%";
      bar.append(fill);
      acc.append(bar, el("span", "", (r.accuracy * 100).toFixed(1) + "%"));
      const cell = el("td");
      cell.append(acc);
      tr.append(el("td", "", r.model), cell, el("td", "num", r.macro_f1.toFixed(3)));
      body.append(tr);
    });

    [["confusion_matrix.png", "Confusion matrix (rows = actual, share per class)"],
     ["confusion_matrix_deep.png", "Raw-signal deep model confusion matrix"],
     ["shap_summary.png", "Global feature impact (SHAP)"],
     ["gradcam_examples.png", "Grad-CAM examples (one window per class)"]].forEach(([file, caption]) => {
      const fig = el("figure");
      const btn = el("button", "zoomable image-box");
      btn.type = "button";
      btn.setAttribute("aria-label", `Enlarge: ${caption}`);
      const img = document.createElement("img");
      img.alt = caption;
      img.loading = "lazy";
      img.src = `${API}/reports/${file}`;
      img.addEventListener("error", () => fig.remove());  // report not generated on this server
      btn.append(img);
      fig.append(btn, el("figcaption", "", caption));
      $("reports").append(fig);
    });
    clearError("model");
  } catch (e) {
    modelReady = false;
    showError(e.message, "model");
  }
}

// ---------------------------------------------------------------- start: connect (the free server may be asleep)
const REVEAL_AFTER_MS = 2500;    // show the waking screen only if the answer is slow
const GIVE_UP_AFTER_MS = 150000;

const WAKE_TEXT = $("wake-text").textContent;
function updateWake(t0) {
  const s = Math.floor((performance.now() - t0) / 1000);
  const offline = navigator.onLine === false;   // no internet is not the same as a sleeping server
  $("wake-title").textContent = offline ? "You are offline" : "Waking up the server";
  $("wake-text").textContent = offline ? "This device has no internet connection right now. The page opens by itself once it is back." : WAKE_TEXT;
  $("wake-elapsed").textContent = `Waited ${s} s`;
  $("wake-fill").style.width = Math.min(95, (s / 60) * 100) + "%";
  $("wake-fill").parentElement.setAttribute("aria-valuenow", String(Math.min(95, Math.round((s / 60) * 100))));
}

async function connect() {
  const t0 = performance.now();
  $("wake-title").textContent = "Waking up the server";
  $("wake-retry").hidden = true;
  setStatus("connecting");
  const reveal = setTimeout(() => { $("wake").hidden = false; updateWake(t0); }, REVEAL_AFTER_MS);
  const tick = setInterval(() => { if (!$("wake").hidden) updateWake(t0); }, 1000);
  let lastError = null;
  try {
    for (let attempt = 0; performance.now() - t0 < GIVE_UP_AFTER_MS; attempt++) {
      try {
        meta = await getJSON("/meta", 15000);
        return true;
      } catch (e) {
        lastError = e;
        setStatus(navigator.onLine === false ? "nonet" : "waking");
        await sleep(attempt < 3 ? 2000 : 4000);
      }
    }
  } finally {
    clearTimeout(reveal);
    clearInterval(tick);
  }
  setStatus(navigator.onLine === false ? "nonet" : "offline");
  $("wake").hidden = false;
  if (navigator.onLine === false) {
    $("wake-title").textContent = "You are offline";
    $("wake-text").textContent = "This device has no internet connection. Connect to the internet, then press Try again.";
  } else {
    $("wake-title").textContent = "The server did not answer";
    $("wake-text").textContent = "It may still be starting. Try again in a minute. " +
      (lastError ? `Last error: ${lastError.message}` : "");
  }
  $("wake-fill").style.width = "0%";
  $("wake-elapsed").textContent = "";
  $("wake-retry").hidden = false;
  return false;
}

function boot() {
  $("wake").hidden = true;
  $("app").hidden = false;
  if (meta.dataset === "synthetic") {
    $("banner").textContent = "Demo mode: the model is trained on synthetic data, so predictions are illustrative only.";
    $("banner").hidden = false;
  }
  buildScenarios();
  buildKey();
  buildSliders();
  buildResult();
  drawGauge(0);
  renderSpark();
  setScenario(null);
  const fromLink = readHash();
  if (fromLink) applyValues(fromLink); else refreshLive();
  ecgSet(values.hr_mean, values.rmssd);
  ecgColor();
}

async function init() {
  if (await connect()) boot();
}
$("wake-retry").addEventListener("click", () => {
  $("wake-text").textContent = "This demo runs on a free server that sleeps when nobody uses it. The first visit can take up to a minute. It will open by itself.";
  init();
});
init();
