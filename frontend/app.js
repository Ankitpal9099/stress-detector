"use strict";
// Frontend for the stress level detector. It only talks to the backend API (see config.js).

const API = (window.API_URL || "http://localhost:8000").replace(/\/$/, "");
const COLORS = { predicted: "#d9480f", actual: "#8a94a0", deep: "#6d28d9" };
const $ = (id) => document.getElementById(id);

let meta = null;      // from GET /meta
let replay = null;    // from GET /replay/{subject}
let step = 1;         // how many replay windows are shown
let playTimer = null;
const values = {};    // current slider values, sent to /predict and /explain

// ---------------------------------------------------------------- helpers
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
const debounce = (fn, ms) => { let h; return (...a) => { clearTimeout(h); h = setTimeout(() => fn(...a), ms); }; };
const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
// One error per source (predict, the SHAP image, replay...), so a call that works cannot hide another one's failure.
const errors = {};
function renderError() {
  const msg = Object.values(errors)[0];
  $("error").textContent = msg || "";
  $("error").hidden = !msg;
}
const showError = (msg, key = "general") => { errors[key] = msg; renderError(); };
const clearError = (key = "general") => { delete errors[key]; renderError(); };

async function api(path, options) {
  let res;
  try {
    res = await fetch(API + path, options);
  } catch (e) {
    throw new Error(`Cannot reach the API at ${API}. Is the backend running?`);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) { /* not JSON */ }
    throw new Error(`${res.status} ${detail}`);
  }
  return res;
}
const getJSON = async (path) => (await api(path)).json();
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
  if (mine === img._seq) img.classList.remove("loading");
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + btn.dataset.tab));
  if (!meta) return;
  if (btn.dataset.tab === "replay") initReplay();
  if (btn.dataset.tab === "model") initModel();
}));

// ---------------------------------------------------------------- live check
function setValue(f, v) {
  values[f.name] = Number(v);
  $("out-" + f.name).textContent = fmt(Number(v));
}

function buildSliders() {
  meta.features.forEach((f) => {
    const wrap = el("div", "slider");
    const label = el("label");
    const out = el("output");
    out.id = "out-" + f.name;
    label.append(el("span", "", f.label), out);
    const input = document.createElement("input");
    input.type = "range";
    input.id = "in-" + f.name;
    input.min = f.min; input.max = f.max; input.step = f.step; input.value = f.median;
    input.addEventListener("input", () => {
      $("preset").value = "Custom";
      setValue(f, input.value);
      refreshLive();
    });
    wrap.append(label, input);
    $("sliders").append(wrap);
    setValue(f, input.value);
  });
}

function buildPreset() {
  const sel = $("preset");
  ["Custom", ...meta.class_names].forEach((n) => sel.add(new Option(n, n)));
  sel.addEventListener("change", () => {
    const typical = meta.class_medians[sel.value];
    if (!typical) return;
    meta.features.forEach((f) => {
      const input = $("in-" + f.name);
      input.value = Math.min(Math.max(typical[f.name], f.min), f.max);
      setValue(f, input.value);  // read back the value the slider actually snapped to
    });
    refreshLive();
  });
}

function renderPrediction(r) {
  const name = $("pred-name");
  name.textContent = r.predicted;
  name.className = "big " + r.predicted;
  $("pred-conf").textContent = `Model confidence: ${(r.confidence * 100).toFixed(0)}%`;
  const sp = r.stress_probability * 100;
  $("stress-bar").style.width = sp + "%";
  $("stress-pct").textContent = `${meta.stress_class} probability: ${sp.toFixed(0)}%`;

  const box = $("proba-bars");
  box.replaceChildren();
  for (const [n, p] of Object.entries(r.probabilities)) {
    const row = el("div", "prob-row");
    const bar = el("div", "bar");
    const fill = el("div", "fill" + (n === meta.stress_class ? " stress" : ""));
    fill.style.width = p * 100 + "%";
    bar.append(fill);
    row.append(el("span", "", n), bar, el("span", "", (p * 100).toFixed(0) + "%"));
    box.append(row);
  }
  const stressed = r.predicted === meta.stress_class;
  const advice = $("advice");
  advice.className = "advice" + (stressed ? " warn" : "");
  advice.textContent = stressed
    ? "Stress pattern detected. Try 2 minutes of slow breathing (inhale 4 s, hold 7 s, exhale 8 s), a short walk, or a glass of water."
    : "No stress pattern detected in this window.";
  $("why-title").textContent = `Why '${r.predicted}'?`;
}

let predictSeq = 0;
const refreshPrediction = debounce(async () => {
  const seq = ++predictSeq;
  try {
    const r = await postJSON("/predict", { features: values });
    if (seq === predictSeq) { renderPrediction(r); clearError("predict"); }
  } catch (e) { if (seq === predictSeq) showError(e.message, "predict"); }
}, 150);
const refreshExplanation = debounce(
  () => showImage($("shap-img"), () => postImage("/explain", { features: values })), 500);
const refreshLive = () => { refreshPrediction(); refreshExplanation(); };

// ---------------------------------------------------------------- session replay
let replayReady = false;

async function initReplay() {
  if (replayReady) { drawChart(); return; }  // coming back to the tab: the window may have been resized meanwhile
  replayReady = true;
  try {
    const sel = $("subject");
    (await getJSON("/subjects")).forEach((s) => sel.add(new Option(s, s)));
    sel.addEventListener("change", () => loadSubject().catch((e) => showError(e.message, "replay")));
    $("step").addEventListener("input", () => { stopPlay(); setStep(Number($("step").value)); });
    $("play").addEventListener("click", () => (playTimer ? stopPlay() : startPlay()));
    $("cam-class").add(new Option("Model's prediction", ""));
    meta.class_names.forEach((n) => $("cam-class").add(new Option(n, n)));
    $("cam-class").addEventListener("change", refreshCam);
    $("gradcam-box").hidden = !meta.deep.available;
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
  setStep(n);
  clearError("replay");
}

function allSeries() {
  const s = [
    { name: `P(${meta.stress_class}) predicted`, color: COLORS.predicted, data: replay.stress_probability },
    { name: `Actual ${meta.stress_class} (0/1)`, color: COLORS.actual, data: replay.actual_stress, dashed: true },
  ];
  if (replay.deep_stress_probability) {
    s.splice(1, 0, { name: `P(${meta.stress_class}) deep model (raw signal)`, color: COLORS.deep,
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
    sw.style.background = s.color;
    item.append(sw, s.name);
    box.append(item);
  });
}

function setStep(k) {
  step = k;
  $("step-label").textContent = `window ${replay.t[k - 1]} (${k} of ${replay.t.length})`;
  drawChart();
  refreshCam();
}

function drawChart() {
  if (!replay) return;
  const c = $("chart");
  if (!c.clientWidth) return;  // tab is hidden (width 0): it is drawn again when the tab is shown
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = 280;
  c.width = w * dpr; c.height = h * dpr; c.style.height = h + "px";
  const g = c.getContext("2d");
  g.scale(dpr, dpr);
  const m = { l: 40, r: 14, t: 12, b: 28 };
  const n = replay.t.length;
  const x = (i) => m.l + (n > 1 ? i / (n - 1) : 0) * (w - m.l - m.r);
  const y = (v) => m.t + (1 - v) * (h - m.t - m.b);

  g.font = "12px system-ui, sans-serif";
  g.fillStyle = "#66727f";
  g.strokeStyle = "#e6e9ed";
  g.lineWidth = 1;
  g.textAlign = "right";
  for (let v = 0; v <= 1.0001; v += 0.2) {
    g.beginPath(); g.moveTo(m.l, y(v)); g.lineTo(w - m.r, y(v)); g.stroke();
    g.fillText(v.toFixed(1), m.l - 6, y(v) + 4);
  }
  g.textAlign = "center";
  const ticks = Math.min(n, 10);
  for (let k = 0; k < ticks; k++) {
    const i = Math.round((k * (n - 1)) / Math.max(ticks - 1, 1));
    g.fillText(replay.t[i], x(i), h - 8);
  }
  allSeries().forEach((s) => {
    g.strokeStyle = s.color; g.lineWidth = 2; g.setLineDash(s.dashed ? [5, 4] : []);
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
  g.strokeStyle = "#c3cad2"; g.lineWidth = 1;
  g.beginPath(); g.moveTo(x(step - 1), m.t); g.lineTo(x(step - 1), h - m.b); g.stroke();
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
  }, 120);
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
      tr.append(el("td", "", r.model), el("td", "num", (r.accuracy * 100).toFixed(1) + "%"),
                el("td", "num", r.macro_f1.toFixed(3)));
      body.append(tr);
    });

    [["confusion_matrix.png", "Confusion matrix (rows = actual, share per class)"],
     ["confusion_matrix_deep.png", "Raw-signal deep model confusion matrix"],
     ["shap_summary.png", "Global feature impact (SHAP)"],
     ["gradcam_examples.png", "Grad-CAM examples (one window per class)"]].forEach(([file, caption]) => {
      const fig = el("figure");
      const img = document.createElement("img");
      img.alt = caption;
      img.src = `${API}/reports/${file}`;
      img.addEventListener("error", () => fig.remove());  // report not generated on this server
      fig.append(img, el("figcaption", "", caption));
      $("reports").append(fig);
    });
    clearError("model");
  } catch (e) {
    modelReady = false;
    showError(e.message, "model");
  }
}

// ---------------------------------------------------------------- start
async function init() {
  try {
    meta = await getJSON("/meta");
  } catch (e) {
    showError(e.message);
    return;
  }
  if (meta.dataset === "synthetic") {
    $("banner").textContent = "Demo mode: the model is trained on synthetic data, so predictions are illustrative only.";
    $("banner").hidden = false;
  }
  buildPreset();
  buildSliders();
  $("live-body").hidden = false;
  refreshLive();
}
init();
