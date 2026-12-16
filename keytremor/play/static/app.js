// keytremor play: the page. Keys go to the server (POST /api/key); the server streams the
// sensor trace and its guesses back (Server-Sent Events on /api/stream).
"use strict";

const $ = (id) => document.getElementById(id);
const ENTER = "⏎", BACK = "⌫";
const WINDOW_S = 5;          // seconds of trace on screen
const state = { phase: "connecting", prompts: [], line: 0, typed: "", calSeconds: 0, calMinS: 180, calGoalS: 900 };

// ---------- trace ---------------------------------------------------------------------------
const canvas = $("trace"), ctx = canvas.getContext("2d");
const samples = { t: new Float64Array(4000), v: new Float32Array(4000), n: 0, head: 0 };
const marks = [];            // { t, guess, truth, hit }
let latest = 0, scale = 20, rateCount = 0, rateT = performance.now();
let clockOffset = null;      // server trace time minus performance.now()/1000

function pushWave(msg) {
  for (let i = 0; i < msg.v.length; i++) {
    const j = samples.head;
    samples.t[j] = msg.t + i * msg.dt;
    samples.v[j] = msg.v[i];
    samples.head = (j + 1) % samples.t.length;
    samples.n = Math.min(samples.n + 1, samples.t.length);
  }
  latest = msg.t + (msg.v.length - 1) * msg.dt;
  const now = performance.now() / 1000;
  const off = latest - now;
  clockOffset = clockOffset === null ? off : Math.max(off, clockOffset * 0.98 + off * 0.02);
  rateCount += msg.v.length * 4;
}

function resize() {
  const r = canvas.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  canvas.width = r.width * d; canvas.height = r.height * d;
  ctx.setTransform(d, 0, 0, d, 0, 0);
}
addEventListener("resize", resize);

function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight, mid = h * 0.58;
  ctx.clearRect(0, 0, w, h);
  const end = clockOffset === null ? latest : Math.min(latest, performance.now() / 1000 + clockOffset);
  const start = end - WINDOW_S, x = (t) => ((t - start) / WINDOW_S) * w;

  // auto-scale to the loudest recent sample, never below ±20 mg, eased so it does not jump
  let peak = 0;
  for (let k = 0; k < samples.n; k++) {
    const i = (samples.head - 1 - k + samples.t.length) % samples.t.length;
    if (samples.t[i] < start) break;
    peak = Math.max(peak, Math.abs(samples.v[i]));
  }
  const target = Math.max(20, peak * 1.15);
  scale += (target - scale) * (target > scale ? 0.25 : 0.03);
  $("scale").textContent = `±${Math.round(scale)} mg`;
  const amp = (h * 0.4) / scale;

  // baseline
  ctx.strokeStyle = "#2a2e2c"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(w, mid); ctx.stroke();

  // the trace: oldest → newest
  ctx.strokeStyle = "#ff4a2b"; ctx.lineWidth = 1.6; ctx.lineJoin = "round";
  ctx.shadowColor = "rgba(255,74,43,0.55)"; ctx.shadowBlur = 8;
  ctx.beginPath();
  let first = true;
  const n = samples.n, L = samples.t.length;
  for (let k = n - 1; k >= 0; k--) {
    const i = (samples.head - 1 - k + L) % L;
    const t = samples.t[i];
    if (t < start - 0.05 || t > end) continue;
    const px = x(t), py = mid - samples.v[i] * amp;
    if (first) { ctx.moveTo(px, py); first = false; } else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.shadowBlur = 0;

  // keystroke pins: the sensor's guess above the spike
  ctx.textAlign = "center";
  for (const m of marks) {
    if (m.t < start || m.t > end) continue;
    const px = x(m.t), age = end - m.t;
    const alpha = Math.max(0.25, 1 - age / WINDOW_S);
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = m.hit === false ? "#ff4a2b" : "#ecebe6";
    ctx.setLineDash([2, 4]);
    ctx.beginPath(); ctx.moveTo(px, 46); ctx.lineTo(px, h - 26); ctx.stroke();
    ctx.setLineDash([]);
    const label = m.guess;
    ctx.font = "600 17px ui-monospace, SF Mono, Menlo, monospace";
    const tw = Math.max(24, ctx.measureText(label).width + 12);
    ctx.fillStyle = m.hit === false ? "#ff4a2b" : "#ecebe6";
    roundRect(px - tw / 2, 14, tw, 26, 4); ctx.fill();
    ctx.fillStyle = "#0d0e0d";
    ctx.fillText(label, px, 33);
    if (m.hit === false && m.truth) {
      ctx.fillStyle = "#8d928e";
      ctx.font = "13px ui-monospace, SF Mono, Menlo, monospace";
      ctx.fillText(m.truth, px, 56);
    }
    ctx.globalAlpha = 1;
  }
  while (marks.length && marks[0].t < start - 1) marks.shift();

  const nowMs = performance.now();
  if (nowMs - rateT > 1000) {
    $("rate").textContent = rateCount ? `${Math.round(rateCount / ((nowMs - rateT) / 1000))} Hz` : "";
    rateCount = 0; rateT = nowMs;
  }
  requestAnimationFrame(draw);
}
function roundRect(x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}

// ---------- clock sync: key times are the browser's own event times, converted to the sensor clock.
// The offset comes from the fastest of several round trips, so network and page delays drop out.
let syncOffsetNs = null, syncRtt = Infinity;
async function syncClock() {
  for (let i = 0; i < 8; i++) {
    const a = performance.now();
    const r = await (await fetch("/api/sync", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })).json();
    const b = performance.now();
    if (b - a < syncRtt) { syncRtt = b - a; syncOffsetNs = r.t - ((a + b) / 2) * 1e6; }
  }
}
const keyTime = (e) => (syncOffsetNs === null ? undefined : Math.round(e.timeStamp * 1e6 + syncOffsetNs));

// ---------- server --------------------------------------------------------------------------
async function post(path, body = {}) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}

function connect() {
  const es = new EventSource("/api/stream");
  es.addEventListener("state", (e) => setState(JSON.parse(e.data)));
  es.addEventListener("wave", (e) => { pushWave(JSON.parse(e.data)); document.body.classList.add("live"); });
  es.addEventListener("key", (e) => onGuess(JSON.parse(e.data)));
  es.onerror = () => {
    document.body.classList.remove("live");
    $("status").textContent = "lost the connection: is `keytremor play` still running?";
  };
}

function setState(s) {
  const changed = s.phase !== state.phase;
  Object.assign(state, { phase: s.phase, calMinS: s.calMinS, calGoalS: s.calGoalS });
  document.body.dataset.phase = s.phase;
  for (const id of ["calibrate", "training", "play"]) $(id).hidden = id !== s.phase;
  const err = s.train && s.train.error;
  $("error").hidden = !err; $("error").textContent = err ? `training failed: ${err}` : "";
  if (s.phase === "calibrate") {
    if (changed || !state.prompts.length) { state.prompts = s.prompts; state.line = 0; state.typed = ""; }
    state.calSeconds = s.calSeconds;
    $("status").textContent = "listening · type the line";
    renderPrompt(); renderCal();
  } else if (s.phase === "training") {
    $("status").textContent = "training on your keystrokes";
    $("trainText").textContent = s.train && s.train.keystrokes
      ? `Training a neural network on ${s.train.keystrokes.toLocaleString()} of your keystrokes…`
      : "Saving your session…";
  } else if (s.phase === "play") {
    $("status").textContent = s.replay ? "replaying a recorded session · model never saw it"
      : s.sensorOnly ? "reading · sensor-only mode" : "reading your keystrokes";
    $("honest").textContent = s.sensorOnly
      ? "Sensor-only mode: the vibrations alone find each keystroke and decide which key it was. Your keyboard is used only to score."
      : "Key timing comes from your keyboard. Which key it was comes from the motion sensor only.";
    document.querySelector(".actions").hidden = !!s.replay;
    if (changed) clearPlay();
    renderScore(s.score);
  }
}

// ---------- calibration ---------------------------------------------------------------------
function renderPrompt() {
  const line = state.prompts[state.line] || "";
  const el = $("prompt"); el.textContent = "";
  for (let i = 0; i <= line.length; i++) {
    const span = document.createElement("span");
    if (i === line.length) span.textContent = ENTER;
    else span.textContent = line[i];
    if (i < state.typed.length) span.className = state.typed[i] === line[i] ? "done" : "wrong";
    else if (i === state.typed.length) span.className = "here";
    el.appendChild(span);
  }
}
function renderCal() {
  const sec = state.calSeconds, mmss = (x) => `${Math.floor(x / 60)}:${String(Math.floor(x % 60)).padStart(2, "0")}`;
  $("calTime").textContent = mmss(sec);
  $("calNote").textContent = sec < state.calMinS ? `${mmss(state.calMinS - sec)} to unlock`
    : sec < state.calGoalS ? `unlocked · ${mmss(state.calGoalS - sec)} more for best results` : "best results";
  $("calFill").style.width = `${Math.min(100, (100 * sec) / state.calGoalS)}%`;
  $("trainBtn").disabled = sec < state.calMinS;
  $("trainBtn").textContent = sec < state.calGoalS ? "Train on my typing" : "Train on my typing ✓";
}
// typing stats: words per minute over the last 10 s (5 characters = 1 word), accuracy, streak
const typing = { times: [], best: 0, right: 0, total: 0, streak: 0, bestStreak: 0 };
function wpmNow(times) {
  const now = performance.now();
  while (times.length && now - times[0] > 10000) times.shift();
  if (times.length < 3) return 0;
  const span = Math.max(3000, now - times[0]);
  return Math.round((times.length / 5) / (span / 60000));
}
function bump(id, value, hot = false) {
  const el = $(id), v = String(value);
  if (el.textContent !== v) { el.textContent = v; el.classList.remove("pop"); void el.offsetWidth; el.classList.add("pop"); }
  el.classList.toggle("hot", hot);
}
function renderHud() {
  const w = wpmNow(typing.times);
  typing.best = Math.max(typing.best, w);
  bump("wpm", w, w > 0 && w >= typing.best);
  bump("best", typing.best);
  bump("typAcc", typing.total ? `${Math.round((100 * typing.right) / typing.total)}%` : "–");
  bump("streak", typing.streak, typing.streak >= 20);
}
setInterval(() => { if (state.phase === "calibrate") renderHud(); else if (state.phase === "play") bump("playWpm", wpmNow(playTimes)); }, 500);
const playTimes = [];

async function calKey(e) {
  const line = state.prompts[state.line] || "";
  if (e.key.length === 1) {
    const ok = e.key.toLowerCase() === line[state.typed.length];
    typing.times.push(performance.now());
    typing.total++; typing.right += ok;
    typing.streak = ok ? typing.streak + 1 : 0;
  }
  if (e.key === "Backspace") state.typed = state.typed.slice(0, -1);
  else if (e.key === "Enter") {
    if (state.typed.length >= line.length - 2) { state.line = (state.line + 1) % state.prompts.length; state.typed = ""; }
  } else if (e.key.length === 1) state.typed += e.key.toLowerCase();
  renderPrompt(); renderHud();
  const r = await post("/api/key", { code: e.code, key: e.key, t: keyTime(e) });
  if (r.seconds !== undefined) { state.calSeconds = r.seconds; renderCal(); }
}
let finishing = false;
async function finishCal() {
  if (finishing) return;
  finishing = true;
  const r = await post("/api/calibrate/finish");
  finishing = false;
  if (r.error) { $("error").hidden = false; $("error").textContent = r.error; }
}
$("trainBtn").addEventListener("click", finishCal);

// ---------- play ----------------------------------------------------------------------------
const MAX_COLS = 40;
const show = (c) => (c === " " ? "·" : c === ENTER ? "↵" : c === BACK ? "⌫" : c);
function clearPlay() { $("cols").textContent = ""; $("lmLine").textContent = ""; }
function playKey(e) {
  if (e.key.length === 1) playTimes.push(performance.now());
  post("/api/key", { code: e.code, key: e.key, t: keyTime(e) });
}
function onGuess(k) {
  marks.push({ t: k.t, guess: show(k.guess), truth: k.truth == null ? null : show(k.truth),
               hit: k.truth == null ? null : k.hit });
  const col = document.createElement("div");
  col.className = `col new${k.truth != null && !k.hit ? " miss" : ""}`;
  for (const [cls, c] of [["t", k.truth == null ? "" : k.truth], ["g", k.guess]]) {
    const s = document.createElement("span");
    s.className = cls + (c === " " || c === ENTER || c === BACK ? " sym" : "");
    s.textContent = show(c) || " ";
    col.appendChild(s);
  }
  const cols = $("cols");
  cols.appendChild(col);
  while (cols.children.length > MAX_COLS) cols.firstChild.remove();
  if (k.lm !== null && k.lm !== undefined) {
    const t = k.lm; $("lmLine").textContent = t.length > 48 ? "…" + t.slice(-47) : t;
  }
  flashKey(k.guess);
  renderScore(k.score);
}
function renderScore(sc) {
  if (!sc) return;
  $("acc").textContent = sc.keys ? Math.round((100 * sc.hits) / sc.keys) : "–";
  $("nKeys").textContent = sc.keys;
  $("top3").textContent = sc.keys ? `${Math.round((100 * sc.top3) / sc.keys)}%` : "–";
}
$("clearBtn").addEventListener("click", async () => { await post("/api/play/reset"); clearPlay(); });
$("moreBtn").addEventListener("click", () => post("/api/calibrate/restart"));

// keyboard heat map (labels follow the US positions; the guess is whatever character it read)
const ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm,."];
const keyEls = {};
function buildKb() {
  const kb = $("kb");
  ROWS.forEach((r, i) => {
    const row = document.createElement("div"); row.className = "kb-row";
    if (i === 0) row.appendChild(makeKey(BACK, "⌫", "wide"));
    for (const c of r) row.appendChild(makeKey(c, c));
    if (i === 1) row.appendChild(makeKey(ENTER, "↵", "wide"));
    kb.appendChild(row);
  });
  const row = document.createElement("div"); row.className = "kb-row";
  row.appendChild(makeKey(" ", "", "space")); kb.appendChild(row);
}
function makeKey(id, label, cls = "") {
  const d = document.createElement("div"); d.className = `k ${cls}`;
  const s = document.createElement("span"); s.textContent = label; d.appendChild(s);
  keyEls[id] = d; d.dataset.n = 0; return d;
}
function flashKey(c) {
  const el = keyEls[c]; if (!el) return;
  el.dataset.n = +el.dataset.n + 1;
  const max = Math.max(...Object.values(keyEls).map((e) => +e.dataset.n));
  for (const e of Object.values(keyEls)) e.style.setProperty("--heat", (0.35 * e.dataset.n) / max);
  el.classList.add("flash");
  setTimeout(() => el.classList.remove("flash"), 120);
}

// ---------- input ---------------------------------------------------------------------------
addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
  const typing = e.key.length === 1 || e.key === "Backspace" || e.key === "Enter";
  if (!typing) return;
  e.preventDefault();
  if (state.phase === "calibrate") calKey(e);
  else if (state.phase === "play") playKey(e);
});

// a clicked button must not keep focus: Space and Enter are game keys
for (const b of document.querySelectorAll("button")) b.addEventListener("click", () => b.blur());

buildKb(); resize(); connect(); syncClock(); setInterval(() => { syncRtt *= 1.5; syncClock(); }, 30000); requestAnimationFrame(draw);
