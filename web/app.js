// In-browser demo: the model runs in llama.cpp compiled to WebAssembly (wllama), and the
// prompt, validation and mock tools run in Python (Pyodide) from the htb package itself.
//
// URL options: ?model=<id from config.json>  ?model_url=<GGUF url>  ?gpu=0 (CPU only)
//              ?test=1 (run the built-in checks and post the results to /__test_results)
//              ?export_state=1 (save the processed instructions and post them to /__state)
//              ?no_state=1 (compute the instructions instead of downloading them)
//              ?now=YYYY-MM-DDTHH:MM (pretend it is this India time; for testing)
import { Wllama } from "./wllama/index.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const cfg = await (await fetch("config.json")).json();
const TEST = params.get("test") === "1";
const EXPORT_STATE = params.get("export_state") === "1";
// Answers to the example chips, recorded by this page's self-test (scripts/build_web.py
// --record-examples), so a visitor sees real outputs before downloading the model.
const RECORDED = await fetch("examples.json").then((r) => (r.ok ? r.json() : {})).catch(() => ({}));
const ANSWERS = RECORDED.answers || {};

// Each one was answered correctly by llama.cpp at six dates and times of day, and in this
// page at every time it was tried (scripts/demo_examples.py).
const EXAMPLES = [
  "Priya ko dedh hazaar bhej do, dinner split",
  "शाम साढ़े 7 बजे मम्मी को कॉल करने का रिमाइंडर लगा दो",
  "balance batao aur Rahul ko 500 bhejo",
  "Amit ko paise bhejne hain",
  "yahan ka mausam kaisa hai?",
  "kal Pune mein baarish hogi kya?",
  "100 dollar kitne rupaye hote hain?",
  "aas paas South Indian veg restaurant dikhao",
  "बिजली का बिल भर दो",
  "mere liye ek acchi si shayari likh do",
];

let api = null;     // htb.web_api, running in Pyodide
let wllama = null;
let live = false;   // the model is loaded and warmed up
let busy = false;
let history = [];
const timings = {};

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (v) => typeof v === "object" ? JSON.stringify(v) : String(v);
const mb = (bytes) => Math.round(bytes / 1e6);

function setStatus(text, sub = "") {
  $("status-text").textContent = text;
  $("status-sub").textContent = sub;
}

function indiaNow() {
  if (params.get("now")) return params.get("now");
  const p = Object.fromEntries(new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Kolkata", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  }).formatToParts(new Date()).map((x) => [x.type, x.value]));
  return `${p.year}-${p.month}-${p.day}T${p.hour}:${p.minute}`;
}

// ---- Python: the same prompt and validation code as the benchmark ----
async function loadPython() {
  const t0 = performance.now();
  const { loadPyodide } = await import(cfg.pyodide + "pyodide.mjs");
  const py = await loadPyodide({ indexURL: cfg.pyodide });
  await py.loadPackage("pydantic");
  const wheel = await (await fetch(cfg.wheel)).arrayBuffer();
  py.unpackArchive(wheel, "wheel");
  api = py.pyimport("htb.web_api");
  timings.python_ms = Math.round(performance.now() - t0);
  for (const c of JSON.parse(api.meta()).cities) {
    const o = document.createElement("option");
    o.value = o.textContent = c;
    if (c === "Delhi") o.selected = true;
    $("city").appendChild(o);
  }
}

// ---- the model ----
async function loadModel(model, cpuOnly = false) {
  const url = params.get("model_url") || model.url;
  if (wllama) await wllama.exit().catch(() => {});
  wllama = new Wllama({ default: "./wllama/wllama.wasm" }, { suppressNativeLog: true });
  const opts = {
    n_ctx: 4096,
    progressCallback: ({ loaded, total }) => {
      $("progress").hidden = false;
      $("progress").value = total ? (100 * loaded) / total : 0;
      setStatus(`Downloading the model: ${mb(loaded)} of ${mb(total)} MB`,
                "Only the first time: your browser keeps a copy for the next visit.");
    },
  };
  if (cpuOnly) opts.n_gpu_layers = 0;
  const t0 = performance.now();
  await wllama.loadModelFromUrl(url, opts);
  timings.model_load_ms = Math.round(performance.now() - t0);
  $("progress").hidden = true;
  timings.threads = wllama.getNumThreads();
  timings.multithread = wllama.isMultithread();
  timings.gpu = !cpuOnly && wllama.isSupportWebGPU();
  $("engine").textContent = ` Engine: llama.cpp in WebAssembly on ${timings.gpu ? "your GPU (WebGPU)" : "your CPU"}, `
    + `${timings.threads} thread(s).`;
}

// The instructions and tool list (~1,650 tokens) are the same in every request. Reading
// them takes minutes on a CPU, so a saved copy of the processed prompt (the KV cache) is
// downloaded instead when one exists for this model and wllama version.
async function restorePrefix(model) {
  const url = params.get("state_url") || model.state_url;
  if (!url || EXPORT_STATE || params.get("no_state") === "1") return false;
  try {
    const res = await fetch(url);
    if (!res.ok) return false;
    const total = Number(res.headers.get("Content-Length")) || model.state_mb * 1e6 || 0;
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      $("progress").hidden = false;
      $("progress").value = total ? (100 * loaded) / total : 0;
      setStatus(`Downloading the pre-read instructions: ${mb(loaded)} of ${mb(total)} MB`,
                "This saves your device from reading 1,650 tokens of instructions itself.");
    }
    const data = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) { data.set(c, off); off += c.length; }
    $("progress").hidden = true;
    timings.state_tokens = await wllama.restoreSlotState(data, 0);
    return true;
  } catch (e) {
    timings.state_error = String(e.message || e).slice(0, 200);
    $("progress").hidden = true;
    return false;
  }
}

async function infer(hist, city, maxTokens = 300, execute = true) {
  const messages = JSON.parse(api.prompt(JSON.stringify(hist), city, indiaNow()));
  const t0 = performance.now();
  const res = await wllama.createChatCompletion({
    messages, temperature: 0, max_tokens: maxTokens, cache_prompt: true,
    chat_template_kwargs: { enable_thinking: false },
  });
  const raw = res.choices?.[0]?.message?.content ?? "";
  return JSON.parse(api.answer(raw, performance.now() - t0, execute));
}

// ---- UI ----
function addMsg(text, cls) {
  const log = $("log");
  log.querySelector(".empty")?.remove();
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.textContent = text;
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
}

// state: "done" (mock results shown), "pending" (waiting for confirmation) or "cancelled"
function render(r, note = "", state = "done") {
  const parts = [`<div class="badges"><span class="badge b-${esc(r.action)}">${esc(r.action)}</span>
    <span class="badge b-meta">${(r.latency_ms / 1000).toFixed(1)} s</span></div>`];
  if (note) parts.push(`<div class="note">${esc(note)}</div>`);
  if (r.errors.length) parts.push(`<div class="errors">${r.errors.map(esc).join("<br>")}</div>`);
  const execs = [...r.executions];
  for (const c of r.tool_calls) {
    const rows = Object.entries(c.arguments || {}).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(fmt(v))}</td></tr>`).join("")
      || `<tr><td colspan="2">(no arguments: defaults)</td></tr>`;
    const ex = c.valid ? execs.shift() : null;
    parts.push(`<div class="card"><div class="head"><span>${esc(c.name)}</span>
      ${c.valid ? "" : '<span class="invalid">invalid, not run</span>'}</div>
      <table>${rows}</table>${state === "pending" && c.valid ? '<div class="result wait">Waiting for your confirmation</div>'
        : state === "cancelled" && c.valid ? '<div class="result wait">Cancelled, not run</div>'
        : ex ? `<div class="result">${esc(ex.summary)}</div>` : ""}</div>`);
  }
  if (r.message) parts.push(`<div>${esc(r.message)}</div>`);
  parts.push(`<details><summary>Raw model output</summary><pre>${esc(r.raw)}</pre></details>`);
  $("out").innerHTML = parts.join("");
}

// Before the model is live, only the chips with a recorded answer can be used.
function setReady(ready) {
  $("input").disabled = $("send").disabled = !(ready && live);
  for (const b of document.querySelectorAll(".chip")) {
    b.disabled = !ready || (!live && !(b.textContent in ANSWERS));
  }
}

function botReply(r) {
  if (r.action === "clarify") return r.message || "Could you give a bit more detail?";
  if (r.action === "call") return r.executions.map((e) => e.summary).join("\n") || "I couldn't run that request.";
  return r.message || (r.action === "error" ? "Sorry, I couldn't understand that." : "");
}

// Requests that move money run only after the user confirms them, as a real app would.
const CONFIRM = new Set(["transfer_money", "pay_bill", "recharge_mobile", "order_food"]);
const inr = (n) => "₹" + Number(n).toLocaleString("en-IN");
function describe(c) {
  const a = c.arguments || {};
  switch (c.name) {
    case "transfer_money": return `send ${inr(a.amount)} to ${a.recipient}`;
    case "pay_bill": return `pay the ${String(a.biller).replace("_", " ")} bill${a.amount ? ` (${inr(a.amount)})` : ""}`;
    case "recharge_mobile": return `recharge ${a.phone_number} with ${inr(a.amount)}`;
    case "order_food": return `order from ${a.restaurant}`;
    default: return c.name;
  }
}

let pendingButtons = [];
function deliver(r, note, run) {
  // run() returns the result with the mock tools' outputs.
  for (const b of pendingButtons) b.disabled = true;
  pendingButtons = [];
  const money = r.action === "call" ? r.tool_calls.filter((c) => c.valid && CONFIRM.has(c.name)) : [];
  if (!money.length) {
    const done = run();
    render(done, note);
    addMsg(botReply(done), done.action === "error" ? "bot err" : "bot");
    return;
  }
  render(r, note, "pending");
  addMsg(`Please confirm: ${money.map(describe).join(" and ")}?`, "bot");
  const row = document.createElement("div");
  row.className = "confirm";
  const yes = document.createElement("button");
  const no = document.createElement("button");
  yes.type = no.type = "button";
  yes.textContent = "Confirm";
  no.textContent = "Cancel";
  yes.onclick = () => {
    yes.disabled = no.disabled = true;
    const done = run();
    render(done, note);
    addMsg(botReply(done), "bot");
  };
  no.onclick = () => {
    yes.disabled = no.disabled = true;
    render(r, note, "cancelled");
    addMsg("Cancelled. Nothing was sent or paid.", "bot");
  };
  row.append(yes, no);
  $("log").appendChild(row);
  $("log").scrollTop = $("log").scrollHeight;
  pendingButtons = [yes, no];
}

function showRecorded(text) {
  const { now, result } = ANSWERS[text];
  addMsg(text, "user");
  deliver({ ...result, executions: [] },
          `Recorded answer (asked at ${now.replace("T", " ")} India time, ${RECORDED.device}). `
          + "Load the model to run your own requests live.", () => result);
}

async function send(text) {
  text = text.trim();
  if (!text || busy) return;
  if (!live) {
    if (text in ANSWERS) showRecorded(text);
    return;
  }
  addMsg(text, "user");
  history.push({ role: "user", content: text });
  busy = true;
  setReady(false);
  setStatus("Thinking…", "The model runs on your device, so speed depends on your computer.");
  try {
    const r = await infer(history, $("city").value, 300, false);
    deliver(r, "", () => JSON.parse(api.answer(r.raw, r.latency_ms, true)));
    if (r.action === "clarify") history.push({ role: "assistant", content: r.message || "" });
    else history = [];  // each request is its own conversation
    setStatus("Ready.", `Last answer in ${(r.latency_ms / 1000).toFixed(1)} s.`);
  } catch (e) {
    addMsg("Error: " + e.message, "bot err");
    setStatus("Something went wrong.", String(e.message || e));
    history = [];
  } finally {
    setReady(true);
    $("input").focus();
  }
}

async function start() {
  const model = cfg.models.find((m) => m.id === $("model-select").value) || cfg.models[0];
  $("start").disabled = $("model-select").disabled = true;
  try {
    // The GPU (WebGPU) is much faster, but some GPUs and drivers fail; then use the CPU.
    let cpuOnly = params.get("gpu") === "0";
    for (;;) {
      try {
        await loadModel(model, cpuOnly);
        timings.state_restored = await restorePrefix(model);
        setStatus(timings.state_restored ? "Almost ready…" : "Reading the instructions and tool list once…",
                  "Later requests reuse this work.");
        const t0 = performance.now();
        await infer([{ role: "user", content: "hi" }], "Delhi", 1);  // fills the prompt cache
        timings.warmup_ms = Math.round(performance.now() - t0);
        break;
      } catch (e) {
        if (cpuOnly) throw e;
        timings.gpu_error = String(e.message || e).slice(0, 300);
        cpuOnly = true;
        setStatus("The GPU path failed on this device; switching to the CPU…");
      }
    }
    $("model").textContent = model.id;
    setStatus("Ready.", `${model.label}. Try an example below.`);
    live = true;
    setReady(true);
    $("start").textContent = "Loaded";
    if (EXPORT_STATE) {
      const state = await wllama.saveSlotState(0);
      await fetch(`/__state?model=${encodeURIComponent(model.id)}`, { method: "POST", body: state });
      await report({ ok: true, exported: state.length, model: model.id, timings });
    } else if (TEST) await selfTest(model);
  } catch (e) {
    setStatus("Could not load the model.", String(e.message || e));
    $("start").disabled = $("model-select").disabled = false;
    if (TEST) await report({ ok: false, error: String(e.stack || e) });
  }
}

async function report(payload) {
  await fetch("/__test_results", { method: "POST", body: JSON.stringify(payload) }).catch(() => {});
  document.title = "TEST DONE";
}

async function selfTest(model) {
  const cases = [];
  for (const text of EXAMPLES) {
    const now = indiaNow();
    const r = await infer([{ role: "user", content: text }], "Delhi");
    cases.push({ text, now, result: r });
  }
  await report({ ok: true, model: model.id, timings, cross_origin_isolated: self.crossOriginIsolated,
                 user_agent: navigator.userAgent, cases });
}

// ---- wiring ----
for (const m of cfg.models) {
  const o = document.createElement("option");
  o.value = m.id;
  o.textContent = `${m.label} (${m.size_mb} MB)`;
  $("model-select").appendChild(o);
}
$("model-select").value = params.get("model") || cfg.default;
$("form").addEventListener("submit", (e) => { e.preventDefault(); const t = $("input").value; $("input").value = ""; send(t); });
$("reset").addEventListener("click", () => { history = []; $("log").innerHTML = '<div class="empty">New conversation.</div>'; });
$("start").addEventListener("click", start);
$("repo-link").href = cfg.repo;
if (Object.keys(ANSWERS).length) {
  $("log-hint").textContent = "Click an example below to see an answer the model gave in this page, "
    + "or load the model to run your own requests.";
}
for (const ex of EXAMPLES) {
  const b = document.createElement("button");
  b.type = "button"; b.className = "chip"; b.textContent = ex; b.disabled = !(ex in ANSWERS);
  b.addEventListener("click", () => send(ex));
  $("chips").appendChild(b);
}

setStatus("Loading the validation code (Python in WebAssembly)…");
try {
  await loadPython();
  const m = cfg.models.find((x) => x.id === $("model-select").value) || cfg.models[0];
  setStatus("Ready to load the model.",
            `It downloads once (${m.size_mb} MB) and is cached by your browser. A laptop or desktop works best.`);
  $("start").disabled = false;
  if (TEST) await start();
} catch (e) {
  setStatus("Could not load the validation code.", String(e.message || e));
  if (TEST) await report({ ok: false, error: String(e.stack || e) });
}
