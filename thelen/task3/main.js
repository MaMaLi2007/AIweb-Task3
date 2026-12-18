// Classic script (no type="module"), so the page also works when opened via file://.
// transformers.js is loaded on demand from the CDN with a dynamic import().
const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

const MODELS = {
  "sentiment-analysis": "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
  "zero-shot-classification": "Xenova/distilbert-base-uncased-mnli",
};

// --- DOM ---
const $ = (sel) => document.querySelector(sel);
const form = $("#form");
const taskSelect = $("#task");
const loadButton = $("#load");
const runButton = $("#run");
const textInput = $("#text");
const labelsInput = $("#labels");
const progressBar = $("#progress");
const statusEl = $("#status");
const resultsEl = $("#results");

// --- State ---
const state = {
  status: "idle", // idle | loading | ready | running | error
  message: "Press “Load model”.",
  progress: 0,
  results: [],
};
let classifier = null;

// --- Render: UI = f(state) ---
function render() {
  statusEl.textContent = state.message;
  progressBar.style.width = `${state.progress}%`;
  loadButton.disabled = state.status === "loading";
  runButton.disabled = state.status !== "ready";
  labelsInput.hidden = taskSelect.value !== "zero-shot-classification";

  resultsEl.replaceChildren(
    ...state.results.map(({ label, score }) => {
      const li = document.createElement("li");
      const name = document.createElement("span");
      name.textContent = label; // textContent: model output is untrusted
      const meter = document.createElement("div");
      meter.className = "meter";
      meter.innerHTML = `<div style="width:${score * 100}%"></div>`;
      const value = document.createElement("span");
      value.className = "score";
      value.textContent = `${(score * 100).toFixed(1)}%`;
      li.append(name, meter, value);
      return li;
    })
  );
}

function setState(changes) {
  Object.assign(state, changes);
  render();
}

// --- Load the model once ---
async function loadModel() {
  const task = taskSelect.value;
  const model = MODELS[task];
  setState({ status: "loading", message: `Loading ${model} …`, progress: 0, results: [] });

  try {
    const t0 = performance.now();
    const { pipeline } = await import(TRANSFORMERS_URL);
    classifier = await pipeline(task, model, {
      progress_callback: (p) => {
        if (p.status === "progress_total") setState({ progress: p.progress });
      },
    });
    const seconds = ((performance.now() - t0) / 1000).toFixed(1);
    setState({ status: "ready", message: `Ready: ${model} (${seconds} s)`, progress: 100 });
  } catch (err) {
    console.error(err);
    setState({ status: "error", message: `Error: ${err.message}` });
  }
}

// --- Run inference ---
async function classify(event) {
  event.preventDefault();
  const text = textInput.value.trim();
  if (!text || !classifier) return;

  setState({ status: "running", message: "Running …" });
  try {
    const t0 = performance.now();
    let results;
    if (taskSelect.value === "sentiment-analysis") {
      results = await classifier(text, { top_k: 2 });
    } else {
      const labels = labelsInput.value.split(",").map((l) => l.trim()).filter(Boolean);
      const out = await classifier(text, labels);
      results = out.labels.map((label, i) => ({ label, score: out.scores[i] }));
    }
    const ms = Math.round(performance.now() - t0);
    setState({ status: "ready", message: `Done in ${ms} ms, computed locally.`, results });
  } catch (err) {
    console.error(err);
    setState({ status: "error", message: `Error: ${err.message}` });
  }
}

// --- Events ---
loadButton.addEventListener("click", loadModel);
form.addEventListener("submit", classify);
taskSelect.addEventListener("change", () => {
  classifier = null;
  setState({ status: "idle", message: "Task changed: press “Load model”.", progress: 0, results: [] });
});

render();
