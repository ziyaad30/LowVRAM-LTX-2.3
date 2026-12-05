const byId = (id) => document.getElementById(id);

const INPUT_STORAGE_KEY = "ltx23-gemma-cache-test:last-inputs:v1";
const PERSISTED_INPUTS = [
  "prompt", "steps", "duration", "fps", "frames", "width", "height", "seed",
  "gguf_path", "gemma_model_path", "connector_path",
  "video_vae_path", "audio_vae_path",
  "i2v-prompt", "i2v-strength", "i2v-steps", "i2v-duration", "i2v-fps",
  "i2v-frames", "i2v-width", "i2v-height", "i2v-seed",
];

function saveLastInputs() {
  try {
    const values = {};
    for (const id of PERSISTED_INPUTS) {
      const element = byId(id);
      if (element) values[id] = element.value;
    }
    localStorage.setItem(INPUT_STORAGE_KEY, JSON.stringify(values));
  } catch (error) {
    // Storage may be disabled or full; generation should still work.
  }
}

function restoreLastInputs() {
  try {
    const saved = JSON.parse(localStorage.getItem(INPUT_STORAGE_KEY) || "{}");
    for (const id of PERSISTED_INPUTS) {
      const element = byId(id);
      if (element && Object.prototype.hasOwnProperty.call(saved, id)) {
        element.value = saved[id];
      }
    }
    updateFrameEstimate();
    updateFrameEstimate("i2v-");
  } catch (error) {
    // Ignore invalid or unavailable browser storage.
  }
}

function updateFrameEstimate(prefix = "") {
  const duration = Number(byId(prefix + "duration").value);
  const fps = Number(byId(prefix + "fps").value);
  if (!Number.isFinite(duration) || duration <= 0 || !Number.isFinite(fps) || fps <= 0) return;
  const intervals = Math.max(1, Math.floor((duration * fps / 8) + 0.5));
  const frames = intervals * 8 + 1;
  const actualDuration = (frames - 1) / fps;
  byId(prefix + "frames").value = frames;
  byId(prefix + "duration-estimate").textContent = "Actual duration: " + actualDuration.toFixed(2) + " s · " + frames + " frames";
}

async function updateSystemMonitor() {
  try {
    const response = await fetch("/api/system", {cache: "no-store"});
    if (!response.ok) throw new Error("Telemetry unavailable");
    const data = await response.json();
    const gpu = data.gpu;
    byId("gpu-usage").textContent = gpu && gpu.available
      ? `${(gpu.used_mb / 1024).toFixed(1)} / ${(gpu.total_mb / 1024).toFixed(1)} GB`
      : "Unavailable";
    byId("ram-usage").textContent =
      `${(data.ram.used_mb / 1024).toFixed(1)} / ${(data.ram.total_mb / 1024).toFixed(1)} GB`;
    byId("cpu-usage").textContent = `${Math.round(data.cpu_percent)}%`;
    byId("gpu-usage").title = gpu && gpu.error ? gpu.error : "NVIDIA GPU memory usage";
  } catch (error) {
    byId("gpu-usage").textContent = "—";
    byId("ram-usage").textContent = "—";
    byId("cpu-usage").textContent = "—";
  }
}

function addLog(message, kind = "") {
  const entry = document.createElement("div");
  entry.className = `log-entry ${kind}`.trim();
  entry.textContent = message;
  byId("activity-log").prepend(entry);
}

function setProgress(percent, label) {
  const value = Math.max(0, Math.min(100, Number(percent) || 0));
  byId("progress-bar").style.width = `${value}%`;
  byId("progress-value").textContent = `${Math.round(value)}%`;
  if (label) byId("progress-label").textContent = label;
}

function formatElapsed(value) {
  if (value === null || value === undefined || value === "") return "—";
  const seconds = typeof value === "number" ? value : Number.parseFloat(String(value));
  if (!Number.isFinite(seconds) || seconds < 0) return String(value);
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remainder = total % 60;
  return [hours, minutes, remainder].map(part => String(part).padStart(2, "0")).join(":");
}

function showJobResult(result) {
  if (result && result.video_url) {
    byId("result-video").src = result.video_url;
    byId("result-video").hidden = false;
    byId("video-empty").hidden = true;
  }
}

let etaSamplingStartedAt = false;

function formatETA(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "Calculating…";
  const total = Math.max(1, Math.round(seconds));
  if (total < 60) return "~" + total + " sec";
  const minutes = Math.floor(total / 60), remainder = total % 60;
  if (minutes < 60) return "~" + minutes + " min" + (remainder ? " " + remainder + " sec" : "");
  const hours = Math.floor(minutes / 60), mins = minutes % 60;
  return "~" + hours + " hr" + (mins ? " " + mins + " min" : "");
}

function resetETA() {
  etaSamplingStartedAt = false;
  byId("metric-eta").textContent = "Preparing…";
}

function updateETA(progress) {
  if (progress.eta_phase === "sampling") {
    etaSamplingStartedAt = true;
    const estimate = progress.eta_seconds;
    byId("metric-eta").textContent = Number.isFinite(estimate)
      ? (estimate <= 0 ? "Finalizing…" : formatETA(estimate))
      : "Calculating…";
  } else if (etaSamplingStartedAt || Number(progress.percent) >= 84) {
    byId("metric-eta").textContent = "Finalizing…";
  } else {
    byId("metric-eta").textContent = "Preparing…";
  }
}

function applyJobProgress(progress) {
  if (!progress) return;
  setProgress(progress.percent, progress.label);
  if (progress.step) byId("metric-step").textContent = progress.step;
  if (progress.block) byId("metric-block").textContent = progress.block;
  if (progress.elapsed !== undefined && progress.elapsed !== null) byId("metric-time").textContent = formatElapsed(progress.elapsed);
  updateETA(progress);
}

function watchExistingJob(jobId) {
  window.activeJobId = jobId;
  byId("generate").disabled = true;
  byId("i2v-generate").disabled = true;
  byId("cancel").disabled = false;
  byId("i2v-cancel").disabled = false;
  byId("job-state").textContent = "RUNNING";
  addLog("Connected to a generation already running in another browser session.");

  const poll = async () => {
    try {
      const response = await fetch(`/api/jobs/${jobId}`, {cache: "no-store"});
      if (!response.ok) throw new Error("Active generation is no longer available.");
      const job = await response.json();
      byId("job-state").textContent = job.status.toUpperCase();
      applyJobProgress(job.progress);
      if (job.status === "completed") {
        setProgress(100, "Generation complete");
        byId("metric-eta").textContent = "Complete";
        showJobResult(job.result);
        addLog("Generation completed.", "success");
        setJobControls(false);
        window.clearInterval(window.activeJobPoll);
        window.activeJobPoll = null;
      } else if (job.status === "failed" || job.status === "cancelled") {
        addLog(job.error || (job.status === "cancelled" ? "Generation cancelled." : "Generation failed."), job.status === "failed" ? "error" : "muted");
        setJobControls(false);
        window.clearInterval(window.activeJobPoll);
        window.activeJobPoll = null;
      }
    } catch (error) {
      addLog(error.message, "error");
      setJobControls(false);
      window.clearInterval(window.activeJobPoll);
      window.activeJobPoll = null;
    }
  };

  if (window.activeJobPoll) window.clearInterval(window.activeJobPoll);
  poll();
  window.activeJobPoll = window.setInterval(poll, 1000);
}

async function loadStatus() {
  const response = await fetch("/api/status");
  const data = await response.json();
  const pill = byId("engine-status");
  pill.textContent = data.engine_ready ? "Engine ready" : "UI ready · engine pending";
  pill.className = `status-pill ${data.engine_ready ? "status-ready" : "status-idle"}`;
  byId("engine-message").textContent = data.engine_message;
  const cache = data.conditioning_cache || {};
  const cacheLabel = cache.entries
    ? cache.entries + " entries · " + cache.memory_mb + " MB · " + cache.hits + " hits"
    : "Empty";
  byId("prompt-cache-usage").textContent = cacheLabel;
  byId("prompt-cache-usage").title =
    (cache.misses || 0) + " misses · max " + (cache.max_entries || 4) + " entries / " +
    (cache.max_memory_mb || 256) + " MB · " + (cache.storage || "RAM only");
  window.engineReady = Boolean(data.engine_ready);
  window.activeJobBusy = Boolean(data.active_job);
  byId("generate").disabled = !window.engineReady || window.activeJobBusy;
  byId("i2v-generate").disabled = !window.engineReady || window.activeJobBusy;
  Object.entries(data.settings || {}).forEach(([key, value]) => {
    if (byId(key)) byId(key).value = value;
  });
  if (data.active_job) {
    watchExistingJob(data.active_job.id);
    byId("job-state").textContent = data.active_job.status.toUpperCase();
    applyJobProgress(data.active_job.progress);
  }
}

async function saveSettings() {
  const keys = [
    "gguf_path", "gemma_model_path",
    "connector_path", "video_vae_path", "audio_vae_path",
  ];
  const settings = Object.fromEntries(keys.map((key) => [key, byId(key).value.trim()]));
  const response = await fetch("/api/settings", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(settings),
  });
  const data = await response.json();
  byId("settings-message").textContent = data.saved ? "Paths saved locally." : "Could not save paths.";
}

function setJobControls(running) {
  window.activeJobBusy = running;
  byId("generate").disabled = running || !window.engineReady;
  byId("i2v-generate").disabled = running || !window.engineReady;
  byId("cancel").disabled = !running;
  byId("i2v-cancel").disabled = !running;
}

function selectMode(mode) {
  const i2v = mode === "i2v";
  byId("tab-t2v").classList.toggle("active", !i2v);
  byId("tab-i2v").classList.toggle("active", i2v);
  byId("tab-t2v").setAttribute("aria-selected", String(!i2v));
  byId("tab-i2v").setAttribute("aria-selected", String(i2v));
  byId("t2v-tab-panel").hidden = i2v;
  byId("i2v-tab-panel").hidden = !i2v;
  try { localStorage.setItem("ltx2-gemma-cache-test:mode", mode); } catch (error) {}
}

async function uploadReferenceImage(file) {
  if (!file) return;
  const previewUrl = URL.createObjectURL(file);
  byId("i2v-image-preview").src = previewUrl;
  byId("i2v-image-preview-wrap").hidden = false;
  byId("i2v-image-name").textContent = file.name;
  window.i2vImagePath = null;
  byId("i2v-generate").disabled = true;
  const form = new FormData();
  form.append("image", file);
  try {
    const response = await fetch("/api/upload-image", {method: "POST", body: form});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Image upload failed.");
    window.i2vImagePath = data.image_path;
    byId("i2v-generate").disabled = !window.engineReady || window.activeJobBusy;
    addLog("Reference image uploaded: " + file.name, "success");
  } catch (error) {
    addLog(error.message, "error");
    byId("i2v-image-name").textContent = error.message;
  }
}

async function startGeneration(mode = "t2v") {
  const prefix = mode === "i2v" ? "i2v-" : "";
  if (mode === "i2v" && !window.i2vImagePath) {
    addLog("Upload a reference image before starting I2V.", "error");
    return;
  }
  const payload = {
    mode: mode,
    prompt: byId(prefix + "prompt").value.trim(),
    steps: Number(byId(prefix + "steps").value),
    frame_rate: Number(byId(prefix + "fps").value),
    duration_seconds: Number(byId(prefix + "duration").value),
    width: Number(byId(prefix + "width").value),
    height: Number(byId(prefix + "height").value),
    frames: Number(byId(prefix + "frames").value),
    seed: Number(byId(prefix + "seed").value)
  };
  if (mode === "i2v") {
    payload.image_path = window.i2vImagePath;
    payload.strength = Number(byId("i2v-strength").value);
  }
  const response = await fetch("/api/generate", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)
  });
  const data = await response.json();
  if (!response.ok) { addLog(data.error || "Generation could not start.", "error"); return; }
  window.activeJobId = data.job_id;
  setJobControls(true);
  resetETA();
  byId("metric-step").textContent = "—";
  byId("metric-block").textContent = "—";
  byId("metric-time").textContent = "—";
  byId("job-state").textContent = "QUEUED";
  setProgress(0, "Starting generation");
  addLog((mode === "i2v" ? "Image-to-video" : "Text-to-video") + " queued · " + data.job_id.slice(0, 8));
  const events = new EventSource("/api/jobs/" + data.job_id + "/events");
  events.onmessage = (message) => {
    const event = JSON.parse(message.data);
    if (event.type === "status") {
      byId("job-state").textContent = event.status.toUpperCase();
      addLog("Job " + event.status);
    } else if (event.type === "progress") {
      setProgress(event.percent, event.label);
      if (event.step) byId("metric-step").textContent = event.step;
      if (event.block) byId("metric-block").textContent = event.block;
      if (event.elapsed !== undefined && event.elapsed !== null) byId("metric-time").textContent = formatElapsed(event.elapsed);
      updateETA(event);
      if (event.message) addLog(event.message);
    } else if (event.type === "complete") {
      byId("job-state").textContent = "COMPLETE";
      setProgress(100, "Generation complete");
      byId("metric-eta").textContent = "Complete";
      showJobResult(event.result);
      if (event.result.audio_url) { byId("result-audio").src = event.result.audio_url; byId("result-audio").hidden = false; }
      addLog("Generation completed.", "success");
      events.close();
      setJobControls(false);
      loadStatus().catch(() => {});
      
    } else if (event.type === "cancelled") {
      byId("job-state").textContent = "CANCELLED";
      byId("metric-eta").textContent = "Stopped";
      addLog("Generation interrupted. GPU staging memory released.", "muted");
      events.close();
      setJobControls(false);
      
    } else if (event.type === "error") {
      byId("job-state").textContent = "FAILED";
      byId("metric-eta").textContent = "Unavailable";
      addLog(event.error, "error");
      events.close();
      setJobControls(false);
      
    }
  };
  events.onerror = () => { events.close(); setJobControls(false); };
}

async function cancelGeneration() {
  const jobId = window.activeJobId;
  if (!jobId) return;
  byId("cancel").disabled = true;
  byId("i2v-cancel").disabled = true;
  addLog("Stop requested. Waiting for the current transformer block to finish...");
  await fetch(`/api/jobs/${jobId}/cancel`, {method: "POST"});
}

byId("cancel").addEventListener("click", cancelGeneration);
byId("i2v-cancel").addEventListener("click", cancelGeneration);
byId("generate").addEventListener("click", () => startGeneration("t2v"));
byId("i2v-generate").addEventListener("click", () => startGeneration("i2v"));
byId("tab-t2v").addEventListener("click", () => selectMode("t2v"));
byId("tab-i2v").addEventListener("click", () => selectMode("i2v"));
byId("i2v-image").addEventListener("change", (event) => uploadReferenceImage(event.target.files[0]));
byId("save-settings").addEventListener("click", saveSettings);
for (const prefix of ["", "i2v-"]) {
  byId(prefix + "duration").addEventListener("input", () => { updateFrameEstimate(prefix); saveLastInputs(); });
  byId(prefix + "fps").addEventListener("input", () => { updateFrameEstimate(prefix); saveLastInputs(); });
}
for (const id of PERSISTED_INPUTS) {
  const element = byId(id);
  if (element && id !== "duration" && id !== "fps") {
    element.addEventListener("input", saveLastInputs);
    element.addEventListener("change", saveLastInputs);
  }
}
updateFrameEstimate();
updateFrameEstimate("i2v-");
try { selectMode(localStorage.getItem("ltx2-gemma-cache-test:mode") || "t2v"); } catch (error) { selectMode("t2v"); }
loadStatus()
  .then(restoreLastInputs)
  .catch((error) => {
    restoreLastInputs();
    addLog(error.message, "error");
  });
updateSystemMonitor();
window.setInterval(updateSystemMonitor, 1000);
