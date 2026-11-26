// Tunisian plate reader: page logic. No framework; the server does all the vision work.

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};

const state = {
  mode: "image",
  settings: {},
  input: null,          // {file} or {sample}
  result: null,
  selected: null,       // vehicle id shown in the pipeline strip
  view: "result",       // "result" or "ba" (each image before and after the steps)
  stage: null,          // before/after stage the user picked: "photo", "vehicle" or "plate"
  job: null,            // video job id
  poll: null,
  camera: null,         // {stream, ws, busy, frames, t0}
  modelByMode: null,    // default vehicle detector per mode, from /api/info
  modelPicked: false,   // true once the user chose a detector themselves
};

const CLASS_NAMES = { car: "Car", truck: "Truck", bus: "Bus", motorcycle: "Motorcycle" };
const pct = (x) => (x == null ? "" : `${Math.round(x * 100)}%`);

// ---------- plate badge ----------
function plateBadge(parts, status, small = false) {
  const plate = el("span", "plate" + (status === "valid" ? "" : " unread") + (small ? " small" : ""));
  plate.append(el("span", "", parts.left));
  if (parts.word) plate.append(el("span", "ar", parts.word));
  if (parts.right) plate.append(el("span", parts.right.match(/\d/) ? "" : "ar", parts.right));
  plate.setAttribute("lang", "ar-TN");
  plate.setAttribute("aria-label", status === "valid" ? `Plate ${parts.left} ${parts.word || ""} ${parts.right}` : `Unrecognised reading ${parts.left}`);
  return plate;
}

function statusText(status) {
  if (status === "valid") return el("span", "status-ok", "Valid Tunisian format");
  if (status === "invalid_format") return el("span", "status-bad", "Format not recognised");
  return el("span", "status-bad", "Nothing readable");
}

// ---------- settings ----------
function readSettings() {
  const s = {};
  document.querySelectorAll("[data-setting]").forEach((input) => {
    s[input.dataset.setting] = input.type === "checkbox" ? input.checked : input.tagName === "SELECT" ? input.value : parseFloat(input.value);
  });
  $("vehicle_conf_out").textContent = s.vehicle_conf.toFixed(2);
  $("plate_conf_out").textContent = s.plate_conf.toFixed(2);
  state.settings = s;
  return s;
}

function applySettings(defaults) {
  document.querySelectorAll("[data-setting]").forEach((input) => {
    const v = defaults[input.dataset.setting];
    if (input.type === "checkbox") input.checked = Boolean(v);
    else input.value = v;
  });
  readSettings();
}

let rerunTimer = null;
function onSettingsChanged() {
  readSettings();
  if (state.mode === "image" && state.input) {
    clearTimeout(rerunTimer);
    rerunTimer = setTimeout(() => analyseImage(state.input), 250);
  }
  if (state.mode === "camera" && state.camera?.ws?.readyState === 1) {
    state.camera.ws.send(JSON.stringify({ settings: state.settings }));
  }
}

// ---------- modes ----------
function setMode(mode) {
  if (!["image", "video", "camera", "results"].includes(mode)) mode = "image";
  if (state.mode === "camera" && mode !== "camera") stopCamera();
  state.mode = mode;
  document.querySelectorAll(".modes a").forEach((a) => {
    if (a.dataset.mode === mode) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  $("workspace").hidden = mode === "results";
  $("results").hidden = mode !== "results";
  if (mode === "results") return loadResults();

  const titles = {
    image: ["Drop a photo of a car", "The reader finds each vehicle, then its plate, then reads the plate."],
    video: ["Drop a video of traffic", "Every frame is processed; each vehicle keeps one reading, voted over the frames it appears in."],
    camera: ["Read plates from your camera", "Hold a plate or a photo of a car in front of the camera."],
  };
  $("drop-title").textContent = titles[mode][0];
  $("drop-help").textContent = titles[mode][1];
  $("file").accept = mode === "video" ? "video/*" : "image/*,video/*";
  $("samples").hidden = mode !== "image";
  $("compare-toggle").closest("label").hidden = mode !== "image";
  if (state.modelByMode && !state.modelPicked) {
    $("vehicle-model").value = state.modelByMode[mode] || $("vehicle-model").value;
    readSettings();
  }
  showEmpty(mode === "camera");
}

function showEmpty(camera = false) {
  $("drop").hidden = camera;
  $("frame").hidden = true;
  $("compare").hidden = true;
  $("view-bar").hidden = true;
  $("ba").hidden = true;
  $("live").hidden = !camera;
  $("camera-start").hidden = !camera;
  $("camera-canvas").hidden = true;
  $("video-stream").hidden = true;
  $("progress").hidden = true;
  $("stop").hidden = true;
  $("download").hidden = true;
  $("live-status").textContent = camera ? "The camera stays on this computer; frames are sent only to the local reader." : "";
  $("pipeline").hidden = true;
  $("error").hidden = true;
  renderReadings([]);
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}

// ---------- image ----------
async function analyseImage(input) {
  state.input = input;
  const form = new FormData();
  if (input.file) form.append("file", input.file);
  else form.append("sample_id", input.sample);
  form.append("settings", JSON.stringify(readSettings()));
  form.append("compare", $("compare-toggle").checked ? "true" : "false");
  $("workspace").classList.add("busy");
  $("error").hidden = true;
  try {
    const response = await fetch("/api/image", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "The image could not be processed.");
    state.result = data;
    renderImageResult(data);
  } catch (err) {
    showError(err.message);
  } finally {
    $("workspace").classList.remove("busy");
  }
}

function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

function renderImageResult(data) {
  $("drop").hidden = true;
  const comparing = Boolean(data.baseline);
  $("view-bar").hidden = false;
  showView();
  if (comparing) {
    $("compare-off").src = data.baseline.annotated;
    $("compare-on").src = data.annotated;
  } else {
    $("frame-img").src = data.annotated;
  }
  const nPlates = data.vehicles.reduce((n, v) => n + v.plates.length, 0);
  const caption = $("frame-caption");
  caption.replaceChildren(
    el("span", "", `${data.vehicles.length} ${data.vehicles.length === 1 ? "vehicle" : "vehicles"}, ${nPlates} ${nPlates === 1 ? "plate" : "plates"}`),
    el("span", "", `${data.width} × ${data.height} px, ${Math.round(data.timings.total)} ms`),
  );

  const items = data.vehicles.map((v) => {
    let baseline;
    if (comparing) {
      const match = data.baseline.vehicles.map((b) => [iou(b.bbox, v.bbox), b]).sort((a, b) => b[0] - a[0])[0];
      baseline = match && match[0] > 0.5 ? match[1] : null;
    }
    return { vehicle: v, plate: v.plates[0], baseline, compared: comparing };
  });
  renderReadings(items);
  const first = data.vehicles.find((v) => v.plates.length) || data.vehicles[0];
  selectVehicle(first ? first.id : null, true);
}

function renderReadings(items, live = false) {
  const list = $("readings");
  list.replaceChildren();
  $("readings-empty").hidden = items.length > 0;
  for (const item of items) {
    const li = el("li", "reading");
    li.tabIndex = 0;
    li.setAttribute("role", "option");
    if (item.plate) li.append(plateBadge(item.plate.parts, item.plate.status));
    else li.append(el("span", "no-plate", "No plate found"));
    const meta = el("div", "reading-meta");
    meta.append(el("span", "", `${CLASS_NAMES[item.vehicle.class] || item.vehicle.class}${item.vehicle.track_id != null ? ` #${item.vehicle.track_id}` : ""}`));
    if (item.plate) {
      meta.append(statusText(item.plate.status));
      if (item.plate.ocr_conf != null) meta.append(el("span", "", `reading ${pct(item.plate.ocr_conf)}`));
      if (item.reads) meta.append(el("span", "", `${item.reads} ${item.reads === 1 ? "read" : "reads"}, ${pct(item.agreement)} agree`));
    }
    li.append(meta);
    if (item.compared) {
      const line = el("div", "reading-baseline");
      const bp = item.baseline?.plates[0];
      line.append("Every step off: ");
      line.append(el("strong", "", bp ? bp.text || bp.raw || "unreadable" : "no plate found"));
      li.append(line);
    }
    if (!live) {
      li.dataset.vehicle = item.vehicle.id;
      li.addEventListener("click", () => selectVehicle(item.vehicle.id));
      li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectVehicle(item.vehicle.id); } });
    }
    list.append(li);
  }
}

function stepFigure(src, caption) {
  const fig = el("figure", "step-img");
  const img = el("img");
  img.src = src;
  img.alt = caption;
  fig.append(img, el("figcaption", "", caption));
  return fig;
}

function selectVehicle(id, reveal = false) {
  state.selected = id;
  document.querySelectorAll(".reading").forEach((li) => li.setAttribute("aria-selected", String(li.dataset.vehicle === String(id))));
  const data = state.result;
  const v = data?.vehicles.find((x) => x.id === id);
  if (!v) { $("pipeline").hidden = true; return; }
  const p = v.plates[0];
  const steps = $("pipeline-steps");
  steps.replaceChildren();
  steps.classList.remove("reveal");

  const s1 = el("li"); s1.append(el("div", "step-head", "Photo"));
  s1.append(stepFigure(data.original, "as received"));
  if (data.enhanced) s1.append(stepFigure(data.enhanced, "cleaned up"));
  const s2 = el("li"); s2.append(el("div", "step-head", "Vehicle"));
  s2.append(stepFigure(v.crop, `${CLASS_NAMES[v.class]}, ${pct(v.conf)} sure`));
  if (v.enhanced_crop) s2.append(stepFigure(v.enhanced_crop, "enhanced for plate search"));
  const s3 = el("li"); s3.append(el("div", "step-head", "Plate"));
  const s4 = el("li"); s4.append(el("div", "step-head", "What the reader sees"));
  const s5 = el("li"); s5.append(el("div", "step-head", "Reading"));
  if (p) {
    s3.append(stepFigure(p.crop, `found, ${pct(p.det_conf)} sure`));
    const changes = [data.settings.plate_deskew && "straightened", data.settings.plate_enhance && "enhanced"].filter(Boolean);
    s4.append(stepFigure(p.ocr_input, changes.length ? changes.join(" and ") : "plate as found"));
    s5.append(plateBadge(p.parts, p.status, true));
    s5.append(el("p", "step-note", `Model output ${p.raw || "(empty)"}`));
    const st = el("p", "step-note"); st.append(statusText(p.status)); s5.append(st);
  } else {
    s3.append(el("p", "step-note", "No plate found on this vehicle. Try a lower plate confidence or enhancing the vehicle."));
    s4.append(el("p", "step-note", "Nothing to read."));
    s5.append(el("p", "step-note", "No reading."));
  }
  steps.append(s1, s2, s3, s4, s5);
  if (reveal) requestAnimationFrame(() => steps.classList.add("reveal"));
  const t = data.timings;
  $("timings").textContent = `Time on this computer: photo clean-up ${Math.round(t.enhance)} ms, vehicles ${Math.round(t.vehicles)} ms, plates and reading ${Math.round(t.plates)} ms, total ${Math.round(t.total)} ms.`;
  $("pipeline").hidden = false;
  if (state.view === "ba") renderBeforeAfter();
}

// ---------- before and after the steps ----------
// Each stage shows the image as received next to what the next model is given once the steps are on.
const STAGES = {
  photo: { before: "as received", after: "cleaned up" },
  vehicle: { before: "as cut from the photo", after: "enhanced" },
  plate: { before: "as cut from the photo", after: "what the reader sees" },
};

function setView(view) {
  state.view = view;
  document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === view)));
  showView();
}

function showView() {
  const data = state.result;
  if (!data) return;
  const ba = state.view === "ba";
  $("frame").hidden = ba || Boolean(data.baseline);
  $("compare").hidden = ba || !data.baseline;
  $("ba").hidden = !ba;
  $("ba-stages").hidden = !ba;
  if (ba) renderBeforeAfter();
}

function stageImages(stage) {
  const data = state.result;
  const s = data.settings;
  const v = data.vehicles.find((x) => x.id === state.selected);
  const p = v?.plates[0];
  const others = data.vehicles.length > 1 ? " Pick another vehicle in the Plates list." : "";
  if (stage === "photo") {
    return {
      before: data.original, after: data.enhanced, changed: s.frame_enhance && Boolean(data.enhanced),
      note: s.frame_enhance
        ? "Clean up the photo is on. The vehicle detector looks at the cleaned photo; each vehicle is still cut from the photo as received."
        : "Clean up the photo is off, so the photo is not changed.",
    };
  }
  if (!v) return { note: "No vehicle was found in this photo." };
  if (stage === "vehicle") {
    return {
      before: v.crop, after: v.enhanced_crop, changed: s.vehicle_enhance && Boolean(v.enhanced_crop),
      note: (s.vehicle_enhance
        ? "Enhance each vehicle is on. The plate detector looks for the plate in the enhanced vehicle."
        : "Enhance each vehicle is off, so the vehicle is not changed.") + others,
    };
  }
  if (!p) return { note: `No plate was found on this vehicle.${others}` };
  const changes = [s.vehicle_enhance && "cut from the enhanced vehicle", s.plate_deskew && "straightened", s.plate_enhance && "enhanced"].filter(Boolean);
  const list = changes.length > 1 ? `${changes.slice(0, -1).join(", ")} and ${changes[changes.length - 1]}` : changes[0];
  return {
    before: p.crop_received || p.crop, after: p.ocr_input, changed: changes.length > 0,
    note: (changes.length
      ? `The reader reads the plate ${list}.`
      : "No step changes the plate: the reader reads it as cut from the photo.") + others,
  };
}

function defaultStage() {
  const s = state.result.settings;
  if (s.frame_enhance) return "photo";
  if (s.vehicle_enhance) return "vehicle";
  if (s.plate_enhance || s.plate_deskew) return "plate";
  return "photo";
}

function renderBeforeAfter() {
  if (!state.result) return;
  const stage = state.stage || defaultStage();
  document.querySelectorAll("[data-stage]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.stage === stage)));
  const info = stageImages(stage);
  const names = STAGES[stage];
  const same = !info.changed || !info.after;
  const view = $("ba-view");
  view.hidden = !info.before;
  view.classList.toggle("same", same);
  if (info.before) $("ba-before").src = info.before;
  if (same) $("ba-after").removeAttribute("src");
  else $("ba-after").src = info.after;
  $("ba-before").alt = `${stage} ${names.before}`;
  $("ba-after").alt = same ? "" : `${stage} ${names.after}`;
  $("ba-tag-before").textContent = same ? "No step changes this image" : `Before: ${names.before}`;
  $("ba-tag-after").textContent = `After: ${names.after}`;
  $("ba-note").textContent = info.note;
}

// ---------- video ----------
async function startVideo(file) {
  stopPolling();
  const form = new FormData();
  form.append("file", file);
  form.append("settings", JSON.stringify(readSettings()));
  $("drop").hidden = true;
  $("frame").hidden = true;
  $("compare").hidden = true;
  $("pipeline").hidden = true;
  $("error").hidden = true;
  $("live").hidden = false;
  $("camera-start").hidden = true;
  $("download").hidden = true;
  $("live-status").textContent = `Uploading ${file.name}`;
  try {
    const response = await fetch("/api/video", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "The video could not be uploaded.");
    state.job = data.job_id;
    $("video-stream").src = `/api/video/${data.job_id}/stream`;
    $("video-stream").hidden = false;
    $("progress").hidden = false;
    $("stop").hidden = false;
    state.poll = setInterval(pollVideo, 600);
  } catch (err) {
    showError(err.message);
  }
}

async function pollVideo() {
  if (!state.job) return;
  const response = await fetch(`/api/video/${state.job}/status`);
  if (!response.ok) return stopPolling();
  const s = await response.json();
  const share = s.total ? s.done / s.total : 0;
  $("progress-bar").style.width = `${Math.round(share * 100)}%`;
  const of = s.total ? ` of ${s.total}` : "";
  $("live-status").textContent = s.finished
    ? `Done: ${s.done} frames, a plate seen on ${s.tracks.length} ${s.tracks.length === 1 ? "vehicle" : "vehicles"}, ${s.fps} frames per second on this computer.`
    : `Frame ${s.done}${of}, ${s.fps} frames per second (video is ${s.video_fps} fps)`;
  // A vehicle can lose its track (occlusion, leaving the frame) and come back with a new id;
  // the same plate text means the same vehicle, so readings are merged by text.
  const byText = new Map();
  for (const t of s.tracks) {
    const g = byText.get(t.text) || { ...t, ids: [], reads: 0, agreeing: 0, confirmed: false };
    g.ids.push(t.track_id);
    g.reads += t.reads;
    g.agreeing += t.reads * t.agreement;
    g.confirmed = g.confirmed || t.confirmed;
    byText.set(t.text, g);
  }
  // Show Tunisian-format readings once the vote confirms them (3 exact reads, 70 %+ agreement over the
  // frames where the reading was seen; see alpr/vehicle/tracker.py).
  // Plates that never match a Tunisian format (e.g. foreign plates) are summarised in one line.
  const groups = [...byText.values()];
  const valid = groups.filter((g) => /^\d+ (TUN \d+|NT)$/.test(g.text));
  const others = groups.filter((g) => !valid.includes(g));
  const items = valid.map((g) => {
    const agreement = g.reads ? g.agreeing / g.reads : 0;
    return {
      vehicle: { class: g.vehicle_class, track_id: g.ids.join(", #") },
      plate: { parts: g.parts, status: "valid" },
      reads: g.reads, agreement, confirmed: g.confirmed,
    };
  });
  renderReadings(items.filter((i) => i.confirmed), true);
  const count = (n) => `${n} ${n === 1 ? "vehicle" : "vehicles"}`;
  const nWeak = items.filter((i) => !i.confirmed).length;
  const nOther = others.reduce((n, g) => n + g.ids.length, 0);
  const notes = [];
  if (nWeak) notes.push(`Reading not confirmed yet (reads do not agree enough): ${count(nWeak)}`);
  if (nOther) notes.push(`Plate seen but not a Tunisian format: ${count(nOther)}`);
  for (const text of notes) $("readings").append(el("li", "reading-summary", text));
  if (notes.length) $("readings-empty").hidden = true;
  if (s.error) showError(s.error);
  if (s.finished) {
    stopPolling();
    $("stop").hidden = true;
    if (s.download) {
      $("download").href = `/api/video/${state.job}/download`;
      $("download").hidden = false;
    }
  }
}

function stopPolling() {
  if (state.poll) clearInterval(state.poll);
  state.poll = null;
}

// ---------- camera ----------
async function startCamera() {
  $("error").hidden = true;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    const video = $("camera-video");
    video.srcObject = stream;
    await video.play();
    const wsUrl = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/camera`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    state.camera = { stream, ws, busy: false, frames: 0, t0: performance.now(), last: null };
    ws.onopen = () => { ws.send(JSON.stringify({ settings: readSettings() })); sendCameraFrame(); };
    ws.onmessage = (e) => { state.camera.busy = false; state.camera.last = JSON.parse(e.data); state.camera.frames += 1; drawCamera(); sendCameraFrame(); };
    ws.onerror = () => showError("The connection to the reader was lost. Reload the page and start the camera again.");
    $("camera-start").hidden = true;
    $("stop").hidden = false;
    $("camera-canvas").hidden = false;
    $("live-status").textContent = "Starting";
  } catch (err) {
    showError(`The camera could not start: ${err.message}. Allow camera access for this page, then try again.`);
  }
}

const grab = document.createElement("canvas");
function sendCameraFrame() {
  const cam = state.camera;
  if (!cam || cam.busy || cam.ws.readyState !== 1) return;
  const video = $("camera-video");
  if (!video.videoWidth) return setTimeout(sendCameraFrame, 100);
  grab.width = video.videoWidth;
  grab.height = video.videoHeight;
  grab.getContext("2d").drawImage(video, 0, 0);
  cam.busy = true;
  grab.toBlob((blob) => blob && cam.ws.readyState === 1 ? cam.ws.send(blob) : (cam.busy = false), "image/jpeg", 0.8);
}

function drawCamera() {
  const cam = state.camera;
  const video = $("camera-video");
  const canvas = $("camera-canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(video, 0, 0);
  const data = cam.last;
  const lw = Math.max(2, canvas.width / 500);
  ctx.lineWidth = lw;
  ctx.font = `600 ${Math.max(14, canvas.width / 55)}px Barlow, sans-serif`;
  const items = [];
  for (const v of data.vehicles) {
    ctx.strokeStyle = "#e8b90d";
    ctx.strokeRect(v.bbox[0], v.bbox[1], v.bbox[2] - v.bbox[0], v.bbox[3] - v.bbox[1]);
    for (const p of v.plates) {
      ctx.strokeStyle = p.status === "valid" ? "#2f7a4a" : "#b3261e";
      ctx.strokeRect(p.bbox[0], p.bbox[1], p.bbox[2] - p.bbox[0], p.bbox[3] - p.bbox[1]);
      // confirmed by the vote: black label (and listed); before that, the best reading so far on grey
      const label = p.stable_text || p.guess_text;
      if (label) {
        const w = ctx.measureText(label).width + 12;
        ctx.fillStyle = p.stable_text ? "#0a0a0a" : "#585858";
        ctx.fillRect(p.bbox[0], p.bbox[3] + 4, w, Math.max(22, canvas.width / 40));
        ctx.fillStyle = "#f4f4f2";
        ctx.fillText(label, p.bbox[0] + 6, p.bbox[3] + Math.max(19, canvas.width / 48));
      }
    }
    if (v.plates[0]?.stable_text) items.push({ vehicle: v, plate: v.plates[0] });
  }
  renderReadings(items, true);
  const secs = (performance.now() - cam.t0) / 1000;
  $("live-status").textContent = `${(cam.frames / secs).toFixed(1)} frames per second, ${Math.round(data.timings.total)} ms per frame on the reader`;
}

function stopCamera() {
  const cam = state.camera;
  if (!cam) return;
  cam.stream.getTracks().forEach((t) => t.stop());
  cam.ws.close();
  state.camera = null;
  $("camera-canvas").hidden = true;
  $("stop").hidden = true;
  $("camera-start").hidden = false;
  $("live-status").textContent = "Camera stopped.";
}

// ---------- results ----------
const fmt = (x, digits = 3) => (x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(digits));
const pc = (x) => (x == null || Number.isNaN(x) ? "–" : `${(x * 100).toFixed(1)} %`);

function table(headers, rows, numericFrom = 1) {
  const t = el("table");
  const head = el("tr");
  headers.forEach((h, i) => head.append(el("th", i >= numericFrom ? "num" : "", h)));
  t.append(head);
  for (const row of rows) {
    const tr = el("tr");
    row.forEach((cell, i) => {
      const td = el("td", i >= numericFrom ? "num" : "");
      if (cell && typeof cell === "object") { td.textContent = cell.text; if (cell.best) td.classList.add("best"); }
      else td.textContent = cell;
      tr.append(td);
    });
    t.append(tr);
  }
  return t;
}

async function loadResults() {
  const root = $("results-inner");
  const response = await fetch("/api/results");
  const r = await response.json();
  root.replaceChildren();
  const intro = el("header");
  intro.append(el("h1", "", "Measured results"));
  intro.append(el("p", "", "Every number below was measured on held-out data that the models never saw during training. The files behind them are in the experiments folder of the repository."));
  root.append(intro);

  const m1 = el("section", "model");
  m1.append(el("h2", "", "Model 1: vehicle detector"));
  if (r.vehicle) {
    const v = r.vehicle;
    m1.append(el("p", "", v.summary || ""));
    const row = (label, res) => {
      const size = (res.any_vehicle || res).per_size;
      return [label, fmt(res.mAP50), fmt(res.any_vehicle_AP50), fmt(size.small.mAP50), fmt(size.medium.mAP50),
        fmt(size.large.mAP50), pc(size.small.recall)];
    };
    const heads = ["Model", "4 classes mAP@0.5", "any vehicle AP@0.5", "small", "medium", "large", "recall small"];
    m1.append(table(heads, Object.entries(v.models).map(([name, res]) => row(name, res))));
    for (const [source, s] of Object.entries(v.sources || {})) {
      m1.append(el("h3", "", `${source === "ua_detrac" ? "Traffic cameras (UA-DETRAC test videos)" : "Photos (Open Images test)"}: ${s.images} images, ${s.objects} vehicles`));
      m1.append(table(heads, Object.entries(s.models).map(([name, res]) => row(name, res))));
    }
    m1.append(el("p", "note", "4 classes: a detection counts only with the right class (car, truck, bus, motorcycle). Any vehicle ignores the class: did the model find the vehicle? The size columns use any vehicle; small is under 32 × 32 pixels. Traffic-camera classes come from a larger teacher model, so trust the any-vehicle columns there."));
  } else {
    m1.append(el("p", "note", "Not measured yet."));
  }
  root.append(m1);

  const m2 = el("section", "model");
  m2.append(el("h2", "", "Model 2: plate detector"));
  if (r.plate_det) {
    const t = r.plate_det.test;
    m2.append(el("p", "", "YOLO11n fine-tuned on vehicle crops from Tunisian photos. Far vehicles are the same crops shrunk to 64–224 pixels."));
    m2.append(table(["Test set", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"], [
      ["Near vehicles", fmt(t.near.precision), fmt(t.near.recall), fmt(t.near.mAP50), fmt(t.near.mAP50_95)],
      ["Far, small vehicles", fmt(t.far_small.precision), fmt(t.far_small.recall), fmt(t.far_small.mAP50), fmt(t.far_small.mAP50_95)],
    ]));
  }
  root.append(m2);

  const m3 = el("section", "model");
  m3.append(el("h2", "", "Model 3: plate reader"));
  const ocr = r.ocr || {};
  if (ocr.mixed) {
    m3.append(el("p", "", `CRNN trained with CTC loss. Share of the ${ocr.mixed.test.plain.n} test plates read completely right, with the character error rate in brackets.`));
    const variants = ["plain", "enhanced", "rectified", "rectified+enhanced"];
    const labels = { real: "Real plates", synth: "Synthetic plates", mixed: "Real and synthetic" };
    const best = Math.max(...Object.values(ocr).filter(Boolean).flatMap((o) => variants.map((k) => o.test[k].exact)));
    const rows = Object.entries(ocr).filter(([, o]) => o).map(([mode, o]) => [labels[mode], ...variants.map((k) => ({ text: `${pc(o.test[k].exact)} (${pc(o.test[k].cer)})`, best: o.test[k].exact === best }))]);
    m3.append(table(["Trained on", "No change", "Enhanced", "Straightened", "Both"], rows));
    m3.append(el("p", "note", "One plate is 0.8 points, so gaps of 1 to 3 points are within noise. Neither change improved reading, so both are off by default."));
  }
  root.append(m3);

  if (r.ablation) {
    const a = r.ablation;
    const ab = el("section", "model");
    ab.append(el("h2", "", "With and without enhancement"));
    ab.append(el("p", "", "Same weights, same test images; only the step changes. Each test also runs on a dark and noisy copy of the images (30 % brightness plus noise)."));
    const conds = ["as recorded", "dark and noisy"];
    const fx = (off, on, f = (v) => pc(v)) => `${f(off)} → ${f(on)}`;
    const rows = [
      ["Clean up the photo", "Model 1: vehicles found (AP@0.5)",
        ...conds.map((c) => fx(a.frame_cleanup_vs_model1[c].off.AP50_any_vehicle, a.frame_cleanup_vs_model1[c].on.AP50_any_vehicle))],
      ["Enhance each vehicle", "Model 2: far plates (mAP@0.5)",
        ...conds.map((c) => fx(a.vehicle_enhancement_vs_model2[c].far.off.mAP50, a.vehicle_enhancement_vs_model2[c].far.on.mAP50))],
      ["Enhance plates", "Model 3: plates read fully right",
        ...conds.map((c) => fx(a.plate_steps_vs_model3[c].nothing.exact, a.plate_steps_vs_model3[c].enhance.exact))],
      ["Straighten plates", "Model 3: plates read fully right",
        ...conds.map((c) => fx(a.plate_steps_vs_model3[c].nothing.exact, a.plate_steps_vs_model3[c].straighten.exact))],
    ];
    ab.append(table(["Step", "Measured with", "As recorded: off → on", "Dark and noisy: off → on"], rows, 2));
    ab.append(el("p", "note", "On clean images the steps change little or cost a little; on dark, noisy images they recover part of the loss. That is why they are switches, off by default."));
    root.append(ab);
  }

  if (r.figures.length) {
    const figs = el("section", "model");
    figs.append(el("h2", "", "Figures"));
    const grid = el("div", "figures");
    for (const f of r.figures) {
      const fig = el("figure");
      const img = el("img"); img.src = f.url; img.alt = f.name; img.loading = "lazy";
      fig.append(img, el("figcaption", "", f.name));
      grid.append(fig);
    }
    figs.append(grid);
    root.append(figs);
  }
}

// ---------- files, drag and drop ----------
function handleFile(file) {
  if (!file) return;
  if (file.type.startsWith("video/")) {
    if (state.mode !== "video") { location.hash = "#video"; }
    startVideo(file);
  } else if (file.type.startsWith("image/")) {
    if (state.mode !== "image") { location.hash = "#image"; }
    analyseImage({ file });
  } else {
    showError("This file is neither an image nor a video. Use JPG, PNG, MP4, AVI or MOV.");
  }
}

function setupDrop() {
  const viewer = $("viewer");
  const drop = $("drop");
  viewer.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragging"); });
  viewer.addEventListener("dragleave", () => drop.classList.remove("dragging"));
  viewer.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("dragging");
    handleFile(e.dataTransfer.files[0]);
  });
  $("file").addEventListener("change", (e) => { handleFile(e.target.files[0]); e.target.value = ""; });
}

async function init() {
  setupDrop();
  document.querySelectorAll("[data-setting]").forEach((input) => input.addEventListener("input", onSettingsChanged));
  $("compare-toggle").addEventListener("change", () => state.input && state.mode === "image" && analyseImage(state.input));
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  document.querySelectorAll("[data-stage]").forEach((b) => b.addEventListener("click", () => { state.stage = b.dataset.stage; renderBeforeAfter(); }));
  $("ba-range").addEventListener("input", (e) => $("ba-view").style.setProperty("--pos", `${e.target.value}%`));
  $("stop").addEventListener("click", () => {
    if (state.mode === "camera") return stopCamera();
    if (state.job) fetch(`/api/video/${state.job}/stop`, { method: "POST" });
  });
  $("camera-start").addEventListener("click", startCamera);
  window.addEventListener("hashchange", () => setMode(location.hash.slice(1)));
  setMode(location.hash.slice(1) || "image");

  try {
    const info = await (await fetch("/api/info")).json();
    const select = $("vehicle-model");
    for (const m of info.vehicle_models) {
      const option = el("option", "", m.label);
      option.value = m.key;
      select.append(option);
    }
    applySettings(info.defaults);
    state.modelByMode = info.vehicle_model_by_mode;
    if (state.modelByMode[state.mode]) { select.value = state.modelByMode[state.mode]; readSettings(); }
    select.addEventListener("change", () => { state.modelPicked = true; });
    $("device").textContent = `Running on ${info.device}`;
    const samples = $("samples");
    if (info.samples.length) {
      samples.append("or try");
      info.samples.forEach((s, i) => {
        const b = el("button", "button small", `Sample ${i + 1}`);
        b.type = "button";
        b.addEventListener("click", () => analyseImage({ sample: s.id }));
        samples.append(b);
      });
    }
  } catch {
    $("device").textContent = "The reader is not responding. Start it with: python -m alpr.ui";
  }
}

init();
