"use strict";

const byId = (id) => document.getElementById(id);
const camera = byId("camera");
const sampleVideo = byId("sample-video");
const viewfinder = byId("viewfinder");
const canvas = byId("landmarks");
const context = canvas.getContext("2d");
const capture = document.createElement("canvas");
const captureContext = capture.getContext("2d");
const cameraButton = byId("camera-button");
const sampleButton = byId("sample-button");
const showPoints = byId("show-points");
const modeButtons = [...document.querySelectorAll("[data-mode]")];
const connections = [
  [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12],
  [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17],
];
const modes = {
  signs: {
    title: ["Give gestures", "a voice."],
    description: "Translate individual ASL signs into words, then hear your phrase spoken aloud.",
    labels: ["Hello", "Thank You", "I Love You", "Yes", "No", "Help"],
    symbols: ["✋", "✦", "♥", "✓", "−", "+"],
    name: "ASL",
    item: "sign",
  },
  gestures: {
    title: ["See what your", "hand says."],
    description: "Watch the model track your hand and classify five familiar gestures in real time.",
    labels: ["Fist", "Open Palm", "Peace", "Thumbs Up", "Pointing"],
    symbols: ["✊", "✋", "✌", "👍", "☝"],
    name: "Gestures",
    item: "gesture",
  },
};

let mode = "signs";
let state = "idle";
let hasSignSample = false;
let stream;
let task;
let liveUrl;
let lastPoints = [];
let pointSize = [640, 360];
let candidate;
let heldFrames = 0;
let lastCommitted;
const phrase = [];

function buttonLabel(button, label, icon) {
  button.querySelector("span").textContent = label;
  button.querySelector("use").setAttribute("href", "#icon-" + icon);
}

function setError(message = "") {
  const error = byId("camera-error");
  error.textContent = message;
  error.hidden = !message;
}

function setState(next) {
  state = next;
  viewfinder.dataset.state = next;
  const starting = next === "starting";
  const live = next === "live";
  const sample = next === "sample";
  byId("camera-state").textContent = { idle: "Standby", starting: "Connecting", live: "Live", sample: "Sample" }[next];
  byId("viewfinder-hint").textContent = {
    idle: "Start your camera or play a sample",
    starting: "Waiting for camera access…",
    live: "Keep one hand in the frame",
    sample: mode === "signs" ? "Recorded ASL sample" : "Recorded gesture landmarks",
  }[next];
  const cameraLabel = live ? "Stop camera" : starting ? "Cancel" : "Start camera";
  buttonLabel(cameraButton, cameraLabel, live || starting ? "stop" : "camera");
  const sampleLabel = mode === "signs" && !hasSignSample ? "Try gesture sample" : "Play sample";
  buttonLabel(sampleButton, sample ? "End sample" : sampleLabel, sample ? "stop" : "play");
}

function resetHold() {
  candidate = null;
  heldFrames = 0;
  lastCommitted = null;
  byId("hold-hint").textContent = "Hold a clear sign briefly to add it.";
}

function drawPoints() {
  canvas.hidden = !showPoints.checked || lastPoints.length === 0;
  if (canvas.hidden) return;
  [canvas.width, canvas.height] = pointSize;
  const [width, height] = pointSize;
  context.strokeStyle = "#ffb38a";
  context.lineWidth = Math.max(2, width / 260);
  context.lineCap = "round";
  for (const chain of connections) {
    context.beginPath();
    chain.forEach((index, step) => {
      const [x, y] = lastPoints[index];
      if (step === 0) context.moveTo(x * width, y * height);
      else context.lineTo(x * width, y * height);
    });
    context.stroke();
  }
  lastPoints.forEach(([x, y], index) => {
    context.beginPath();
    context.arc(x * width, y * height, index % 4 === 0 ? width / 135 : width / 205, 0, Math.PI * 2);
    context.fillStyle = index % 4 === 0 ? "#fff2d6" : "#f89a70";
    context.fill();
  });
}

function showPrediction(result, size = [640, 360]) {
  lastPoints = result?.points ?? [];
  pointSize = size;
  const label = result?.label;
  const reading = byId("prediction-label");
  reading.textContent = label ?? (state === "live" ? "Looking for a hand" : "Waiting for input");
  reading.toggleAttribute("data-match", Boolean(label));
  byId("score-bar").value = result?.score ?? 0;
  byId("score-value").textContent = label ? Math.round(result.score * 100) + "%" : "—";
  byId("tracking-count").textContent = lastPoints.length + " / 21";
  byId("gesture-tracking").textContent = lastPoints.length ? "21 hand landmarks tracked." : "Waiting for a hand in view.";
  for (const item of byId("word-list").children) {
    item.toggleAttribute("data-match", item.dataset.label === label);
  }
  drawPoints();
}

function renderPhrase() {
  const box = byId("phrase-text");
  const tokens = phrase.map((word) => {
    const token = document.createElement("span");
    token.className = "token";
    token.textContent = word;
    return token;
  });
  if (tokens.length === 0) {
    const empty = document.createElement("span");
    empty.textContent = "Recognized words will appear here.";
    tokens.push(empty);
  }
  box.replaceChildren(...tokens);
  box.scrollTop = box.scrollHeight;
  byId("undo-button").disabled = phrase.length === 0;
  byId("clear-button").disabled = phrase.length === 0;
  byId("speak-button").disabled = phrase.length === 0 || !("speechSynthesis" in window);
}

function updatePhrase(result) {
  if (!result.label) {
    resetHold();
    return;
  }
  if (result.score < 0.85 || result.label === lastCommitted) {
    candidate = null;
    heldFrames = 0;
    byId("hold-hint").textContent = result.label === lastCommitted
      ? "Lower your hand to repeat this sign." : "Hold a clear sign briefly to add it.";
    return;
  }
  heldFrames = result.label === candidate ? heldFrames + 1 : 1;
  candidate = result.label;
  byId("hold-hint").textContent = "Keep holding " + candidate + "…";
  if (heldFrames >= 15) {
    phrase.push(candidate);
    lastCommitted = candidate;
    byId("hold-hint").textContent = candidate + " added to your phrase.";
    renderPhrase();
  }
}

function cancelTask() {
  task?.abort();
  if (liveUrl) {
    fetch(liveUrl, { method: "DELETE", keepalive: true }).catch(() => {});
    liveUrl = null;
  }
}

function stop() {
  cancelTask();
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  camera.srcObject = null;
  camera.hidden = true;
  sampleVideo.pause();
  sampleVideo.removeAttribute("src");
  sampleVideo.load();
  sampleVideo.hidden = true;
  resetHold();
  setState("idle");
  showPrediction(null);
}

async function json(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? "The model could not respond.");
  return data;
}

function runCamera() {
  task = new AbortController();
  const { signal } = task;
  const session = crypto.randomUUID().replaceAll("-", "");
  liveUrl = "/api/live/" + mode + "/" + session;
  const endpoint = liveUrl;
  const currentMode = mode;
  camera.hidden = false;
  setState("live");
  showPrediction(null);

  async function frame() {
    if (signal.aborted) return;
    if (camera.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
      const width = Math.min(camera.videoWidth, 640);
      const height = Math.round(camera.videoHeight * width / camera.videoWidth);
      if (capture.width !== width || capture.height !== height) {
        capture.width = width;
        capture.height = height;
      }
      captureContext.drawImage(camera, 0, 0, width, height);
      const image = await new Promise((resolve) => capture.toBlob(resolve, "image/jpeg", 0.72));
      if (signal.aborted) return;
      if (!image) throw new Error("Could not capture a camera frame.");
      const result = await json(endpoint, { method: "POST", body: image, signal });
      if (signal.aborted) return;
      showPrediction(result, [width, height]);
      if (currentMode === "signs") updatePhrase(result);
    }
    window.setTimeout(tick, 55);
  }

  function tick() {
    frame().catch((error) => {
      if (signal.aborted) return;
      stop();
      setError(error instanceof TypeError ? "The local recognition server is unavailable." : error.message);
    });
  }

  tick();
}

async function startCamera() {
  stop();
  setError();
  if (!navigator.mediaDevices?.getUserMedia) {
    setError("Camera access requires localhost and a browser with webcam support.");
    return;
  }
  task = new AbortController();
  const { signal } = task;
  setState("starting");
  try {
    const pendingStream = await navigator.mediaDevices.getUserMedia({ video: {
      width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user",
    }, audio: false });
    if (signal.aborted) {
      for (const track of pendingStream.getTracks()) track.stop();
      return;
    }
    stream = pendingStream;
    const track = stream.getVideoTracks()[0];
    track.addEventListener("ended", () => {
      if (stream !== pendingStream) return;
      stop();
      setError("The camera disconnected. Reconnect it and start again.");
    }, { once: true });
    camera.srcObject = stream;
    await camera.play();
    if (!signal.aborted) runCamera();
  } catch (error) {
    if (signal.aborted) return;
    stop();
    const messages = {
      NotAllowedError: "Camera access was denied. Allow it in your browser or play a sample.",
      NotFoundError: "No camera was found. Connect a webcam or play a sample.",
      NotReadableError: "The camera is unavailable. Close other apps using it and try again.",
    };
    setError(messages[error.name] ?? "Could not start the camera. Try again or play a sample.");
  }
}

function selectMode(next) {
  if (next === mode) return;
  const keepCamera = state === "live";
  if (keepCamera) {
    cancelTask();
    resetHold();
  } else {
    stop();
  }
  mode = next;
  setError();
  const config = modes[mode];
  for (const button of modeButtons) button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  byId("title-start").textContent = config.title[0];
  byId("title-end").textContent = config.title[1];
  byId("intro-copy").textContent = config.description;
  byId("readout-mode").textContent = config.name + " · " + config.labels.length + " " + config.item + "s";
  byId("library-title").textContent = "Supported " + config.item + "s";
  byId("library-description").textContent = "Try one " + config.item + " at a time.";
  byId("phrase-panel").hidden = mode !== "signs";
  byId("gesture-panel").hidden = mode !== "gestures";
  byId("word-list").replaceChildren(...config.labels.map((label, index) => {
    const item = document.createElement("li");
    const symbol = document.createElement("span");
    symbol.setAttribute("aria-hidden", "true");
    symbol.textContent = config.symbols[index];
    item.dataset.label = label;
    item.append(symbol, label);
    return item;
  }));
  if (keepCamera) runCamera();
  else setState("idle");
}

function positionSample(points) {
  const x = points.map((point) => point[0]);
  const y = points.map((point) => point[1]);
  const xMin = Math.min(...x), xMax = Math.max(...x);
  const yMin = Math.min(...y), yMax = Math.max(...y);
  const scale = 0.58 / Math.max((xMax - xMin) * 16 / 9, yMax - yMin);
  return points.map(([a, b]) => [0.5 + (a - (xMin + xMax) / 2) * scale * 9 / 16, 0.5 + (b - (yMin + yMax) / 2) * scale]);
}

async function playSample() {
  stop();
  setError();
  if (mode === "signs" && !hasSignSample) selectMode("gestures");
  task = new AbortController();
  const { signal } = task;
  const recordedSign = mode === "signs";
  setState("sample");
  byId("prediction-label").textContent = "Analyzing sample…";
  try {
    const analysis = json("/api/sample/" + mode, { signal });
    let playback = Promise.resolve();
    if (recordedSign) {
      sampleVideo.src = "/sample.mp4";
      sampleVideo.hidden = false;
      playback = sampleVideo.play().then(() => new Promise((resolve, reject) => {
        if (sampleVideo.ended || signal.aborted) {
          resolve();
          return;
        }
        const cleanup = () => {
          sampleVideo.removeEventListener("ended", ended);
          sampleVideo.removeEventListener("error", failed);
          signal.removeEventListener("abort", ended);
        };
        const ended = () => { cleanup(); resolve(); };
        const failed = () => { cleanup(); reject(new Error("This browser could not play the recorded sample.")); };
        sampleVideo.addEventListener("ended", ended);
        sampleVideo.addEventListener("error", failed);
        signal.addEventListener("abort", ended);
      }));
    }
    const [result] = await Promise.all([analysis, playback]);
    if (signal.aborted) return;
    if (recordedSign) {
      phrase.push(result.label);
      renderPhrase();
      byId("hold-hint").textContent = result.label + " added from the sample.";
    } else {
      result.points = positionSample(result.points);
      if (!showPoints.checked) showPoints.checked = true;
    }
    showPrediction(result);
  } catch (error) {
    if (signal.aborted) return;
    stop();
    setError(error.message || "Could not play the sample.");
  }
}

cameraButton.addEventListener("click", () => {
  if (state === "live" || state === "starting") stop();
  else startCamera();
});
sampleButton.addEventListener("click", () => {
  if (state === "sample") stop();
  else playSample();
});
showPoints.addEventListener("change", drawPoints);
modeButtons.forEach((button) => button.addEventListener("click", () => selectMode(button.dataset.mode)));
byId("guide-button").addEventListener("click", () => byId("guide").showModal());
byId("undo-button").addEventListener("click", () => { phrase.pop(); resetHold(); renderPhrase(); });
byId("clear-button").addEventListener("click", () => { phrase.length = 0; resetHold(); renderPhrase(); });
byId("speak-button").addEventListener("click", () => {
  const speech = new SpeechSynthesisUtterance(phrase.join(" "));
  speech.lang = "en-US";
  speech.addEventListener("error", (event) => {
    if (event.error !== "interrupted" && event.error !== "canceled") {
      byId("speech-status").textContent = "Your browser could not speak the phrase.";
    }
  });
  byId("speech-status").textContent = "";
  speechSynthesis.cancel();
  speechSynthesis.speak(speech);
});
window.addEventListener("pagehide", stop);

async function initialize() {
  for (const [index, item] of [...byId("word-list").children].entries()) {
    item.dataset.label = modes.signs.labels[index];
    item.querySelector("span").setAttribute("aria-hidden", "true");
  }
  sampleButton.disabled = true;
  try {
    const config = await json("/api/config");
    hasSignSample = config.signSample;
    for (const key of Object.keys(modes)) modes[key].labels = config.labels[key];
    setState(state);
    sampleButton.disabled = false;
  } catch {
    setError("The local recognition server is unavailable. Restart the studio and reload.");
  }
}

initialize();
