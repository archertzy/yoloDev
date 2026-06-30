const message = document.querySelector("#message");
const trainImages = document.querySelector("#trainImages");
const trainLabels = document.querySelector("#trainLabels");
const valImages = document.querySelector("#valImages");
const valLabels = document.querySelector("#valLabels");
const datasetHint = document.querySelector("#datasetHint");
const refreshDataset = document.querySelector("#refreshDataset");
const trainForm = document.querySelector("#trainForm");
const startButton = document.querySelector("#startButton");
const stopButton = document.querySelector("#stopButton");
const runState = document.querySelector("#runState");
const refreshStatus = document.querySelector("#refreshStatus");
const refreshModels = document.querySelector("#refreshModels");
const activeModel = document.querySelector("#activeModel");
const modelList = document.querySelector("#modelList");
const rawStatus = document.querySelector("#rawStatus");

const statusFields = {
  state: document.querySelector("#statusState"),
  message: document.querySelector("#statusMessage"),
  startedAt: document.querySelector("#startedAt"),
  finishedAt: document.querySelector("#finishedAt"),
  lastModel: document.querySelector("#lastModel"),
};

let pollTimer = null;

function setMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

function updateStateBadge(state) {
  runState.textContent = state || "idle";
  runState.classList.toggle("running", state === "running");
  runState.classList.toggle("failed", state === "failed");
  startButton.disabled = state === "running";
  if (stopButton) stopButton.disabled = state !== "running";
}

async function loadDatasetStatus() {
  const response = await fetch("/dataset/status");
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "读取数据集状态失败");

  trainImages.textContent = data.train.images;
  trainLabels.textContent = data.train.labels;
  valImages.textContent = data.val.images;
  valLabels.textContent = data.val.labels;

  const trainReady = data.train.images > 0 && data.train.labels > 0;
  const valReady = data.val.images > 0 && data.val.labels > 0;
  datasetHint.textContent = trainReady && valReady
    ? "数据集已包含 train 和 val 样本，可以测试训练。"
    : "训练前建议至少准备 train 和 val 样本，否则训练可能失败。";
}

async function loadStatus() {
  const response = await fetch("/train/status");
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "读取训练状态失败");

  const status = data.status;
  statusFields.state.textContent = status.state || "idle";
  statusFields.message.textContent = status.message || "-";
  statusFields.startedAt.textContent = status.started_at || "-";
  statusFields.finishedAt.textContent = status.finished_at || "-";
  statusFields.lastModel.textContent = status.last_model || "-";
  rawStatus.textContent = JSON.stringify(data, null, 2);
  updateStateBadge(status.state);

  if (status.state === "running" && !pollTimer) {
    pollTimer = window.setInterval(loadStatusSafely, 3000);
  }
  if (status.state !== "running" && pollTimer) {
    window.clearInterval(pollTimer);
    pollTimer = null;
    loadModelsSafely();
  }
}

async function loadModels() {
  const response = await fetch("/models");
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "读取模型列表失败");

  activeModel.textContent = data.active_model || "-";
  modelList.innerHTML = (data.models || [])
    .map((name) => `<li>${name}${name === data.active_model ? "（当前）" : ""}</li>`)
    .join("") || "<li>暂无模型</li>";
}

async function startTraining(event) {
  event.preventDefault();
  startButton.disabled = true;
  setMessage("正在提交训练任务。");

  const body = {
    epochs: Number(document.querySelector("#epochsInput").value || 1),
    batch: Number(document.querySelector("#batchInput").value || 2),
    imgsz: Number(document.querySelector("#imgszInput").value || 640),
    device: document.querySelector("#deviceInput").value || "cpu",
  };

  try {
    const response = await fetch("/train/start", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "启动训练失败");

    setMessage("训练任务已启动，页面会自动刷新状态。");
    await loadStatus();
  } catch (error) {
    setMessage(error.message || "启动训练失败", true);
    startButton.disabled = false;
  }
}

async function stopTraining() {
  if (!window.confirm("确定要终止当前训练任务吗？")) return;
  if (stopButton) stopButton.disabled = true;
  setMessage("正在终止训练任务。");

  try {
    const response = await fetch("/train/stop", {method: "POST"});
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "终止训练失败");

    setMessage("训练任务已终止。");
    await loadStatus();
  } catch (error) {
    setMessage(error.message || "终止训练失败", true);
    await loadStatusSafely();
  }
}

async function loadDatasetSafely() {
  try {
    await loadDatasetStatus();
  } catch (error) {
    setMessage(error.message || "读取数据集状态失败", true);
  }
}

async function loadStatusSafely() {
  try {
    await loadStatus();
  } catch (error) {
    setMessage(error.message || "读取训练状态失败", true);
  }
}

async function loadModelsSafely() {
  try {
    await loadModels();
  } catch (error) {
    setMessage(error.message || "读取模型列表失败", true);
  }
}

refreshDataset.addEventListener("click", loadDatasetSafely);
refreshStatus.addEventListener("click", loadStatusSafely);
refreshModels.addEventListener("click", loadModelsSafely);
trainForm.addEventListener("submit", startTraining);
if (stopButton) stopButton.addEventListener("click", stopTraining);

loadDatasetSafely();
loadStatusSafely();
loadModelsSafely();
