const viewMeta = {
  detect: {title: "牛类图片识别", eyebrow: "Cow Detection"},
  video: {title: "牛类视频识别", eyebrow: "Cow Video Tracking"},
  training: {title: "牛类训练管理", eyebrow: "Cow Training"},
  datasets: {title: "牛类数据集管理", eyebrow: "Cow Datasets"},
  "sheep-detect": {title: "羊类图片识别", eyebrow: "Sheep Detection"},
  "sheep-video": {title: "羊类视频识别", eyebrow: "Sheep Video Tracking"},
  "sheep-datasets": {title: "羊类数据集管理", eyebrow: "Sheep Datasets"},
  "sheep-training": {title: "羊类训练管理", eyebrow: "Sheep Training"},
  "sheep-models": {title: "羊类模型管理", eyebrow: "Sheep Models"},
  annotate: {title: "牛类标注修正", eyebrow: "Cow Annotation"},
  "sheep-annotate": {title: "羊类标注修正", eyebrow: "Sheep Annotation"},
  models: {title: "牛类模型管理", eyebrow: "Models"},
  accounts: {title: "管理员账号", eyebrow: "Accounts"},
};

const menuItems = document.querySelectorAll(".menu-item");
const menuGroupTriggers = document.querySelectorAll(".menu-group-trigger");
const views = document.querySelectorAll(".view");
const viewTitle = document.querySelector("#viewTitle");
const viewEyebrow = document.querySelector("#viewEyebrow");
const healthText = document.querySelector("#healthText");
const trainingBadge = document.querySelector("#trainingBadge");
const toast = document.querySelector("#toast");

const loginForm = document.querySelector("#loginForm");
const logoutButton = document.querySelector("#logoutButton");
const loginStatus = document.querySelector("#loginStatus");
const loginScreen = document.querySelector("#loginScreen");
const consoleShell = document.querySelector("#consoleShell");
const currentUserText = document.querySelector("#currentUserText");
const createUserForm = document.querySelector("#createUserForm");
const refreshUsers = document.querySelector("#refreshUsers");
const usersBody = document.querySelector("#usersBody");
const refreshModels = document.querySelector("#refreshModels");
const activeModel = document.querySelector("#activeModel");
const trainingModel = document.querySelector("#trainingModel");
const modelList = document.querySelector("#modelList");
const createCowDatasetForm = byId("createCowDatasetForm");
const newCowDatasetName = byId("newCowDatasetName");
const refreshCowDatasets = byId("refreshCowDatasets");
const cowDatasetList = byId("cowDatasetList");
const cowSampleFilterForm = byId("cowSampleFilterForm");
const cowSampleSourceDataset = byId("cowSampleSourceDataset");
const cowSampleSourceSplit = byId("cowSampleSourceSplit");
const cowSampleTargetDataset = byId("cowSampleTargetDataset");
const cowSampleTargetSplit = byId("cowSampleTargetSplit");
const importSelectedCowSamples = byId("importSelectedCowSamples");
const cowSampleSummary = byId("cowSampleSummary");
const cowSampleGrid = byId("cowSampleGrid");
const createSheepDatasetForm = byId("createSheepDatasetForm");
const newSheepDatasetName = byId("newSheepDatasetName");
const refreshSheepDatasets = byId("refreshSheepDatasets");
const sheepDatasetList = byId("sheepDatasetList");
const sheepSampleFilterForm = byId("sheepSampleFilterForm");
const sampleSourceDataset = byId("sampleSourceDataset");
const sampleSourceSplit = byId("sampleSourceSplit");
const sampleTargetDataset = byId("sampleTargetDataset");
const sampleTargetSplit = byId("sampleTargetSplit");
const importSelectedSamples = byId("importSelectedSamples");
const sampleSummary = byId("sampleSummary");
const sheepSampleGrid = byId("sheepSampleGrid");
const refreshSheepModels = byId("refreshSheepModels");
const sheepActiveModel = byId("sheepActiveModel");
const sheepTrainingModel = byId("sheepTrainingModel");
const sheepModelList = byId("sheepModelList");

const TOKEN_KEY = "cow_admin_token";
let currentUser = null;
let toastTimer = null;
const trainingPollTimers = {};
let cowModelsState = {models: [], active_model: "", training_model: ""};
let sheepModelsState = {models: [], active_model: "", training_model: ""};

function byId(id) {
  return document.querySelector(`#${id}`);
}

const cowTraining = {
  speciesName: "牛类",
  baseUrl: "",
  form: byId("trainForm"),
  startButton: byId("startTraining"),
  stopButton: byId("stopTraining"),
  refreshDatasetButton: byId("refreshDataset"),
  refreshTrainingButton: byId("refreshTraining"),
  fields: {
    trainImages: byId("trainImages"),
    trainLabels: byId("trainLabels"),
    valImages: byId("valImages"),
    valLabels: byId("valLabels"),
    datasetYaml: byId("datasetYaml"),
    dataset: byId("cowTrainDatasetInput"),
    epochs: byId("epochsInput"),
    batch: byId("batchInput"),
    imgsz: byId("imgszInput"),
    device: byId("deviceInput"),
    state: byId("statusState"),
    message: byId("statusMessage"),
    startedAt: byId("startedAt"),
    finishedAt: byId("finishedAt"),
    pid: byId("trainingPid"),
    lastModel: byId("lastModel"),
    rawStatus: byId("rawStatus"),
  },
};

const sheepTraining = {
  speciesName: "羊类",
  baseUrl: "/sheep",
  form: byId("sheepTrainForm"),
  startButton: byId("startSheepTraining"),
  stopButton: byId("stopSheepTraining"),
  refreshDatasetButton: byId("refreshSheepDataset"),
  refreshTrainingButton: byId("refreshSheepTraining"),
  fields: {
    trainImages: byId("sheepTrainImages"),
    trainLabels: byId("sheepTrainLabels"),
    valImages: byId("sheepValImages"),
    valLabels: byId("sheepValLabels"),
    datasetYaml: byId("sheepDatasetYaml"),
    dataset: byId("sheepTrainDatasetInput"),
    model: byId("sheepTrainModelInput"),
    epochs: byId("sheepEpochsInput"),
    batch: byId("sheepBatchInput"),
    imgsz: byId("sheepImgszInput"),
    device: byId("sheepDeviceInput"),
    state: byId("sheepStatusState"),
    message: byId("sheepStatusMessage"),
    startedAt: byId("sheepStartedAt"),
    finishedAt: byId("sheepFinishedAt"),
    pid: byId("sheepTrainingPid"),
    lastModel: byId("sheepLastModel"),
    rawStatus: byId("sheepRawStatus"),
  },
};

const cowDatasetManager = {
  speciesName: "牛类",
  baseUrl: "",
  datasets: [],
  samples: [],
  createForm: createCowDatasetForm,
  newNameInput: newCowDatasetName,
  refreshButton: refreshCowDatasets,
  datasetList: cowDatasetList,
  sampleFilterForm: cowSampleFilterForm,
  sourceDataset: cowSampleSourceDataset,
  sourceSplit: cowSampleSourceSplit,
  targetDataset: cowSampleTargetDataset,
  targetSplit: cowSampleTargetSplit,
  importButton: importSelectedCowSamples,
  sampleSummary: cowSampleSummary,
  sampleGrid: cowSampleGrid,
  training: cowTraining,
};

const sheepDatasetManager = {
  speciesName: "羊类",
  baseUrl: "/sheep",
  datasets: [],
  samples: [],
  createForm: createSheepDatasetForm,
  newNameInput: newSheepDatasetName,
  refreshButton: refreshSheepDatasets,
  datasetList: sheepDatasetList,
  sampleFilterForm: sheepSampleFilterForm,
  sourceDataset: sampleSourceDataset,
  sourceSplit: sampleSourceSplit,
  targetDataset: sampleTargetDataset,
  targetSplit: sampleTargetSplit,
  importButton: importSelectedSamples,
  sampleSummary,
  sampleGrid: sheepSampleGrid,
  training: sheepTraining,
};

const cowModelManager = {
  speciesName: "牛类",
  baseUrl: "",
  stateName: "cow",
  activeModel,
  trainingModel,
  modelList,
  training: cowTraining,
};

const sheepModelManager = {
  speciesName: "羊类",
  baseUrl: "/sheep",
  stateName: "sheep",
  activeModel: sheepActiveModel,
  trainingModel: sheepTrainingModel,
  modelList: sheepModelList,
  training: sheepTraining,
};

const cowVideo = {
  speciesName: "牛",
  form: byId("videoForm"),
  endpoint: "/detect/video",
  input: byId("videoInput"),
  conf: byId("videoConfInput"),
  iou: byId("videoIouInput"),
  frameStride: byId("frameStrideInput"),
  maxSeconds: byId("maxSecondsInput"),
  button: byId("videoDetectButton"),
  uniqueCount: byId("uniqueCowCount"),
  maxCount: byId("maxCowCount"),
  processedFrames: byId("processedFrames"),
  duration: byId("videoDuration"),
  summary: byId("videoSummary"),
  video: byId("resultVideo"),
  tracksBody: byId("tracksBody"),
};

const sheepVideo = {
  speciesName: "羊",
  form: byId("sheepVideoForm"),
  endpoint: "/sheep/detect/video",
  input: byId("sheepVideoInput"),
  conf: byId("sheepVideoConfInput"),
  iou: byId("sheepVideoIouInput"),
  frameStride: byId("sheepFrameStrideInput"),
  maxSeconds: byId("sheepMaxSecondsInput"),
  button: byId("sheepVideoDetectButton"),
  uniqueCount: byId("sheepUniqueCowCount"),
  maxCount: byId("sheepMaxCowCount"),
  processedFrames: byId("sheepProcessedFrames"),
  duration: byId("sheepVideoDuration"),
  summary: byId("sheepVideoSummary"),
  video: byId("sheepResultVideo"),
  tracksBody: byId("sheepTracksBody"),
};

function showToast(text) {
  toast.textContent = text;
  toast.classList.add("show");
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => toast.classList.remove("show"), 2600);
}

function setMenuSectionOpen(section, open) {
  const trigger = section?.querySelector(".menu-group-trigger");
  if (!trigger) return;
  section.classList.toggle("is-open", open);
  trigger.setAttribute("aria-expanded", String(open));
}

function openMenuSectionForView(name) {
  const activeItem = Array.from(menuItems).find((item) => item.dataset.view === name);
  const activeSection = activeItem?.closest(".menu-section");
  document.querySelectorAll(".menu-section").forEach((section) => {
    setMenuSectionOpen(section, section === activeSection);
  });
}

function switchView(name) {
  const meta = viewMeta[name] || viewMeta.detect;
  menuItems.forEach((item) => item.classList.toggle("active", item.dataset.view === name));
  views.forEach((view) => view.classList.toggle("active", view.id === `view-${name}`));
  viewTitle.textContent = meta.title;
  viewEyebrow.textContent = meta.eyebrow;
  openMenuSectionForView(name);

  if (name === "training") {
    loadDatasetSafely(cowTraining);
    loadTrainingStatusSafely(cowTraining);
    loadDatasetManagerSafely(cowDatasetManager);
  }
  if (name === "sheep-training") {
    loadDatasetSafely(sheepTraining);
    loadTrainingStatusSafely(sheepTraining);
    loadDatasetManagerSafely(sheepDatasetManager);
    loadSheepModelsSafely();
  }
  if (name === "datasets") {
    loadDatasetManagerSafely(cowDatasetManager);
  }
  if (name === "sheep-datasets") {
    loadDatasetManagerSafely(sheepDatasetManager);
  }
  if (name === "sheep-models") {
    loadSheepModelsSafely();
  }
  if (name === "models") {
    loadModelsSafely();
  }
  if (name === "accounts") {
    loadUsersSafely();
  }
}

async function fetchJson(url, options) {
  const config = options || {};
  const headers = new Headers(config.headers || {});
  const token = localStorage.getItem(TOKEN_KEY);
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  config.headers = headers;
  const response = await fetch(url, config);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || data.message || "请求失败");
  }
  return data;
}

function setCurrentUser(user) {
  currentUser = user || null;
  loginScreen.classList.toggle("hidden", Boolean(currentUser));
  consoleShell.classList.toggle("hidden", !currentUser);
  if (currentUser) {
    loginStatus.textContent = `已登录：${currentUser.nickname || currentUser.username}`;
    currentUserText.textContent = `已登录：${currentUser.nickname || currentUser.username}`;
  } else {
    loginStatus.textContent = "未登录。默认管理员：admin / admin123";
    currentUserText.textContent = "未登录";
  }
}

async function loadHealth() {
  try {
    const [cow, sheep] = await Promise.all([fetchJson("/health"), fetchJson("/sheep/health")]);
    healthText.textContent = `牛：${cow.active_model || "-"} / 羊：${sheep.active_model || "-"}`;
  } catch {
    healthText.textContent = "服务连接失败";
  }
}

async function loadDatasetStatus(config) {
  const url = config.baseUrl ? "/sheep/dataset/status" : "/dataset/status";
  const data = await fetchJson(url);
  config.fields.trainImages.textContent = data.train?.images ?? 0;
  config.fields.trainLabels.textContent = data.train?.labels ?? 0;
  config.fields.valImages.textContent = data.val?.images ?? 0;
  config.fields.valLabels.textContent = data.val?.labels ?? 0;
  config.fields.datasetYaml.textContent = `data.yaml：${data.data_yaml || "-"}`;
}

function updateTrainingUI(config, status) {
  const state = status?.state || "idle";
  config.fields.state.textContent = state;
  config.fields.message.textContent = status?.message || "-";
  config.fields.startedAt.textContent = status?.started_at || "-";
  config.fields.finishedAt.textContent = status?.finished_at || "-";
  config.fields.pid.textContent = status?.pid || "-";
  config.fields.lastModel.textContent = status?.last_model || "-";
  config.fields.rawStatus.textContent = JSON.stringify({success: true, status}, null, 2);

  if (config === cowTraining) {
    trainingBadge.textContent = `牛类训练状态：${state}`;
    trainingBadge.className = `status-pill ${state}`;
  }

  config.startButton.disabled = state === "running";
  config.stopButton.disabled = state !== "running";

  const timerKey = config.baseUrl || "cow";
  if (state === "running" && !trainingPollTimers[timerKey]) {
    trainingPollTimers[timerKey] = window.setInterval(() => loadTrainingStatusSafely(config), 3000);
  }
  if (state !== "running" && trainingPollTimers[timerKey]) {
    window.clearInterval(trainingPollTimers[timerKey]);
    trainingPollTimers[timerKey] = null;
    loadModelsSafely(config === sheepTraining ? sheepModelManager : cowModelManager);
  }
}

async function loadTrainingStatus(config) {
  const url = config.baseUrl ? "/sheep/train/status" : "/train/status";
  const data = await fetchJson(url);
  updateTrainingUI(config, data.status || {});
}

async function loadModels() {
  const data = await fetchJson("/models");
  activeModel.textContent = data.active_model || "-";
  modelList.innerHTML = (data.models || [])
    .map((name) => `<li>${name}${name === data.active_model ? "（当前）" : ""}</li>`)
    .join("") || "<li>暂无模型</li>";
}

function datasetOptionHtml(config, selected) {
  return config.datasets
    .map((item) => `<option value="${item.name}"${item.name === selected ? " selected" : ""}>${item.name}</option>`)
    .join("");
}

function ensureDefaultDataset(config) {
  if (!config.datasets.some((item) => item.name === "default")) {
    config.datasets.unshift({
      name: "default",
      train: {images: 0, labels: 0},
      val: {images: 0, labels: 0},
      test: {images: 0, labels: 0},
    });
  }
}

function fillDatasetSelects(config) {
  const selectedSource = config.sourceDataset.value || "default";
  const selectedTarget = config.targetDataset.value || (config.datasets.find((item) => item.name !== "default")?.name || "default");
  const selectedTrain = config.training?.fields.dataset?.value || "default";
  const sourceOptions = datasetOptionHtml(config, selectedSource);
  const targetOptions = datasetOptionHtml(config, selectedTarget);
  config.sourceDataset.innerHTML = sourceOptions;
  config.targetDataset.innerHTML = targetOptions;
  if (config.training?.fields.dataset) {
    config.training.fields.dataset.innerHTML = datasetOptionHtml(config, selectedTrain);
  }
}

function renderDatasetList(config) {
  if (!config.datasets.length) {
    config.datasetList.innerHTML = '<li class="blank-row">暂无数据集</li>';
    return;
  }
  config.datasetList.innerHTML = config.datasets.map((dataset) => {
    const total = (dataset.train?.images || 0) + (dataset.val?.images || 0) + (dataset.test?.images || 0);
    const renameButton = dataset.name === "default" ? "" : `<button type="button" class="table-button" data-dataset-action="rename" data-name="${dataset.name}">重命名</button>`;
    return `
      <li>
        <div>
          <strong>${dataset.name}</strong>
          <small>train ${dataset.train?.images || 0} / valid ${dataset.val?.images || 0} / test ${dataset.test?.images || 0}，共 ${total} 张</small>
        </div>
        <div class="dataset-actions">${renameButton}</div>
      </li>
    `;
  }).join("");
}

async function loadDatasetManager(config) {
  const data = await fetchJson(`${config.baseUrl}/datasets`);
  config.datasets = data.datasets || [];
  ensureDefaultDataset(config);
  renderDatasetList(config);
  fillDatasetSelects(config);
}

async function createDataset(config, event) {
  event.preventDefault();
  const name = config.newNameInput.value.trim();
  if (!name) {
    showToast("请输入新数据集名称");
    return;
  }
  try {
    await fetchJson(`${config.baseUrl}/datasets`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name}),
    });
    config.newNameInput.value = "";
    showToast(`${config.speciesName}数据集已创建`);
    await loadDatasetManagerSafely(config);
  } catch (error) {
    showToast(error.message || "创建数据集失败");
  }
}

async function handleDatasetAction(config, event) {
  const button = event.target.closest("button[data-dataset-action]");
  if (!button) return;
  const oldName = button.dataset.name;
  const newName = window.prompt("请输入新的数据集名称", oldName);
  if (!newName || newName === oldName) return;
  try {
    await fetchJson(`${config.baseUrl}/datasets/rename`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({old_name: oldName, new_name: newName.trim()}),
    });
    showToast("数据集已重命名");
    await loadDatasetManagerSafely(config);
  } catch (error) {
    showToast(error.message || "重命名数据集失败");
  }
}

function renderSamples(config, samples) {
  config.samples = samples || [];
  config.sampleSummary.textContent = config.samples.length ? `已加载 ${config.samples.length} 张样本` : "没有可显示的样本";
  if (!config.samples.length) {
    config.sampleGrid.innerHTML = '<div class="blank-row">没有样本</div>';
    return;
  }
  config.sampleGrid.innerHTML = config.samples.map((sample) => `
    <article class="sample-card">
      <img src="${sample.image_url}" alt="${sample.filename}">
      <label>
        <input type="checkbox" value="${sample.filename}">
        <span>
          ${sample.filename}
          <small>${sample.has_label ? `${sample.box_count} 个框` : "缺少标签"}</small>
        </span>
      </label>
    </article>
  `).join("");
}

async function loadSamples(config, event) {
  event.preventDefault();
  const dataset = config.sourceDataset.value || "default";
  const split = config.sourceSplit.value || "train";
  try {
    const data = await fetchJson(`${config.baseUrl}/datasets/${encodeURIComponent(dataset)}/samples?split=${encodeURIComponent(split)}`);
    renderSamples(config, data.samples || []);
  } catch (error) {
    showToast(error.message || "加载样本失败");
  }
}

async function importSelectedSamplesFor(config) {
  const selected = Array.from(config.sampleGrid.querySelectorAll("input[type='checkbox']:checked")).map((item) => item.value);
  if (!selected.length) {
    showToast("请先勾选样本");
    return;
  }
  try {
    const data = await fetchJson(`${config.baseUrl}/datasets/${encodeURIComponent(config.targetDataset.value || "default")}/import-samples`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        source_dataset: config.sourceDataset.value || "default",
        source_split: config.sourceSplit.value || "train",
        target_split: config.targetSplit.value || "train",
        filenames: selected,
      }),
    });
    showToast(`已导入 ${data.copied || 0} 张样本`);
    await loadDatasetManagerSafely(config);
  } catch (error) {
    showToast(error.message || "导入样本失败");
  }
}

function fillSheepTrainingModelSelect() {
  const selected = sheepTraining.fields.model.value || sheepModelsState.training_model || sheepModelsState.active_model;
  sheepTraining.fields.model.innerHTML = (sheepModelsState.models || [])
    .map((name) => `<option value="${name}"${name === selected ? " selected" : ""}>${name}</option>`)
    .join("");
}

function renderSheepModels() {
  sheepActiveModel.textContent = sheepModelsState.active_model || "-";
  sheepTrainingModel.textContent = sheepModelsState.training_model || "-";
  fillSheepTrainingModelSelect();
  const models = sheepModelsState.models || [];
  sheepModelList.innerHTML = models.map((name) => `
    <li>
      <div>
        <strong>${name}</strong>
        <small>${name === sheepModelsState.active_model ? "图片识别模型" : ""}${name === sheepModelsState.training_model ? "　训练起始模型" : ""}</small>
      </div>
      <div class="model-actions">
        <button type="button" class="table-button" data-model-action="activate" data-name="${name}">用于识别</button>
        <button type="button" class="table-button" data-model-action="training" data-name="${name}">用于训练</button>
        <button type="button" class="table-button" data-model-action="rename" data-name="${name}">重命名</button>
      </div>
    </li>
  `).join("") || "<li>暂无模型</li>";
}

async function loadSheepModels() {
  sheepModelsState = await fetchJson("/sheep/models");
  renderSheepModels();
}

async function handleSheepModelAction(event) {
  const button = event.target.closest("button[data-model-action]");
  if (!button) return;
  const action = button.dataset.modelAction;
  const name = button.dataset.name;
  try {
    if (action === "activate") {
      await fetchJson("/sheep/models/activate", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({model_name: name}),
      });
      showToast("羊类图片识别模型已切换");
    }
    if (action === "training") {
      await fetchJson("/sheep/models/training-base", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({model_name: name}),
      });
      showToast("羊类训练起始模型已切换");
    }
    if (action === "rename") {
      const newName = window.prompt("请输入新的模型文件名", name);
      if (!newName || newName === name) return;
      await fetchJson("/sheep/models/rename", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({old_name: name, new_name: newName.trim()}),
      });
      showToast("模型已重命名");
    }
    await loadSheepModelsSafely();
  } catch (error) {
    showToast(error.message || "模型操作失败");
  }
}

function modelState(config) {
  return config.stateName === "sheep" ? sheepModelsState : cowModelsState;
}

function setModelState(config, state) {
  if (config.stateName === "sheep") {
    sheepModelsState = state;
  } else {
    cowModelsState = state;
  }
}

function fillTrainingModelSelect(config) {
  if (!config.training?.fields.model) return;
  const state = modelState(config);
  const selected = config.training.fields.model.value || state.training_model || state.active_model;
  config.training.fields.model.innerHTML = (state.models || [])
    .map((name) => `<option value="${name}"${name === selected ? " selected" : ""}>${name}</option>`)
    .join("");
}

function renderModels(config) {
  const state = modelState(config);
  config.activeModel.textContent = state.active_model || "-";
  config.trainingModel.textContent = state.training_model || "-";
  fillTrainingModelSelect(config);
  const models = state.models || [];
  config.modelList.innerHTML = models.map((name) => `
    <li>
      <div>
        <strong>${name}</strong>
        <small>${name === state.active_model ? "图片识别模型" : ""}${name === state.training_model ? "　训练起始模型" : ""}</small>
      </div>
      <div class="model-actions">
        <button type="button" class="table-button" data-model-action="activate" data-name="${name}">用于识别</button>
        <button type="button" class="table-button" data-model-action="training" data-name="${name}">用于训练</button>
        <button type="button" class="table-button" data-model-action="rename" data-name="${name}">重命名</button>
      </div>
    </li>
  `).join("") || "<li>暂无模型</li>";
}

async function loadModels(config = cowModelManager) {
  const data = await fetchJson(`${config.baseUrl}/models`);
  setModelState(config, data);
  renderModels(config);
}

async function handleModelAction(config, event) {
  const button = event.target.closest("button[data-model-action]");
  if (!button) return;
  const action = button.dataset.modelAction;
  const name = button.dataset.name;
  try {
    if (action === "activate") {
      await fetchJson(`${config.baseUrl}/models/activate`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({model_name: name}),
      });
      showToast(`${config.speciesName}图片识别模型已切换`);
    }
    if (action === "training") {
      await fetchJson(`${config.baseUrl}/models/training-base`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({model_name: name}),
      });
      showToast(`${config.speciesName}训练起始模型已切换`);
    }
    if (action === "rename") {
      const newName = window.prompt("请输入新的模型文件名", name);
      if (!newName || newName === name) return;
      await fetchJson(`${config.baseUrl}/models/rename`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({old_name: name, new_name: newName.trim()}),
      });
      showToast("模型已重命名");
    }
    await loadModelsSafely(config);
  } catch (error) {
    showToast(error.message || "模型操作失败");
  }
}

async function login(event) {
  event.preventDefault();
  const username = byId("loginUsername").value.trim();
  const password = byId("loginPassword").value;
  try {
    const data = await fetchJson("/auth/login", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({username, password}),
    });
    localStorage.setItem(TOKEN_KEY, data.token);
    setCurrentUser(data.user);
    showToast("登录成功");
    await loadUsersSafely();
  } catch (error) {
    showToast(error.message || "登录失败");
  }
}

async function loadMe() {
  if (!localStorage.getItem(TOKEN_KEY)) {
    setCurrentUser(null);
    return;
  }
  try {
    const data = await fetchJson("/auth/me");
    setCurrentUser(data.user);
  } catch {
    localStorage.removeItem(TOKEN_KEY);
    setCurrentUser(null);
  }
}

async function logout() {
  try {
    await fetchJson("/auth/logout", {method: "POST"});
  } catch {
    // Local logout still succeeds when the network request fails.
  }
  localStorage.removeItem(TOKEN_KEY);
  setCurrentUser(null);
  usersBody.innerHTML = '<tr><td colspan="7" class="blank-row">请先登录</td></tr>';
  showToast("已退出登录");
}

function renderUsers(users) {
  if (!users || !users.length) {
    usersBody.innerHTML = '<tr><td colspan="7" class="blank-row">暂无管理员账号</td></tr>';
    return;
  }
  usersBody.innerHTML = users.map((user) => `
    <tr>
      <td>${user.id}</td>
      <td>${user.username}</td>
      <td>${user.nickname || ""}</td>
      <td>${user.role || ""}</td>
      <td>${user.status === 1 ? "启用" : "停用"}</td>
      <td>${user.last_login_at || "-"}</td>
      <td>
        <button type="button" class="table-button" data-action="toggle" data-id="${user.id}" data-status="${user.status === 1 ? 0 : 1}">
          ${user.status === 1 ? "停用" : "启用"}
        </button>
        <button type="button" class="table-button" data-action="reset" data-id="${user.id}">重置密码</button>
      </td>
    </tr>
  `).join("");
}

async function loadUsers() {
  const data = await fetchJson("/admin/users");
  renderUsers(data.users || []);
}

async function loadUsersSafely() {
  if (!localStorage.getItem(TOKEN_KEY)) {
    usersBody.innerHTML = '<tr><td colspan="7" class="blank-row">请先登录</td></tr>';
    return;
  }
  try {
    await loadUsers();
  } catch (error) {
    showToast(error.message || "读取管理员列表失败");
  }
}

async function createUser(event) {
  event.preventDefault();
  const username = byId("newUsername").value.trim();
  const nickname = byId("newNickname").value.trim();
  const role = byId("newRole").value.trim() || "admin";
  const password = byId("newPassword").value;
  try {
    await fetchJson("/admin/users", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({username, password, nickname, role}),
    });
    createUserForm.reset();
    byId("newRole").value = "admin";
    showToast("管理员账号已创建");
    await loadUsersSafely();
  } catch (error) {
    showToast(error.message || "创建管理员失败");
  }
}

async function handleUserAction(event) {
  const button = event.target.closest("button[data-action]");
  if (!button) return;

  const userId = button.dataset.id;
  const action = button.dataset.action;
  try {
    if (action === "toggle") {
      await fetchJson(`/admin/users/${userId}/status`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({status: Number(button.dataset.status)}),
      });
      showToast("账号状态已更新");
    }
    if (action === "reset") {
      const password = window.prompt("请输入新密码，至少 6 位");
      if (!password) return;
      await fetchJson(`/admin/users/${userId}/reset-password`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({password}),
      });
      showToast("密码已重置");
    }
    await loadUsersSafely();
  } catch (error) {
    showToast(error.message || "操作失败");
  }
}

function renderVideoResult(config, data) {
  config.uniqueCount.textContent = String(data.unique_cow_count ?? 0);
  config.maxCount.textContent = String(data.max_cow_count_in_frame ?? 0);
  config.processedFrames.textContent = String(data.processed_frame_count ?? 0);
  config.duration.textContent = String(data.duration_seconds ?? 0);
  config.summary.textContent = `模型：${data.model_name || "-"}，追踪可靠性：${data.tracking_reliable === false ? "未获取稳定追踪ID" : "正常"}`;

  if (data.video_url || data.result_video_url) {
    config.video.src = `${data.video_url || data.result_video_url}?t=${Date.now()}`;
    config.video.load();
  }

  const tracks = data.tracks || [];
  if (!tracks.length) {
    config.tracksBody.innerHTML = `<tr><td colspan="8" class="blank-row">未追踪到${config.speciesName}只</td></tr>`;
    return;
  }

  config.tracksBody.innerHTML = tracks.map((track) => `
    <tr>
      <td>${track.track_id}</td>
      <td>${track.label || config.speciesName}</td>
      <td>${track.first_frame ?? ""}</td>
      <td>${track.last_frame ?? ""}</td>
      <td>${track.appear_frames ?? ""}</td>
      <td>${track.first_time ?? ""}s</td>
      <td>${track.last_time ?? ""}s</td>
      <td>${Number(track.max_confidence || 0).toFixed(4)}</td>
    </tr>
  `).join("");
}

async function detectVideo(config, event) {
  event.preventDefault();
  const file = config.input.files[0];
  if (!file) {
    showToast("请选择视频文件");
    return;
  }

  config.button.disabled = true;
  config.button.textContent = "检测中";

  const form = new FormData();
  form.append("video", file);
  form.append("conf", config.conf.value || "0.25");
  form.append("iou", config.iou.value || "0.45");
  form.append("frame_stride", config.frameStride.value || "1");
  form.append("max_seconds", config.maxSeconds.value || "30");

  try {
    const data = await fetchJson(config.endpoint, {
      method: "POST",
      body: form,
    });
    renderVideoResult(config, data);
    showToast(`视频检测完成：出现过 ${data.unique_cow_count ?? 0} 只${config.speciesName}`);
  } catch (error) {
    showToast(error.message || "视频检测失败");
  } finally {
    config.button.disabled = false;
    config.button.textContent = "开始视频检测";
  }
}

async function startTrainingTask(config, event) {
  event.preventDefault();
  config.startButton.disabled = true;

  const body = {
    epochs: Number(config.fields.epochs.value || 1),
    batch: Number(config.fields.batch.value || 2),
    imgsz: Number(config.fields.imgsz.value || 640),
    device: config.fields.device.value || "cpu",
  };
  if (config.fields.dataset) {
    body.dataset_name = config.fields.dataset.value || "default";
  }
  if (config.fields.model) {
    body.model_name = config.fields.model.value || "";
  }

  try {
    const data = await fetchJson(config.baseUrl ? "/sheep/train/start" : "/train/start", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    updateTrainingUI(config, data.status || {});
    showToast(`${config.speciesName}训练任务已启动`);
  } catch (error) {
    showToast(error.message || "启动训练失败");
    config.startButton.disabled = false;
  }
}

async function stopTrainingTask(config) {
  if (!window.confirm(`确定要终止当前${config.speciesName}训练任务吗？`)) {
    return;
  }
  config.stopButton.disabled = true;
  try {
    const data = await fetchJson(config.baseUrl ? "/sheep/train/stop" : "/train/stop", {method: "POST"});
    updateTrainingUI(config, data.status || {});
    showToast(`${config.speciesName}训练任务已终止`);
  } catch (error) {
    showToast(error.message || "终止训练失败");
    await loadTrainingStatusSafely(config);
  }
}

async function loadDatasetSafely(config) {
  try {
    await loadDatasetStatus(config);
  } catch (error) {
    showToast(error.message || "读取数据集状态失败");
  }
}

async function loadTrainingStatusSafely(config) {
  try {
    await loadTrainingStatus(config);
  } catch (error) {
    showToast(error.message || "读取训练状态失败");
  }
}

async function loadModelsSafely() {
  try {
    await loadModels();
  } catch (error) {
    showToast(error.message || "读取模型列表失败");
  }
}

async function loadDatasetManagerSafely(config) {
  if (!config.datasets.some((item) => item.name === "default")) {
    ensureDefaultDataset(config);
    renderDatasetList(config);
    fillDatasetSelects(config);
  }
  try {
    await loadDatasetManager(config);
  } catch (error) {
    config.datasets = [];
    ensureDefaultDataset(config);
    renderDatasetList(config);
    fillDatasetSelects(config);
    showToast(error.message || `读取${config.speciesName}数据集失败`);
  }
}

async function loadSheepModelsSafely() {
  try {
    await loadSheepModels();
  } catch (error) {
    showToast(error.message || "读取羊类模型列表失败");
  }
}

async function loadModelsSafely(config = cowModelManager) {
  try {
    await loadModels(config);
  } catch (error) {
    showToast(error.message || `读取${config.speciesName}模型列表失败`);
  }
}

async function loadSheepModelsSafely() {
  await loadModelsSafely(sheepModelManager);
}

menuItems.forEach((item) => {
  item.addEventListener("click", () => switchView(item.dataset.view));
});

menuGroupTriggers.forEach((trigger) => {
  trigger.addEventListener("click", () => {
    const section = trigger.closest(".menu-section");
    const willOpen = !section.classList.contains("is-open");
    document.querySelectorAll(".menu-section").forEach((item) => setMenuSectionOpen(item, false));
    setMenuSectionOpen(section, willOpen);
  });
});

cowVideo.form.addEventListener("submit", (event) => detectVideo(cowVideo, event));
sheepVideo.form.addEventListener("submit", (event) => detectVideo(sheepVideo, event));
cowTraining.form.addEventListener("submit", (event) => startTrainingTask(cowTraining, event));
sheepTraining.form.addEventListener("submit", (event) => startTrainingTask(sheepTraining, event));
cowTraining.stopButton.addEventListener("click", () => stopTrainingTask(cowTraining));
sheepTraining.stopButton.addEventListener("click", () => stopTrainingTask(sheepTraining));
cowTraining.refreshDatasetButton.addEventListener("click", () => loadDatasetSafely(cowTraining));
sheepTraining.refreshDatasetButton.addEventListener("click", () => loadDatasetSafely(sheepTraining));
cowTraining.refreshTrainingButton.addEventListener("click", () => loadTrainingStatusSafely(cowTraining));
sheepTraining.refreshTrainingButton.addEventListener("click", () => loadTrainingStatusSafely(sheepTraining));

loginForm.addEventListener("submit", login);
logoutButton.addEventListener("click", logout);
createUserForm.addEventListener("submit", createUser);
refreshUsers.addEventListener("click", loadUsersSafely);
usersBody.addEventListener("click", handleUserAction);
refreshModels.addEventListener("click", () => loadModelsSafely(cowModelManager));
modelList.addEventListener("click", (event) => handleModelAction(cowModelManager, event));
createCowDatasetForm.addEventListener("submit", (event) => createDataset(cowDatasetManager, event));
createSheepDatasetForm.addEventListener("submit", (event) => createDataset(sheepDatasetManager, event));
refreshCowDatasets.addEventListener("click", () => loadDatasetManagerSafely(cowDatasetManager));
refreshSheepDatasets.addEventListener("click", () => loadDatasetManagerSafely(sheepDatasetManager));
cowDatasetList.addEventListener("click", (event) => handleDatasetAction(cowDatasetManager, event));
sheepDatasetList.addEventListener("click", (event) => handleDatasetAction(sheepDatasetManager, event));
cowSampleFilterForm.addEventListener("submit", (event) => loadSamples(cowDatasetManager, event));
sheepSampleFilterForm.addEventListener("submit", (event) => loadSamples(sheepDatasetManager, event));
importSelectedCowSamples.addEventListener("click", () => importSelectedSamplesFor(cowDatasetManager));
importSelectedSamples.addEventListener("click", () => importSelectedSamplesFor(sheepDatasetManager));
refreshSheepModels.addEventListener("click", loadSheepModelsSafely);
sheepModelList.addEventListener("click", (event) => handleModelAction(sheepModelManager, event));

loadHealth();
loadMe();
loadTrainingStatusSafely(cowTraining);
loadDatasetSafely(cowTraining);
loadTrainingStatusSafely(sheepTraining);
loadDatasetSafely(sheepTraining);
loadDatasetManagerSafely(cowDatasetManager);
loadDatasetManagerSafely(sheepDatasetManager);
loadModelsSafely();
loadSheepModelsSafely();
