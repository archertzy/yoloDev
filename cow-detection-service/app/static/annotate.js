const apiPrefix = window.location.pathname.startsWith("/sheep/") ? "/sheep" : "";
const species = apiPrefix ? {name: "羊", label: "sheep"} : {name: "牛", label: "cow"};

const state = {
  file: null,
  imageId: null,
  imageUrl: null,
  naturalWidth: 0,
  naturalHeight: 0,
  boxes: [],
  selectedId: null,
  action: null,
  queue: [],
  queueIndex: -1,
};

const imageInput = document.querySelector("#imageInput");
const folderInput = document.querySelector("#folderInput");
const fileName = document.querySelector("#fileName");
const queueInfo = document.querySelector("#queueInfo");
const detectButton = document.querySelector("#detectButton");
const prevButton = document.querySelector("#prevButton");
const nextButton = document.querySelector("#nextButton");
const addBoxButton = document.querySelector("#addBoxButton");
const deleteBoxButton = document.querySelector("#deleteBoxButton");
const saveButton = document.querySelector("#saveButton");
const saveNextButton = document.querySelector("#saveNextButton");
const message = document.querySelector("#message");
const sourceImage = document.querySelector("#sourceImage");
const boxLayer = document.querySelector("#boxLayer");
const emptyState = document.querySelector("#emptyState");
const summary = document.querySelector("#summary");
const boxCount = document.querySelector("#boxCount");
const boxesBody = document.querySelector("#boxesBody");
const confInput = document.querySelector("#confInput");
const iouInput = document.querySelector("#iouInput");
const datasetInput = document.querySelector("#datasetInput");
const splitInput = document.querySelector("#splitInput");

function configureCopy() {
  document.title = `${species.name}类标注修正台`;
  const serviceLabel = document.querySelector(".eyebrow");
  const subtitle = document.querySelector(".subtitle");
  const canvasTitle = document.querySelector(".canvas-head h2");
  const testLink = document.querySelector('nav a[href="/web"]');
  const trainLink = document.querySelector('nav a[href="/train-web"]');
  if (serviceLabel) serviceLabel.textContent = apiPrefix ? "Sheep Detection Service" : "Cow Detection Service";
  if (subtitle) subtitle.textContent = `自动检测后手动修正${species.name}框，保存为训练标注。`;
  if (canvasTitle) canvasTitle.textContent = `原图与可编辑${species.name}框`;
  addBoxButton.textContent = `新增${species.name}框`;
  if (testLink) testLink.href = `${apiPrefix}/web`;
  if (trainLink && apiPrefix) trainLink.href = "/admin";
}

function setMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

function hasImportTargetControls() {
  if (!datasetInput || !splitInput) {
    setMessage("页面缺少导入目标控件，请刷新后台页面后重试。", true);
    saveButton.disabled = true;
    saveNextButton.disabled = true;
    return false;
  }
  return true;
}

async function loadDatasets() {
  if (!hasImportTargetControls()) return;
  try {
    const response = await fetch(`${apiPrefix}/datasets`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "读取数据集失败");
    const selected = datasetInput.value || "default";
    const datasets = data.datasets || [];
    datasetInput.innerHTML = datasets
      .map((item) => `<option value="${item.name}"${item.name === selected ? " selected" : ""}>${item.name}</option>`)
      .join("") || '<option value="default">default</option>';
  } catch (error) {
    datasetInput.innerHTML = '<option value="default">default</option>';
  }
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function normalizeBox(box) {
  const x1 = clamp(Math.min(box.x1, box.x2), 0, state.naturalWidth);
  const y1 = clamp(Math.min(box.y1, box.y2), 0, state.naturalHeight);
  const x2 = clamp(Math.max(box.x1, box.x2), 0, state.naturalWidth);
  const y2 = clamp(Math.max(box.y1, box.y2), 0, state.naturalHeight);
  return {x1: Math.round(x1), y1: Math.round(y1), x2: Math.round(x2), y2: Math.round(y2)};
}

function svgPoint(event) {
  const point = boxLayer.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  const matrix = boxLayer.getScreenCTM();
  return matrix ? point.matrixTransform(matrix.inverse()) : {x: 0, y: 0};
}

function setFile(file) {
  state.file = file;
  state.imageId = null;
  state.imageUrl = null;
  state.boxes = [];
  state.selectedId = null;
  fileName.textContent = file ? file.name : "JPG、PNG 均可";
  detectButton.disabled = !file;
  addBoxButton.disabled = true;
  deleteBoxButton.disabled = true;
  saveButton.disabled = true;
  saveNextButton.disabled = true;
  sourceImage.style.display = "none";
  emptyState.style.display = "block";
  render();
  setMessage(file ? "图片已选择，点击重新检测或等待自动检测。" : "请选择一张图片。");
  updateQueueControls();
}

function render() {
  boxLayer.innerHTML = "";
  if (state.naturalWidth && state.naturalHeight) {
    boxLayer.setAttribute("viewBox", `0 0 ${state.naturalWidth} ${state.naturalHeight}`);
    boxLayer.setAttribute("preserveAspectRatio", "xMidYMid meet");
  }

  state.boxes.forEach((box) => {
    const normalized = normalizeBox(box);
    const group = document.createElementNS("http://www.w3.org/2000/svg", "g");
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", normalized.x1);
    rect.setAttribute("y", normalized.y1);
    rect.setAttribute("width", Math.max(1, normalized.x2 - normalized.x1));
    rect.setAttribute("height", Math.max(1, normalized.y2 - normalized.y1));
    rect.classList.add("box-rect");
    if (box.id === state.selectedId) rect.classList.add("selected");
    rect.addEventListener("pointerdown", (event) => startMove(event, box.id));
    group.appendChild(rect);

    if (box.id === state.selectedId) {
      [["nw", normalized.x1, normalized.y1], ["ne", normalized.x2, normalized.y1], ["sw", normalized.x1, normalized.y2], ["se", normalized.x2, normalized.y2]].forEach(([corner, x, y]) => {
        const handle = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        handle.setAttribute("x", x - 6);
        handle.setAttribute("y", y - 6);
        handle.setAttribute("width", 12);
        handle.setAttribute("height", 12);
        handle.classList.add("handle");
        handle.addEventListener("pointerdown", (event) => startResize(event, box.id, corner));
        group.appendChild(handle);
      });
    }
    boxLayer.appendChild(group);
  });

  boxCount.textContent = `${state.boxes.length} 个框`;
  summary.textContent = state.imageId ? `当前图片：${state.imageId}` : "等待检测";
  deleteBoxButton.disabled = !state.selectedId;
  saveButton.disabled = !state.imageId;
  saveNextButton.disabled = !state.imageId;
  updateQueueControls();
  renderTable();
}

function updateQueueControls() {
  const total = state.queue.length;
  const current = state.queueIndex >= 0 ? state.queueIndex + 1 : 0;
  queueInfo.textContent = total ? `${current}/${total}：${state.file?.webkitRelativePath || state.file?.name || ""}` : "未选择文件夹";
  prevButton.disabled = total < 2 || state.queueIndex <= 0;
  nextButton.disabled = total < 2 || state.queueIndex < 0 || state.queueIndex >= total - 1;
}

function loadQueueFile(index) {
  if (index < 0 || index >= state.queue.length) return;
  state.queueIndex = index;
  setFile(state.queue[state.queueIndex]);
  detect();
}

function renderTable() {
  if (!state.boxes.length) {
    boxesBody.innerHTML = '<tr><td colspan="6" class="blank-row">暂无标注框</td></tr>';
    return;
  }
  boxesBody.innerHTML = state.boxes.map((box, index) => {
    const b = normalizeBox(box);
    return `<tr><td>${index + 1}</td><td>${species.label}</td><td>${b.x1}</td><td>${b.y1}</td><td>${b.x2}</td><td>${b.y2}</td></tr>`;
  }).join("");
}

async function detect() {
  if (!state.file) return;
  detectButton.disabled = true;
  setMessage("正在检测并加载可编辑框。");

  const form = new FormData();
  form.append("image", state.file);
  form.append("conf", confInput.value || "0.25");
  form.append("iou", iouInput.value || "0.45");

  try {
    const response = await fetch(`${apiPrefix}/annotation/detect`, {method: "POST", body: form});
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "检测失败");

    state.imageId = data.image_id;
    state.imageUrl = data.original_image_url;
    state.boxes = (data.detections || []).map((item, index) => ({
      id: `box_${Date.now()}_${index}`,
      ...item.box,
    }));
    state.selectedId = state.boxes[0]?.id || null;
    sourceImage.onload = () => {
      state.naturalWidth = sourceImage.naturalWidth;
      state.naturalHeight = sourceImage.naturalHeight;
      sourceImage.style.display = "block";
      emptyState.style.display = "none";
      addBoxButton.disabled = false;
      render();
    };
    sourceImage.src = `${state.imageUrl}?t=${Date.now()}`;
    setMessage(`检测完成，识别到 ${data.cow_count} 个${species.name}框。可以拖动修正后保存。`);
  } catch (error) {
    setMessage(error.message || "检测失败", true);
  } finally {
    detectButton.disabled = !state.file;
  }
}

function startMove(event, id) {
  event.preventDefault();
  state.selectedId = id;
  const box = state.boxes.find((item) => item.id === id);
  const point = svgPoint(event);
  state.action = {type: "move", id, start: point, original: {...box}};
  boxLayer.setPointerCapture(event.pointerId);
  render();
}

function startResize(event, id, corner) {
  event.preventDefault();
  state.selectedId = id;
  const box = state.boxes.find((item) => item.id === id);
  state.action = {type: "resize", id, corner, original: {...box}};
  boxLayer.setPointerCapture(event.pointerId);
  render();
}

function handlePointerMove(event) {
  if (!state.action) return;
  const box = state.boxes.find((item) => item.id === state.action.id);
  const point = svgPoint(event);

  if (state.action.type === "move") {
    const dx = point.x - state.action.start.x;
    const dy = point.y - state.action.start.y;
    const width = state.action.original.x2 - state.action.original.x1;
    const height = state.action.original.y2 - state.action.original.y1;
    box.x1 = clamp(state.action.original.x1 + dx, 0, state.naturalWidth - width);
    box.y1 = clamp(state.action.original.y1 + dy, 0, state.naturalHeight - height);
    box.x2 = box.x1 + width;
    box.y2 = box.y1 + height;
  } else if (state.action.type === "resize") {
    if (state.action.corner.includes("n")) box.y1 = point.y;
    if (state.action.corner.includes("s")) box.y2 = point.y;
    if (state.action.corner.includes("w")) box.x1 = point.x;
    if (state.action.corner.includes("e")) box.x2 = point.x;
    Object.assign(box, normalizeBox(box));
  }
  render();
}

function stopAction() {
  state.action = null;
}

function addBox() {
  if (!state.naturalWidth || !state.naturalHeight) return;
  const width = Math.round(state.naturalWidth * 0.25);
  const height = Math.round(state.naturalHeight * 0.25);
  const x1 = Math.round((state.naturalWidth - width) / 2);
  const y1 = Math.round((state.naturalHeight - height) / 2);
  const box = {id: `box_${Date.now()}`, x1, y1, x2: x1 + width, y2: y1 + height};
  state.boxes.push(box);
  state.selectedId = box.id;
  render();
}

function deleteSelected() {
  state.boxes = state.boxes.filter((box) => box.id !== state.selectedId);
  state.selectedId = state.boxes[0]?.id || null;
  render();
}

async function saveAnnotation() {
  if (!state.imageId) return;
  if (!hasImportTargetControls()) return false;
  saveButton.disabled = true;
  setMessage("正在导入标注到目标数据集。");

  const detections = state.boxes.map((box) => ({label: species.label, box: normalizeBox(box)}));
  try {
    const response = await fetch(`${apiPrefix}/annotation/save`, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        image_id: state.imageId,
        dataset_name: datasetInput.value || "default",
        split: splitInput.value || "train",
        detections,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "保存失败");
    setMessage(`保存成功：${data.labels_written} 个框，标签文件 ${data.label_path}`);
    return true;
  } catch (error) {
    setMessage(error.message || "保存失败", true);
    return false;
  } finally {
    saveButton.disabled = !state.imageId;
    saveNextButton.disabled = !state.imageId;
  }
}

async function saveAndNext() {
  const saved = await saveAnnotation();
  if (saved && state.queueIndex >= 0 && state.queueIndex < state.queue.length - 1) {
    loadQueueFile(state.queueIndex + 1);
  }
}

function goNext() {
  if (state.queueIndex >= 0 && state.queueIndex < state.queue.length - 1) {
    loadQueueFile(state.queueIndex + 1);
  }
}

function goPrev() {
  if (state.queueIndex > 0) {
    loadQueueFile(state.queueIndex - 1);
  }
}

imageInput.addEventListener("change", () => {
  state.queue = [];
  state.queueIndex = -1;
  setFile(imageInput.files[0] || null);
  if (state.file) detect();
});
folderInput.addEventListener("change", () => {
  state.queue = Array.from(folderInput.files)
    .filter((file) => file.type.startsWith("image/"))
    .sort((a, b) => (a.webkitRelativePath || a.name).localeCompare(b.webkitRelativePath || b.name));
  if (!state.queue.length) {
    setFile(null);
    setMessage("文件夹中没有可用图片。", true);
    return;
  }
  loadQueueFile(0);
});
detectButton.addEventListener("click", detect);
prevButton.addEventListener("click", goPrev);
nextButton.addEventListener("click", goNext);
addBoxButton.addEventListener("click", addBox);
deleteBoxButton.addEventListener("click", deleteSelected);
saveButton.addEventListener("click", saveAnnotation);
saveNextButton.addEventListener("click", saveAndNext);
boxLayer.addEventListener("pointermove", handlePointerMove);
boxLayer.addEventListener("pointerup", stopAction);
boxLayer.addEventListener("pointercancel", stopAction);
configureCopy();
loadDatasets();
