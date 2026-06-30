const apiPrefix = window.location.pathname.startsWith("/sheep/") ? "/sheep" : "";
const species = apiPrefix ? {name: "羊", label: "sheep"} : {name: "牛", label: "cow"};

const state = {
  file: null,
  lastResult: null,
};

const imageInput = document.querySelector("#imageInput");
const dropzone = document.querySelector("#dropzone");
const fileName = document.querySelector("#fileName");
const detectButton = document.querySelector("#detectButton");
const message = document.querySelector("#message");
const healthStatus = document.querySelector("#healthStatus");
const resultImage = document.querySelector("#resultImage");
const emptyState = document.querySelector("#emptyState");
const cowCount = document.querySelector("#cowCount");
const countLabel = document.querySelector("#countLabel");
const summary = document.querySelector("#summary");
const detectionsBody = document.querySelector("#detectionsBody");
const confInput = document.querySelector("#confInput");
const iouInput = document.querySelector("#iouInput");
const pageTitle = document.querySelector("#pageTitle");
const serviceLabel = document.querySelector("#serviceLabel");
const inputHint = document.querySelector("#inputHint");

function setMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

function configureCopy() {
  pageTitle.textContent = `${species.name}类图片识别测试台`;
  serviceLabel.textContent = apiPrefix ? "Sheep Detection Service" : "Cow Detection Service";
  inputHint.textContent = `上传一张${species.name}类图片进行识别。`;
  countLabel.textContent = `只${species.name}`;
}

function setFile(file) {
  state.file = file;
  state.lastResult = null;
  fileName.textContent = file ? file.name : "JPG、PNG 均可";
  detectButton.disabled = !file;
  resultImage.style.display = "none";
  resultImage.removeAttribute("src");
  emptyState.style.display = "block";
  cowCount.textContent = "0";
  summary.textContent = "尚未识别";
  detectionsBody.innerHTML = '<tr><td colspan="7" class="blank-row">暂无识别结果</td></tr>';
  setMessage(file ? "图片已选择，可以开始识别。" : "等待选择图片。");
}

function renderDetections(result) {
  const count = result.cow_count ?? 0;
  cowCount.textContent = String(count);
  summary.textContent = `识别完成，识别到 ${count} 只${species.name}。`;

  if (result.image_url) {
    resultImage.src = `${result.image_url}?t=${Date.now()}`;
    resultImage.style.display = "block";
    emptyState.style.display = "none";
  }

  const detections = result.detections || [];
  if (!detections.length) {
    detectionsBody.innerHTML = `<tr><td colspan="7" class="blank-row">未识别到${species.name}</td></tr>`;
    return;
  }

  detectionsBody.innerHTML = detections.map((item, index) => {
    const box = item.box || {};
    return `
      <tr>
        <td>${index + 1}</td>
        <td>${item.label || species.label}</td>
        <td>${Number(item.confidence || 0).toFixed(4)}</td>
        <td>${box.x1 ?? ""}</td>
        <td>${box.y1 ?? ""}</td>
        <td>${box.x2 ?? ""}</td>
        <td>${box.y2 ?? ""}</td>
      </tr>
    `;
  }).join("");
}

async function checkHealth() {
  try {
    const response = await fetch(`${apiPrefix}/health`);
    const data = await response.json();
    healthStatus.textContent = data.active_model ? `模型 ${data.active_model}` : "已连接";
    healthStatus.classList.add("ok");
  } catch {
    healthStatus.textContent = "未连接";
    healthStatus.classList.add("bad");
  }
}

async function detect() {
  if (!state.file) return;

  detectButton.disabled = true;
  setMessage("正在识别，请稍候。CPU 首次推理可能需要几十秒。");

  const form = new FormData();
  form.append("image", state.file);
  form.append("conf", confInput.value || "0.25");
  form.append("iou", iouInput.value || "0.45");

  try {
    const response = await fetch(`${apiPrefix}/detect/image`, {
      method: "POST",
      body: form,
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.detail || "识别失败");
    }
    state.lastResult = data;
    renderDetections(data);
    setMessage("识别完成。");
  } catch (error) {
    setMessage(error.message || "识别失败", true);
  } finally {
    detectButton.disabled = !state.file;
  }
}

imageInput.addEventListener("change", () => {
  setFile(imageInput.files[0] || null);
});

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dragging");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragging");
});

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragging");
  const file = Array.from(event.dataTransfer.files).find((item) => item.type.startsWith("image/"));
  if (file) {
    imageInput.files = event.dataTransfer.files;
    setFile(file);
  }
});

detectButton.addEventListener("click", detect);
configureCopy();
checkHealth();
