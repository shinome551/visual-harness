// visual-harness UI（ビルド工程なし）。座標は API では元画像ピクセル、キャンバス内部では表示画像ピクセル。
"use strict";

const DISPLAY_MAX = 2048;
const $ = (s) => document.querySelector(s);

async function api(method, url, body) {
  const r = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(`${r.status} ${msg}`);
  }
  return r.status === 204 ? null : r.json();
}

function toast(msg, ok = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = ok ? "ok" : "";
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.textContent = ""), 4000);
}

function color(i) {
  const h = (i * 0.618034) % 1;
  const f = (n) => {
    const k = (n + h * 6) % 6;
    return Math.round(255 * (1 - 0.75 * Math.max(0, Math.min(k, 4 - k, 1))));
  };
  return [f(5), f(3), f(1)];
}

// ---------------- routing ----------------
const S = { project: null, image: null, insts: [], sel: [], mode: "edit", brush: 12, statusFilter: "" };

function show(id) {
  for (const v of document.querySelectorAll(".view")) v.hidden = v.id !== id;
}

async function route() {
  const h = location.hash.slice(1) || "/";
  let m;
  try {
    if ((m = h.match(/^\/p\/(\d+)$/))) await openProject(+m[1]);
    else if ((m = h.match(/^\/p\/(\d+)\/settings$/))) await openSettings(+m[1]);
    else if ((m = h.match(/^\/i\/(\d+)$/))) await openImage(+m[1]);
    else await openProjects();
  } catch (e) {
    toast(e.message);
  }
}
window.addEventListener("hashchange", route);

// ---------------- projects ----------------
async function openProjects() {
  show("view-projects");
  $("#crumbs").textContent = "";
  const ps = await api("GET", "/api/projects");
  $("#project-list").innerHTML = "";
  for (const p of ps) {
    const li = document.createElement("li");
    const c = p.counts;
    li.innerHTML = `<a href="#/p/${p.id}"></a> <small>未推論 ${c.pending} / 推論済 ${c.predicted} / レビュー中 ${c.in_review} / 承認 ${c.approved}</small>`;
    li.querySelector("a").textContent = p.name;
    $("#project-list").append(li);
  }
}

$("#project-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const p = await api("POST", "/api/projects", { name: e.target.name.value });
    location.hash = `#/p/${p.id}`;
  } catch (err) { toast(err.message); }
});

// ---------------- images ----------------
async function loadProject(pid) {
  if (!S.project || S.project.id !== pid) S.project = await api("GET", `/api/projects/${pid}`);
  return S.project;
}

function crumbs() {
  const p = S.project;
  $("#crumbs").innerHTML = p ? `/ <a href="#/p/${p.id}"></a>` : "";
  if (p) $("#crumbs a").textContent = p.name;
}

async function openProject(pid) {
  S.project = null;
  await loadProject(pid);
  show("view-images");
  crumbs();
  $("#status-filter").value = S.statusFilter;
  $("#btn-export").href = `/api/projects/${pid}/export/coco`;
  $("#btn-settings").href = `#/p/${pid}/settings`;
  await refreshImages();
  await refreshMemory();
  pollJobs();
}

// ---------------- L3 memory ----------------
async function refreshMemory() {
  const pid = S.project.id;
  const [gs, mem] = await Promise.all([api("GET", `/api/projects/${pid}/guidelines`), api("GET", `/api/projects/${pid}/memory`)]);
  $("#mem-version").textContent = `v${mem.version}`;
  $("#examples").innerHTML = mem.examples.length
    ? "例示: " + mem.examples.map((e) => `<a href="#/i/${e.image_id}">#${e.image_id}</a>`).join(" ")
    : "例示: なし（承認済み画像がありません）";
  const ul = $("#guidelines");
  ul.innerHTML = "";
  for (const g of gs) {
    const li = document.createElement("li");
    li.dataset.id = g.id;
    li.innerHTML = `<span class="badge ${g.status}">${g.status}</span><input type="text"><button data-s="active">採用</button><button data-s="rejected">却下</button><button class="del">削除</button>`;
    const input = li.querySelector("input");
    input.value = g.text;
    input.addEventListener("change", () => guidelineOp("PATCH", g.id, { text: input.value }));
    li.querySelectorAll("[data-s]").forEach((b) => {
      b.disabled = g.status === b.dataset.s;
      b.addEventListener("click", () => guidelineOp("PATCH", g.id, { status: b.dataset.s }));
    });
    li.querySelector(".del").addEventListener("click", () => guidelineOp("DELETE", g.id));
    ul.append(li);
  }
}

async function guidelineOp(method, gid, body) {
  try { await api(method, `/api/guidelines/${gid}`, body); await refreshMemory(); }
  catch (e) { toast(e.message); }
}

$("#guideline-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    await api("POST", `/api/projects/${S.project.id}/guidelines`, { text: e.target.text.value });
    e.target.reset();
    await refreshMemory();
  } catch (err) { toast(err.message); }
});

$("#btn-propose").addEventListener("click", async (e) => {
  e.target.disabled = true;
  try {
    const gs = await api("POST", `/api/projects/${S.project.id}/guidelines:propose`);
    toast(gs.length ? `${gs.length} 件の案を追加しました` : "案は生成されませんでした", gs.length > 0);
    await refreshMemory();
  } catch (err) { toast(err.message); }
  finally { e.target.disabled = false; }
});

async function refreshImages() {
  const pid = S.project.id;
  const q = S.statusFilter ? `?status=${S.statusFilter}` : "";
  const [imgs, p] = await Promise.all([api("GET", `/api/projects/${pid}/images${q}`), api("GET", `/api/projects/${pid}`)]);
  S.project = p;
  $("#counts").textContent = Object.entries(p.counts).map(([k, v]) => `${k} ${v}`).join(" / ");
  const grid = $("#image-grid");
  grid.innerHTML = "";
  for (const im of imgs) {
    const d = document.createElement("div");
    d.className = "thumb";
    d.dataset.id = im.id;
    d.innerHTML = `<img loading="lazy" src="/api/images/${im.id}/file?max=320"><div class="meta"><span class="badge ${im.status}">${im.status}</span><span>${im.n_instances} 個体</span></div>`;
    d.title = im.path;
    d.onclick = () => (location.hash = `#/i/${im.id}`);
    grid.append(d);
  }
}

$("#status-filter").addEventListener("change", (e) => { S.statusFilter = e.target.value; refreshImages(); });

$("#import-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try {
    const r = await api("POST", `/api/projects/${S.project.id}/images:import`, { directory: e.target.directory.value });
    toast(`追加 ${r.added} / 既存 ${r.skipped} / エラー ${r.errors.length}`, true);
    refreshImages();
  } catch (err) { toast(err.message); }
});

// ---- アップロード（ドラッグ＆ドロップ・ファイル選択）----
const UPLOAD_CHUNK = 8;
const IMAGE_RE = /\.(jpe?g|png|webp|bmp|tiff?)$/i;

// フォルダのドロップにも対応する（webkitGetAsEntry で再帰的に辿る）
async function filesFromDrop(dt) {
  const entries = [...dt.items].map((it) => it.webkitGetAsEntry && it.webkitGetAsEntry()).filter(Boolean);
  if (!entries.length) return [...dt.files];
  const out = [];
  async function walk(entry) {
    if (entry.isFile) {
      out.push(await new Promise((res, rej) => entry.file(res, rej)));
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      let batch;
      do {
        batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        for (const e of batch) await walk(e);
      } while (batch.length);
    }
  }
  for (const e of entries) await walk(e);
  return out;
}

function postFiles(pid, files, onProgress) {
  return new Promise((resolve, reject) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f, f.name));
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/projects/${pid}/images:upload?predict=false`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded);
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText));
      else reject(new Error(`${xhr.status} ${xhr.responseText.slice(0, 200)}`));
    };
    xhr.onerror = () => reject(new Error("upload failed"));
    xhr.send(fd);
  });
}

async function uploadFiles(all) {
  if (!S.project) return;
  const pid = S.project.id;
  const files = all.filter((f) => IMAGE_RE.test(f.name) || f.type.startsWith("image/"));
  const ignored = all.length - files.length;
  if (!files.length) return toast("画像ファイルがありません");
  const total = files.reduce((a, f) => a + f.size, 0);
  const st = $("#upload-status");
  let sent = 0;
  const added = [], skipped = [], errors = [];
  try {
    for (let i = 0; i < files.length; i += UPLOAD_CHUNK) {
      const chunk = files.slice(i, i + UPLOAD_CHUNK);
      const r = await postFiles(pid, chunk, (loaded) => {
        st.textContent = `アップロード中 ${Math.min(i + chunk.length, files.length)}/${files.length} 枚（${Math.round(((sent + loaded) / total) * 100)}%）`;
      });
      sent += chunk.reduce((a, f) => a + f.size, 0);
      added.push(...r.added); skipped.push(...r.skipped); errors.push(...r.errors);
    }
    // 推論はまとめて 1 ジョブにする
    if (added.length) await api("POST", `/api/projects/${pid}/predict`, { image_ids: added.map((a) => a.image_id) });
    st.textContent = `追加 ${added.length} 枚 / 登録済み ${skipped.length} 枚 / エラー ${errors.length} 件` +
      (ignored ? ` / 画像以外 ${ignored} 件を無視` : "") +
      (errors.length ? `: ${errors.map((e) => `${e.name} (${e.error})`).join(", ")}` : "");
    await refreshImages();
    pollJobs();
  } catch (e) {
    st.textContent = `アップロードに失敗しました: ${e.message}`;
  }
}

let dragDepth = 0;
const imagesView = $("#view-images");
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
imagesView.addEventListener("dragenter", (e) => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth++; $("#drop-overlay").hidden = false; });
imagesView.addEventListener("dragover", (e) => { if (hasFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; } });
imagesView.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("#drop-overlay").hidden = true; } });
imagesView.addEventListener("drop", async (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  $("#drop-overlay").hidden = true;
  uploadFiles(await filesFromDrop(e.dataTransfer));
});
// 画面の他の場所に落としてもブラウザが画像を開かないようにする
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());
$("#file-input").addEventListener("change", (e) => { uploadFiles([...e.target.files]); e.target.value = ""; });

$("#btn-batch").addEventListener("click", async () => {
  try {
    await api("POST", `/api/projects/${S.project.id}/predict`, {});
    pollJobs();
  } catch (err) { toast(err.message); }
});

$("#btn-review").addEventListener("click", async () => {
  const imgs = await api("GET", `/api/projects/${S.project.id}/images?status=in_review&status=predicted&limit=1`);
  if (imgs.length) location.hash = `#/i/${imgs[0].id}`;
  else toast("レビュー待ちの画像はありません");
});

async function pollJobs() {
  if (!S.project || $("#view-images").hidden) return;
  const jobs = await api("GET", `/api/projects/${S.project.id}/jobs`);
  const j = jobs[0];
  const active = j && (j.status === "queued" || j.status === "running");
  $("#job").textContent = j ? `ジョブ #${j.id} ${j.status}: ${j.done + j.failed}/${j.total}${j.failed ? `（失敗 ${j.failed}）` : ""}` : "";
  if (active) {
    clearTimeout(pollJobs.t);
    pollJobs.t = setTimeout(async () => { await refreshImages(); pollJobs(); }, 2000);
  }
}

// ---------------- settings ----------------
const ROW_FIELDS = { classes: ["name", "description"], exclude: ["name", "description", "occludes"] };

function getPath(o, path) { return path.split(".").reduce((a, k) => (a == null ? a : a[k]), o); }
function setPath(o, path, v) {
  const ks = path.split(".");
  const last = ks.pop();
  ks.reduce((a, k) => a[k], o)[last] = v;
}

function addRow(table, row = {}) {
  const tr = document.createElement("tr");
  for (const f of ROW_FIELDS[table]) {
    const td = document.createElement("td");
    const input = document.createElement("input");
    input.dataset.field = f;
    if (f === "occludes") { input.type = "checkbox"; input.checked = row[f] !== false; }
    else { input.value = row[f] || ""; input.size = f === "name" ? 14 : 48; if (f === "name") input.required = true; }
    td.append(input);
    tr.append(td);
  }
  const td = document.createElement("td");
  td.innerHTML = `<button type="button">削除</button>`;
  td.querySelector("button").onclick = () => tr.remove();
  tr.append(td);
  $(`#${table} tbody`).append(tr);
}

function readRows(table) {
  return [...document.querySelectorAll(`#${table} tbody tr`)].map((tr) => {
    const o = {};
    tr.querySelectorAll("[data-field]").forEach((i) => (o[i.dataset.field] = i.type === "checkbox" ? i.checked : i.value.trim()));
    return o;
  });
}

async function openSettings(pid) {
  S.project = null;
  const [p, profiles] = await Promise.all([loadProject(pid), api("GET", `/api/profiles?pid=${pid}`)]);
  show("view-settings");
  crumbs();
  $("#crumbs").append(" / 設定");
  S.profiles = profiles;
  $("#profile-select").innerHTML = profiles.map((x) => `<option>${x.name}</option>`).join("");
  fillSettings(p);
}

function fillSettings(p) {
  const cfg = p.config;
  S.config = cfg;
  document.querySelectorAll("#settings [data-path]").forEach((el) => {
    const v = getPath(cfg, el.dataset.path);
    if (el.type === "checkbox") el.checked = !!v;
    else el.value = v == null ? "" : v;
  });
  document.querySelectorAll("#settings [data-attr]").forEach((el) => (el.checked = cfg.attributes.includes(el.dataset.attr)));
  for (const t of ["classes", "exclude"]) {
    $(`#${t} tbody`).innerHTML = "";
    (t === "classes" ? cfg.classes : cfg.policy.exclude).forEach((r) => addRow(t, r));
  }
  $("#config-yaml").value = p.config_yaml;
  describeProfile();
  $("#settings-msg").textContent = "";
}

function describeProfile() {
  const x = (S.profiles || []).find((q) => q.name === $("#profile-select").value);
  $("#profile-desc").textContent = x ? `座標 ${x.coord_format} / ${x.bbox_order} / キー ${x.bbox_key} / 複数画像 ${x.supports_multi_image ? "可" : "不可"}` : "";
}
$("#profile-select").addEventListener("change", describeProfile);

function readSettings() {
  const cfg = JSON.parse(JSON.stringify(S.config));
  document.querySelectorAll("#settings [data-path]").forEach((el) => {
    let v = el.type === "checkbox" ? el.checked : el.value;
    const t = el.dataset.type;
    if (t === "number") v = parseFloat(v);
    else if (t === "int") v = parseInt(v, 10);
    else if (t === "nullable") v = v.trim() || null;
    setPath(cfg, el.dataset.path, v);
  });
  cfg.attributes = [...document.querySelectorAll("#settings [data-attr]")].filter((e) => e.checked).map((e) => e.dataset.attr);
  cfg.classes = readRows("classes").filter((r) => r.name);
  cfg.policy.exclude = readRows("exclude").filter((r) => r.name);
  return cfg;
}

async function saveConfig(body) {
  try {
    const p = await api("PUT", `/api/projects/${S.project.id}/config`, body);
    S.project = p;
    fillSettings(p);
    const orphans = Object.entries(p.orphan_labels || {});
    $("#settings-msg").textContent = "保存しました" +
      (orphans.length ? `。クラスに無いラベルの個体があります（COCO に出力されません）: ${orphans.map(([k, v]) => `${k} ${v}`).join(", ")}` : "");
    toast("設定を保存しました", true);
  } catch (e) { toast(e.message); $("#settings-msg").textContent = e.message; }
}

$("#settings").addEventListener("submit", (e) => { e.preventDefault(); saveConfig({ config: readSettings() }); });
$("#btn-yaml-save").addEventListener("click", () => saveConfig({ config_yaml: $("#config-yaml").value }));
$("#btn-settings-reset").addEventListener("click", () => fillSettings(S.project));
document.querySelectorAll("[data-add]").forEach((b) => b.addEventListener("click", () => addRow(b.dataset.add)));

$("#btn-vlm-test").addEventListener("click", async (e) => {
  e.target.disabled = true;
  $("#vlm-test").textContent = "問い合わせ中…";
  try {
    const r = await api("POST", `/api/projects/${S.project.id}/vlm:test`, { config: readSettings() });
    $("#vlm-test").textContent = r.ok ? `接続 OK（${r.latency_ms} ms）: ${r.reply}` : `失敗: ${r.error}`;
  } catch (err) { $("#vlm-test").textContent = err.message; }
  finally { e.target.disabled = false; }
});

// ---------------- editor ----------------
const cv = $("#canvas");
const ctx = cv.getContext("2d");
const V = { zoom: 1, ox: 0, oy: 0, img: null, scale: 1 }; // scale: 元画像→表示画像

async function openImage(iid) {
  show("view-editor");
  const im = await api("GET", `/api/images/${iid}`);
  await loadProject(im.project_id);
  S.image = im;
  S.sel = [];
  clearProposals();
  setMode("edit");
  crumbs();
  $("#crumbs").append(` / ${im.path.split("/").pop()}`);
  const sel = $("#new-label");
  sel.innerHTML = S.project.classes.map((c) => `<option>${c}</option>`).join("");
  V.scale = Math.min(1, DISPLAY_MAX / Math.max(im.width, im.height));
  V.img = await new Promise((res, rej) => {
    const i = new Image();
    i.onload = () => res(i);
    i.onerror = rej;
    i.src = `/api/images/${iid}/file?max=${DISPLAY_MAX}`;
  });
  await loadInstances();
  fit();
  renderStatus();
}

async function loadInstances() {
  const insts = await api("GET", `/api/images/${S.image.id}/instances?max=${DISPLAY_MAX}`);
  S.insts = insts.map(prepInst);
  S.sel = S.sel.filter((id) => S.insts.some((i) => i.id === id));
  renderPanel();
  draw();
}

function prepInst(inst) {
  const m = rleDecode(inst.mask_rle);
  inst._mask = m;
  inst._layer = null;
  return inst;
}

function layer(inst, idx, selected) {
  const key = `${idx}:${selected}`;
  if (inst._layer && inst._layerKey === key) return inst._layer;
  const { w, h, data } = inst._mask;
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d");
  const id = g.createImageData(w, h);
  const [r, gg, b] = color(idx);
  const a = selected ? 150 : 95;
  for (let i = 0; i < data.length; i++) {
    if (data[i]) { const o = i * 4; id.data[o] = r; id.data[o + 1] = gg; id.data[o + 2] = b; id.data[o + 3] = a; }
  }
  g.putImageData(id, 0, 0);
  inst._layer = c;
  inst._layerKey = key;
  return c;
}

function resize() {
  const r = cv.getBoundingClientRect();
  cv.width = Math.round(r.width * devicePixelRatio);
  cv.height = Math.round(r.height * devicePixelRatio);
}

function fit() {
  resize();
  if (!V.img) return;
  V.zoom = Math.min(cv.width / V.img.width, cv.height / V.img.height);
  V.ox = (cv.width - V.img.width * V.zoom) / 2;
  V.oy = (cv.height - V.img.height * V.zoom) / 2;
  draw();
}
window.addEventListener("resize", () => { if (!$("#view-editor").hidden) fit(); });

// 画面座標 ↔ 表示画像座標 ↔ 元画像座標
function toDisp(ev) {
  const r = cv.getBoundingClientRect();
  const x = (ev.clientX - r.left) * devicePixelRatio, y = (ev.clientY - r.top) * devicePixelRatio;
  return [(x - V.ox) / V.zoom, (y - V.oy) / V.zoom];
}
const toOrig = ([x, y]) => [x / V.scale, y / V.scale];
const fromOrig = ([x, y]) => [x * V.scale, y * V.scale];

function selected() { return S.insts.find((i) => i.id === S.sel[0]); }

function draw() {
  if (!V.img) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.setTransform(V.zoom, 0, 0, V.zoom, V.ox, V.oy);
  ctx.imageSmoothingEnabled = V.zoom < 1;
  ctx.drawImage(V.img, 0, 0);
  S.insts.forEach((inst, idx) => {
    const isSel = S.sel.includes(inst.id);
    ctx.drawImage(layer(inst, idx, isSel), 0, 0, V.img.width, V.img.height);
  });
  const lw = 2 / V.zoom;
  S.insts.forEach((inst, idx) => {
    const isSel = S.sel.includes(inst.id);
    const [x1, y1] = fromOrig(inst.bbox.slice(0, 2)), [x2, y2] = fromOrig(inst.bbox.slice(2));
    ctx.strokeStyle = `rgb(${color(idx).join(",")})`;
    ctx.lineWidth = isSel ? lw * 2 : lw;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.font = `${14 / V.zoom}px sans-serif`;
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillText(`#${idx + 1} ${inst.label}`, x1 + 3 / V.zoom, y1 + 15 / V.zoom);
  });
  const s = selected();
  if (s && S.sel.length === 1) {
    const p = s.sam_prompt || {};
    if (p.box) {
      const [x1, y1] = fromOrig(p.box.slice(0, 2)), [x2, y2] = fromOrig(p.box.slice(2));
      ctx.setLineDash([6 / V.zoom, 4 / V.zoom]);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = lw;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.setLineDash([]);
    }
    (p.points || []).forEach((pt, i) => {
      const [x, y] = fromOrig(pt);
      ctx.beginPath();
      ctx.arc(x, y, 6 / V.zoom, 0, Math.PI * 2);
      ctx.fillStyle = p.labels[i] ? "#3fb950" : "#f85149";
      ctx.fill();
      ctx.strokeStyle = "#000";
      ctx.stroke();
    });
  }
  (S.proposals || []).forEach((p, k) => {
    if (!p.checked) return;
    if (p._layer) ctx.drawImage(p._layer, 0, 0, V.img.width, V.img.height);
    const box = p.kind === "add" ? p.box : (S.insts.find((i) => i.id === p.instance_id) || {}).bbox;
    if (!box) return;
    const [x1, y1] = fromOrig(box.slice(0, 2)), [x2, y2] = fromOrig(box.slice(2));
    ctx.setLineDash([10 / V.zoom, 6 / V.zoom]);
    ctx.strokeStyle = p.kind === "add" ? "#ffd33d" : p.kind === "remove" ? "#f85149" : "#a371f7";
    ctx.lineWidth = 3 / V.zoom;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
    ctx.font = `bold ${16 / V.zoom}px sans-serif`;
    ctx.fillStyle = ctx.strokeStyle;
    ctx.fillText(`提案${k + 1}`, x1 + 3 / V.zoom, y2 - 6 / V.zoom);
  });
  if (drag && drag.kind === "box" && drag.moved) {
    ctx.strokeStyle = S.mode === "new" || !s ? "#ffd33d" : "#fff";
    ctx.lineWidth = lw;
    ctx.strokeRect(drag.x0, drag.y0, drag.x - drag.x0, drag.y - drag.y0);
  }
  if (drag && drag.kind === "brush") {
    ctx.strokeStyle = "rgba(255,80,80,.7)";
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.lineWidth = S.brush * 2;
    ctx.beginPath();
    drag.pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
  }
  if (S.mode === "brush" && hover) {
    ctx.beginPath();
    ctx.arc(hover[0], hover[1], S.brush, 0, Math.PI * 2);
    ctx.strokeStyle = "#f85149";
    ctx.lineWidth = lw;
    ctx.stroke();
  }
}

function instAt([x, y]) {
  for (let k = S.insts.length - 1; k >= 0; k--) {
    const m = S.insts[k]._mask;
    const xi = Math.floor(x * m.w / V.img.width), yi = Math.floor(y * m.h / V.img.height);
    if (xi >= 0 && yi >= 0 && xi < m.w && yi < m.h && m.data[yi * m.w + xi]) return S.insts[k];
  }
  return null;
}

function setMode(m) {
  S.mode = m;
  $("#mode").textContent = { edit: "編集", new: "新規: クリックかドラッグ", brush: `ブラシ消去 r=${S.brush}` }[m];
  draw();
}

function renderStatus() {
  const st = $("#img-status");
  st.textContent = S.image.status;
  st.className = `badge ${S.image.status}`;
  // 承認済みの画像は推論をロックする
  const approved = S.image.status === "approved";
  $("#btn-repredict").hidden = approved;
  $("#btn-unapprove").hidden = !approved;
}

function renderPanel() {
  const ol = $("#inst-list");
  ol.innerHTML = "";
  S.insts.forEach((inst, idx) => {
    const li = document.createElement("li");
    li.dataset.id = inst.id;
    if (S.sel.includes(inst.id)) li.className = "sel";
    const opts = S.project.classes.map((c) => `<option ${c === inst.label ? "selected" : ""}>${c}</option>`).join("");
    const attrs = ["occluded", "truncated", "iscrowd"]
      .filter((a) => S.project.attributes.includes(a))
      .map((a) => `<label><input type="checkbox" data-attr="${a}" ${inst.attrs[a] ? "checked" : ""}>${a}</label>`).join("");
    li.innerHTML = `<div class="head"><span class="sw" style="background:rgb(${color(idx).join(",")})"></span>#${idx + 1}
      <select class="label">${opts}</select><span class="score">${inst.source} ${inst.score.toFixed(2)}</span></div>
      <div class="attrs">${attrs}</div>
      <div class="row"><button class="split">分割</button><button class="del">削除</button></div>`;
    li.addEventListener("click", (e) => {
      if (e.target.closest("select,input,button")) return;
      selectInst(inst.id, e.ctrlKey || e.metaKey);
    });
    li.querySelector(".label").addEventListener("change", (e) => patchInst(inst, { label: e.target.value }));
    li.querySelectorAll("[data-attr]").forEach((cb) =>
      cb.addEventListener("change", (e) => patchInst(inst, { attrs: { [cb.dataset.attr]: e.target.checked } })));
    li.querySelector(".del").addEventListener("click", () => deleteInst(inst.id));
    li.querySelector(".split").addEventListener("click", () => splitInst(inst.id));
    ol.append(li);
  });
}

function selectInst(id, multi = false) {
  if (id == null) S.sel = [];
  else if (multi) S.sel = S.sel.includes(id) ? S.sel.filter((x) => x !== id) : [...S.sel, id];
  else S.sel = [id];
  renderPanel();
  draw();
}

function replaceInst(updated) {
  const i = S.insts.findIndex((x) => x.id === updated.id);
  const p = prepInst(updated);
  if (i >= 0) S.insts[i] = p; else S.insts.push(p);
}

let busy = false;
async function run(fn) {
  if (busy) return;
  busy = true;
  cv.style.cursor = "progress";
  try {
    await fn();
    S.image.status = S.image.status === "approved" ? "approved" : "in_review";
    renderStatus();
  } catch (e) { toast(e.message); }
  finally { busy = false; cv.style.cursor = ""; renderPanel(); draw(); }
}

const base = () => `/api/images/${S.image.id}/instances`;

function refine(inst, change) {
  const p = inst.sam_prompt || {};
  const body = { box: p.box || null, points: p.points || [], labels: p.labels || [], ...change };
  return run(async () => replaceInst(await api("POST", `${base()}/${inst.id}:refine?max=${DISPLAY_MAX}`, body)));
}

function createInst(body) {
  return run(async () => {
    const inst = await api("POST", `${base()}?max=${DISPLAY_MAX}`, { label: $("#new-label").value, ...body });
    replaceInst(inst);
    S.sel = [inst.id];
    setMode("edit");
  });
}

function patchInst(inst, body) {
  return run(async () => Object.assign(inst, await api("PATCH", `${base()}/${inst.id}`, body), { _layer: null }));
}

function deleteInst(id) {
  return run(async () => {
    await api("DELETE", `${base()}/${id}`);
    S.insts = S.insts.filter((x) => x.id !== id);
    S.sel = S.sel.filter((x) => x !== id);
  });
}

function splitInst(id) {
  return run(async () => {
    const parts = await api("POST", `${base()}/${id}:split?max=${DISPLAY_MAX}`);
    parts.forEach(replaceInst);
    S.sel = parts.map((p) => p.id);
  });
}

function mergeSel() {
  if (S.sel.length < 2) return toast("Ctrl+クリックで 2 つ以上選択してください");
  const ids = [...S.sel];
  return run(async () => {
    const m = await api("POST", `${base()}:merge?max=${DISPLAY_MAX}`, { ids });
    S.insts = S.insts.filter((x) => !ids.slice(1).includes(x.id));
    replaceInst(m);
    S.sel = [m.id];
  });
}

async function approve() {
  try {
    const r = await api("POST", `/api/images/${S.image.id}:approve`);
    toast("承認しました", true);
    if (r.next_id) location.hash = `#/i/${r.next_id}`;
    else location.hash = `#/p/${S.project.id}`;
  } catch (e) { toast(e.message); }
}

$("#btn-approve").addEventListener("click", approve);
$("#btn-skip").addEventListener("click", async () => {
  const r = await api("POST", `/api/images/${S.image.id}:skip`);
  location.hash = r.next_id ? `#/i/${r.next_id}` : `#/p/${S.project.id}`;
});
$("#btn-repredict").addEventListener("click", () => {
  if (!confirm("この画像を再推論します。ユーザー修正は破棄されます。")) return;
  run(async () => {
    await api("POST", `/api/images/${S.image.id}:predict`);
    S.sel = [];
    await loadInstances();
    S.image.status = "predicted";
  });
});

$("#btn-unapprove").addEventListener("click", async () => {
  try {
    await api("POST", `/api/images/${S.image.id}:unapprove`);
    S.image.status = "in_review";
    renderStatus();
  } catch (e) { toast(e.message); }
});

// ---- L2 再問合せ ----
function clearProposals() {
  S.proposals = null;
  S.requeryEvent = null;
  $("#proposals").hidden = true;
  $("#l2-status").textContent = "";
}

function proposalText(p) {
  const n = (id) => S.insts.findIndex((i) => i.id === id) + 1;
  if (p.kind === "add") return `追加: ${p.label}`;
  if (p.kind === "remove") return `削除: #${n(p.instance_id)} ${p.label}`;
  return `ラベル変更: #${n(p.instance_id)} ${p.from} → ${p.label}`;
}

function renderProposals() {
  const ul = $("#proposal-list");
  ul.innerHTML = "";
  S.proposals.forEach((p, k) => {
    const li = document.createElement("li");
    li.innerHTML = `<input type="checkbox" ${p.checked ? "checked" : ""}><span>提案${k + 1} ${proposalText(p)}</span>`;
    li.querySelector("input").addEventListener("change", (e) => { p.checked = e.target.checked; draw(); });
    ul.append(li);
  });
  $("#proposals").hidden = S.proposals.length === 0;
}

$("#btn-requery").addEventListener("click", async (e) => {
  const text = $("#feedback").value.trim();
  if (!text) return toast("指摘を入力してください");
  e.target.disabled = true;
  $("#l2-status").textContent = "問い合わせ中…";
  try {
    const r = await api("POST", `/api/images/${S.image.id}:requery?max=${DISPLAY_MAX}`, { text });
    S.requeryEvent = r.event_id;
    S.proposals = r.proposals.map((p) => {
      p.checked = true;
      if (p.preview_rle) {
        const m = rleDecode(p.preview_rle);
        const c = document.createElement("canvas");
        c.width = m.w; c.height = m.h;
        const g = c.getContext("2d"), id = g.createImageData(m.w, m.h);
        for (let i = 0; i < m.data.length; i++) if (m.data[i]) { const o = i * 4; id.data[o] = 255; id.data[o + 1] = 211; id.data[o + 2] = 61; id.data[o + 3] = 120; }
        g.putImageData(id, 0, 0);
        p._layer = c;
      }
      return p;
    });
    $("#l2-status").textContent = r.proposals.length ? `${r.proposals.length} 件の提案（${(r.latency_ms / 1000).toFixed(1)} 秒）` : "変更の提案はありませんでした。L1 操作で直してください";
    renderProposals();
    draw();
  } catch (err) { toast(err.message); $("#l2-status").textContent = ""; }
  finally { e.target.disabled = false; }
});

$("#btn-apply").addEventListener("click", () => {
  const accept = S.proposals.map((p, k) => (p.checked ? k : -1)).filter((k) => k >= 0);
  const eid = S.requeryEvent;
  run(async () => {
    await api("POST", `/api/images/${S.image.id}/requery/${eid}:apply`, { accept });
    clearProposals();
    $("#feedback").value = "";
    await loadInstances();
    toast(`${accept.length} 件を適用しました`, true);
  });
});

$("#btn-discard").addEventListener("click", async () => {
  // 全件却下も記録する（L3 の素材）
  if (S.requeryEvent) await api("POST", `/api/images/${S.image.id}/requery/${S.requeryEvent}:apply`, { accept: [] });
  clearProposals();
  draw();
});

// ---- mouse ----
let drag = null, hover = null, space = false;

cv.addEventListener("contextmenu", (e) => e.preventDefault());

cv.addEventListener("mousedown", (e) => {
  const [x, y] = toDisp(e);
  if (e.button === 1 || (e.button === 0 && space)) {
    drag = { kind: "pan", sx: e.clientX, sy: e.clientY, ox: V.ox, oy: V.oy };
    return;
  }
  if (e.button === 2) {
    const s = selected();
    if (s && S.sel.length === 1 && S.mode === "edit") {
      const [ox, oy] = toOrig([x, y]);
      refine(s, { points: [...(s.sam_prompt.points || []), [ox, oy]], labels: [...(s.sam_prompt.labels || []), 0] });
    }
    return;
  }
  if (e.button !== 0) return;
  if (S.mode === "brush") {
    if (!selected()) return toast("消去するインスタンスを選択してください");
    drag = { kind: "brush", pts: [[x, y]] };
  } else {
    drag = { kind: "box", x0: x, y0: y, x, y, moved: false, shift: e.shiftKey, ctrl: e.ctrlKey || e.metaKey };
  }
});

window.addEventListener("mousemove", (e) => {
  if ($("#view-editor").hidden) return;
  hover = toDisp(e);
  if (!drag) { if (S.mode === "brush") draw(); return; }
  if (drag.kind === "pan") {
    V.ox = drag.ox + (e.clientX - drag.sx) * devicePixelRatio;
    V.oy = drag.oy + (e.clientY - drag.sy) * devicePixelRatio;
  } else if (drag.kind === "brush") {
    drag.pts.push(hover);
  } else {
    [drag.x, drag.y] = hover;
    if (Math.hypot(drag.x - drag.x0, drag.y - drag.y0) * V.zoom > 6) drag.moved = true;
  }
  draw();
});

window.addEventListener("mouseup", (e) => {
  if (!drag) return;
  const d = drag;
  drag = null;
  if (d.kind === "pan") return;
  if (d.kind === "brush") {
    const s = selected();
    const pts = d.pts.map(toOrig);
    run(async () => replaceInst(await api("POST", `${base()}/${s.id}:erase?max=${DISPLAY_MAX}`, { strokes: [{ points: pts, radius: S.brush / V.scale }] })));
    return;
  }
  const s = selected();
  if (d.moved) {
    const [a, b] = [toOrig([d.x0, d.y0]), toOrig([d.x, d.y])];
    const box = [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
    if (S.mode === "new" || !s || S.sel.length !== 1) createInst({ box });
    else refine(s, { box });
    return;
  }
  const pt = toOrig([d.x0, d.y0]);
  if (S.mode === "new") return createInst({ points: [pt], labels: [1] });
  if (d.shift || d.ctrl || !s) {
    const hit = instAt([d.x0, d.y0]);
    if (hit || !d.ctrl) selectInst(hit ? hit.id : null, d.ctrl);
    return;
  }
  if (S.sel.length === 1) refine(s, { points: [...(s.sam_prompt.points || []), pt], labels: [...(s.sam_prompt.labels || []), 1] });
});

cv.addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = cv.getBoundingClientRect();
  const mx = (e.clientX - r.left) * devicePixelRatio, my = (e.clientY - r.top) * devicePixelRatio;
  const f = Math.exp(-e.deltaY * 0.0015);
  V.ox = mx - (mx - V.ox) * f;
  V.oy = my - (my - V.oy) * f;
  V.zoom *= f;
  draw();
}, { passive: false });

// ---- keyboard ----
window.addEventListener("keydown", (e) => {
  if ($("#view-editor").hidden || e.target.closest("input,select,textarea")) return;
  const k = e.key;
  if (k === " ") { space = true; e.preventDefault(); }
  else if (k === "Escape") { setMode("edit"); selectInst(null); }
  else if (k === "n" || k === "N") setMode(S.mode === "new" ? "edit" : "new");
  else if (k === "b" || k === "B") setMode(S.mode === "brush" ? "edit" : "brush");
  else if (k === "[") { S.brush = Math.max(2, Math.round(S.brush / 1.25)); setMode(S.mode); }
  else if (k === "]") { S.brush = Math.round(S.brush * 1.25) + 1; setMode(S.mode); }
  else if (k === "Delete" || k === "Backspace") { if (S.sel.length) S.sel.slice().forEach(deleteInst); }
  else if (k === "m" || k === "M") mergeSel();
  else if (k === "a" || k === "A") approve();
  else if (k === "f" || k === "F") fit();
  else if (k === "Tab") {
    e.preventDefault();
    if (!S.insts.length) return;
    const i = S.insts.findIndex((x) => x.id === S.sel[0]);
    selectInst(S.insts[(i + (e.shiftKey ? -1 : 1) + S.insts.length) % S.insts.length].id);
  }
});
window.addEventListener("keyup", (e) => { if (e.key === " ") space = false; });

route();
