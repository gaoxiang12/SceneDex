import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';

const OBB_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

// Global Z-up convention matching SceneDex / ARKitScenes world frame
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const state = {
  sceneData: null,
  objectsById: new Map(),
  meshesById: new Map(),
  wallMeshes: [],
  glassMeshes: [],
  floorMesh: null,
  groundLinesGroup: null,
  obbHelper: null,
  selectedId: null,
  hoveredId: null,
  filter: 'all',
  search: '',
  wallMode: 'solid',
  showGround: true,
  showLabels: true,
  showObb: true,
  isDirty: false,
  camAnim: null,
  roomBounds: { cx: 0, cy: 0, cz: 0, zFloor: -1.21, zCeil: 1.15, theta: 0.5318 },
};

// DOM elements
const canvas = document.getElementById('canvas3d');
const viewportWrap = document.getElementById('viewport-wrap');
const labelsLayer = document.getElementById('labels-layer');
const hoverTip = document.getElementById('hover-tip');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingText = document.getElementById('loading-text');
const objectListEl = document.getElementById('object-list');
const searchInput = document.getElementById('search-input');
const emptyStateEl = document.getElementById('empty-state');
const inspectorBodyEl = document.getElementById('inspector-body');
const editForm = document.getElementById('edit-form');
const dirtyIndicator = document.getElementById('dirty-indicator');
const toastEl = document.getElementById('toast');

let toastTimer = null;
function showToast(msg, isError = false) {
  toastEl.textContent = msg;
  toastEl.className = isError ? 'toast error' : 'toast';
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add('hidden'), 2600);
}

// ---------------------------------------------------------------------------
// Three.js Scene Setup
// ---------------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x090e19);

const camera = new THREE.PerspectiveCamera(48, 1, 0.05, 80);
camera.up.set(0, 0, 1);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.495;
controls.minDistance = 0.45;
controls.maxDistance = 24;

// Crisp 3-point architectural lighting
scene.add(new THREE.HemisphereLight(0xdbeafe, 0x263147, 0.95));
const dir1 = new THREE.DirectionalLight(0xfff8eb, 1.15);
dir1.position.set(6, -6, 10);
scene.add(dir1);
const dir2 = new THREE.DirectionalLight(0x93c5fd, 0.55);
dir2.position.set(-7, 7, 6);
scene.add(dir2);

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();

function resizeRenderer() {
  const w = viewportWrap.clientWidth;
  const h = viewportWrap.clientHeight;
  if (w <= 0 || h <= 0) return;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
window.addEventListener('resize', resizeRenderer);
resizeRenderer();

// ---------------------------------------------------------------------------
// Coordinate helpers (Manhattan -> World Z-up for camera presets)
// ---------------------------------------------------------------------------
function manhattanToWorldVec(mx, my, mz) {
  const th = state.roomBounds.theta;
  const c = Math.cos(th), s = Math.sin(th);
  return new THREE.Vector3(c * mx - s * my, s * mx + c * my, mz);
}

function animateCameraTo(pos, target, durationMs = 480) {
  state.camAnim = {
    startPos: camera.position.clone(),
    endPos: pos.clone(),
    startTarget: controls.target.clone(),
    endTarget: target.clone(),
    t0: performance.now(),
    dur: durationMs,
  };
}

function applyCameraPreset(name) {
  document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === name));
  const { zFloor, zCeil } = state.roomBounds;
  const presets = {
    dollhouse: {
      pos: manhattanToWorldVec(4.8, -5.8, zCeil + 5.6),
      tgt: manhattanToWorldVec(-0.8, -1.0, zFloor + 0.55),
    },
    kitchen: {
      pos: manhattanToWorldVec(-0.8, 0.6, zFloor + 1.65),
      tgt: manhattanToWorldVec(-3.4, -2.0, zFloor + 0.85),
    },
    living: {
      pos: manhattanToWorldVec(-1.4, -0.4, zFloor + 1.55),
      tgt: manhattanToWorldVec(1.6, -0.6, zFloor + 0.65),
    },
    tv: {
      pos: manhattanToWorldVec(0.5, -1.3, zFloor + 1.35),
      tgt: manhattanToWorldVec(1.0, 1.25, zFloor + 0.95),
    },
    top: {
      pos: manhattanToWorldVec(-0.8, -1.35, zCeil + 11.2),
      tgt: manhattanToWorldVec(-0.8, -1.3, zFloor + 0.2),
    },
  };
  const p = presets[name] || presets.dollhouse;
  animateCameraTo(p.pos, p.tgt, 520);
}

// ---------------------------------------------------------------------------
// Wall display mode (solid / translucent / cutaway / hidden)
// ---------------------------------------------------------------------------
function applyWallMode(mode) {
  state.wallMode = mode;
  document.querySelectorAll('[data-wall]').forEach(b => b.classList.toggle('active', b.dataset.wall === mode));
  const zFloor = state.roomBounds.zFloor;

  for (const m of state.wallMeshes) {
    m.visible = mode !== 'hidden';
    if (mode === 'hidden') continue;
    if (mode === 'translucent') {
      m.material.transparent = true;
      m.material.opacity = 0.22;
      m.material.depthWrite = false;
      m.scale.set(1, 1, 1);
      m.position.z = 0;
    } else if (mode === 'cutaway') {
      m.material.transparent = false;
      m.material.opacity = 1.0;
      m.material.depthWrite = true;
      // Scale wall cleanly downward toward floor to 0.55m dollhouse cutaway height
      const s = 0.26;
      m.scale.set(1, 1, s);
      m.position.z = zFloor * (1 - s);
    } else {
      m.material.transparent = false;
      m.material.opacity = 1.0;
      m.material.depthWrite = true;
      m.scale.set(1, 1, 1);
      m.position.z = 0;
    }
    m.material.needsUpdate = true;
  }
  for (const g of state.glassMeshes) {
    g.visible = mode === 'solid' || mode === 'translucent';
  }
}

// ---------------------------------------------------------------------------
// Object styling, hover & selection highlight
// ---------------------------------------------------------------------------
function colorHexForObject(obj) {
  const extra = obj.extra || {};
  if (extra.user_edited) return '#4ade80';
  if (extra.stage5_fixture) return '#ffb84d';
  return '#38e8ff';
}

function updateMeshHighlight(iid) {
  const meshes = state.meshesById.get(iid);
  if (!meshes || meshes.length === 0) return;
  for (const mesh of meshes) {
    if (!mesh.material) continue;
    const mat = mesh.material;
    if (iid === state.selectedId) {
      mat.emissive.setHex(0x0ea5e9);
      mat.emissiveIntensity = 0.52;
    } else if (iid === state.hoveredId) {
      mat.emissive.setHex(0x38bdf8);
      mat.emissiveIntensity = 0.28;
    } else {
      mat.emissive.setHex(0x000000);
      mat.emissiveIntensity = 0.0;
    }
  }
}

function updateSelectedOBB() {
  if (state.obbHelper) {
    scene.remove(state.obbHelper);
    state.obbHelper.geometry.dispose();
    state.obbHelper.material.dispose();
    state.obbHelper = null;
  }
  if (!state.showObb || !state.selectedId) return;
  const obj = state.objectsById.get(state.selectedId);
  if (!obj || !obj.corners_3d || obj.corners_3d.length !== 8) return;

  const positions = [];
  for (const [i, j] of OBB_EDGES) {
    positions.push(...obj.corners_3d[i], ...obj.corners_3d[j]);
  }
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  const mat = new THREE.LineBasicMaterial({ color: 0x38e8ff, transparent: true, opacity: 0.95 });
  state.obbHelper = new THREE.LineSegments(geom, mat);
  scene.add(state.obbHelper);
}

function focusObject(iid) {
  const obj = state.objectsById.get(iid);
  if (!obj) return;
  const ctr = new THREE.Vector3(...obj.obb.center);
  const maxExt = Math.max(...obj.obb.extent, 0.35);
  const dist = Math.max(1.35, Math.min(4.2, maxExt * 2.2));
  const dir = camera.position.clone().sub(controls.target);
  if (dir.lengthSq() < 1e-4) dir.set(1, -1, 0.8);
  dir.normalize();
  dir.z = Math.max(0.28, Math.min(0.68, dir.z));
  dir.normalize();
  animateCameraTo(ctr.clone().addScaledVector(dir, dist), ctr, 460);
}

function selectObject(iid, scrollSidebar = true) {
  const prev = state.selectedId;
  state.selectedId = iid;
  if (prev) updateMeshHighlight(prev);
  if (iid) updateMeshHighlight(iid);
  updateSelectedOBB();
  renderSidebarSelection(scrollSidebar);
  renderInspector();
  updateLabelStyles();
}

// ---------------------------------------------------------------------------
// Left Sidebar List
// ---------------------------------------------------------------------------
function updateCounts() {
  const all = [...state.objectsById.values()];
  const fixtures = all.filter(o => (o.extra || {}).stage5_fixture);
  const edited = all.filter(o => (o.extra || {}).user_edited);
  document.getElementById('cnt-all').textContent = all.length;
  document.getElementById('cnt-obj').textContent = all.length - fixtures.length;
  document.getElementById('cnt-fix').textContent = fixtures.length;
  document.getElementById('cnt-edit').textContent = edited.length;
}

function renderObjectList() {
  const q = state.search.trim().toLowerCase();
  const items = [...state.objectsById.values()].filter(obj => {
    const ex = obj.extra || {};
    if (state.filter === 'objects' && ex.stage5_fixture) return false;
    if (state.filter === 'fixtures' && !ex.stage5_fixture) return false;
    if (state.filter === 'edited' && !ex.user_edited) return false;
    if (!q) return true;
    const p = obj.profile;
    const hay = [
      obj.instance_id, p.category, p.fine_grained_name, ex.name_zh || '',
      p.brand || '', (p.ocr_text || []).join(' '), p.material || '', p.state || '',
      p.description || '', ex.description_zh || '',
    ].join(' ').toLowerCase();
    return hay.includes(q);
  });

  objectListEl.innerHTML = '';
  for (const obj of items) {
    const ex = obj.extra || {};
    const p = obj.profile;
    const div = document.createElement('div');
    div.className = 'obj-item' + (obj.instance_id === state.selectedId ? ' selected' : '');
    div.dataset.id = obj.instance_id;

    let tagHtml = '';
    if (ex.user_edited) tagHtml = '<span class="obj-tag edited">已改</span>';
    else if (ex.stage5_fixture) tagHtml = '<span class="obj-tag fixture">立面</span>';
    else tagHtml = `<span class="obj-tag">${p.category}</span>`;

    const zh = ex.name_zh || p.fine_grained_name;
    div.innerHTML = `
      <span class="obj-swatch" style="background:${colorHexForObject(obj)}"></span>
      <div class="obj-text">
        <div class="obj-zh">${escapeHtml(zh)}</div>
        <div class="obj-en">${escapeHtml(obj.instance_id.replace('obj_', '#'))} · ${escapeHtml(p.fine_grained_name)}</div>
      </div>
      ${tagHtml}
    `;
    div.addEventListener('click', () => selectObject(obj.instance_id, false));
    div.addEventListener('dblclick', () => { selectObject(obj.instance_id, false); focusObject(obj.instance_id); });
    objectListEl.appendChild(div);
  }
}

function renderSidebarSelection(scrollIntoView) {
  objectListEl.querySelectorAll('.obj-item').forEach(el => {
    const isSel = el.dataset.id === state.selectedId;
    el.classList.toggle('selected', isSel);
    if (isSel && scrollIntoView) {
      el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    }
  });
}

function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

// ---------------------------------------------------------------------------
// Right Inspector & Live Semantic Editor
// ---------------------------------------------------------------------------
function setDirty(dirty) {
  state.isDirty = dirty;
  dirtyIndicator.textContent = dirty ? '● 有未保存的修改 (Ctrl+S)' : '';
}

function renderInspector() {
  const obj = state.selectedId ? state.objectsById.get(state.selectedId) : null;
  if (!obj) {
    emptyStateEl.classList.remove('hidden');
    inspectorBodyEl.classList.add('hidden');
    return;
  }
  emptyStateEl.classList.add('hidden');
  inspectorBodyEl.classList.remove('hidden');

  const p = obj.profile;
  const ex = obj.extra || {};
  document.getElementById('insp-id').textContent = obj.instance_id;

  const badge = document.getElementById('insp-source');
  if (ex.user_edited) {
    badge.textContent = '用户已修改';
    badge.className = 'badge edited';
  } else if (ex.stage5_fixture) {
    badge.textContent = 'Stage 5 建筑立面';
    badge.className = 'badge fixture';
  } else {
    badge.textContent = (p.source || 'Qwen4').replace('stage3_', '');
    badge.className = 'badge qwen';
  }

  const wdh = obj.wdh_cm || [0, 0, 0];
  const iouTxt = ex.stage4_mv_mask_iou ? ` · 多视角 IoU ${Number(ex.stage4_mv_mask_iou).toFixed(2)}` : '';
  document.getElementById('insp-dims').textContent = `实测 3D 尺寸：${wdh[0]} × ${wdh[1]} × ${wdh[2]} cm${iouTxt}`;

  const thumb = document.getElementById('insp-thumb');
  thumb.src = obj.thumb_url ? `${obj.thumb_url}?t=${Date.now()}` : '';
  thumb.style.display = obj.thumb_url ? 'block' : 'none';

  document.getElementById('btn-reset').classList.toggle('hidden', !ex.user_edited);

  editForm.elements['name_zh'].value = ex.name_zh || '';
  editForm.elements['category'].value = p.category || '';
  editForm.elements['fine_grained_name'].value = p.fine_grained_name || '';
  editForm.elements['brand'].value = p.brand || '';
  editForm.elements['mobility'].value = obj.mobility || 'semi_static';
  editForm.elements['ocr_text'].value = (p.ocr_text || []).join(', ');
  editForm.elements['color'].value = (p.color || []).join(', ');
  editForm.elements['material'].value = p.material || '';
  editForm.elements['contents'].value = p.contents || '';
  editForm.elements['state'].value = p.state || '';
  editForm.elements['volume_estimate'].value = p.volume_estimate || '';
  editForm.elements['spatial_relation'].value = p.spatial_relation || '';
  editForm.elements['description_zh'].value = ex.description_zh || '';
  editForm.elements['description'].value = p.description || '';
  setDirty(false);
}

async function saveCurrentEdits() {
  if (!state.selectedId) return;
  const fd = new FormData(editForm);
  const payload = Object.fromEntries(fd.entries());
  const btn = document.getElementById('btn-save');
  btn.disabled = true;
  btn.textContent = '保存中...';
  try {
    const resp = await fetch(`/api/objects/${encodeURIComponent(state.selectedId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '保存失败');
    state.objectsById.set(state.selectedId, data.object);
    updateCounts();
    renderObjectList();
    renderInspector();
    rebuildFloatingLabels();
    showToast(`已保存 ${state.selectedId} 并同步写入 scene_graph.json`);
  } catch (err) {
    showToast(`保存失败：${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = '保存修改';
  }
}

async function resetCurrentObject() {
  if (!state.selectedId) return;
  try {
    const resp = await fetch(`/api/objects/${encodeURIComponent(state.selectedId)}/reset`, { method: 'POST' });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '恢复失败');
    state.objectsById.set(state.selectedId, data.object);
    updateCounts();
    renderObjectList();
    renderInspector();
    rebuildFloatingLabels();
    showToast(`已恢复 ${state.selectedId} 的 Qwen 原始标注`);
  } catch (err) {
    showToast(`恢复失败：${err.message}`, true);
  }
}

async function deleteCurrentObject() {
  if (!state.selectedId) return;
  const iid = state.selectedId;
  const obj = state.objectsById.get(iid);
  const title = (obj && ((obj.extra || {}).name_zh || obj.profile.fine_grained_name)) || iid;
  if (!window.confirm(`确定要从场景地图中移除物体「${title} (${iid})」吗？\n（该操作会同步更新 scene_graph.json，被删记录会备份在 metadata.user_deleted_objects 中）`)) {
    return;
  }
  try {
    const resp = await fetch(`/api/objects/${encodeURIComponent(iid)}`, { method: 'DELETE' });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '移除失败');
    const meshes = state.meshesById.get(iid) || [];
    for (const m of meshes) m.visible = false;
    state.objectsById.delete(iid);
    state.selectedId = null;
    updateSelectedOBB();
    updateCounts();
    renderObjectList();
    renderInspector();
    rebuildFloatingLabels();
    showToast(`已移除 ${iid}（剩余 ${data.remaining} 个物体）`);
  } catch (err) {
    showToast(`移除失败：${err.message}`, true);
  }
}

// ---------------------------------------------------------------------------
// 3D Projected Floating Labels
// ---------------------------------------------------------------------------
const labelElements = new Map();

function rebuildFloatingLabels() {
  labelsLayer.innerHTML = '';
  labelElements.clear();
  for (const obj of state.objectsById.values()) {
    const ex = obj.extra || {};
    const el = document.createElement('div');
    el.className = 'label-3d' + (ex.stage5_fixture ? ' fixture' : '') + (obj.instance_id === state.selectedId ? ' selected' : '');
    const num = obj.instance_id.startsWith('obj_') ? `#${obj.instance_id.split('_')[1]} ` : '';
    const zh = ex.name_zh || obj.profile.fine_grained_name;
    el.textContent = `${num}${zh.slice(0, 12)}`;
    el.addEventListener('click', e => { e.stopPropagation(); selectObject(obj.instance_id, true); });
    el.addEventListener('dblclick', e => { e.stopPropagation(); selectObject(obj.instance_id, true); focusObject(obj.instance_id); });
    labelsLayer.appendChild(el);
    labelElements.set(obj.instance_id, { el, pos: new THREE.Vector3(...obj.obb.center) });
  }
}

function updateLabelStyles() {
  for (const [iid, rec] of labelElements.entries()) {
    rec.el.classList.toggle('selected', iid === state.selectedId);
  }
}

function projectLabels() {
  if (!state.showLabels) {
    labelsLayer.style.display = 'none';
    return;
  }
  labelsLayer.style.display = 'block';
  const w = viewportWrap.clientWidth;
  const h = viewportWrap.clientHeight;
  const tmp = new THREE.Vector3();
  const placed = [];

  // Sort closer objects first so near labels win collisions; selected label always wins!
  const entries = [...labelElements.entries()].map(([iid, rec]) => {
    const d = camera.position.distanceTo(rec.pos);
    return { iid, rec, d: iid === state.selectedId ? -1 : d };
  }).sort((a, b) => a.d - b.d);

  for (const { iid, rec } of entries) {
    const meshes = state.meshesById.get(iid);
    if (meshes && meshes.length > 0 && !meshes[0].visible) {
      rec.el.style.display = 'none';
      continue;
    }
    tmp.copy(rec.pos);
    tmp.z += 0.12;
    tmp.project(camera);
    if (tmp.z < -1 || tmp.z > 1) {
      rec.el.style.display = 'none';
      continue;
    }
    const sx = (tmp.x * 0.5 + 0.5) * w;
    const sy = (-tmp.y * 0.5 + 0.5) * h;
    if (sx < 12 || sx > w - 12 || sy < 16 || sy > h - 24) {
      rec.el.style.display = 'none';
      continue;
    }
    // Simple 2D overlap culling (selected label always shown)
    const box = [sx - 56, sy - 22, sx + 56, sy + 2];
    const hit = iid !== state.selectedId && placed.some(b => !(box[2] < b[0] || box[0] > b[2] || box[3] < b[1] || box[1] > b[3]));
    if (hit) {
      rec.el.style.display = 'none';
      continue;
    }
    placed.push(box);
    rec.el.style.display = 'block';
    rec.el.style.left = `${sx.toFixed(1)}px`;
    rec.el.style.top = `${sy.toFixed(1)}px`;
  }
}

// ---------------------------------------------------------------------------
// Pointer Picking (Click / Double-Click / Hover)
// ---------------------------------------------------------------------------
function pickObjectAtEvent(ev) {
  const rect = canvas.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);

  const pickables = [];
  for (const arr of state.meshesById.values()) {
    for (const m of arr) {
      if (m.visible) pickables.push(m);
    }
  }
  const hits = raycaster.intersectObjects(pickables, false);
  if (hits.length === 0) return null;
  return hits[0].object.userData.instanceId || null;
}

let pointerDownXY = null;
canvas.addEventListener('pointerdown', ev => {
  pointerDownXY = [ev.clientX, ev.clientY];
});
canvas.addEventListener('pointerup', ev => {
  if (!pointerDownXY) return;
  const dist = Math.hypot(ev.clientX - pointerDownXY[0], ev.clientY - pointerDownXY[1]);
  pointerDownXY = null;
  if (dist > 5) return; // dragged to orbit
  const iid = pickObjectAtEvent(ev);
  if (iid) selectObject(iid, true);
});
canvas.addEventListener('dblclick', ev => {
  const iid = pickObjectAtEvent(ev);
  if (iid) {
    selectObject(iid, true);
    focusObject(iid);
  }
});
canvas.addEventListener('pointermove', ev => {
  const iid = pickObjectAtEvent(ev);
  if (iid !== state.hoveredId) {
    const prev = state.hoveredId;
    state.hoveredId = iid;
    if (prev) updateMeshHighlight(prev);
    if (iid) updateMeshHighlight(iid);
  }
  if (iid) {
    canvas.style.cursor = 'pointer';
    const obj = state.objectsById.get(iid);
    const zh = (obj.extra || {}).name_zh || obj.profile.fine_grained_name;
    const wdh = obj.wdh_cm || [0, 0, 0];
    hoverTip.innerHTML = `<b>${escapeHtml(zh)}</b><div class="tip-sub">${escapeHtml(obj.profile.fine_grained_name)} · ${wdh[0]}×${wdh[1]}×${wdh[2]} cm</div>`;
    const rect = viewportWrap.getBoundingClientRect();
    hoverTip.style.left = `${Math.min(rect.width - 230, ev.clientX - rect.left + 14)}px`;
    hoverTip.style.top = `${Math.max(10, ev.clientY - rect.top - 12)}px`;
    hoverTip.classList.remove('hidden');
  } else {
    canvas.style.cursor = 'grab';
    hoverTip.classList.add('hidden');
  }
});

// ---------------------------------------------------------------------------
// Load Scene API + GLB + Ground Lines
// ---------------------------------------------------------------------------
async function init() {
  try {
    loadingText.textContent = '正在加载场景图元数据与 Qwen4 细粒度语义...';
    const resp = await fetch('/api/scene');
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    state.sceneData = data;

    const meta = data.metadata || {};
    state.roomBounds.zFloor = Number(meta.stage5_floor_z_m ?? -1.214);
    state.roomBounds.zCeil = Number(meta.stage5_ceiling_z_m ?? 1.146);
    state.roomBounds.theta = ((Number(meta.stage5_manhattan_yaw_deg ?? 30.47)) * Math.PI) / 180.0;

    for (const obj of data.objects) {
      state.objectsById.set(obj.instance_id, obj);
    }

    const nWalls = meta.stage5_num_walls ?? data.structures.filter(s => s.label === 'wall').length;
    const nFix = data.objects.filter(o => (o.extra || {}).stage5_fixture).length;
    const nObj = data.objects.length - nFix;
    document.getElementById('scene-stats').textContent =
      `Scene ${data.scene_id} · ${meta.stage5_room_area_m2 ?? 27.4} m² · ${nWalls} 墙体 · ${nFix} 建筑立面 · ${nObj} Qwen4 物体`;

    document.getElementById('arch-summary').innerHTML = `
      <div><b>建筑壳体：</b>${nWalls} 面实测内墙 · 1 入口门 · 1 阳台落地窗</div>
      <div><b>房间尺寸：</b>套内面积 ${meta.stage5_room_area_m2 ?? 27.4} m² · 层高 ${(state.roomBounds.zCeil - state.roomBounds.zFloor).toFixed(2)} m</div>
      <div><b>语义模型：</b>${escapeHtml(meta.stage3_model || 'Qwen4-35B-A3B-FP8')}</div>
      <div><b>几何模型：</b>SpatialLM1.1 + Hunyuan3D-2.1 + Metric6D</div>
    `;

    updateCounts();
    renderObjectList();

    // Build Ground Polylines group
    const glGroup = new THREE.Group();
    for (const gl of data.ground_lines || []) {
      if (!gl.points_3d || gl.points_3d.length < 2) continue;
      const pts = gl.points_3d.map(p => new THREE.Vector3(p[0], p[1], p[2] + 0.008));
      if (gl.closed) pts.push(pts[0].clone());
      const geom = new THREE.BufferGeometry().setFromPoints(pts);
      const col = gl.color_rgb ? new THREE.Color(gl.color_rgb[0] / 255, gl.color_rgb[1] / 255, gl.color_rgb[2] / 255) : new THREE.Color(0x38e8ff);
      const mat = new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: gl.line_id === 'floor_perimeter' ? 0.95 : 0.55 });
      glGroup.add(new THREE.Line(geom, mat));
    }
    state.groundLinesGroup = glGroup;
    scene.add(glGroup);

    // Subtle dark architectural reference grid under floor
    const gridHelper = new THREE.GridHelper(16, 32, 0x1e2d48, 0x131d30);
    gridHelper.rotation.x = Math.PI / 2; // XY plane for Z-up
    gridHelper.position.set(0, -1.2, state.roomBounds.zFloor - 0.05);
    scene.add(gridHelper);

    // Load complete Stage 5 GLB
    loadingText.textContent = '正在加载 3D 建筑 + 家具模型 (17 MB)...';
    const loader = new GLTFLoader();
    const gltf = await loader.loadAsync(data.glb_url);

    gltf.scene.traverse(node => {
      if (!node.isMesh) return;
      let name = '';
      for (let cur = node; cur; cur = cur.parent) {
        if (cur.name && (state.objectsById.has(cur.name) || cur.name === 'arch_floor' || cur.name.startsWith('wall_'))) {
          name = cur.name;
          break;
        }
      }
      if (!name) name = node.name || (node.parent && node.parent.name) || '';
      const hasVertexColors = Boolean(node.geometry && node.geometry.attributes && node.geometry.attributes.color);

      if (name === 'arch_floor') {
        node.material = new THREE.MeshStandardMaterial({
          vertexColors: hasVertexColors,
          color: hasVertexColors ? 0xffffff : 0x9c7e5c,
          roughness: 0.85,
          metalness: 0.04,
          side: THREE.DoubleSide,
        });
        state.floorMesh = node;
      } else if (name.startsWith('wall_') && name.includes('glass')) {
        node.material = new THREE.MeshPhysicalMaterial({
          color: 0x67d8ff,
          transparent: true,
          opacity: 0.28,
          roughness: 0.12,
          metalness: 0.1,
          side: THREE.DoubleSide,
          depthWrite: false,
        });
        state.glassMeshes.push(node);
      } else if (name.startsWith('wall_')) {
        node.material = new THREE.MeshStandardMaterial({
          vertexColors: hasVertexColors,
          color: hasVertexColors ? 0xffffff : 0xd6dce4,
          roughness: 0.88,
          metalness: 0.02,
          side: THREE.DoubleSide,
        });
        state.wallMeshes.push(node);
      } else if (state.objectsById.has(name)) {
        node.material = new THREE.MeshStandardMaterial({
          vertexColors: hasVertexColors,
          color: hasVertexColors ? 0xffffff : 0xc8d2e0,
          roughness: 0.62,
          metalness: 0.12,
          side: THREE.DoubleSide,
        });
        node.userData.instanceId = name;
        if (!state.meshesById.has(name)) state.meshesById.set(name, []);
        state.meshesById.get(name).push(node);
      } else {
        if (name && (name.startsWith('obj_') || name.startsWith('arch_countertop'))) {
          node.visible = false;
        }
      }
    });

    scene.add(gltf.scene);
    rebuildFloatingLabels();
    applyWallMode('solid');
    applyCameraPreset('dollhouse');
    loadingOverlay.classList.add('hidden');
  } catch (err) {
    console.error(err);
    loadingText.textContent = `加载失败：${err.message}`;
  }
}

// ---------------------------------------------------------------------------
// UI Event Wiring
// ---------------------------------------------------------------------------
document.querySelectorAll('[data-cam]').forEach(btn => {
  btn.addEventListener('click', () => applyCameraPreset(btn.dataset.cam));
});
document.querySelectorAll('[data-wall]').forEach(btn => {
  btn.addEventListener('click', () => applyWallMode(btn.dataset.wall));
});
document.getElementById('btn-ground').addEventListener('click', e => {
  state.showGround = !state.showGround;
  e.currentTarget.classList.toggle('active', state.showGround);
  if (state.groundLinesGroup) state.groundLinesGroup.visible = state.showGround;
});
document.getElementById('btn-labels').addEventListener('click', e => {
  state.showLabels = !state.showLabels;
  e.currentTarget.classList.toggle('active', state.showLabels);
});
document.getElementById('btn-obb').addEventListener('click', e => {
  state.showObb = !state.showObb;
  e.currentTarget.classList.toggle('active', state.showObb);
  updateSelectedOBB();
});

searchInput.addEventListener('input', () => {
  state.search = searchInput.value;
  renderObjectList();
});
document.getElementById('filter-tabs').addEventListener('click', e => {
  const btn = e.target.closest('.tab');
  if (!btn) return;
  state.filter = btn.dataset.filter;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t === btn));
  renderObjectList();
});

editForm.addEventListener('input', () => setDirty(true));
editForm.addEventListener('submit', e => { e.preventDefault(); saveCurrentEdits(); });
document.getElementById('btn-focus').addEventListener('click', () => state.selectedId && focusObject(state.selectedId));
document.getElementById('btn-reset').addEventListener('click', resetCurrentObject);
document.getElementById('btn-delete').addEventListener('click', deleteCurrentObject);

window.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
    if (state.selectedId) {
      e.preventDefault();
      saveCurrentEdits();
    }
  }
});

// ---------------------------------------------------------------------------
// Animation Loop
// ---------------------------------------------------------------------------
function animate() {
  requestAnimationFrame(animate);
  if (state.camAnim) {
    const a = state.camAnim;
    const u = Math.min(1, (performance.now() - a.t0) / a.dur);
    const ease = 1 - Math.pow(1 - u, 3);
    camera.position.lerpVectors(a.startPos, a.endPos, ease);
    controls.target.lerpVectors(a.startTarget, a.endTarget, ease);
    if (u >= 1) state.camAnim = null;
  }
  controls.update();
  renderer.render(scene, camera);
  projectLabels();
}

init();
animate();
