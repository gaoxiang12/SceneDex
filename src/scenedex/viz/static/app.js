import * as THREE from './vendor/three.module.min.js';
import { OrbitControls } from './vendor/OrbitControls.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { parseZipArrayBuffer, guessMimeType } from './vendor/mini_zip.js';

const OBB_EDGES = [
  [0, 1], [1, 2], [2, 3], [3, 0],
  [4, 5], [5, 6], [6, 7], [7, 4],
  [0, 4], [1, 5], [2, 6], [3, 7],
];

// Global Z-up convention matching SceneDex world frame
THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const state = {
  scenesList: [],
  currentSceneId: null,
  sceneData: null,
  sceneRoot: null,
  gridHelper: null,
  objectsById: new Map(),
  meshesById: new Map(),
  wallMeshes: [],
  glassMeshes: [],
  bgSurfaceMeshes: [],
  floorMesh: null,
  groundLinesGroup: null,
  obbHelper: null,
  selectedId: null,
  hoveredId: null,
  hdSoloId: null,
  filter: 'all',
  search: '',
  wallMode: 'solid',
  showGround: true,
  showLabels: true,
  showObb: true,
  showVideo: true,
  videos: [],
  activeVideoId: null,
  videoCollapsed: false,
  videoExpanded: false,
  photoMode: 'crop',
  activePhotos: [],
  activePhotoIdx: 0,
  lightboxOpen: false,
  lightboxZoom: 1,
  isDirty: false,
  isStaticMode: false,
  isLocalZipScene: false,
  isPublicMode: false,
  sceneTokens: new Map(),
  currentSceneToken: '',
  staticManifest: null,
  activeObjectUrls: [],
  localZipFiles: new Map(),
  camAnim: null,
  roomBounds: { x0: -3, x1: 3, y0: -3, y1: 3, cx: 0, cy: 0, spanX: 5, spanY: 5, zFloor: -1.21, zCeil: 1.15, theta: 0.0 },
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
const videoDock = document.getElementById('video-dock');
const videoTabsEl = document.getElementById('video-tabs');
const sceneVideo = document.getElementById('scene-video');
const btnVideoToggle = document.getElementById('btn-video');
const btnVideoExpand = document.getElementById('btn-video-expand');
const btnVideoCollapse = document.getElementById('btn-video-collapse');
const btnSeekVideo = document.getElementById('btn-seek-video');
const sceneSelect = document.getElementById('scene-select');
const btnExportJson = document.getElementById('btn-export-json');
const btnOpenBundle = document.getElementById('btn-open-bundle');
const bundleFileInput = document.getElementById('bundle-file-input');
const btnDownloadBundle = document.getElementById('btn-download-bundle');
const btnUploadVideo = document.getElementById('btn-upload-video');
const bundleDropOverlay = document.getElementById('bundle-drop-overlay');
const staticWelcomeOverlay = document.getElementById('static-welcome-overlay');
const btnWelcomeOpen = document.getElementById('btn-welcome-open');
const inspThumbWrap = document.getElementById('insp-thumb-wrap');
const inspPhotoCount = document.getElementById('insp-photo-count');
const inspPhotoStrip = document.getElementById('insp-photo-strip');
const btnOpenLightbox = document.getElementById('btn-open-lightbox');
const btnHdSolo = document.getElementById('btn-hd-solo');
const hdSoloBanner = document.getElementById('hd-solo-banner');
const hdSoloTitle = document.getElementById('hd-solo-title');
const btnHdExit = document.getElementById('btn-hd-exit');
const photoLightbox = document.getElementById('photo-lightbox');
const lbTitle = document.getElementById('lb-title');
const lbSub = document.getElementById('lb-sub');
const lbImg = document.getElementById('lb-img');
const lbStrip = document.getElementById('lb-strip');
const btnLbClose = document.getElementById('btn-lb-close');
const valuationBanner = document.getElementById('valuation-banner');
const valBannerCount = document.getElementById('val-banner-count');
const valBannerRange = document.getElementById('val-banner-range');
const valBannerSub = document.getElementById('val-banner-sub');
const valTierBadge = document.getElementById('val-tier-badge');
const valPriceMain = document.getElementById('val-price-main');
const valPriceSub = document.getElementById('val-price-sub');
const valBadges = document.getElementById('val-badges');
const valRationale = document.getElementById('val-rationale');
const valSavedCands = document.getElementById('val-saved-cands');
const btnSearchPrice = document.getElementById('btn-search-price');
const btnSearchPriceGo = document.getElementById('btn-search-price-go');
const btnRevaluePrice = document.getElementById('btn-revalue-price');
const valStaleHint = document.getElementById('val-stale-hint');
const priceQueryInput = document.getElementById('price-query-input');
const valSearchStatus = document.getElementById('val-search-status');
const valSearchResults = document.getElementById('val-search-results');

const ASSET_CLASS_ZH = {
  electronics: '数码电子',
  appliance: '家用电器',
  furniture: '家具家居',
  equipment: '专业设备',
  decor: '软装装饰',
  daily_goods: '日用百货',
  fixture: '固定硬装',
  packaging_or_waste: '包装/杂物',
  other: '其他',
};

const TIER_ZH = {
  exact_sku: '联网/精确型号',
  visual_similar: '联网相似款',
  brand_category_prior: '品牌+品类先验',
  vlm_prior: '无牌外观先验',
  non_retail_fixture: '固定硬装',
  negligible_or_packaging: '包装/海报',
};

function formatMoney(v, currency = 'CNY') {
  if (v == null || !Number.isFinite(Number(v))) return '—';
  const num = Number(v);
  const sym = String(currency || 'CNY').toUpperCase() === 'USD' ? '$' : '¥';
  if (num >= 100) return `${sym}${Math.round(num).toLocaleString('en-US')}`;
  return `${sym}${Number(num.toFixed(1)).toLocaleString('en-US')}`;
}

function renderSceneValuationSummary() {
  const vs = state.sceneData && state.sceneData.valuation_summary;
  const cnt = vs && vs.counts ? vs.counts : null;
  const hasVal = Boolean(cnt && cnt.valued_movable_assets > 0);

  if (valuationBanner) {
    valuationBanner.classList.toggle('hidden', !hasVal);
    if (hasVal) {
      const cur = vs.currency || 'CNY';
      const rep = vs.movable_replacement_total || {};
      const res = vs.movable_resale_total || {};
      valBannerCount.textContent = `${cnt.valued_movable_assets} 件动产 · 品牌 ${cnt.brand_grounded_assets || 0}`;
      valBannerRange.textContent = `${formatMoney(rep.low, cur)} – ${formatMoney(rep.high, cur)}`;
      valBannerSub.textContent = `中位 ${formatMoney(rep.median, cur)} · 二手参考 ${formatMoney(res.low, cur)}–${formatMoney(res.high, cur)}`;
    }
  }

  if (state.sceneData) {
    const data = state.sceneData;
    const meta = data.metadata || {};
    const nWalls = meta.stage5_num_walls ?? (data.structures || []).filter(s => s.label === 'wall').length;
    const nDoors = meta.stage5_num_doors ?? (data.structures || []).filter(s => s.label === 'door').length;
    const nWins = meta.stage5_num_windows ?? (data.structures || []).filter(s => s.label === 'window').length;
    const objs = [...state.objectsById.values()];
    const nFix = objs.filter(o => (o.extra || {}).stage5_fixture).length;
    const nObj = objs.length - nFix;
    const areaStr = meta.stage5_room_area_m2 ?? '—';
    const geomModelStr = meta.geometry_model || 'SceneDex 3D Engine';
    const titleDisp = meta.title && meta.title !== data.scene_id ? `${meta.title} (${data.scene_id})` : data.scene_id;
    const valSuffix = hasVal
      ? ` · 动产估值中位 ${formatMoney(vs.movable_replacement_total.median, vs.currency)}`
      : '';
    document.getElementById('scene-stats').textContent =
      `${data.room_type_zh || '室内家居'} · ${areaStr} m² · ${nWalls} 墙体 · ${nFix} 建筑立面 · ${nObj} 识别物体${valSuffix}`;

    const valHtml = hasVal
      ? `<div><b>整屋动产估值：</b><span style="color:#1f5c3e;font-weight:700;">${formatMoney(vs.movable_replacement_total.low, vs.currency)} – ${formatMoney(vs.movable_replacement_total.high, vs.currency)}</span>（中位 ${formatMoney(vs.movable_replacement_total.median, vs.currency)}，${cnt.valued_movable_assets} 件）</div>`
      : '';
    const modelRowsHtml = state.isPublicMode
      ? ''
      : `
      <div><b>语义模型：</b>${escapeHtml(meta.stage3_model || 'SceneDex AI')}</div>
      <div><b>几何模型：</b>${escapeHtml(geomModelStr)}</div>
      `;
    document.getElementById('arch-summary').innerHTML = `
      <div><b>当前场景：</b>${escapeHtml(titleDisp)}（${escapeHtml(data.room_type_zh || '室内家居')}）</div>
      ${valHtml}
      <div><b>建筑壳体：</b>${nWalls} 面实测内墙 · ${nDoors} 门洞 · ${nWins} 窗/采光立面</div>
      <div><b>房间尺寸：</b>套内面积 ${areaStr} m² · 层高 ${(state.roomBounds.zCeil - state.roomBounds.zFloor).toFixed(2)} m</div>
      ${modelRowsHtml}
    `;
  }
}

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
renderer.toneMappingExposure = 1.14;
renderer.outputColorSpace = THREE.SRGBColorSpace;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf2ebe0);

// Dedicated container holding all per-scene 3D nodes (walls, floor, objects, grid, OBB)
const sceneContentGroup = new THREE.Group();
sceneContentGroup.name = 'scenedex_scene_content';
scene.add(sceneContentGroup);

let _sceneLoadSeq = 0;
let _sceneAbortCtrl = null;

const camera = new THREE.PerspectiveCamera(48, 1, 0.05, 400);
camera.up.set(0, 0, 1);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.85;
controls.minDistance = 0.12;
controls.maxDistance = 240;

// Warm daylight interior studio lighting
scene.add(new THREE.AmbientLight(0xfff8ee, 0.68));
scene.add(new THREE.HemisphereLight(0xfffaf0, 0xd8c8b4, 0.96));
const dir1 = new THREE.DirectionalLight(0xfff6e8, 1.05);
dir1.position.set(6, -6, 11);
scene.add(dir1);
const dir2 = new THREE.DirectionalLight(0xeef5ff, 0.58);
dir2.position.set(-7, 7, 8);
scene.add(dir2);
const dir3 = new THREE.DirectionalLight(0xffebd4, 0.36);
dir3.position.set(0, 6, -4);
scene.add(dir3);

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
  if (state.hdSoloId) exitHdSolo(false);
  document.querySelectorAll('[data-cam]').forEach(b => b.classList.toggle('active', b.dataset.cam === name));
  const { cx, cy, spanX, spanY, zFloor, zCeil } = state.roomBounds;
  const zMid = 0.5 * (zFloor + zCeil);
  const diag = Math.max(2.6, Math.hypot(spanX, spanY));
  const rx = Math.max(1.8, spanX * 0.72);
  const ry = Math.max(1.8, spanY * 0.72);
  const meta = (state.sceneData && state.sceneData.metadata) || {};
  const isFrontPhoneScan = meta.source_type === 'phone_video' && (meta.scene_type === 'retail' || meta.scene_type === 'tabletop');
  const presets = isFrontPhoneScan
    ? {
        dollhouse: {
          pos: manhattanToWorldVec(cx + rx * 0.18, cy - Math.max(2.4, diag * 0.92), zMid + diag * 0.22),
          tgt: manhattanToWorldVec(cx, cy, zMid),
        },
        corner_a: {
          pos: manhattanToWorldVec(cx - rx * 0.78, cy - Math.max(2.2, diag * 0.82), zMid + diag * 0.18),
          tgt: manhattanToWorldVec(cx, cy, zMid),
        },
        corner_b: {
          pos: manhattanToWorldVec(cx + rx * 0.82, cy - Math.max(2.2, diag * 0.82), zMid + diag * 0.18),
          tgt: manhattanToWorldVec(cx, cy, zMid),
        },
        eye: {
          pos: manhattanToWorldVec(cx, cy - Math.max(1.8, diag * 0.72), zMid),
          tgt: manhattanToWorldVec(cx, cy, zMid),
        },
        top: {
          pos: manhattanToWorldVec(cx, cy - 0.1, zCeil + diag * 1.15),
          tgt: manhattanToWorldVec(cx, cy, zMid),
        },
      }
    : {
        dollhouse: {
          pos: manhattanToWorldVec(cx + rx * 1.15, cy - ry * 1.25, zCeil + diag * 0.72),
          tgt: manhattanToWorldVec(cx, cy, zFloor + 0.55),
        },
        corner_a: {
          pos: manhattanToWorldVec(cx - rx * 1.15, cy - ry * 1.10, zCeil + diag * 0.58),
          tgt: manhattanToWorldVec(cx, cy, zFloor + 0.65),
        },
        corner_b: {
          pos: manhattanToWorldVec(cx - rx * 1.05, cy + ry * 1.20, zCeil + diag * 0.62),
          tgt: manhattanToWorldVec(cx, cy, zFloor + 0.65),
        },
        eye: {
          pos: manhattanToWorldVec(cx + rx * 0.35, cy - ry * 0.35, zFloor + 1.50),
          tgt: manhattanToWorldVec(cx + rx * 0.35 - 0.65, cy - ry * 0.35 + 0.65, zFloor + 1.38),
        },
        top: {
          pos: manhattanToWorldVec(cx, cy - 0.05, zCeil + diag * 1.38),
          tgt: manhattanToWorldVec(cx, cy, zFloor + 0.2),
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
  const hasWalls = state.wallMeshes.length > 0;
  for (const bg of state.bgSurfaceMeshes) {
    // Clean architecture first: hide background surface whenever architectural walls exist
    const hideBg = hasWalls || mode === 'hidden';
    bg.visible = !hideBg;
    if (hideBg) continue;
    if (mode === 'translucent') {
      bg.material.transparent = true;
      bg.material.opacity = 0.22;
      bg.material.depthWrite = false;
    } else if (mode === 'cutaway') {
      bg.material.transparent = true;
      bg.material.opacity = 0.52;
      bg.material.depthWrite = true;
    } else {
      bg.material.transparent = false;
      bg.material.opacity = 1.0;
      bg.material.depthWrite = true;
    }
    bg.material.needsUpdate = true;
  }
}

// ---------------------------------------------------------------------------
// Object styling, hover & selection highlight
// ---------------------------------------------------------------------------
function colorHexForObject(obj) {
  const extra = obj.extra || {};
  if (extra.user_edited) return '#2f7d57';
  if (extra.stage5_fixture) return '#d97706';
  return '#c26a2d';
}

function updateMeshHighlight(iid) {
  const meshes = state.meshesById.get(iid);
  if (!meshes || meshes.length === 0) return;
  for (const mesh of meshes) {
    if (!mesh.material) continue;
    const mat = mesh.material;
    if (iid === state.selectedId) {
      mat.emissive.setHex(0xd97706);
      mat.emissiveIntensity = 0.36;
    } else if (iid === state.hoveredId) {
      mat.emissive.setHex(0xf59e0b);
      mat.emissiveIntensity = 0.20;
    } else {
      mat.emissive.setHex(0x000000);
      mat.emissiveIntensity = 0.0;
    }
  }
}

function updateSelectedOBB() {
  if (state.obbHelper) {
    sceneContentGroup.remove(state.obbHelper);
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
  const mat = new THREE.LineBasicMaterial({ color: 0xc26a2d, transparent: true, opacity: 0.95 });
  state.obbHelper = new THREE.LineSegments(geom, mat);
  sceneContentGroup.add(state.obbHelper);
}

function focusObject(iid, closeUp = false) {
  const obj = state.objectsById.get(iid);
  if (!obj) return;
  const ctr = new THREE.Vector3(...obj.obb.center);
  const maxExt = Math.max(...obj.obb.extent, 0.22);
  const dist = closeUp
    ? Math.max(0.55, Math.min(2.6, maxExt * 1.55))
    : Math.max(1.35, Math.min(4.2, maxExt * 2.2));
  const dir = camera.position.clone().sub(controls.target);
  if (dir.lengthSq() < 1e-4) dir.set(1, -1, 0.8);
  dir.normalize();
  dir.z = Math.max(0.18, Math.min(0.62, dir.z));
  dir.normalize();
  animateCameraTo(ctr.clone().addScaledVector(dir, dist), ctr, 460);
}

function enterHdSolo(iid) {
  const obj = iid ? state.objectsById.get(iid) : null;
  if (!obj) return;
  state.hdSoloId = iid;
  // Allow full 360° orbit (including underneath) and ultra-close HD inspection
  controls.maxPolarAngle = Math.PI * 0.96;
  controls.minDistance = 0.22;

  for (const m of state.wallMeshes) m.visible = false;
  for (const g of state.glassMeshes) g.visible = false;
  for (const bg of state.bgSurfaceMeshes) bg.visible = false;
  if (state.floorMesh) state.floorMesh.visible = false;
  if (state.groundLinesGroup) state.groundLinesGroup.visible = false;
  for (const [otherId, arr] of state.meshesById.entries()) {
    const keep = otherId === iid;
    for (const m of arr) m.visible = keep;
  }
  const ex = obj.extra || {};
  const zh = ex.name_zh || obj.profile.fine_grained_name;
  const hdTag = ex.hd_uv_textured ? ' · 原生高清 UV 贴图' : '';
  if (hdSoloTitle) hdSoloTitle.textContent = `高清检视「${zh}」${hdTag} · 自由 360° 旋转`;
  if (hdSoloBanner) hdSoloBanner.classList.remove('hidden');
  if (btnHdSolo) {
    btnHdSolo.classList.add('active');
    btnHdSolo.textContent = '退出 HD 检视';
  }
  focusObject(iid, true);
}

function exitHdSolo(restoreCam = false) {
  if (!state.hdSoloId) return;
  state.hdSoloId = null;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.minDistance = 0.45;
  if (state.floorMesh) state.floorMesh.visible = true;
  if (state.groundLinesGroup) state.groundLinesGroup.visible = state.showGround;
  for (const [oid, arr] of state.meshesById.entries()) {
    const alive = state.objectsById.has(oid);
    for (const m of arr) m.visible = alive;
  }
  applyWallMode(state.wallMode);
  if (hdSoloBanner) hdSoloBanner.classList.add('hidden');
  if (btnHdSolo) {
    btnHdSolo.classList.remove('active');
    btnHdSolo.textContent = 'HD 孤立检视';
  }
  if (restoreCam) applyCameraPreset('dollhouse');
}

function toggleHdSolo() {
  if (!state.selectedId) return;
  if (state.hdSoloId === state.selectedId) exitHdSolo(false);
  else enterHdSolo(state.selectedId);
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
  if (state.hdSoloId && iid && state.hdSoloId !== iid) {
    enterHdSolo(iid);
  }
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

function formatShortObjId(iid) {
  if (typeof iid === 'string' && iid.startsWith('obj_')) {
    const parts = iid.split('_');
    if (parts.length >= 2 && /^\d+$/.test(parts[1])) return `#${parts[1]}`;
  }
  return String(iid || '');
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
    const pe = p.price_estimate;
    const hay = [
      formatShortObjId(obj.instance_id), p.category, p.fine_grained_name, ex.name_zh || '',
      p.brand || '', (p.ocr_text || []).join(' '), p.material || '', p.state || '',
      p.description || '', ex.description_zh || '',
      (pe && pe.brand_verified) || '', (pe && pe.model_hint) || '', (pe && pe.rationale) || '',
    ].join(' ').toLowerCase();
    return hay.includes(q);
  });

  objectListEl.innerHTML = '';
  for (const obj of items) {
    const ex = obj.extra || {};
    const p = obj.profile;
    const pe = p.price_estimate;
    const div = document.createElement('div');
    div.className = 'obj-item' + (obj.instance_id === state.selectedId ? ' selected' : '');
    div.dataset.id = obj.instance_id;

    let tagHtml = '';
    if (pe && pe.pricing_tier === 'non_retail_fixture') {
      tagHtml = '<span class="obj-tag fixture">硬装</span>';
    } else if (pe && pe.pricing_tier === 'negligible_or_packaging') {
      tagHtml = '<span class="obj-tag pkg">包装</span>';
    } else if (pe && pe.replacement_median != null && Number(pe.replacement_median) > 0) {
      tagHtml = `<span class="obj-tag price">${escapeHtml(formatMoney(pe.replacement_median, pe.currency))}</span>`;
    } else if (ex.user_edited) {
      tagHtml = '<span class="obj-tag edited">已改</span>';
    } else if (ex.stage5_fixture) {
      tagHtml = '<span class="obj-tag fixture">立面</span>';
    } else {
      tagHtml = `<span class="obj-tag">${escapeHtml(p.category)}</span>`;
    }

    const zh = ex.name_zh || p.fine_grained_name;
    div.innerHTML = `
      <span class="obj-swatch" style="background:${colorHexForObject(obj)}"></span>
      <div class="obj-text">
        <div class="obj-zh">${escapeHtml(zh)}</div>
        <div class="obj-en">${escapeHtml(formatShortObjId(obj.instance_id))} · ${escapeHtml(p.fine_grained_name)}</div>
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
  const inspIdEl = document.getElementById('insp-id');
  const shortId = formatShortObjId(obj.instance_id);
  inspIdEl.textContent = p.category ? `${shortId} · ${p.category}` : shortId;
  inspIdEl.title = `Asset ID: ${obj.instance_id}`;

  const badge = document.getElementById('insp-source');
  if (ex.user_edited) {
    badge.textContent = '用户已修改';
    badge.className = 'badge edited';
  } else if (ex.stage5_fixture) {
    badge.textContent = state.isPublicMode ? '建筑立面' : 'Stage 5 建筑立面';
    badge.className = 'badge fixture';
  } else {
    badge.textContent = state.isPublicMode ? 'AI 图鉴' : (p.source || 'AI 图鉴').replace('stage3_', '');
    badge.className = 'badge qwen';
  }

  const wdh = obj.wdh_cm || [0, 0, 0];
  const iouTxt = (!state.isPublicMode && ex.stage4_mv_mask_iou) ? ` · IoU ${Number(ex.stage4_mv_mask_iou).toFixed(2)}` : '';
  const hdTxt = ex.hd_uv_textured ? ' · 高清贴图' : '';
  document.getElementById('insp-dims').textContent = `实测 3D 尺寸：${wdh[0]} × ${wdh[1]} × ${wdh[2]} cm${iouTxt}${hdTxt}`;
  if (btnHdSolo) {
    const isSoloHere = state.hdSoloId === obj.instance_id;
    btnHdSolo.classList.toggle('active', isSoloHere);
    btnHdSolo.textContent = isSoloHere ? '退出 HD 检视' : 'HD 孤立检视';
  }

  const thumb = document.getElementById('insp-thumb');
  const thumbSrc = obj.thumb_url
    ? (obj.thumb_url.startsWith('blob:') || obj.thumb_url.startsWith('data:') ? obj.thumb_url : `${obj.thumb_url}?t=${Date.now()}`)
    : '';
  thumb.src = thumbSrc;
  thumb.style.display = obj.thumb_url ? 'block' : 'none';
  if (Array.isArray(obj.photos) && obj.photos.length > 0) {
    state.activePhotos = obj.photos;
    state.activePhotoIdx = 0;
    syncInspectorPhoto();
  } else {
    state.activePhotos = obj.thumb_url
      ? [{ index: 0, label: '实拍参考图', crop_url: obj.thumb_url, frame_url: obj.thumb_url }]
      : [];
    state.activePhotoIdx = 0;
    inspPhotoCount.textContent = '点击放大查看';
  }
  loadObjectPhotos(obj.instance_id);

  document.getElementById('btn-reset').classList.toggle('hidden', !ex.user_edited);

  if (obj.best_video_time_s != null && state.videos.length > 0) {
    btnSeekVideo.textContent = `实拍 ${formatTimeSec(obj.best_video_time_s)}`;
    btnSeekVideo.classList.remove('hidden');
  } else {
    btnSeekVideo.classList.add('hidden');
  }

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
  renderValuationCard(obj, true);
  setDirty(false);
}

function renderValuationCard(obj, resetSearchPanel = false) {
  const pe = obj.profile && obj.profile.price_estimate ? obj.profile.price_estimate : null;
  const cur = (pe && pe.currency) || 'CNY';

  if (priceQueryInput) {
    priceQueryInput.value = obj.suggested_price_query || (obj.extra && obj.extra.name_zh) || obj.profile.fine_grained_name || '';
  }
  if (resetSearchPanel) {
    if (valSearchStatus) {
      valSearchStatus.classList.add('hidden');
      valSearchStatus.textContent = '';
    }
    if (valSearchResults) {
      valSearchResults.classList.add('hidden');
      valSearchResults.innerHTML = '';
    }
  }

  if (!pe) {
    valTierBadge.textContent = '未估值';
    valTierBadge.className = 'val-tier-badge';
    valPriceMain.className = 'val-price-main muted';
    valPriceMain.textContent = '暂无离线估值';
    valPriceSub.textContent = '点击右上角「联网搜价」检索网上实时价格，或展开下方手动录入';
    valBadges.innerHTML = obj.size_spec ? `<span class="val-mini-badge">3D 规格：${escapeHtml(obj.size_spec)}</span>` : '';
    valRationale.classList.add('hidden');
    valSavedCands.classList.add('hidden');
    valSavedCands.innerHTML = '';
  } else {
    valTierBadge.textContent = TIER_ZH[pe.pricing_tier] || pe.pricing_tier;
    valTierBadge.className = `val-tier-badge tier-${pe.pricing_tier}`;
    if (pe.pricing_tier === 'non_retail_fixture') {
      valPriceMain.className = 'val-price-main muted';
      valPriceMain.textContent = '固定硬装 · 不计入动产总值';
      valPriceSub.textContent = '建筑嵌入式构件（橱柜/台面/墙面标牌等）';
    } else {
      valPriceMain.className = 'val-price-main';
      valPriceMain.innerHTML = `${escapeHtml(formatMoney(pe.replacement_low, cur))} – ${escapeHtml(formatMoney(pe.replacement_high, cur))}<span class="val-med">中位 ${escapeHtml(formatMoney(pe.replacement_median, cur))}</span>`;
      const resaleTxt = (pe.resale_low != null || pe.resale_high != null)
        ? `二手参考：${formatMoney(pe.resale_low, cur)} – ${formatMoney(pe.resale_high, cur)}`
        : '二手参考：—';
      valPriceSub.textContent = `${resaleTxt}${pe.pricing_tier === 'negligible_or_packaging' ? ' · 包装/低值件(不计入动产总计)' : ''}`;
    }

    const bList = [];
    if (pe.asset_class) {
      bList.push(`<span class="val-mini-badge">${escapeHtml(ASSET_CLASS_ZH[pe.asset_class] || pe.asset_class)}</span>`);
    }
    if (pe.confidence != null) {
      bList.push(`<span class="val-mini-badge conf">置信度 ${Math.round(Number(pe.confidence) * 100)}%</span>`);
    }
    if (pe.brand_verified) {
      const bm = pe.brand_verified + (pe.model_hint ? ` · ${pe.model_hint}` : '');
      bList.push(`<span class="val-mini-badge brand">品牌：${escapeHtml(bm)}</span>`);
    }
    if (pe.size_spec_used || obj.size_spec) {
      bList.push(`<span class="val-mini-badge">${escapeHtml(pe.size_spec_used || obj.size_spec)}</span>`);
    }
    valBadges.innerHTML = bList.join('');

    if (pe.rationale) {
      valRationale.textContent = pe.rationale;
      valRationale.classList.remove('hidden');
    } else {
      valRationale.classList.add('hidden');
    }

    const saved = Array.isArray(pe.matched_candidates) ? pe.matched_candidates : [];
    if (saved.length > 0) {
      valSavedCands.classList.remove('hidden');
      valSavedCands.innerHTML = `<div><b>已关联联网参考价：</b></div>` + saved.slice(0, 4).map(c => {
        const label = `${formatMoney(c.price, c.currency || cur)} · ${c.source ? `[${c.source}] ` : ''}${c.title}`;
        return c.url
          ? `<a href="${escapeHtml(c.url)}" target="_blank" rel="noopener noreferrer">↗ ${escapeHtml(label)}</a>`
          : `<div>· ${escapeHtml(label)}</div>`;
      }).join('');
    } else {
      valSavedCands.classList.add('hidden');
      valSavedCands.innerHTML = '';
    }
  }

  if (valStaleHint) valStaleHint.classList.add('hidden');
  // Sync manual edit controls
  editForm.elements['price_low'].value = pe && pe.replacement_low != null ? String(pe.replacement_low) : '';
  editForm.elements['price_median'].value = pe && pe.replacement_median != null ? String(pe.replacement_median) : '';
  editForm.elements['price_high'].value = pe && pe.replacement_high != null ? String(pe.replacement_high) : '';
  editForm.elements['price_resale_low'].value = pe && pe.resale_low != null ? String(pe.resale_low) : '';
  editForm.elements['price_resale_high'].value = pe && pe.resale_high != null ? String(pe.resale_high) : '';
  editForm.elements['price_tier'].value = (pe && pe.pricing_tier) || 'vlm_prior';
  editForm.elements['price_asset_class'].value = (pe && pe.asset_class) || 'other';
  editForm.elements['price_rationale'].value = (pe && pe.rationale) || '';
}

async function runOnlinePriceSearch() {
  if (!state.selectedId) return;
  const iid = state.selectedId;
  const obj = state.objectsById.get(iid);
  const query = (priceQueryInput ? priceQueryInput.value.trim() : '') || (obj && (obj.suggested_price_query || (obj.extra && obj.extra.name_zh) || obj.profile.fine_grained_name)) || iid;

  // Offline / GitHub Pages mode: open direct comparison links without backend API
  if (isOfflineScene()) {
    const qEnc = encodeURIComponent(query);
    valSearchStatus.className = 'val-search-status';
    valSearchStatus.textContent = `离线浏览模式 · 已为「${query}」生成直达比价入口：`;
    valSearchStatus.classList.remove('hidden');
    valSearchResults.innerHTML = `
      <div class="val-quick-links">
        <span>直达比价：</span>
        <a href="https://search.jd.com/Search?keyword=${qEnc}" target="_blank" rel="noopener noreferrer">京东 ↗</a>
        <a href="https://search.smzdm.com/?s=${qEnc}" target="_blank" rel="noopener noreferrer">什么值得买 ↗</a>
        <a href="https://s.taobao.com/search?q=${qEnc}" target="_blank" rel="noopener noreferrer">淘宝 ↗</a>
      </div>
    `;
    valSearchResults.classList.remove('hidden');
    return;
  }

  btnSearchPrice.disabled = true;
  if (btnSearchPriceGo) btnSearchPriceGo.disabled = true;
  btnSearchPrice.textContent = '搜价中...';
  valSearchStatus.className = 'val-search-status';
  valSearchStatus.textContent = `正在联网检索「${query || iid}」的实时参考价...`;
  valSearchStatus.classList.remove('hidden');
  valSearchResults.classList.add('hidden');

  try {
    const resp = await fetch(apiObjectUrl(iid, '/search_price'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    if (state.selectedId !== iid) return;

    if (priceQueryInput && data.query) priceQueryInput.value = data.query;
    const cands = Array.isArray(data.candidates) ? data.candidates : [];
    const sum = data.summary;
    const ql = data.quick_links || {};
    const cur = data.currency || 'CNY';

    valSearchStatus.className = 'val-search-status';
    valSearchStatus.textContent = sum
      ? `联网命中 ${sum.count} 条参考价（来源：${(sum.sources || []).join('、') || '网络搜索'}）`
      : `未直接提取到结构化标价，可简化关键词重试或点击下方直达电商搜索`;

    let html = '';
    if (sum) {
      html += `
        <div class="val-web-summary">
          <div>
            <div class="val-web-sum-price">联网参考 ${escapeHtml(formatMoney(sum.low, cur))} – ${escapeHtml(formatMoney(sum.high, cur))}</div>
            <div class="val-web-sum-sub">中位 ${escapeHtml(formatMoney(sum.median, cur))} · 二手约 ${escapeHtml(formatMoney(sum.resale_low, cur))}–${escapeHtml(formatMoney(sum.resale_high, cur))}</div>
          </div>
          <button type="button" class="btn-adopt-price" id="btn-adopt-web-range">采用此区间</button>
        </div>
      `;
    }
    if (cands.length > 0) {
      html += '<div class="val-cand-list">' + cands.map((c, idx) => {
        const titleEl = c.url
          ? `<a class="val-cand-title" href="${escapeHtml(c.url)}" target="_blank" rel="noopener noreferrer" title="${escapeHtml(c.title)}">↗ ${escapeHtml(c.title)}</a>`
          : `<div class="val-cand-title" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</div>`;
        return `
          <div class="val-cand-item">
            <div class="val-cand-info">
              ${titleEl}
              <div class="val-cand-meta">${escapeHtml(c.source || '网络')} ${c.snippet ? '· ' + escapeHtml(c.snippet) : ''}</div>
            </div>
            <div class="val-cand-right">
              <span class="val-cand-price">${escapeHtml(formatMoney(c.price, c.currency || cur))}</span>
              <button type="button" class="btn-adopt-one" data-cand-idx="${idx}">采用</button>
            </div>
          </div>
        `;
      }).join('') + '</div>';
    }
    html += `
      <div class="val-quick-links">
        <span>直达比价：</span>
        ${ql.jd ? `<a href="${escapeHtml(ql.jd)}" target="_blank" rel="noopener noreferrer">京东 ↗</a>` : ''}
        ${ql.smzdm ? `<a href="${escapeHtml(ql.smzdm)}" target="_blank" rel="noopener noreferrer">什么值得买 ↗</a>` : ''}
        ${ql.taobao ? `<a href="${escapeHtml(ql.taobao)}" target="_blank" rel="noopener noreferrer">淘宝 ↗</a>` : ''}
      </div>
    `;
    valSearchResults.innerHTML = html;
    valSearchResults.classList.remove('hidden');

    const btnAdoptRange = document.getElementById('btn-adopt-web-range');
    if (btnAdoptRange && sum) {
      btnAdoptRange.addEventListener('click', () => adoptOnlinePrice(iid, {
        currency: cur,
        low: sum.low,
        median: sum.median,
        high: sum.high,
        resale_low: sum.resale_low,
        resale_high: sum.resale_high,
        tier: 'visual_similar',
        confidence: Math.min(0.88, 0.65 + sum.count * 0.04),
        candidates: cands.slice(0, 6),
        rationale: `联网检索「${data.query}」命中 ${sum.count} 条实时参考价（${(sum.sources || []).join('、')}），区间 ${formatMoney(sum.low, cur)}–${formatMoney(sum.high, cur)}，中位 ${formatMoney(sum.median, cur)}。`,
      }));
    }
    valSearchResults.querySelectorAll('.btn-adopt-one').forEach(btn => {
      btn.addEventListener('click', () => {
        const c = cands[Number(btn.dataset.candIdx)];
        if (!c) return;
        const pr = Number(c.price);
        adoptOnlinePrice(iid, {
          currency: c.currency || cur,
          low: Math.round(pr * 0.9),
          median: pr,
          high: Math.round(pr * 1.1),
          resale_low: Math.round(pr * 0.4),
          resale_high: Math.round(pr * 0.65),
          tier: 'exact_sku',
          confidence: 0.9,
          candidates: [c],
          rationale: `采用联网参考价（${c.source || '电商'}）：${c.title}，标价 ${formatMoney(pr, c.currency || cur)}。`,
        });
      });
    });
  } catch (err) {
    valSearchStatus.className = 'val-search-status error';
    valSearchStatus.textContent = `联网搜价失败：${err.message}`;
  } finally {
    btnSearchPrice.disabled = false;
    if (btnSearchPriceGo) btnSearchPriceGo.disabled = false;
    btnSearchPrice.textContent = '联网搜价';
  }
}

async function adoptOnlinePrice(iid, cfg) {
  const obj = state.objectsById.get(iid);
  if (!obj) return;
  const prevPe = (obj.profile && obj.profile.price_estimate) || {};
  const cls = (prevPe.asset_class && prevPe.asset_class !== 'fixture' && prevPe.asset_class !== 'packaging_or_waste')
    ? prevPe.asset_class
    : 'other';
  const payload = {
    price_estimate: {
      currency: cfg.currency || 'CNY',
      replacement_low: cfg.low,
      replacement_median: cfg.median,
      replacement_high: cfg.high,
      resale_low: cfg.resale_low,
      resale_high: cfg.resale_high,
      pricing_tier: cfg.tier || 'exact_sku',
      asset_class: cls,
      confidence: cfg.confidence || 0.85,
      brand_verified: prevPe.brand_verified || obj.profile.brand || null,
      model_hint: prevPe.model_hint || null,
      size_spec_used: prevPe.size_spec_used || obj.size_spec || null,
      condition_grade: prevPe.condition_grade || 'good_used',
      matched_candidates: cfg.candidates || [],
      rationale: cfg.rationale || '',
      model: 'online_price_search',
    },
  };
  try {
    const resp = await fetch(apiObjectUrl(iid), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '采用失败');
    state.objectsById.set(iid, data.object);
    if (state.sceneData) state.sceneData.valuation_summary = data.valuation_summary || null;
    updateCounts();
    renderSceneValuationSummary();
    renderObjectList();
    renderInspector();
    showToast(`已采用联网价 ${formatMoney(cfg.median, cfg.currency)} 并写入 scene_graph.json`);
  } catch (err) {
    showToast(`采用联网价失败：${err.message}`, true);
  }
}

function apiObjectUrl(iid, suffix = '') {
  const sid = state.currentSceneId;
  if (sid) {
    return `/api/scenes/${encodeURIComponent(sid)}/objects/${encodeURIComponent(iid)}${suffix}`;
  }
  return `/api/objects/${encodeURIComponent(iid)}${suffix}`;
}

function getPhotoUrl(photo, mode) {
  if (!photo) return '';
  return mode === 'frame' ? (photo.frame_url || photo.crop_url || '') : (photo.crop_url || photo.frame_url || '');
}

function syncInspectorPhoto() {
  const thumb = document.getElementById('insp-thumb');
  const photo = state.activePhotos[state.activePhotoIdx] || state.activePhotos[0];
  const url = getPhotoUrl(photo, state.photoMode);
  if (url) {
    thumb.src = url;
    thumb.style.display = 'block';
  }
  document.querySelectorAll('[data-pmode]').forEach(b => b.classList.toggle('active', b.dataset.pmode === state.photoMode));
  document.querySelectorAll('[data-lb-mode]').forEach(b => b.classList.toggle('active', b.dataset.lbMode === state.photoMode));
  if (state.activePhotos.length > 1) {
    inspPhotoCount.textContent = `${state.activePhotos.length} 个高清视角 · 点击放大`;
    if (inspPhotoStrip) {
      inspPhotoStrip.classList.remove('hidden');
      inspPhotoStrip.innerHTML = '';
      state.activePhotos.forEach((p, idx) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'insp-strip-btn' + (idx === state.activePhotoIdx ? ' active' : '');
        btn.innerHTML = `<img src="${escapeHtml(p.crop_url)}" alt="${escapeHtml(p.label)}" /><span>${escapeHtml(p.label.split(' · ')[0])}</span>`;
        btn.addEventListener('click', () => {
          state.activePhotoIdx = idx;
          syncInspectorPhoto();
        });
        inspPhotoStrip.appendChild(btn);
      });
    }
  } else {
    inspPhotoCount.textContent = '点击放大查看';
    if (inspPhotoStrip) {
      inspPhotoStrip.classList.add('hidden');
      inspPhotoStrip.innerHTML = '';
    }
  }
  if (state.lightboxOpen) renderLightboxContent();
}

async function loadObjectPhotos(iid) {
  if (state.isStaticMode || state.isLocalZipScene) return;
  try {
    const tok = getTokenForScene(state.currentSceneId);
    const url = apiObjectUrl(iid, '/photos') + (tok ? `?token=${encodeURIComponent(tok)}` : '');
    const resp = await fetch(url, { headers: getBrowserJobTokensHeader() });
    if (!resp.ok) return;
    const data = await resp.json();
    if (state.selectedId !== iid) return;
    if (Array.isArray(data.photos) && data.photos.length > 0) {
      state.activePhotos = data.photos;
      state.activePhotoIdx = 0;
      syncInspectorPhoto();
    }
  } catch (_) {}
}

function setLightboxZoom(z) {
  state.lightboxZoom = z;
  lbImg.style.transform = z === 1 ? '' : `scale(${z})`;
  lbImg.style.cursor = z > 1 ? 'zoom-out' : 'zoom-in';
  document.querySelectorAll('[data-lb-zoom]').forEach(b => b.classList.toggle('active', Number(b.dataset.lbZoom) === z));
}

function renderLightboxContent() {
  const obj = state.selectedId ? state.objectsById.get(state.selectedId) : null;
  if (!obj) return;
  const ex = obj.extra || {};
  const wdh = obj.wdh_cm || [0, 0, 0];
  const photo = state.activePhotos[state.activePhotoIdx] || state.activePhotos[0];
  lbTitle.textContent = `${ex.name_zh || obj.profile.fine_grained_name}（${formatShortObjId(obj.instance_id)} · ${obj.profile.category}）`;
  lbSub.textContent = `${obj.profile.fine_grained_name} · ${wdh[0]} × ${wdh[1]} × ${wdh[2]} cm` + (photo && photo.label ? ` · ${photo.label}` : '');
  const url = getPhotoUrl(photo, state.photoMode);
  if (url) lbImg.src = url;

  if (state.activePhotos.length > 1) {
    lbStrip.classList.remove('hidden');
    lbStrip.innerHTML = '';
    state.activePhotos.forEach((p, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'lb-thumb' + (idx === state.activePhotoIdx ? ' active' : '');
      btn.innerHTML = `<img src="${escapeHtml(p.crop_url)}" alt="${escapeHtml(p.label)}" /><span>${escapeHtml(p.label)}</span>`;
      btn.addEventListener('click', () => {
        state.activePhotoIdx = idx;
        syncInspectorPhoto();
      });
      lbStrip.appendChild(btn);
    });
  } else {
    lbStrip.classList.add('hidden');
    lbStrip.innerHTML = '';
  }
}

function openPhotoLightbox() {
  if (!state.selectedId || state.activePhotos.length === 0) return;
  state.lightboxOpen = true;
  setLightboxZoom(1);
  renderLightboxContent();
  photoLightbox.classList.remove('hidden');
}

function closePhotoLightbox() {
  state.lightboxOpen = false;
  photoLightbox.classList.add('hidden');
  setLightboxZoom(1);
}

async function runOfflineRevalue() {
  if (!state.selectedId) return;
  const iid = state.selectedId;
  if (btnRevaluePrice) {
    btnRevaluePrice.disabled = true;
    btnRevaluePrice.textContent = '重估中...';
  }
  try {
    // If the user has unsaved edits in the form, save them first (which automatically revalues!)
    if (state.isDirty) {
      await saveCurrentEdits();
      return;
    }
    const resp = await fetch(apiObjectUrl(iid, '/revalue'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    if (state.selectedId !== iid) return;
    state.objectsById.set(iid, data.object);
    if (state.sceneData && 'valuation_summary' in data) {
      state.sceneData.valuation_summary = data.valuation_summary;
    }
    updateCounts();
    renderSceneValuationSummary();
    renderObjectList();
    renderInspector();
    const pe = data.object && data.object.profile && data.object.profile.price_estimate;
    const eng = data.revalue_engine && data.revalue_engine.includes('vlm') || (data.revalue_engine && data.revalue_engine.startsWith('qwen')) ? '本地多模态模型' : '离线 3D 先验';
    const rangeTxt = pe && pe.pricing_tier !== 'non_retail_fixture'
      ? `${formatMoney(pe.replacement_low, pe.currency)}–${formatMoney(pe.replacement_high, pe.currency)}`
      : '固定硬装(¥0)';
    showToast(`已完成离线重估（${eng}）：${rangeTxt}`);
  } catch (err) {
    showToast(`离线重估失败：${err.message}`, true);
  } finally {
    if (btnRevaluePrice) {
      btnRevaluePrice.disabled = false;
      btnRevaluePrice.textContent = '离线重估';
    }
  }
}

function isOfflineScene() {
  return Boolean(state.isStaticMode || state.isLocalZipScene || state.isPublicMode);
}

function getBrowserJobTokensHeader() {
  const toks = new Set();
  if (state.currentSceneToken) toks.add(state.currentSceneToken);
  for (const t of state.sceneTokens.values()) if (t) toks.add(t);
  try {
    const raw = localStorage.getItem('scenedex_my_job_tokens');
    const obj = raw ? JSON.parse(raw) : {};
    if (obj && typeof obj === 'object') {
      for (const v of Object.values(obj)) if (v) toks.add(String(v));
    }
  } catch (_) {}
  const arr = [...toks];
  return arr.length > 0 ? { 'X-Job-Tokens': arr.join(',') } : {};
}

function getTokenForScene(sceneId) {
  if (!sceneId) return state.currentSceneToken || '';
  return state.sceneTokens.get(sceneId) || (sceneId === state.currentSceneId ? state.currentSceneToken : '') || '';
}

function parseListStr(val) {
  return String(val || '')
    .replace(/[，；;]/g, ',')
    .split(',')
    .map(s => s.trim())
    .filter(Boolean);
}

function cleanOptField(val) {
  const s = String(val ?? '').trim();
  return s && !['null', 'none'].includes(s.toLowerCase()) ? s : null;
}

function parseOptNum(val) {
  if (val === '' || val == null) return null;
  const n = Number(val);
  return Number.isFinite(n) && n >= 0 ? n : null;
}

function recomputeClientValuationSummary() {
  const objs = [...state.objectsById.values()];
  let hasAny = false;
  let repLow = 0, repMed = 0, repHigh = 0, resLow = 0, resHigh = 0;
  let valuedMovable = 0, brandGrounded = 0;
  let currency = 'CNY';

  for (const obj of objs) {
    const pe = obj.profile && obj.profile.price_estimate;
    if (!pe) continue;
    hasAny = true;
    if (pe.currency) currency = pe.currency;
    if (pe.pricing_tier === 'non_retail_fixture' || pe.pricing_tier === 'negligible_or_packaging') continue;
    if (pe.replacement_median != null && Number(pe.replacement_median) > 0) {
      valuedMovable += 1;
      repLow += Number(pe.replacement_low || 0);
      repMed += Number(pe.replacement_median || 0);
      repHigh += Number(pe.replacement_high || 0);
      resLow += Number(pe.resale_low || 0);
      resHigh += Number(pe.resale_high || 0);
      if (pe.brand_verified || obj.profile.brand) brandGrounded += 1;
    }
  }
  if (!hasAny) return null;
  return {
    currency,
    counts: {
      total_objects: objs.length,
      valued_movable_assets: valuedMovable,
      brand_grounded_assets: brandGrounded,
    },
    movable_replacement_total: {
      low: Math.round(repLow),
      median: Math.round(repMed),
      high: Math.round(repHigh),
    },
    movable_resale_total: {
      low: Math.round(resLow),
      high: Math.round(resHigh),
    },
  };
}

function applyOfflineUiChrome() {
  const offline = isOfflineScene();
  if (btnRevaluePrice) btnRevaluePrice.classList.toggle('hidden', offline);
  if (btnSearchPrice) {
    btnSearchPrice.textContent = offline ? '比价链接' : '联网搜价';
    btnSearchPrice.title = offline
      ? '打开京东/什么值得买/淘宝比价搜索链接'
      : '联网检索京东/什么值得买/宜家等实时参考价';
  }
  if (btnDownloadBundle) {
    if (!state.isStaticMode && !state.isLocalZipScene && state.currentSceneId) {
      const tok = getTokenForScene(state.currentSceneId);
      const tokQs = tok ? `?token=${encodeURIComponent(tok)}` : '';
      btnDownloadBundle.href = `/api/scenes/${encodeURIComponent(state.currentSceneId)}/bundle.zip${tokQs}`;
      btnDownloadBundle.classList.remove('hidden');
    } else {
      btnDownloadBundle.classList.add('hidden');
    }
  }
  if (btnUploadVideo && state.isStaticMode) {
    const subUrl = state.staticManifest && state.staticManifest.submit_url;
    if (subUrl) {
      btnUploadVideo.href = subUrl;
      btnUploadVideo.target = '_blank';
      btnUploadVideo.rel = 'noopener noreferrer';
      btnUploadVideo.title = '提交你的手机视频，跑完后发你便携地图包 (.zip)';
      btnUploadVideo.textContent = (state.staticManifest && state.staticManifest.submit_label) || '提交视频试建';
      btnUploadVideo.classList.remove('hidden');
    } else {
      btnUploadVideo.classList.add('hidden');
    }
  }
}

function exportCurrentSceneJsonOffline() {
  if (!state.sceneData) return;
  const UI_ONLY_KEYS = new Set([
    'wdh_cm', 'corners_3d', 'thumb_url', 'best_video_time_s',
    'size_spec', 'suggested_price_query', 'photos',
  ]);
  const cleanObjects = [...state.objectsById.values()].map(obj => {
    const copy = {};
    for (const [k, v] of Object.entries(obj)) {
      if (!UI_ONLY_KEYS.has(k)) copy[k] = v;
    }
    return copy;
  });
  const meta = { ...(state.sceneData.metadata || {}) };
  if (state.sceneData.valuation_summary) {
    meta.valuation_summary = state.sceneData.valuation_summary;
  }
  const canonical = {
    schema_version: state.sceneData.schema_version || '1.0',
    scene_id: state.sceneData.scene_id,
    dataset: state.sceneData.dataset || 'phone_video',
    coordinate_frame: state.sceneData.coordinate_frame || 'world_z_up',
    metadata: meta,
    structures: state.sceneData.structures || [],
    ground_lines: state.sceneData.ground_lines || [],
    objects: cleanObjects,
  };
  const blob = new Blob([JSON.stringify(canonical, null, 2)], { type: 'application/json; charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `scene_graph_${state.sceneData.scene_id || 'scene'}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  showToast(`已导出 ${a.download}`);
}

async function saveCurrentEdits() {
  if (!state.selectedId) return;
  const fd = new FormData(editForm);
  const payload = Object.fromEntries(fd.entries());

  // Offline / Static / Local ZIP mode: apply edit in-memory and let user export JSON
  if (isOfflineScene()) {
    const obj = state.objectsById.get(state.selectedId);
    if (!obj) return;
    const ex = { ...(obj.extra || {}) };
    if (!ex.original_profile) {
      ex.original_profile = {
        profile: JSON.parse(JSON.stringify(obj.profile)),
        mobility: obj.mobility,
        name_zh: ex.name_zh || '',
        description_zh: ex.description_zh || '',
      };
    }
    const p = obj.profile;
    if (String(payload.category || '').trim()) p.category = String(payload.category).trim();
    if (String(payload.fine_grained_name || '').trim()) p.fine_grained_name = String(payload.fine_grained_name).trim();
    p.brand = cleanOptField(payload.brand);
    p.contents = cleanOptField(payload.contents);
    p.volume_estimate = cleanOptField(payload.volume_estimate);
    p.ocr_text = parseListStr(payload.ocr_text);
    p.color = parseListStr(payload.color);
    p.material = cleanOptField(payload.material);
    p.state = cleanOptField(payload.state);
    p.spatial_relation = cleanOptField(payload.spatial_relation);
    p.description = cleanOptField(payload.description);
    p.source = 'user_edited';
    if (['static', 'semi_static', 'dynamic'].includes(payload.mobility)) obj.mobility = payload.mobility;
    ex.name_zh = String(payload.name_zh || '').trim();
    ex.description_zh = String(payload.description_zh || '').trim();
    ex.user_edited = true;
    ex.user_edited_at = new Date().toISOString();

    const pLow = parseOptNum(payload.price_low);
    const pMed = parseOptNum(payload.price_median);
    const pHigh = parseOptNum(payload.price_high);
    if (pLow != null || pMed != null || pHigh != null) {
      const prevPe = p.price_estimate || {};
      const med = pMed ?? (pLow != null && pHigh != null ? Math.round(0.5 * (pLow + pHigh)) : (pLow ?? pHigh));
      p.price_estimate = {
        ...prevPe,
        currency: prevPe.currency || 'CNY',
        replacement_low: pLow ?? med,
        replacement_median: med,
        replacement_high: pHigh ?? med,
        resale_low: parseOptNum(payload.price_resale_low) ?? prevPe.resale_low ?? null,
        resale_high: parseOptNum(payload.price_resale_high) ?? prevPe.resale_high ?? null,
        pricing_tier: payload.price_tier || prevPe.pricing_tier || 'vlm_prior',
        asset_class: payload.price_asset_class || prevPe.asset_class || 'other',
        rationale: cleanOptField(payload.price_rationale) ?? prevPe.rationale ?? '',
      };
    }

    obj.extra = ex;
    if (state.sceneData) state.sceneData.valuation_summary = recomputeClientValuationSummary();
    updateCounts();
    renderSceneValuationSummary();
    renderObjectList();
    renderInspector();
    rebuildFloatingLabels();
    showToast(`已在浏览器中更新 ${state.selectedId}（点击右上角「导出 JSON」可保存到本地）`);
    return;
  }

  const btn = document.getElementById('btn-save');
  btn.disabled = true;
  btn.textContent = '保存中...';
  try {
    const resp = await fetch(apiObjectUrl(state.selectedId), {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '保存失败');
    state.objectsById.set(state.selectedId, data.object);
    if (state.sceneData && 'valuation_summary' in data) {
      state.sceneData.valuation_summary = data.valuation_summary;
    }
    updateCounts();
    renderSceneValuationSummary();
    renderObjectList();
    renderInspector();
    rebuildFloatingLabels();
    if (data.revalued) {
      const pe = data.object && data.object.profile && data.object.profile.price_estimate;
      const eng = data.revalue_engine && data.revalue_engine.includes('vlm') || (data.revalue_engine && data.revalue_engine.startsWith('qwen')) ? '本地多模态模型' : '离线 3D 先验';
      const rangeTxt = pe && pe.pricing_tier !== 'non_retail_fixture'
        ? `${formatMoney(pe.replacement_low, pe.currency)}–${formatMoney(pe.replacement_high, pe.currency)}`
        : '固定硬装(¥0)';
      showToast(`已保存 ${state.selectedId}，离线估值已自动更新为 ${rangeTxt}（${eng}）`);
    } else {
      showToast(`已保存 ${state.selectedId} 并同步写入 scene_graph.json`);
    }
  } catch (err) {
    showToast(`保存失败：${err.message}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = '保存修改';
  }
}

async function resetCurrentObject() {
  if (!state.selectedId) return;
  if (isOfflineScene()) {
    const obj = state.objectsById.get(state.selectedId);
    if (!obj) return;
    const ex = { ...(obj.extra || {}) };
    const orig = ex.original_profile;
    if (orig && orig.profile) {
      obj.profile = JSON.parse(JSON.stringify(orig.profile));
      if (orig.mobility) obj.mobility = orig.mobility;
      ex.name_zh = orig.name_zh || '';
      ex.description_zh = orig.description_zh || '';
    }
    delete ex.original_profile;
    delete ex.user_edited;
    delete ex.user_edited_at;
    obj.extra = ex;
    if (state.sceneData) state.sceneData.valuation_summary = recomputeClientValuationSummary();
    updateCounts();
    renderSceneValuationSummary();
    renderObjectList();
    renderInspector();
    rebuildFloatingLabels();
    showToast(`已恢复 ${state.selectedId} 的原始标注`);
    return;
  }
  try {
    const resp = await fetch(apiObjectUrl(state.selectedId, '/reset'), { method: 'POST' });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '恢复失败');
    state.objectsById.set(state.selectedId, data.object);
    if (state.sceneData && 'valuation_summary' in data) {
      state.sceneData.valuation_summary = data.valuation_summary;
    }
    updateCounts();
    renderSceneValuationSummary();
    renderObjectList();
    renderInspector();
    rebuildFloatingLabels();
    showToast(`已恢复 ${state.selectedId} 的原始 AI 标注`);
  } catch (err) {
    showToast(`恢复失败：${err.message}`, true);
  }
}

async function deleteCurrentObject() {
  if (!state.selectedId) return;
  const iid = state.selectedId;
  const obj = state.objectsById.get(iid);
  const title = (obj && ((obj.extra || {}).name_zh || obj.profile.fine_grained_name)) || iid;
  if (!window.confirm(`确定要从场景地图中移除物体「${title} (${iid})」吗？`)) {
    return;
  }
  if (isOfflineScene()) {
    if (state.hdSoloId === iid) exitHdSolo(false);
    const meshes = state.meshesById.get(iid) || [];
    for (const m of meshes) m.visible = false;
    state.objectsById.delete(iid);
    if (state.sceneData) state.sceneData.valuation_summary = recomputeClientValuationSummary();
    state.selectedId = null;
    updateSelectedOBB();
    updateCounts();
    renderSceneValuationSummary();
    renderObjectList();
    renderInspector();
    rebuildFloatingLabels();
    showToast(`已从当前视图移除 ${iid}（剩余 ${state.objectsById.size} 个物体，可点击「导出 JSON」保存）`);
    return;
  }
  try {
    const resp = await fetch(apiObjectUrl(iid), { method: 'DELETE' });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || '移除失败');
    if (state.hdSoloId === iid) exitHdSolo(false);
    const meshes = state.meshesById.get(iid) || [];
    for (const m of meshes) m.visible = false;
    state.objectsById.delete(iid);
    if (state.sceneData && 'valuation_summary' in data) {
      state.sceneData.valuation_summary = data.valuation_summary;
    }
    state.selectedId = null;
    updateSelectedOBB();
    updateCounts();
    renderSceneValuationSummary();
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
  const MAX_VISIBLE_LABELS = 45;
  const entries = [...labelElements.entries()].map(([iid, rec]) => {
    const d = camera.position.distanceTo(rec.pos);
    return { iid, rec, d: iid === state.selectedId ? -1 : d };
  }).sort((a, b) => a.d - b.d);

  for (const { iid, rec } of entries) {
    if (iid !== state.selectedId && placed.length >= MAX_VISIBLE_LABELS) {
      rec.el.style.display = 'none';
      continue;
    }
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
    const box = [sx - 68, sy - 28, sx + 68, sy + 2];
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
    const pe = obj.profile && obj.profile.price_estimate;
    const priceTip = (pe && pe.pricing_tier !== 'non_retail_fixture' && pe.replacement_low != null && pe.replacement_high != null && Number(pe.replacement_high) > 0)
      ? ` · 估值 ${formatMoney(pe.replacement_low, pe.currency)}–${formatMoney(pe.replacement_high, pe.currency)}`
      : '';
    hoverTip.innerHTML = `<b>${escapeHtml(zh)}</b><div class="tip-sub">${escapeHtml(obj.profile.fine_grained_name)} · ${wdh[0]}×${wdh[1]}×${wdh[2]} cm${escapeHtml(priceTip)}</div>`;
    const rect = viewportWrap.getBoundingClientRect();
    hoverTip.style.left = `${Math.min(rect.width - 230, ev.clientX - rect.left + 14)}px`;
    hoverTip.style.top = `${Math.max(10, ev.clientY - rect.top - 12)}px`;
    hoverTip.classList.remove('hidden');
  } else {
    canvas.style.cursor = 'grab';
    hoverTip.classList.add('hidden');
  }
});

function formatTimeSec(sec) {
  const s = Math.max(0, Math.round(Number(sec) || 0));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

function setupVideoDock(videos) {
  state.videos = Array.isArray(videos) ? videos : [];
  if (state.videos.length === 0) {
    videoDock.classList.add('hidden');
    btnVideoToggle.classList.add('hidden');
    return;
  }
  videoDock.classList.remove('hidden');
  btnVideoToggle.classList.remove('hidden');
  videoTabsEl.innerHTML = '';
  for (const v of state.videos) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'video-tab';
    b.dataset.vid = v.id;
    b.textContent = v.label;
    b.addEventListener('click', () => switchVideoSource(v.id, true));
    videoTabsEl.appendChild(b);
  }
  switchVideoSource(state.videos[0].id, false);
}

function switchVideoSource(vid, preserveTime = true) {
  const rec = state.videos.find(v => v.id === vid);
  if (!rec) return;
  const prevTime = preserveTime && Number.isFinite(sceneVideo.currentTime) ? sceneVideo.currentTime : 0;
  const wasPlaying = preserveTime && !sceneVideo.paused && !sceneVideo.ended;
  state.activeVideoId = vid;
  videoTabsEl.querySelectorAll('.video-tab').forEach(b => b.classList.toggle('active', b.dataset.vid === vid));
  sceneVideo.src = rec.url;
  sceneVideo.load();
  if (prevTime > 0 || wasPlaying) {
    const onMeta = () => {
      sceneVideo.removeEventListener('loadedmetadata', onMeta);
      if (prevTime > 0 && Number.isFinite(sceneVideo.duration)) {
        sceneVideo.currentTime = Math.min(prevTime, Math.max(0, sceneVideo.duration - 0.5));
      }
      if (wasPlaying) sceneVideo.play().catch(() => {});
    };
    sceneVideo.addEventListener('loadedmetadata', onMeta);
  }
}

function seekVideoToObject(obj) {
  if (!obj || obj.best_video_time_s == null || state.videos.length === 0) return;
  if (!state.showVideo) {
    state.showVideo = true;
    videoDock.classList.remove('hidden');
    btnVideoToggle.classList.add('active');
  }
  if (state.videoCollapsed) {
    state.videoCollapsed = false;
    videoDock.classList.remove('collapsed');
    btnVideoCollapse.textContent = '收起';
  }
  const target = Number(obj.best_video_time_s);
  const doSeek = () => {
    sceneVideo.pause();
    const maxT = Number.isFinite(sceneVideo.duration) ? Math.max(0, sceneVideo.duration - 0.5) : target;
    sceneVideo.currentTime = Math.min(target, maxT);
    sceneVideo.pause();
  };
  if (sceneVideo.readyState >= 1) {
    doSeek();
  } else {
    const onMeta = () => {
      sceneVideo.removeEventListener('loadedmetadata', onMeta);
      doSeek();
    };
    sceneVideo.addEventListener('loadedmetadata', onMeta);
    sceneVideo.load();
  }
}

// ---------------------------------------------------------------------------
// Scene Cleanup & Multi-Scene Loading
// ---------------------------------------------------------------------------
function disposeMaterial(m) {
  if (!m) return;
  for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'emissiveMap', 'aoMap', 'alphaMap']) {
    if (m[k] && typeof m[k].dispose === 'function') m[k].dispose();
  }
  if (typeof m.dispose === 'function') m.dispose();
}

function disposeObject3D(root) {
  if (!root) return;
  root.traverse(obj => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach(disposeMaterial);
      else disposeMaterial(obj.material);
    }
  });
}

function revokeActiveObjectUrls() {
  for (const u of state.activeObjectUrls) {
    try { URL.revokeObjectURL(u); } catch (_) {}
  }
  state.activeObjectUrls = [];
}

function clearCurrentScene() {
  revokeActiveObjectUrls();
  // Sweep every per-scene 3D node (walls, floor, objects, grid, ground lines, OBB)
  while (sceneContentGroup.children.length > 0) {
    const child = sceneContentGroup.children[sceneContentGroup.children.length - 1];
    sceneContentGroup.remove(child);
    disposeObject3D(child);
  }
  state.sceneRoot = null;
  state.groundLinesGroup = null;
  state.gridHelper = null;
  state.obbHelper = null;
  state.objectsById.clear();
  state.meshesById.clear();
  state.wallMeshes = [];
  state.glassMeshes = [];
  state.bgSurfaceMeshes = [];
  state.floorMesh = null;
  state.selectedId = null;
  state.hoveredId = null;
  state.hdSoloId = null;
  controls.maxPolarAngle = Math.PI * 0.495;
  controls.minDistance = 0.45;
  if (hdSoloBanner) hdSoloBanner.classList.add('hidden');
  state.isDirty = false;
  labelsLayer.innerHTML = '';
  labelElements.clear();
  hoverTip.classList.add('hidden');
  sceneVideo.pause();
  sceneVideo.removeAttribute('src');
  sceneVideo.load();
  renderInspector();
}

function beginSceneLoad() {
  const loadSeq = ++_sceneLoadSeq;
  if (_sceneAbortCtrl) {
    try { _sceneAbortCtrl.abort(); } catch (_) {}
  }
  _sceneAbortCtrl = new AbortController();
  clearCurrentScene();
  return { loadSeq, signal: _sceneAbortCtrl.signal };
}

function resolveRelativeUrl(basePath, rel) {
  if (!rel) return rel;
  if (/^(https?:|blob:|data:|\/)/i.test(rel)) return rel;
  const cleanBase = String(basePath || '').replace(/\/+$/, '');
  const cleanRel = String(rel).replace(/^\.\//, '');
  return cleanBase ? `${cleanBase}/${cleanRel}` : cleanRel;
}

function computeObbCornersJs(obb) {
  const [cx, cy, cz] = (obb && obb.center) || [0, 0, 0];
  const [ex, ey, ez] = (obb && obb.extent) || [0.3, 0.3, 0.3];
  const hx = ex * 0.5, hy = ey * 0.5, hz = ez * 0.5;
  let R = obb && obb.rotation_matrix;
  if (!Array.isArray(R) || R.length !== 3) {
    const yaw = Number((obb && obb.yaw) || 0);
    const c = Math.cos(yaw), s = Math.sin(yaw);
    R = [[c, -s, 0], [s, c, 0], [0, 0, 1]];
  }
  const local = [
    [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
    [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
  ];
  return local.map(([lx, ly, lz]) => [
    Number((cx + R[0][0] * lx + R[0][1] * ly + R[0][2] * lz).toFixed(4)),
    Number((cy + R[1][0] * lx + R[1][1] * ly + R[1][2] * lz).toFixed(4)),
    Number((cz + R[2][0] * lx + R[2][1] * ly + R[2][2] * lz).toFixed(4)),
  ]);
}

function computeRoomBoundsJs(sceneData) {
  const meta = sceneData.metadata || {};
  const theta = ((Number(meta.stage5_manhattan_yaw_deg || 0)) * Math.PI) / 180;
  const c = Math.cos(theta), s = Math.sin(theta);
  const pts = [];
  for (const st of sceneData.structures || []) {
    if ((st.label === 'floor' || st.label === 'wall') && Array.isArray(st.polygon_3d)) {
      for (const p of st.polygon_3d) pts.push([c * p[0] + s * p[1], -s * p[0] + c * p[1]]);
    }
  }
  if (pts.length === 0) {
    for (const obj of sceneData.objects || []) {
      const ctr = (obj.obb && obj.obb.center) || [0, 0, 0];
      pts.push([c * ctr[0] + s * ctr[1], -s * ctr[0] + c * ctr[1]]);
    }
  }
  let x0 = -2.5, x1 = 2.5, y0 = -2.5, y1 = 2.5;
  if (pts.length > 0) {
    x0 = Math.min(...pts.map(p => p[0]));
    x1 = Math.max(...pts.map(p => p[0]));
    y0 = Math.min(...pts.map(p => p[1]));
    y1 = Math.max(...pts.map(p => p[1]));
  }
  return {
    x0, x1, y0, y1,
    cx: 0.5 * (x0 + x1),
    cy: 0.5 * (y0 + y1),
    span_x: Math.max(1.5, x1 - x0),
    span_y: Math.max(1.5, y1 - y0),
    z_floor: Number(meta.stage5_floor_z_m ?? -1.2),
    z_ceil: Number(meta.stage5_ceiling_z_m ?? 1.2),
    theta,
  };
}

async function renderLoadedScenePayload(data, { isLocalZip = false, updateUrl = true, loadSeq = _sceneLoadSeq, signal = undefined } = {}) {
  if (loadSeq !== _sceneLoadSeq) return;
  if (staticWelcomeOverlay) staticWelcomeOverlay.classList.add('hidden');
  state.isLocalZipScene = Boolean(isLocalZip);
  state.sceneData = data;
  state.currentSceneId = data.scene_id;
  if (sceneSelect && sceneSelect.value !== data.scene_id && [...sceneSelect.options].some(o => o.value === data.scene_id)) {
    sceneSelect.value = data.scene_id;
  }
  if (btnExportJson) {
    btnExportJson.href = isOfflineScene()
      ? '#'
      : `/api/scenes/${encodeURIComponent(data.scene_id)}/export`;
  }
  applyOfflineUiChrome();

  if (updateUrl && !isLocalZip) {
    try {
      const u = new URL(window.location.href);
      u.searchParams.set('scene', data.scene_id);
      const tok = getTokenForScene(data.scene_id);
      if (tok) u.searchParams.set('token', tok);
      else u.searchParams.delete('token');
      window.history.replaceState(null, '', u.toString());
    } catch (_) {}
  }

  setupVideoDock(data.videos || []);

  const meta = data.metadata || {};
  const rb = data.room_bounds_manhattan || computeRoomBoundsJs(data);
  state.roomBounds = {
    x0: Number(rb.x0 ?? -3),
    x1: Number(rb.x1 ?? 3),
    y0: Number(rb.y0 ?? -3),
    y1: Number(rb.y1 ?? 3),
    cx: Number(rb.cx ?? 0),
    cy: Number(rb.cy ?? 0),
    spanX: Number(rb.span_x ?? 5),
    spanY: Number(rb.span_y ?? 5),
    zFloor: Number(rb.z_floor ?? meta.stage5_floor_z_m ?? -1.214),
    zCeil: Number(rb.z_ceil ?? meta.stage5_ceiling_z_m ?? 1.146),
    theta: Number(rb.theta ?? (((Number(meta.stage5_manhattan_yaw_deg ?? 0)) * Math.PI) / 180.0)),
  };

  for (const obj of data.objects || []) {
    if (!obj.corners_3d && obj.obb) obj.corners_3d = computeObbCornersJs(obj.obb);
    if (!obj.wdh_cm && obj.obb && obj.obb.extent) {
      obj.wdh_cm = obj.obb.extent.map(v => Number((Number(v) * 100).toFixed(1)));
    }
    state.objectsById.set(obj.instance_id, obj);
  }
  if (!data.valuation_summary) {
    data.valuation_summary = recomputeClientValuationSummary();
  }

  renderSceneValuationSummary();
  updateCounts();
  renderObjectList();

  // Build Ground Polylines group (warm architectural tones readable on bright studio canvas)
  const glGroup = new THREE.Group();
  for (const gl of data.ground_lines || []) {
    if (!gl.points_3d || gl.points_3d.length < 2) continue;
    const pts = gl.points_3d.map(p => new THREE.Vector3(p[0], p[1], p[2] + 0.008));
    if (gl.closed) pts.push(pts[0].clone());
    const geom = new THREE.BufferGeometry().setFromPoints(pts);
    const isPerim = gl.line_id === 'floor_perimeter';
    let col;
    if (isPerim) {
      col = new THREE.Color(0xb45309);
    } else if (gl.color_rgb) {
      col = new THREE.Color(gl.color_rgb[0] / 255, gl.color_rgb[1] / 255, gl.color_rgb[2] / 255).multiplyScalar(0.68);
    } else {
      col = new THREE.Color(0xc26a2d);
    }
    const mat = new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: isPerim ? 0.92 : 0.62 });
    glGroup.add(new THREE.Line(geom, mat));
  }
  glGroup.visible = state.showGround;
  state.groundLinesGroup = glGroup;
  sceneContentGroup.add(glGroup);

  // Dynamically adapt camera frustum, zoom range, and lights for anything from 5 m² rooms to 1000+ m² floors
  const floorDiag = Math.max(4.0, Math.hypot(state.roomBounds.spanX, state.roomBounds.spanY));
  camera.near = Math.max(0.05, Math.min(0.25, floorDiag * 0.0015));
  camera.far = Math.max(160, floorDiag * 6.5);
  camera.updateProjectionMatrix();
  controls.maxDistance = Math.max(32, floorDiag * 2.6);

  const floorCenterW = manhattanToWorldVec(state.roomBounds.cx, state.roomBounds.cy, state.roomBounds.zFloor - 0.05);
  dir1.position.set(floorCenterW.x + floorDiag * 0.8, floorCenterW.y - floorDiag * 0.8, state.roomBounds.zCeil + floorDiag * 1.4);
  dir2.position.set(floorCenterW.x - floorDiag * 0.9, floorCenterW.y + floorDiag * 0.9, state.roomBounds.zCeil + floorDiag * 1.0);
  dir3.position.set(floorCenterW.x, floorCenterW.y + floorDiag * 0.8, state.roomBounds.zFloor - floorDiag * 0.4);

  // Subtle warm architectural reference grid centered directly beneath this room/floor
  const gridSize = Math.max(14, Math.ceil(Math.max(state.roomBounds.spanX, state.roomBounds.spanY) * 2.2));
  const gridDivs = Math.min(120, Math.max(20, Math.round(gridSize / (gridSize > 40 ? 2.0 : 0.5))));
  const gridHelper = new THREE.GridHelper(gridSize, gridDivs, 0xd4c4ae, 0xe4d9c8);
  gridHelper.rotation.x = Math.PI / 2; // XY plane for Z-up
  gridHelper.position.copy(floorCenterW);
  state.gridHelper = gridHelper;
  sceneContentGroup.add(gridHelper);

  // Load complete Stage 5 GLB via abortable fetch + parseAsync so rapid scene switching never leaves stale walls/floor
  loadingText.textContent = `正在加载场景 ${data.scene_id} 的 3D 建筑 + 家具模型...`;
  const loader = new GLTFLoader();
  const glbVer = data.glb_version || Date.now();
  const glbFetchUrl = data.glb_url.startsWith('blob:')
    ? data.glb_url
    : `${data.glb_url}${data.glb_url.includes('?') ? '&' : '?'}v=${encodeURIComponent(glbVer)}`;
  const glbResp = await fetch(glbFetchUrl, { signal });
  if (loadSeq !== _sceneLoadSeq) return;
  if (!glbResp.ok) throw new Error(`3D 模型加载失败 (HTTP ${glbResp.status})`);
  const glbBuf = await glbResp.arrayBuffer();
  if (loadSeq !== _sceneLoadSeq) return;
  const gltf = await loader.parseAsync(glbBuf, '');
  if (loadSeq !== _sceneLoadSeq) {
    disposeObject3D(gltf.scene);
    return;
  }

  gltf.scene.traverse(node => {
    if (!node.isMesh) return;
    let name = '';
    for (let cur = node; cur; cur = cur.parent) {
      if (cur.name && (state.objectsById.has(cur.name) || cur.name === 'arch_floor' || cur.name === 'scene_bg_surface' || cur.name.startsWith('wall_'))) {
        name = cur.name;
        break;
      }
    }
    if (!name) name = node.name || (node.parent && node.parent.name) || '';

    if (node.geometry && !node.geometry.attributes.normal) {
      node.geometry.computeVertexNormals();
    }
    const hasVertexColors = Boolean(node.geometry && node.geometry.attributes && node.geometry.attributes.color);
    const texMap = node.material && node.material.map ? node.material.map : null;
    if (texMap) {
      texMap.colorSpace = THREE.SRGBColorSpace;
      texMap.anisotropy = Math.min(16, renderer.capabilities.getMaxAnisotropy());
      texMap.minFilter = THREE.LinearMipmapLinearFilter;
      texMap.magFilter = THREE.LinearFilter;
      texMap.needsUpdate = true;
    }
    if (!texMap && hasVertexColors && !node.geometry.userData._srgbFixed) {
      const colAttr = node.geometry.attributes.color;
      const cTmp = new THREE.Color();
      const fArr = new Float32Array(colAttr.count * 3);
      for (let i = 0; i < colAttr.count; i++) {
        cTmp.setRGB(colAttr.getX(i), colAttr.getY(i), colAttr.getZ(i));
        cTmp.convertSRGBToLinear();
        fArr[i * 3] = cTmp.r;
        fArr[i * 3 + 1] = cTmp.g;
        fArr[i * 3 + 2] = cTmp.b;
      }
      node.geometry.setAttribute('color', new THREE.BufferAttribute(fArr, 3));
      node.geometry.userData._srgbFixed = true;
    }

    if (name === 'arch_floor') {
      node.material = new THREE.MeshStandardMaterial({
        map: texMap,
        vertexColors: !texMap && hasVertexColors,
        color: (texMap || hasVertexColors) ? 0xffffff : 0xb39169,
        roughness: 0.85,
        metalness: 0.02,
        flatShading: !texMap,
        side: THREE.DoubleSide,
      });
      state.floorMesh = node;
    } else if (name.startsWith('wall_') && name.includes('glass')) {
      node.material = new THREE.MeshPhysicalMaterial({
        color: 0x7ec8e3,
        transparent: true,
        opacity: 0.28,
        roughness: 0.12,
        metalness: 0.06,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      state.glassMeshes.push(node);
    } else if (name.startsWith('wall_')) {
      node.material = new THREE.MeshStandardMaterial({
        map: texMap,
        vertexColors: !texMap && hasVertexColors,
        color: (texMap || hasVertexColors) ? 0xffffff : 0xe9e1d4,
        roughness: 0.88,
        metalness: 0.02,
        flatShading: !texMap,
        side: THREE.DoubleSide,
      });
      state.wallMeshes.push(node);
    } else if (name === 'scene_bg_surface') {
      node.material = new THREE.MeshStandardMaterial({
        map: texMap,
        vertexColors: !texMap && hasVertexColors,
        color: (texMap || hasVertexColors) ? 0xffffff : 0xe4dacb,
        roughness: texMap ? 0.92 : 0.88,
        metalness: 0.0,
        side: THREE.DoubleSide,
      });
      state.bgSurfaceMeshes.push(node);
    } else if (state.objectsById.has(name)) {
      const objData = state.objectsById.get(name);
      const isBoxFixture = Boolean((objData && objData.extra || {}).stage5_fixture);
      node.material = new THREE.MeshStandardMaterial({
        map: texMap,
        vertexColors: !texMap && hasVertexColors,
        color: (texMap || hasVertexColors) ? 0xffffff : 0xd6cab8,
        roughness: texMap ? 0.82 : (isBoxFixture ? 0.72 : 0.60),
        metalness: texMap ? 0.02 : 0.05,
        flatShading: !texMap && isBoxFixture,
        side: THREE.DoubleSide,
      });
      node.userData.instanceId = name;
      if (!state.meshesById.has(name)) state.meshesById.set(name, []);
      state.meshesById.get(name).push(node);

      if (isBoxFixture && node.geometry) {
        const edgeGeom = new THREE.EdgesGeometry(node.geometry, 25);
        const edgeMat = new THREE.LineBasicMaterial({ color: 0x8c6d4f, transparent: true, opacity: 0.34 });
        node.add(new THREE.LineSegments(edgeGeom, edgeMat));
      }
    } else {
      if (name && (name.startsWith('obj_') || name.startsWith('arch_countertop'))) {
        node.visible = false;
      }
    }
  });

  if (loadSeq !== _sceneLoadSeq) {
    disposeObject3D(gltf.scene);
    return;
  }
  if (state.sceneRoot) {
    sceneContentGroup.remove(state.sceneRoot);
    disposeObject3D(state.sceneRoot);
  }
  state.sceneRoot = gltf.scene;
  sceneContentGroup.add(gltf.scene);
  rebuildFloatingLabels();
  applyWallMode(state.wallMode);
  applyCameraPreset('dollhouse');
  loadingOverlay.classList.add('hidden');
}

function hydrateStaticPayloadUrls(data, basePath) {
  data.glb_url = resolveRelativeUrl(basePath, data.glb_url || 'scene_stage5_complete.glb');
  if (Array.isArray(data.videos)) {
    data.videos = data.videos.map(v => ({ ...v, url: resolveRelativeUrl(basePath, v.url) }));
  }
  for (const obj of data.objects || []) {
    if (obj.thumb_url) obj.thumb_url = resolveRelativeUrl(basePath, obj.thumb_url);
    if (Array.isArray(obj.photos)) {
      obj.photos = obj.photos.map(ph => ({
        ...ph,
        crop_url: resolveRelativeUrl(basePath, ph.crop_url),
        frame_url: resolveRelativeUrl(basePath, ph.frame_url),
      }));
    }
  }
  return data;
}

async function loadSceneById(sceneId) {
  if (sceneId && state.localZipFiles.has(sceneId)) {
    await loadSceneFromZipFile(state.localZipFiles.get(sceneId), sceneId);
    return;
  }
  loadingOverlay.classList.remove('hidden');
  const { loadSeq, signal } = beginSceneLoad();
  try {
    loadingText.textContent = `正在加载场景 ${sceneId || ''} 的三维数据与物体档案...`;
    let data;
    if (state.isStaticMode) {
      const rec = state.scenesList.find(s => s.scene_id === sceneId) || state.scenesList[0];
      if (!rec) {
        if (loadSeq === _sceneLoadSeq) {
          loadingOverlay.classList.add('hidden');
          if (staticWelcomeOverlay) staticWelcomeOverlay.classList.remove('hidden');
        }
        return;
      }
      const payloadUrl = rec.payload_url || `${rec.path}/scene_payload.json`;
      const resp = await fetch(payloadUrl, { signal });
      if (loadSeq !== _sceneLoadSeq) return;
      if (!resp.ok) throw new Error(`HTTP ${resp.status} (${payloadUrl})`);
      data = hydrateStaticPayloadUrls(await resp.json(), rec.path || `demos/${rec.scene_id}`);
    } else {
      const tok = getTokenForScene(sceneId);
      const baseUrl = sceneId ? `/api/scenes/${encodeURIComponent(sceneId)}` : '/api/scene';
      const url = tok ? `${baseUrl}?token=${encodeURIComponent(tok)}` : baseUrl;
      const resp = await fetch(url, { headers: getBrowserJobTokensHeader(), signal });
      if (loadSeq !== _sceneLoadSeq) return;
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      data = await resp.json();
      if (loadSeq !== _sceneLoadSeq) return;
      if (tok) {
        state.currentSceneToken = tok;
        state.sceneTokens.set(data.scene_id, tok);
      }
    }
    await renderLoadedScenePayload(data, { isLocalZip: false, updateUrl: true, loadSeq, signal });
  } catch (err) {
    if (err && err.name === 'AbortError') return;
    if (loadSeq !== _sceneLoadSeq) return;
    console.error(err);
    loadingText.textContent = `加载失败：${err.message}`;
  }
}

async function loadSceneFromZipFile(file, existingLocalId = null) {
  if (!file) return;
  loadingOverlay.classList.remove('hidden');
  if (staticWelcomeOverlay) staticWelcomeOverlay.classList.add('hidden');
  const { loadSeq, signal } = beginSceneLoad();
  try {
    loadingText.textContent = `正在本地解包 ${file.name} (${(file.size / (1024 * 1024)).toFixed(1)} MB)...`;
    const buf = await file.arrayBuffer();
    if (loadSeq !== _sceneLoadSeq) return;
    const entries = await parseZipArrayBuffer(buf);
    if (loadSeq !== _sceneLoadSeq) return;

    const findEntry = (...candidates) => {
      for (const c of candidates) {
        if (!c) continue;
        const norm = String(c).replace(/^\.\//, '').replace(/^\/+/, '');
        if (entries.has(norm)) return entries.get(norm);
      }
      return null;
    };

    const blobCache = new Map();
    const entryToBlobUrl = async (entry) => {
      if (!entry) return null;
      if (blobCache.has(entry.path)) return blobCache.get(entry.path);
      const u = await entry.toBlobUrl(guessMimeType(entry.path));
      blobCache.set(entry.path, u);
      state.activeObjectUrls.push(u);
      return u;
    };

    let data = null;
    const payloadEntry = findEntry('scene_payload.json');
    if (payloadEntry) {
      data = JSON.parse(await payloadEntry.readText());
    } else {
      const sgEntry = findEntry('scene_map/scene_graph.json', 'scene_graph.json');
      if (!sgEntry) {
        throw new Error('压缩包中未找到 scene_payload.json 或 scene_map/scene_graph.json');
      }
      const sg = JSON.parse(await sgEntry.readText());
      data = {
        scene_id: sg.scene_id || file.name.replace(/\.zip$/i, ''),
        dataset: sg.dataset || 'phone_video',
        coordinate_frame: sg.coordinate_frame || 'world_z_up',
        room_type_zh: (sg.metadata && sg.metadata.room_type_zh) || '室内场景',
        glb_url: 'scene_stage5_complete.glb',
        videos: [],
        metadata: sg.metadata || {},
        structures: sg.structures || [],
        ground_lines: sg.ground_lines || [],
        objects: sg.objects || [],
      };
      if (findEntry('videos/source.mp4', 'source_video.mp4', 'raw_video.mp4')) {
        const ve = findEntry('videos/source.mp4', 'source_video.mp4', 'raw_video.mp4');
        data.videos.push({ id: 'source', label: '原始实拍', url: ve.path });
      }
    }

    const glbEntry =
      findEntry(data.glb_url, 'scene_stage5_complete.glb') ||
      [...entries.values()].find(e => e.path.toLowerCase().endsWith('.glb'));
    if (!glbEntry) {
      throw new Error('压缩包中未找到 3D 模型文件 (.glb)');
    }
    data.glb_url = await entryToBlobUrl(glbEntry);

    const resolvedVideos = [];
    for (const v of data.videos || []) {
      const ve = findEntry(v.url, `videos/${v.id}.mp4`, v.id === 'source' ? 'source_video.mp4' : 'ar_stage5_structure_elevations.mp4');
      if (ve) {
        resolvedVideos.push({ ...v, url: await entryToBlobUrl(ve) });
      }
    }
    data.videos = resolvedVideos;

    loadingText.textContent = `正在加载 ${(data.objects || []).length} 个物体缩略图与档案...`;
    for (const obj of data.objects || []) {
      const te = findEntry(
        obj.thumb_url,
        `assets/thumbs/${obj.instance_id}.jpg`,
        `scene_map/assets/thumbs/${obj.instance_id}.jpg`,
      );
      obj.thumb_url = te ? await entryToBlobUrl(te) : null;

      if (Array.isArray(obj.photos) && obj.photos.length > 0) {
        const resolvedPhotos = [];
        for (const ph of obj.photos) {
          const ce = findEntry(ph.crop_url);
          const fe = findEntry(ph.frame_url);
          const cUrl = ce ? await entryToBlobUrl(ce) : obj.thumb_url;
          const fUrl = fe ? await entryToBlobUrl(fe) : cUrl;
          if (cUrl || fUrl) {
            resolvedPhotos.push({ ...ph, crop_url: cUrl, frame_url: fUrl });
          }
        }
        obj.photos = resolvedPhotos;
      }
    }

    const localKey = existingLocalId || `local_zip::${data.scene_id || file.name}`;
    state.localZipFiles.set(localKey, file);
    if (sceneSelect) {
      let opt = [...sceneSelect.options].find(o => o.value === localKey);
      const titleDisp = (data.metadata && data.metadata.title) || data.scene_id || file.name;
      const lbl = `📦 ${titleDisp} (本地包 · ${(data.objects || []).length}件)`;
      if (!opt) {
        opt = document.createElement('option');
        opt.value = localKey;
        sceneSelect.insertBefore(opt, sceneSelect.firstChild);
      }
      opt.textContent = lbl;
      sceneSelect.value = localKey;
    }

    if (loadSeq !== _sceneLoadSeq) return;
    await renderLoadedScenePayload(data, { isLocalZip: true, updateUrl: false, loadSeq, signal });
    if (loadSeq !== _sceneLoadSeq) return;
    state.currentSceneId = localKey;
    showToast(`已从本地加载「${file.name}」（纯浏览器离线解析，未上传）`);
  } catch (err) {
    if (err && err.name === 'AbortError') return;
    if (loadSeq !== _sceneLoadSeq) return;
    console.error(err);
    loadingText.textContent = `本地地图包加载失败：${err.message}`;
    showToast(`地图包加载失败：${err.message}`, true);
  }
}

async function refreshSceneDropdown(quiet = true) {
  try {
    const resp = await fetch('/api/scenes', { headers: getBrowserJobTokensHeader() });
    if (!resp.ok) return null;
    const cat = await resp.json();
    const prevIds = new Set(state.scenesList.map(s => s.scene_id));
    const nextList = cat.scenes || [];
    const added = nextList.filter(s => !prevIds.has(s.scene_id));
    state.scenesList = nextList;
    for (const s of nextList) {
      if (s.owner_token) state.sceneTokens.set(s.scene_id, s.owner_token);
    }
    if (sceneSelect) {
      const curVal = state.currentSceneId || sceneSelect.value;
      const localOpts = [...sceneSelect.options].filter(o => o.value.startsWith('local_zip::'));
      sceneSelect.innerHTML = '';
      for (const lo of localOpts) sceneSelect.appendChild(lo);
      for (const s of state.scenesList) {
        const opt = document.createElement('option');
        opt.value = s.scene_id;
        opt.textContent = s.label;
        sceneSelect.appendChild(opt);
      }
      if (curVal && [...sceneSelect.options].some(o => o.value === curVal)) {
        sceneSelect.value = curVal;
      }
    }
    if (!quiet && added.length > 0) {
      showToast(`新场景「${added[0].title || added[0].scene_id}」已建图完成，可在顶部场景列表切换！`);
    }
    return cat;
  } catch (_) {
    return null;
  }
}

async function loadStaticManifest() {
  try {
    const resp = await fetch('./demos/manifest.json', { cache: 'no-cache' });
    if (!resp.ok) return null;
    return await resp.json();
  } catch (_) {
    return null;
  }
}

let _lastActiveJobs = 0;
async function pollUploadStatus() {
  if (state.isStaticMode) return;
  const badge = document.getElementById('upload-badge');
  const uploadLink = document.getElementById('btn-upload-video');
  try {
    const resp = await fetch('/api/jobs');
    if (!resp.ok) return;
    const data = await resp.json();
    if (uploadLink && data.upload_enabled === false) {
      uploadLink.classList.add('hidden');
      return;
    }
    const active = Number(data.active_count || 0);
    if (badge) {
      badge.textContent = String(active);
      badge.classList.toggle('hidden', active <= 0);
    }
    if (_lastActiveJobs > 0 && active < _lastActiveJobs) {
      await refreshSceneDropdown(false);
    }
    _lastActiveJobs = active;
  } catch (_) {}
}

async function init() {
  const params = new URLSearchParams(window.location.search);
  const urlToken = (params.get('token') || '').trim();
  const reqScene = params.get('scene');
  if (urlToken) {
    state.currentSceneToken = urlToken;
    if (reqScene) state.sceneTokens.set(reqScene, urlToken);
  }
  const forceStatic = params.get('static') === '1' || window.location.protocol === 'file:';
  if (!forceStatic) {
    try {
      const cfgResp = await fetch('/api/config');
      if (cfgResp.ok) {
        const cfg = await cfgResp.json();
        state.isPublicMode = Boolean(cfg.public_mode);
      }
    } catch (_) {}
  }
  const cat = forceStatic ? null : await refreshSceneDropdown(true);
  if (cat) {
    state.isStaticMode = false;
    const initialId =
      (reqScene && (state.scenesList.some(s => s.scene_id === reqScene) || urlToken) ? reqScene : null) ||
      cat.default_scene_id ||
      (state.scenesList[0] && state.scenesList[0].scene_id) ||
      null;
    await loadSceneById(initialId);
    pollUploadStatus();
    setInterval(pollUploadStatus, 6000);
    return;
  }

  // Static / GitHub Pages offline mode
  state.isStaticMode = true;
  const manifest = await loadStaticManifest();
  state.staticManifest = manifest || { mode: 'static', scenes: [] };
  state.scenesList = Array.isArray(state.staticManifest.scenes) ? state.staticManifest.scenes : [];
  if (sceneSelect) {
    sceneSelect.innerHTML = '';
    for (const s of state.scenesList) {
      const opt = document.createElement('option');
      opt.value = s.scene_id;
      opt.textContent = s.label || s.title || s.scene_id;
      sceneSelect.appendChild(opt);
    }
    if (state.scenesList.length === 0) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = '请拖入或选择本地 .zip 地图包';
      sceneSelect.appendChild(opt);
    }
  }
  applyOfflineUiChrome();

  if (state.scenesList.length > 0) {
    const reqScene = params.get('scene');
    const initialId =
      (reqScene && state.scenesList.some(s => s.scene_id === reqScene) ? reqScene : null) ||
      state.staticManifest.default_scene_id ||
      state.scenesList[0].scene_id;
    await loadSceneById(initialId);
  } else {
    loadingOverlay.classList.add('hidden');
    document.getElementById('scene-stats').textContent = '离线 3D 地图查看器 · 拖入 .zip 地图包即可开始浏览';
    if (staticWelcomeOverlay) staticWelcomeOverlay.classList.remove('hidden');
  }
}

// ---------------------------------------------------------------------------
// UI Event Wiring
// ---------------------------------------------------------------------------
document.querySelectorAll('[data-cam]').forEach(btn => {
  btn.addEventListener('click', () => applyCameraPreset(btn.dataset.cam));
});
if (sceneSelect) {
  sceneSelect.addEventListener('change', () => {
    const nextId = sceneSelect.value;
    if (nextId && nextId !== state.currentSceneId) {
      if (state.isDirty && !window.confirm('当前物体有未保存的修改，确定要切换到其他场景吗？')) {
        sceneSelect.value = state.currentSceneId;
        return;
      }
      loadSceneById(nextId);
    }
  });
}
if (btnOpenBundle && bundleFileInput) {
  btnOpenBundle.addEventListener('click', () => {
    bundleFileInput.value = '';
    bundleFileInput.click();
  });
  bundleFileInput.addEventListener('change', () => {
    const f = bundleFileInput.files && bundleFileInput.files[0];
    if (f) loadSceneFromZipFile(f);
  });
}
if (btnWelcomeOpen && bundleFileInput) {
  btnWelcomeOpen.addEventListener('click', () => {
    bundleFileInput.value = '';
    bundleFileInput.click();
  });
}
if (btnExportJson) {
  btnExportJson.addEventListener('click', e => {
    if (isOfflineScene()) {
      e.preventDefault();
      exportCurrentSceneJsonOffline();
    }
  });
}
let _dragDepth = 0;
window.addEventListener('dragenter', e => {
  if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
  e.preventDefault();
  _dragDepth += 1;
  if (bundleDropOverlay) bundleDropOverlay.classList.remove('hidden');
});
window.addEventListener('dragover', e => {
  if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
  e.preventDefault();
  e.dataTransfer.dropEffect = 'copy';
});
window.addEventListener('dragleave', e => {
  if (_dragDepth <= 0) return;
  _dragDepth -= 1;
  if (_dragDepth <= 0 && bundleDropOverlay) {
    _dragDepth = 0;
    bundleDropOverlay.classList.add('hidden');
  }
});
window.addEventListener('drop', e => {
  if (!e.dataTransfer || !e.dataTransfer.files || e.dataTransfer.files.length === 0) return;
  e.preventDefault();
  _dragDepth = 0;
  if (bundleDropOverlay) bundleDropOverlay.classList.add('hidden');
  const zipFile = Array.from(e.dataTransfer.files).find(f => f.name.toLowerCase().endsWith('.zip')) || e.dataTransfer.files[0];
  if (zipFile) loadSceneFromZipFile(zipFile);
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
btnVideoToggle.addEventListener('click', () => {
  state.showVideo = !state.showVideo;
  videoDock.classList.toggle('hidden', !state.showVideo);
  btnVideoToggle.classList.toggle('active', state.showVideo);
  if (!state.showVideo) sceneVideo.pause();
});
btnVideoExpand.addEventListener('click', () => {
  state.videoExpanded = !state.videoExpanded;
  if (state.videoExpanded && state.videoCollapsed) {
    state.videoCollapsed = false;
    videoDock.classList.remove('collapsed');
    btnVideoCollapse.textContent = '收起';
  }
  videoDock.classList.toggle('expanded', state.videoExpanded);
  btnVideoExpand.textContent = state.videoExpanded ? '还原' : '放大';
});
btnVideoCollapse.addEventListener('click', () => {
  if (state.videoExpanded) {
    state.videoExpanded = false;
    videoDock.classList.remove('expanded');
    btnVideoExpand.textContent = '放大';
  }
  state.videoCollapsed = !state.videoCollapsed;
  videoDock.classList.toggle('collapsed', state.videoCollapsed);
  btnVideoCollapse.textContent = state.videoCollapsed ? '展开' : '收起';
  if (state.videoCollapsed) sceneVideo.pause();
});
btnSeekVideo.addEventListener('click', () => {
  if (state.selectedId) seekVideoToObject(state.objectsById.get(state.selectedId));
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

const SEMANTIC_REVALUE_FIELDS = new Set([
  'name_zh', 'category', 'fine_grained_name', 'brand', 'ocr_text',
  'material', 'state', 'volume_estimate', 'description', 'description_zh', 'mobility',
]);
editForm.addEventListener('input', e => {
  if (e.target === priceQueryInput) return;
  setDirty(true);
  if (valStaleHint && e.target && SEMANTIC_REVALUE_FIELDS.has(e.target.name)) {
    valStaleHint.classList.remove('hidden');
  }
});
editForm.addEventListener('submit', e => { e.preventDefault(); saveCurrentEdits(); });
if (btnSearchPrice) btnSearchPrice.addEventListener('click', runOnlinePriceSearch);
if (btnSearchPriceGo) btnSearchPriceGo.addEventListener('click', runOnlinePriceSearch);
if (btnRevaluePrice) btnRevaluePrice.addEventListener('click', runOfflineRevalue);
if (priceQueryInput) {
  priceQueryInput.addEventListener('keydown', e => {
    if (e.key === 'Enter') {
      e.preventDefault();
      runOnlinePriceSearch();
    }
  });
}
document.getElementById('btn-focus').addEventListener('click', () => state.selectedId && focusObject(state.selectedId));
if (btnHdSolo) btnHdSolo.addEventListener('click', toggleHdSolo);
if (btnHdExit) btnHdExit.addEventListener('click', () => exitHdSolo(false));
document.getElementById('btn-reset').addEventListener('click', resetCurrentObject);
document.getElementById('btn-delete').addEventListener('click', deleteCurrentObject);

inspThumbWrap.addEventListener('click', openPhotoLightbox);
btnOpenLightbox.addEventListener('click', openPhotoLightbox);
btnLbClose.addEventListener('click', closePhotoLightbox);
photoLightbox.addEventListener('click', e => {
  if (e.target === photoLightbox) closePhotoLightbox();
});
lbImg.addEventListener('click', () => setLightboxZoom(state.lightboxZoom > 1 ? 1 : 1.5));
document.querySelectorAll('[data-pmode]').forEach(btn => {
  btn.addEventListener('click', () => {
    state.photoMode = btn.dataset.pmode;
    syncInspectorPhoto();
  });
});
document.querySelectorAll('[data-lb-mode]').forEach(btn => {
  btn.addEventListener('click', () => {
    state.photoMode = btn.dataset.lbMode;
    syncInspectorPhoto();
  });
});
document.querySelectorAll('[data-lb-zoom]').forEach(btn => {
  btn.addEventListener('click', () => setLightboxZoom(Number(btn.dataset.lbZoom)));
});

// ---------------------------------------------------------------------------
// WSAD / Q-E / Shift Smooth 3D Walkthrough Roaming (Z-up World Space)
// ---------------------------------------------------------------------------
const moveKeys = new Set();
const MOVE_CODE_MAP = {
  KeyW: 'fwd',
  ArrowUp: 'fwd',
  KeyS: 'back',
  ArrowDown: 'back',
  KeyA: 'left',
  ArrowLeft: 'left',
  KeyD: 'right',
  ArrowRight: 'right',
  KeyE: 'up',
  KeyQ: 'down',
  ShiftLeft: 'boost',
  ShiftRight: 'boost',
};

function isEditableFocused() {
  const el = document.activeElement;
  if (!el) return false;
  if (el.isContentEditable) return true;
  return ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName);
}

window.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
    if (state.selectedId) {
      e.preventDefault();
      saveCurrentEdits();
    }
    return;
  }
  if (e.key === 'Escape') {
    moveKeys.clear();
    if (state.lightboxOpen) {
      closePhotoLightbox();
    } else if (state.hdSoloId) {
      exitHdSolo(false);
    } else if (state.videoExpanded) {
      state.videoExpanded = false;
      videoDock.classList.remove('expanded');
      btnVideoExpand.textContent = '放大';
    }
    return;
  }
  if (state.lightboxOpen && state.activePhotos.length > 1) {
    if (e.key === 'ArrowRight') {
      state.activePhotoIdx = (state.activePhotoIdx + 1) % state.activePhotos.length;
      syncInspectorPhoto();
    } else if (e.key === 'ArrowLeft') {
      state.activePhotoIdx = (state.activePhotoIdx - 1 + state.activePhotos.length) % state.activePhotos.length;
      syncInspectorPhoto();
    }
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey || isEditableFocused()) return;

  const act = MOVE_CODE_MAP[e.code];
  if (act) {
    if (act !== 'boost') {
      e.preventDefault();
      state.camAnim = null;
    }
    moveKeys.add(act);
    return;
  }

  if (e.key.toLowerCase() === 'h' && state.selectedId) {
    toggleHdSolo();
  }
});

window.addEventListener('keyup', e => {
  const act = MOVE_CODE_MAP[e.code];
  if (act) moveKeys.delete(act);
});
window.addEventListener('blur', () => moveKeys.clear());
document.addEventListener('visibilitychange', () => {
  if (document.hidden) moveKeys.clear();
});

// ---------------------------------------------------------------------------
// Animation Loop
// ---------------------------------------------------------------------------
const _roamFwd = new THREE.Vector3();
const _roamRight = new THREE.Vector3();
const _roamUp = new THREE.Vector3(0, 0, 1);
const _roamDesired = new THREE.Vector3();
const _roamVel = new THREE.Vector3();
let _lastFrameTime = performance.now();

function updateRoamMovement(dt) {
  _roamDesired.set(0, 0, 0);
  if (!state.lightboxOpen && !isEditableFocused() && moveKeys.size > 0) {
    const fInput = (moveKeys.has('fwd') ? 1 : 0) - (moveKeys.has('back') ? 1 : 0);
    const sInput = (moveKeys.has('right') ? 1 : 0) - (moveKeys.has('left') ? 1 : 0);
    const uInput = (moveKeys.has('up') ? 1 : 0) - (moveKeys.has('down') ? 1 : 0);

    if (fInput !== 0 || sInput !== 0 || uInput !== 0) {
      camera.getWorldDirection(_roamFwd);
      _roamFwd.z = 0;
      if (_roamFwd.lengthSq() < 1e-4) {
        // Top-down fallback: use camera's screen-up projected onto XY floor plane
        _roamFwd.set(0, 1, 0).applyQuaternion(camera.quaternion);
        _roamFwd.z = 0;
      }
      _roamFwd.normalize();
      _roamRight.crossVectors(_roamFwd, _roamUp).normalize();

      _roamDesired.addScaledVector(_roamFwd, fInput);
      _roamDesired.addScaledVector(_roamRight, sInput);
      _roamDesired.z += uInput * 0.8;
      if (_roamDesired.lengthSq() > 1e-6) {
        _roamDesired.normalize();
        const baseSpeed = 2.6; // comfortable indoor walking speed (m/s)
        const speed = moveKeys.has('boost') ? baseSpeed * 2.3 : baseSpeed;
        _roamDesired.multiplyScalar(speed);
      }
    }
  }

  // Smooth exponential damping so start/stop feels silky
  const alpha = 1 - Math.exp(-12 * dt);
  _roamVel.lerp(_roamDesired, alpha);
  if (_roamVel.lengthSq() > 1e-6) {
    camera.position.addScaledVector(_roamVel, dt);
    controls.target.addScaledVector(_roamVel, dt);
  }
}

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  const dt = Math.min(0.05, Math.max(0.001, (now - _lastFrameTime) / 1000));
  _lastFrameTime = now;

  if (state.camAnim) {
    const a = state.camAnim;
    const u = Math.min(1, (now - a.t0) / a.dur);
    const ease = 1 - Math.pow(1 - u, 3);
    camera.position.lerpVectors(a.startPos, a.endPos, ease);
    controls.target.lerpVectors(a.startTarget, a.endTarget, ease);
    if (u >= 1) state.camAnim = null;
  } else {
    updateRoamMovement(dt);
  }
  controls.update();
  renderer.render(scene, camera);
  projectLabels();
}

init();
animate();
