/* ============================================================================
   AstroPilote · Frontend Application Logic
   - 2-Mode Spring Segmented Control: Sky Copilot | Sky Vision
   - Live SSE execution with reactive starfield & session plan charts
   - Local Ollama model picker & OpenAI-compatible / Cloud API settings
   - Deep-Sky Encyclopedia & Astropy WCS Pixel Inspector panel
   ============================================================================ */

const SESSION_HISTORY_KEY = 'astropilote_session_history_v2';
const EQUIPMENT_PROFILE_KEY = 'astropilote_equipment_profile_v2';
const RED_NIGHT_KEY = 'astropilote_red_night_v1';
const MAX_VISION_UPLOAD_BYTES = 15 * 1024 * 1024;
const CHART_COLORS = ['#38BDF8', '#34D399', '#FBBF24', '#C084FC', '#F87171'];

const SENSOR_SPECS = {
  'full-frame': { w: 36.0, h: 24.0, label: 'Full-Frame', crop: 1.0, pitch: 5.9 },
  'APS-C': { w: 23.5, h: 15.6, label: 'APS-C', crop: 1.5, pitch: 3.76 },
  'micro-4/3': { w: 17.3, h: 13.0, label: 'Micro 4/3', crop: 2.0, pitch: 3.3 },
  '1-inch': { w: 13.2, h: 8.8, label: '1" Sensor', crop: 2.7, pitch: 3.76 },
  '1-inch-square': { w: 11.31, h: 11.31, label: '1" Square IMX533', crop: 2.7, pitch: 3.76 },
  '1/2.8-inch': { w: 5.57, h: 3.13, label: '1/2.8" CMOS · 5.6×3.1 mm', crop: 6.46, pitch: 2.9 },
  smartphone: { w: 7.6, h: 5.7, label: 'Smartphone', crop: 4.7, pitch: 1.4 },
};
const SENSOR_SPECS_UI = SENSOR_SPECS;

const MOUNT_SHORT_LABELS = {
  equatorial_goto: 'Eq. GoTo',
  star_tracker: 'Star Tracker',
  altaz_goto: 'Smart Scope / Alt-Az',
  tripod: 'Fixed Tripod',
};

const CARD_BUTTON_LABELS = {
  none: 'Rig',
  smartphone_night: 'Smartphone',
  dslr_50mm_tripod: '50mm · Tripod',
  tele_135_tracker: '135mm · Tracker',
  seestar_s50: 'Smart Scope',
  apo_80ed_eq: '80ED · GoTo',
};

const DEFAULT_EQUIPMENT_PROFILE = {
  enabled: false,
  preset_id: 'none',
  rig_name: '',
  telescope_or_lens: '50mm f/1.8 Prime Lens',
  focal_length_mm: 50.0,
  aperture_mm: 28.0,
  camera_model: 'APS-C Mirrorless / DSLR',
  sensor_format: 'APS-C',
  mount_type: 'tripod',
  has_autoguiding: false,
  filters: ['broadband'],
  bortle_class: 4,
};

const COMPASS_LABELS = {
  N: 'North (N)',
  NE: 'North-East (NE)',
  E: 'East (E)',
  SE: 'South-East (SE)',
  S: 'South (S)',
  SW: 'South-West (SW)',
  W: 'West (W)',
  NW: 'North-West (NW)',
};

const state = {
  mode: 'agent',             // 'agent' | 'vision'
  llmMode: null,             // auto-synced from /api/health ('api' | 'local')
  selectedProvider: null,    // UI-selected provider inside popover
  llmHealth: null,
  corpusDocs: 567,
  localizableDocs: 447,
  indexedChunks: 3139,
  corpusItems: [],
  corpusTotal: 0,
  corpusOffset: 0,
  corpusCounts: null,
  corpusSearchTimer: null,
  corpusFilterCat: 'ALL',
  presets: [],
  visionPresets: [],
  equipmentPresets: [],
  equipmentProfile: { ...DEFAULT_EQUIPMENT_PROFILE },
  selectedVisionPresetId: 'andromeda_widefield',
  uploadedVisionFile: null,  // { name, base64 }
  activeTurns: [],
  currentTrace: null,
  timerInterval: null,
  activeAbortController: null,
  chatHistory: [],
  activeChatId: null,
  _redrawSpaceCanvas: null,
};

function prefersReducedMotion() {
  return Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
}

function shouldAutoOpenDesktopPanel() {
  return Boolean(window.matchMedia && window.matchMedia('(min-width: 1025px)').matches);
}

function initRedNightMode() {
  let enabled = false;
  try {
    enabled = localStorage.getItem(RED_NIGHT_KEY) === '1';
  } catch (e) {
    enabled = document.documentElement.classList.contains('red-night');
  }
  document.documentElement.classList.toggle('red-night', enabled);
  const btn = document.getElementById('red-night-btn');
  if (btn) btn.setAttribute('aria-pressed', String(enabled));
}

function toggleRedNightMode() {
  const enabled = document.documentElement.classList.toggle('red-night');
  const btn = document.getElementById('red-night-btn');
  if (btn) btn.setAttribute('aria-pressed', String(enabled));
  try {
    localStorage.setItem(RED_NIGHT_KEY, enabled ? '1' : '0');
  } catch (e) {
    // ignore storage errors
  }
  if (typeof state._redrawSpaceCanvas === 'function') {
    state._redrawSpaceCanvas();
  }
}

// Restore scotopic theme immediately on script evaluation as well as DOMContentLoaded
initRedNightMode();

document.addEventListener('DOMContentLoaded', async () => {
  initRedNightMode();
  initSpaceCanvas();
  initDialogLightDismiss();
  loadEquipmentProfile();
  loadSessionHistory();
  updateNewChatButtonState();
  await Promise.all([fetchSystemStatus(), fetchPresets()]);

  const params = new URLSearchParams(window.location.search);
  const initMode = params.get('mode');
  if (initMode && ['agent', 'rag', 'vision'].includes(initMode)) {
    setMode(initMode);
  }
  const runVisionId = params.get('run_vision');
  if (runVisionId) {
    setMode('vision');
    await selectVisionPresetAndRun(runVisionId);
  } else {
    const runPresetId = params.get('run_preset');
    if (runPresetId) {
      await selectPresetScenario(runPresetId);
    }
  }

  document.addEventListener('click', (e) => {
    const apiAnchor = document.querySelector('.api-popover-anchor');
    const apiPop = document.getElementById('api-popover');
    if (apiPop && !apiPop.classList.contains('hidden') && apiAnchor && !apiAnchor.contains(e.target)) {
      apiPop.classList.add('hidden');
      document.getElementById('ollama-pill')?.setAttribute('aria-expanded', 'false');
    }
    const histAnchor = document.querySelector('.history-popover-anchor');
    const histPop = document.getElementById('history-popover');
    if (histPop && !histPop.classList.contains('hidden') && histAnchor && !histAnchor.contains(e.target)) {
      histPop.classList.add('hidden');
      document.getElementById('history-btn')?.setAttribute('aria-expanded', 'false');
    }
  });

  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    const apiPop = document.getElementById('api-popover');
    if (apiPop && !apiPop.classList.contains('hidden')) {
      apiPop.classList.add('hidden');
      document.getElementById('ollama-pill')?.setAttribute('aria-expanded', 'false');
    }
    const histPop = document.getElementById('history-popover');
    if (histPop && !histPop.classList.contains('hidden')) {
      histPop.classList.add('hidden');
      document.getElementById('history-btn')?.setAttribute('aria-expanded', 'false');
    }
    const panel = document.getElementById('source-panel');
    if (
      panel &&
      !panel.classList.contains('hidden') &&
      window.matchMedia &&
      window.matchMedia('(max-width: 1024px)').matches
    ) {
      closeSourcePanel();
    }
  });
});

function initDialogLightDismiss() {
  ['source-dialog', 'corpus-dialog', 'equipment-dialog'].forEach((id) => {
    const dlg = document.getElementById(id);
    if (!dlg) return;
    dlg.addEventListener('click', (e) => {
      if (e.target === dlg) {
        dlg.close();
      }
    });
  });
}

// ============================================================================
// System Status, Model Switcher & API Key Popover
// ============================================================================
async function fetchSystemStatus() {
  try {
    const res = await fetch('/api/health');
    const data = await res.json();
    state.corpusDocs = data.corpus_documents || 567;
    state.openngcObjects = data.openngc_objects || 13372;
    state.localizableDocs = data.localizable_documents || 447;
    state.indexedChunks = data.indexed_chunks || 3139;
    state.solvers = data.solvers || {};
    state.llmHealth = {
      ...(data.llm || {}),
      has_local_astrometry: Boolean(data.has_local_astrometry ?? data.llm?.has_local_astrometry),
    };
    applyLlmStatus(state.llmHealth);
  } catch (err) {
    const dot = document.getElementById('ollama-dot');
    if (dot) dot.classList.add('offline');
  }
}

async function fetchPresets() {
  try {
    const res = await fetch('/api/presets');
    const data = await res.json();
    state.presets = Array.isArray(data.presets) ? data.presets : [];
    state.visionPresets = Array.isArray(data.vision_presets) ? data.vision_presets : [];
    state.equipmentPresets = Array.isArray(data.equipment_presets) ? data.equipment_presets : [];
    if (state.visionPresets.length > 0) {
      applyVisionPresetToInputs(state.visionPresets[0]);
    }
    renderSuggestions();
    renderEquipmentProfileUi();
  } catch (err) {
    console.error('Failed to load presets:', err);
  }
}

// ============================================================================
// User Photography & Optical Equipment Profile (Modal + Natural Language Parser)
// ============================================================================
function loadEquipmentProfile() {
  try {
    const raw = localStorage.getItem(EQUIPMENT_PROFILE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object') {
        state.equipmentProfile = {
          ...DEFAULT_EQUIPMENT_PROFILE,
          ...parsed,
          filters: Array.isArray(parsed.filters) ? parsed.filters : DEFAULT_EQUIPMENT_PROFILE.filters,
        };
      }
    }
  } catch (e) {
    state.equipmentProfile = { ...DEFAULT_EQUIPMENT_PROFILE };
  }
  syncEquipmentModalFromState();
  renderEquipmentProfileUi();
}

function saveEquipmentProfile() {
  try {
    localStorage.setItem(EQUIPMENT_PROFILE_KEY, JSON.stringify(state.equipmentProfile));
  } catch (e) {
    // ignore storage errors
  }
  renderEquipmentProfileUi();
}

function openEquipmentModal() {
  const dlg = document.getElementById('equipment-dialog');
  if (!dlg) return;
  syncEquipmentModalFromState();
  renderEquipmentProfileUi();
  dlg.showModal();
}

function selectEquipmentCard(presetId) {
  if (presetId === 'none') {
    state.equipmentProfile = {
      ...state.equipmentProfile,
      enabled: false,
      preset_id: 'none',
      rig_name: '',
    };
    syncEquipmentModalFromState();
    saveEquipmentProfile();
    return;
  }

  const found = (state.equipmentPresets || []).find((pr) => pr.preset_id === presetId);
  const fallbackMap = {
    smartphone_night: {
      preset_id: 'smartphone_night',
      rig_name: 'Smartphone on Tripod (Night / Astro Mode)',
      telescope_or_lens: 'Smartphone Main Wide Lens (5.1mm f/1.8 · 24mm eq.)',
      focal_length_mm: 5.1,
      aperture_mm: 2.8,
      camera_model: 'Smartphone Main Wide Sensor (7.6×5.7 mm)',
      sensor_format: 'smartphone',
      mount_type: 'tripod',
      has_autoguiding: false,
      filters: ['broadband'],
      bortle_class: state.equipmentProfile.bortle_class || 5,
    },
    dslr_50mm_tripod: {
      preset_id: 'dslr_50mm_tripod',
      rig_name: '50mm f/1.8 Lens + APS-C Camera on Fixed Tripod',
      telescope_or_lens: '50mm f/1.8 Prime Lens',
      focal_length_mm: 50.0,
      aperture_mm: 28.0,
      camera_model: 'APS-C Mirrorless / DSLR',
      sensor_format: 'APS-C',
      mount_type: 'tripod',
      has_autoguiding: false,
      filters: ['broadband'],
      bortle_class: state.equipmentProfile.bortle_class || 4,
    },
    tele_135_tracker: {
      preset_id: 'tele_135_tracker',
      rig_name: '135mm f/2 Telephoto + Full-Frame on Star Tracker',
      telescope_or_lens: '135mm f/2 Telephoto Lens',
      focal_length_mm: 135.0,
      aperture_mm: 67.5,
      camera_model: 'Full-Frame 36×24 mm Camera',
      sensor_format: 'full-frame',
      mount_type: 'star_tracker',
      has_autoguiding: false,
      filters: ['broadband'],
      bortle_class: state.equipmentProfile.bortle_class || 4,
    },
    seestar_s50: {
      preset_id: 'seestar_s50',
      rig_name: 'Smart Telescope 50/250mm (Seestar S50 / Alt-Az GoTo)',
      telescope_or_lens: 'Integrated 50/250mm f/5 APO Triplet (Seestar S50)',
      focal_length_mm: 250.0,
      aperture_mm: 50.0,
      camera_model: 'Built-in Sony IMX462 1/2.8" CMOS Sensor',
      sensor_format: '1/2.8-inch',
      mount_type: 'altaz_goto',
      has_autoguiding: false,
      filters: ['broadband', 'dual_band'],
      bortle_class: state.equipmentProfile.bortle_class || 6,
    },
    apo_80ed_eq: {
      preset_id: 'apo_80ed_eq',
      rig_name: '80mm f/6 APO Refractor + APS-C on Equatorial GoTo Mount',
      telescope_or_lens: '80/480mm f/6 APO Refractor',
      focal_length_mm: 480.0,
      aperture_mm: 80.0,
      camera_model: 'APS-C Astro / Mirrorless Camera',
      sensor_format: 'APS-C',
      mount_type: 'equatorial_goto',
      has_autoguiding: true,
      filters: ['broadband', 'dual_band'],
      bortle_class: state.equipmentProfile.bortle_class || 4,
    },
  };

  const presetData = found || fallbackMap[presetId] || fallbackMap.apo_80ed_eq;
  state.equipmentProfile = {
    ...state.equipmentProfile,
    ...presetData,
    enabled: true,
    preset_id: presetId,
    filters: [...(presetData.filters || ['broadband'])],
  };
  syncEquipmentModalFromState();
  saveEquipmentProfile();
}

function parseNaturalEquipmentInput(rawText, currentProfile) {
  const text = (rawText || '').trim();
  const lower = text.toLowerCase();
  const next = {
    ...currentProfile,
    enabled: true,
    rig_name: text,
    telescope_or_lens: text,
  };

  let focal = Number(next.focal_length_mm || 135);
  let aperture = Number(next.aperture_mm || 45);
  let explicitRatio = null;

  // 1. Check explicit f-stop like "f/1.8", "f/2", "f/2.8", "f/5.6", "f2.8"
  const fMatch = lower.match(/\bf\s*\/?\s*(\d{1,2}(?:[.,]\d{1,2})?)\b/);
  if (fMatch) {
    const val = parseFloat(fMatch[1].replace(',', '.'));
    if (val >= 0.95 && val <= 25) {
      explicitRatio = val;
    }
  }

  // 2. Check telescope "aperture/focal" notation like "150/750", "80/480", "200/1000", "72/420"
  const slashMatch = lower.match(/\b(\d{2,3})\s*\/\s*(\d{3,4})\s*(?:mm)?\b/);
  if (slashMatch) {
    const ap = parseFloat(slashMatch[1]);
    const fl = parseFloat(slashMatch[2]);
    if (ap >= 20 && ap <= 600 && fl >= 100 && fl <= 5000) {
      aperture = ap;
      focal = fl;
    }
  } else {
    // 3. Check focal length like "5.1mm", "50 mm", "135mm", "480mm", "1280mm"
    const mmMatch = lower.match(/\b(\d{1,4}(?:[.,]\d{1,2})?)\s*mm\b/);
    if (mmMatch) {
      const fl = parseFloat(mmMatch[1].replace(',', '.'));
      if (fl >= 1 && fl <= 5000) {
        focal = fl;
        if (explicitRatio) {
          aperture = Number((focal / explicitRatio).toFixed(1));
        } else if (fl <= 85) {
          aperture = Number((focal / 2.0).toFixed(1));
        } else if (fl <= 200) {
          aperture = Number((focal / 2.8).toFixed(1));
        } else {
          aperture = Number((focal / 5.6).toFixed(1));
        }
      }
    } else if (/\b(?:80\s*ed|72\s*ed)\b/.test(lower)) {
      if (lower.includes('72')) {
        aperture = 72;
        focal = 420;
      } else {
        aperture = 80;
        focal = 480;
      }
    } else if (/\bc8\b/.test(lower)) {
      aperture = 203;
      focal = explicitRatio && explicitRatio < 7 ? 1280 : 2030;
    } else if (/\bseestar\s*s30\b/.test(lower)) {
      aperture = 30;
      focal = 150;
    } else if (/\bseestar\b/.test(lower)) {
      aperture = 50;
      focal = 250;
    } else if (/\bvespera\b/.test(lower)) {
      aperture = 50;
      focal = 200;
    } else if (/\bdwarf\b/.test(lower)) {
      aperture = 24;
      focal = 100;
    } else if (/\b(iphone|samsung|galaxy\s*s|pixel|smartphone|téléphone)\b/.test(lower)) {
      focal = 5.1;
      aperture = explicitRatio ? Number((focal / explicitRatio).toFixed(1)) : 2.8;
    } else if (explicitRatio) {
      aperture = Number((focal / explicitRatio).toFixed(1));
    }
  }

  if (explicitRatio && !slashMatch) {
    aperture = Number((focal / explicitRatio).toFixed(1));
  }

  next.focal_length_mm = focal;
  next.aperture_mm = Math.max(1.0, aperture);

  // 4. Detect camera / sensor format
  if (/(?:1\/2\.8|\b(?:seestar|dwarf|asi462|imx462|imx662)\b)/.test(lower)) {
    next.sensor_format = '1/2.8-inch';
  } else if (/\b(iphone|samsung|galaxy\s*s|pixel|smartphone|téléphone)\b/.test(lower)) {
    next.sensor_format = 'smartphone';
  } else if (/\b(full[-\s]?frame|plein\s*format|24x36|a7|a9|eos\s*r[3568]|eos\s*6d|eos\s*5d|z[56789]|d850|d750|asi6200|asi2400)\b/.test(lower)) {
    next.sensor_format = 'full-frame';
  } else if (/\b(asi533|asi183|asi585|vespera|1[\s-]?inch|1\s*pouce)\b/.test(lower)) {
    next.sensor_format = '1-inch-square';
  } else if (/\b(micro\s*4\/3|m43|mft|om-?1|olympus|lumix\s*g|gh[456]|asi294|asi1600)\b/.test(lower)) {
    next.sensor_format = 'micro-4/3';
  } else if (/\b(aps-?c|asi2600|asi071|600d|650d|700d|800d|2000d|4000d|90d|r7|r10|r50|a6\d00|xt-?\d|x-t\d|x-s\d|d5\d00|d7\d00|z50|zfc)\b/.test(lower)) {
    next.sensor_format = 'APS-C';
  }

  // 5. Detect mount / tracking
  if (/\b(trépied|trepied|sans\s+suivi|fixe|tripod)\b/.test(lower)) {
    next.mount_type = 'tripod';
    next.has_autoguiding = false;
  } else if (/\b(star\s*adventurer|star\s*tracker|skyguider|nomade|move\s*shoot|minitrack|tracker)\b/.test(lower)) {
    next.mount_type = 'star_tracker';
    next.has_autoguiding = /\b(autoguid|guidage|asiair)\b/.test(lower);
  } else if (/\b(seestar|vespera|dwarf|alt-?az|smart\s*scope|unistellar|evscope)\b/.test(lower)) {
    next.mount_type = 'altaz_goto';
    next.has_autoguiding = false;
  } else if (/\b(eq6|heq5|eq5|eqm-?35|am5|am3|cem|gem|avx|goto|équatoriale|equatoriale|newton|lunette|c8)\b/.test(lower)) {
    next.mount_type = 'equatorial_goto';
    next.has_autoguiding = true;
  }

  // 6. Detect filters
  const detectedFilters = new Set(next.filters || ['broadband']);
  if (/\b(l-?extreme|l-?enhance|l-?ultimate|dual[-\s]?band|duo[-\s]?band|alp-?t|nbz)\b/.test(lower)) {
    detectedFilters.add('dual_band');
  }
  if (/\b(uhc|cls|l-?pro)\b/.test(lower)) {
    detectedFilters.add('uhc_cls');
  }
  if (/\b(sho|h-?alpha|sii|oiii)\b/.test(lower)) {
    detectedFilters.add('narrowband_sho');
  }
  next.filters = Array.from(detectedFilters);
  return next;
}

function handleFreeTextEquipmentInput(value) {
  const trimmed = (value || '').trim();
  if (!trimmed) {
    renderEquipmentProfileUi();
    return;
  }
  state.equipmentProfile = parseNaturalEquipmentInput(trimmed, state.equipmentProfile);
  if (!state.equipmentProfile.preset_id || state.equipmentProfile.preset_id === 'none') {
    state.equipmentProfile.preset_id = 'custom';
  }
  syncAdvancedInputsFromState();
  saveEquipmentProfile();
}

function applyFreeTextExample(exampleText) {
  const input = document.getElementById('eq-free-text');
  if (input) {
    input.value = exampleText;
  }
  state.equipmentProfile.preset_id = 'custom';
  handleFreeTextEquipmentInput(exampleText);
  syncEquipmentModalFromState();
}

function selectSkyBortle(bortleVal) {
  state.equipmentProfile.bortle_class = Number(bortleVal) || 4;
  document.querySelectorAll('#eq-sky-pills .eq-sky-pill').forEach((btn) => {
    btn.classList.toggle('active', Number(btn.dataset.bortle) === state.equipmentProfile.bortle_class);
  });
  saveEquipmentProfile();
}

function toggleEquipmentFilter(filterKey) {
  const filters = new Set(state.equipmentProfile.filters || []);
  if (filters.has(filterKey)) {
    filters.delete(filterKey);
  } else {
    filters.add(filterKey);
  }
  if (filters.size === 0) filters.add('broadband');
  state.equipmentProfile.filters = Array.from(filters);
  syncAdvancedInputsFromState();
  saveEquipmentProfile();
}

function handleManualFineTune() {
  const focalVal = parseFloat(document.getElementById('eq-focal')?.value || '135');
  const fRatioVal = parseFloat(document.getElementById('eq-fratio')?.value || '2.8');
  const sensorVal = document.getElementById('eq-sensor')?.value || 'APS-C';
  const mountVal = document.getElementById('eq-mount')?.value || 'tripod';
  const autoguideVal = Boolean(document.getElementById('eq-autoguiding')?.checked);

  const safeFocal = Number.isFinite(focalVal) && focalVal > 0 ? focalVal : 135.0;
  const safeFRatio = Number.isFinite(fRatioVal) && fRatioVal >= 0.9 ? fRatioVal : 2.8;
  const computedAperture = Number((safeFocal / safeFRatio).toFixed(1));

  state.equipmentProfile = {
    ...state.equipmentProfile,
    enabled: true,
    focal_length_mm: safeFocal,
    aperture_mm: Math.max(1.0, computedAperture),
    sensor_format: sensorVal,
    mount_type: mountVal,
    has_autoguiding: autoguideVal,
  };
  saveEquipmentProfile();
}

function syncAdvancedInputsFromState() {
  const p = state.equipmentProfile || DEFAULT_EQUIPMENT_PROFILE;
  const focal = Number(p.focal_length_mm || 50);
  const aperture = Number(p.aperture_mm || 28);
  const fRatio = aperture > 0 ? (focal / aperture).toFixed(1) : '2.8';
  const formattedFocal = Number.isInteger(focal) ? focal : Number(focal.toFixed(1));

  const setVal = (id, v) => {
    const el = document.getElementById(id);
    if (el) el.value = v ?? '';
  };
  setVal('eq-focal', formattedFocal);
  setVal('eq-fratio', fRatio);
  setVal('eq-sensor', p.sensor_format || 'APS-C');
  setVal('eq-mount', p.mount_type || 'tripod');
  const autoEl = document.getElementById('eq-autoguiding');
  if (autoEl) autoEl.checked = Boolean(p.has_autoguiding);

  const activeFilters = new Set(Array.isArray(p.filters) ? p.filters : ['broadband']);
  document.querySelectorAll('#eq-filter-chips .eq-filter-chip').forEach((chip) => {
    chip.classList.toggle('active', activeFilters.has(chip.dataset.filter));
  });
}

function syncEquipmentModalFromState() {
  const p = state.equipmentProfile || DEFAULT_EQUIPMENT_PROFILE;
  const activePreset = p.enabled ? p.preset_id || 'custom' : 'none';

  document.querySelectorAll('#eq-cards-grid .eq-visual-card').forEach((card) => {
    card.classList.toggle('active', card.dataset.preset === activePreset);
  });

  const detailsSec = document.getElementById('eq-details-section');
  if (detailsSec) {
    detailsSec.classList.toggle('is-muted', !p.enabled);
  }

  const freeInput = document.getElementById('eq-free-text');
  if (freeInput) {
    freeInput.value = p.enabled ? p.rig_name || p.telescope_or_lens || '' : '';
  }

  const bortle = Number(p.bortle_class || 4);
  const bucket = bortle <= 3 ? 2 : bortle <= 4 ? 4 : bortle <= 6 ? 6 : 8;
  document.querySelectorAll('#eq-sky-pills .eq-sky-pill').forEach((btn) => {
    btn.classList.toggle('active', Number(btn.dataset.bortle) === bucket);
  });

  syncAdvancedInputsFromState();
}

function computeRigSummaryMetrics(profile) {
  const p = profile || DEFAULT_EQUIPMENT_PROFILE;
  const spec = SENSOR_SPECS[p.sensor_format] || SENSOR_SPECS['APS-C'];
  const f = Math.max(Number(p.focal_length_mm || 50), 0.5);
  const aperture = Math.max(Number(p.aperture_mm || 28), 0.5);
  const rawFRatio = f / aperture;
  const clampedFRatio = Math.max(1.2, Math.min(16.0, rawFRatio));
  const fRatio = rawFRatio.toFixed(1);
  const fovWArcmin = 2 * Math.atan(spec.w / (2 * f)) * (180 / Math.PI) * 60;
  const fovHArcmin = 2 * Math.atan(spec.h / (2 * f)) * (180 / Math.PI) * 60;
  const fovWDeg = (fovWArcmin / 60).toFixed(1);
  const fovHDeg = (fovHArcmin / 60).toFixed(1);
  const pitch = Number(p.pixel_size_um) > 0 ? Number(p.pixel_size_um) : (spec.pitch || 3.76);
  const pixelScaleArcsec = (206.264806 * Math.max(pitch, 0.5)) / f;
  const npfSeconds = Math.max(0.5, Math.min(30.0, (35.0 * clampedFRatio + 30.0 * pitch) / Math.max(f, 1.0)));
  const focalLabel = Number.isInteger(f) ? String(f) : String(Number(f.toFixed(1)));
  return {
    spec,
    focal: f,
    focalLabel,
    aperture,
    fRatio,
    fovWArcmin,
    fovHArcmin,
    fovWDeg,
    fovHDeg,
    pixelScaleArcsec,
    npfSeconds: Number(npfSeconds.toFixed(1)),
  };
}

function renderEquipmentProfileUi() {
  const p = state.equipmentProfile || DEFAULT_EQUIPMENT_PROFILE;
  const metrics = computeRigSummaryMetrics(p);
  const { spec, focal, focalLabel, fRatio, fovWDeg, fovHDeg, npfSeconds } = metrics;
  const mountShort = MOUNT_SHORT_LABELS[p.mount_type] || p.mount_type || '';

  let subHint = '120s–240s (Autoguided)';
  if (p.mount_type === 'tripod') {
    subHint = `${npfSeconds.toFixed(1)}s max sub (NPF tripod)`;
  } else if (p.mount_type === 'altaz_goto') {
    subHint = '10s–20s (Auto Live-Stack)';
  } else if (p.mount_type === 'star_tracker') {
    subHint = focal <= 150 ? '60s–120s (Star Tracker)' : '30s–60s (Star Tracker)';
  } else if (!p.has_autoguiding) {
    subHint = '60s–120s (Unguided Eq.)';
  }

  // Update decoded badges inside the modal
  const badgesEl = document.getElementById('eq-decoded-badges');
  if (badgesEl) {
    if (!p.enabled) {
      badgesEl.innerHTML = `
        <span class="eq-decoded-pill muted">No specific camera rig active (general and visual sky guidance)</span>
      `;
    } else {
      const hasDual = (p.filters || []).includes('dual_band');
      const filterLabel = hasDual ? 'Dual-Band (Hα+OIII) available' : 'Broadband / Unfiltered';
      badgesEl.innerHTML = `
        <span class="eq-decoded-pill">Focal <strong>${escapeHtml(focalLabel)} mm</strong> (f/${escapeHtml(fRatio)})</span>
        <span class="eq-decoded-pill">FOV <strong>${escapeHtml(fovWDeg)}° × ${escapeHtml(fovHDeg)}°</strong> (${escapeHtml(spec.label)})</span>
        <span class="eq-decoded-pill">Sub <strong>${escapeHtml(subHint)}</strong></span>
        <span class="eq-decoded-pill">${escapeHtml(filterLabel)} · ${escapeHtml(mountShort)}</span>
      `;
    }
  }

  // Update active state on the 6 visual cards
  const activePreset = p.enabled ? p.preset_id || 'custom' : 'none';
  document.querySelectorAll('#eq-cards-grid .eq-visual-card').forEach((card) => {
    card.classList.toggle('active', card.dataset.preset === activePreset);
  });
  const detailsSec = document.getElementById('eq-details-section');
  if (detailsSec) {
    detailsSec.classList.toggle('is-muted', !p.enabled);
  }

  // Update the ultra-discreet ghost button in Home and Chat prompt bars
  let btnLabel = 'Rig';
  if (p.enabled) {
    if (CARD_BUTTON_LABELS[p.preset_id]) {
      btnLabel = CARD_BUTTON_LABELS[p.preset_id];
    } else {
      btnLabel = `${focalLabel}mm f/${fRatio}`;
    }
  }

  ['home', 'chat'].forEach((prefix) => {
    const btn = document.getElementById(`${prefix}-eq-btn`);
    const dot = document.getElementById(`${prefix}-eq-dot`);
    const lbl = document.getElementById(`${prefix}-eq-label`);
    if (lbl) lbl.textContent = btnLabel;
    if (dot) {
      dot.classList.toggle('hidden', !p.enabled);
      dot.classList.toggle('active', Boolean(p.enabled));
    }
    if (btn) btn.classList.toggle('has-rig', Boolean(p.enabled));
  });
}

const FALLBACK_PROVIDER_PRESETS = {
  ollama: { label: 'Ollama (Local)', base_url: '', default_model: 'gemma4', key_placeholder: 'No API key needed' },
  openai: { label: 'OpenAI', base_url: 'https://api.openai.com/v1', default_model: 'gpt-4o-mini', key_placeholder: 'sk-...' },
  anthropic: { label: 'Anthropic', base_url: '', default_model: 'claude-sonnet-4-6', key_placeholder: 'sk-ant-...' },
  gemini: { label: 'Google Gemini', base_url: 'https://generativelanguage.googleapis.com/v1beta/openai', default_model: 'gemini-2.5-flash', key_placeholder: 'AIza...' },
  openrouter: { label: 'OpenRouter', base_url: 'https://openrouter.ai/api/v1', default_model: 'anthropic/claude-sonnet-4.6', key_placeholder: 'sk-or-...' },
  groq: { label: 'Groq', base_url: 'https://api.groq.com/openai/v1', default_model: 'llama-3.3-70b-versatile', key_placeholder: 'gsk_...' },
  mistral: { label: 'Mistral', base_url: 'https://api.mistral.ai/v1', default_model: 'mistral-small-latest', key_placeholder: 'Mistral API key' },
  deepseek: { label: 'DeepSeek', base_url: 'https://api.deepseek.com/v1', default_model: 'deepseek-chat', key_placeholder: 'sk-...' },
  xai: { label: 'xAI (Grok)', base_url: 'https://api.x.ai/v1', default_model: 'grok-3-mini', key_placeholder: 'xai-...' },
  custom: { label: 'Custom OpenAI-Compatible', base_url: 'http://localhost:1234/v1', default_model: '', key_placeholder: 'API key (optional for local servers)' },
};

function getProviderPreset(providerId) {
  const serverPresets = state.llmHealth && state.llmHealth.providers;
  return (serverPresets && serverPresets[providerId]) || FALLBACK_PROVIDER_PRESETS[providerId] || FALLBACK_PROVIDER_PRESETS.custom;
}

function applyLlmStatus(llm) {
  const prevAstrometry = state.llmHealth?.has_local_astrometry;
  state.llmHealth = {
    ...(state.llmHealth || {}),
    ...(llm || {}),
    has_local_astrometry: Boolean(llm?.has_local_astrometry ?? prevAstrometry),
  };
  if (!state.llmMode) {
    const cfg = state.llmHealth.configured_mode;
    if (cfg === 'api' && state.llmHealth.anthropic_ready) {
      state.llmMode = 'api';
    } else if (state.llmHealth.ollama_running) {
      state.llmMode = 'local';
    } else if (state.llmHealth.anthropic_ready) {
      state.llmMode = 'api';
    } else {
      state.llmMode = cfg || 'local';
    }
  }

  const dot = document.getElementById('ollama-dot');
  const statusText = document.getElementById('ollama-status-text');
  const corpusPillText = document.getElementById('corpus-pill-text');
  const visionEngineLabel = document.getElementById('vision-engine-label');

  const isApi = state.llmMode === 'api';
  const localRaw = state.llmHealth.ollama_model || 'gemma4';
  const modelName = isApi
    ? (state.llmHealth.llm_model || state.llmHealth.anthropic_model || 'API model').replace(/-\d{8}$/, '')
    : localRaw;
  const isReady = isApi
    ? Boolean(state.llmHealth.anthropic_ready || state.llmHealth.openai_compat_ready)
    : Boolean(state.llmHealth.ollama_running);

  if (dot) {
    dot.classList.toggle('offline', !isReady);
  }
  if (corpusPillText) {
    corpusPillText.textContent = state.openngcObjects
      ? `${state.openngcObjects.toLocaleString()} DSOs`
      : 'Catalog';
  }
  if (visionEngineLabel) {
    const s = state.solvers || {};
    const solverTag = s.astap
      ? 'ASTAP Local Solver'
      : s.solve_field
        ? 'Astrometry.net Local'
        : s.nova_astrometry_net
          ? 'Astrometry.net API'
          : 'TAN WCS Overlay';
    visionEngineLabel.textContent = `${solverTag} · ${state.localizableDocs} catalogued objects`;
  }
  if (statusText) {
    if (isApi) {
      statusText.textContent = isReady ? modelName : 'Configure API';
    } else {
      statusText.textContent = isReady ? modelName : 'Ollama offline';
    }
  }

  renderApiPopover();
}

function selectLlmMode(mode) {
  if (mode !== 'api' && mode !== 'local') return;
  state.llmMode = mode;
  state.selectedProvider = mode === 'local' ? 'ollama' : (state.llmHealth?.provider && state.llmHealth.provider !== 'ollama' ? state.llmHealth.provider : 'openai');
  applyLlmStatus(state.llmHealth || {});
}

function renderApiPopover() {
  const llm = state.llmHealth || {};
  const activeServerProv = state.llmMode === 'local'
    ? 'ollama'
    : (llm.provider && llm.provider !== 'ollama' ? llm.provider : 'openai');
  const selectedProv = state.selectedProvider || activeServerProv;

  const providerSelect = document.getElementById('llm-provider-select');
  const ollamaFields = document.getElementById('ollama-config-fields');
  const apiFields = document.getElementById('api-config-fields');
  const badgeEl = document.getElementById('api-key-badge');
  const ollamaNote = document.getElementById('ollama-status-note');
  const ollamaPickerRow = document.getElementById('ollama-picker-row');
  const ollamaSelect = document.getElementById('ollama-model-select');
  const keyInput = document.getElementById('api-key-input');
  const modelInput = document.getElementById('llm-model-input');
  const baseUrlWrap = document.getElementById('llm-base-url-wrap');
  const baseUrlInput = document.getElementById('llm-base-url-input');

  if (providerSelect && providerSelect.value !== selectedProv) {
    providerSelect.value = selectedProv;
  }

  const isOllama = selectedProv === 'ollama';
  if (ollamaFields) ollamaFields.classList.toggle('hidden', !isOllama);
  if (apiFields) apiFields.classList.toggle('hidden', isOllama);

  const apiReady = Boolean(llm.anthropic_ready || llm.openai_compat_ready);

  if (isOllama) {
    const installed = Array.isArray(llm.ollama_installed_models) ? llm.ollama_installed_models : [];
    const curModel = llm.ollama_model || 'gemma4';
    if (badgeEl) {
      badgeEl.textContent = llm.ollama_running
        ? llm.ollama_model_installed === false && installed.length > 0
          ? 'Pick model'
          : 'Online'
        : 'Offline';
      badgeEl.classList.toggle('active', Boolean(llm.ollama_running));
    }
    if (ollamaNote) {
      ollamaNote.textContent = llm.ollama_running
        ? `Running locally via Ollama (${curModel}) on localhost:11434.`
        : 'Ollama not detected on localhost:11434. Sky Vision and Catalog also work without an LLM.';
    }
    if (ollamaPickerRow && ollamaSelect) {
      if (llm.ollama_running && installed.length > 0) {
        ollamaPickerRow.classList.remove('hidden');
        const options = Array.from(new Set([curModel, ...installed]));
        ollamaSelect.innerHTML = options
          .map((m) => `<option value="${escapeHtml(m)}"${m === curModel ? ' selected' : ''}>${escapeHtml(m)}</option>`)
          .join('');
      } else {
        ollamaPickerRow.classList.add('hidden');
      }
    }
  } else {
    const preset = getProviderPreset(selectedProv);
    const isCurrentServerProvider = apiReady && llm.provider === selectedProv;
    if (badgeEl) {
      badgeEl.textContent = isCurrentServerProvider ? 'Configured' : apiReady ? 'Ready' : 'Not configured';
      badgeEl.classList.toggle('active', isCurrentServerProvider);
    }
    if (keyInput) {
      keyInput.placeholder = isCurrentServerProvider
        ? `Saved (${preset.key_placeholder || 'enter new key to replace'})`
        : (preset.key_placeholder || 'Paste API key...');
    }
    if (baseUrlWrap) {
      baseUrlWrap.classList.toggle('hidden', selectedProv === 'anthropic');
    }
    if (modelInput && document.activeElement !== modelInput && !modelInput.dataset.dirty) {
      modelInput.value = isCurrentServerProvider
        ? (llm.llm_model || llm.anthropic_model || preset.default_model || '')
        : (preset.default_model || '');
    }
    if (baseUrlInput && document.activeElement !== baseUrlInput && !baseUrlInput.dataset.dirty) {
      baseUrlInput.value = isCurrentServerProvider
        ? (llm.llm_base_url || preset.base_url || '')
        : (preset.base_url || '');
    }
  }
}

async function handleProviderSelectChange(providerId) {
  const prov = String(providerId || 'ollama');
  state.selectedProvider = prov;

  const feedback = document.getElementById('llm-save-feedback');
  if (feedback) {
    feedback.textContent = '';
    feedback.classList.remove('is-error');
  }
  const modelInput = document.getElementById('llm-model-input');
  const baseUrlInput = document.getElementById('llm-base-url-input');
  if (modelInput) delete modelInput.dataset.dirty;
  if (baseUrlInput) delete baseUrlInput.dataset.dirty;

  if (prov === 'ollama') {
    state.llmMode = 'local';
    renderApiPopover();
    try {
      const res = await fetch('/api/config/llm', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ provider: 'ollama', llm_mode: 'local' }),
      });
      if (res.ok) {
        const data = await res.json();
        applyLlmStatus(data.llm || {});
      }
    } catch (err) {
      console.error('Failed to switch to Ollama:', err);
    }
    return;
  }

  const preset = getProviderPreset(prov);
  const llm = state.llmHealth || {};
  const isCurrent = llm.provider === prov && (llm.anthropic_ready || llm.openai_compat_ready);
  if (modelInput) {
    modelInput.value = isCurrent
      ? (llm.llm_model || llm.anthropic_model || preset.default_model || '')
      : (preset.default_model || '');
  }
  if (baseUrlInput) {
    baseUrlInput.value = isCurrent
      ? (llm.llm_base_url || preset.base_url || '')
      : (preset.base_url || '');
  }
  renderApiPopover();
  document.getElementById('api-key-input')?.focus();
}

async function selectOllamaModelFromUi(modelName) {
  const clean = String(modelName || '').trim();
  if (!clean) return;
  try {
    const res = await fetch('/api/config/llm', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ provider: 'ollama', ollama_model: clean, llm_mode: 'local' }),
    });
    if (res.ok) {
      const data = await res.json();
      state.llmMode = 'local';
      state.selectedProvider = 'ollama';
      applyLlmStatus(data.llm || {});
    }
  } catch (err) {
    console.error('Failed to switch Ollama model:', err);
  }
}

async function saveUniversalLlmConfig() {
  const provider = document.getElementById('llm-provider-select')?.value || 'openai';
  const keyInput = document.getElementById('api-key-input');
  const modelInput = document.getElementById('llm-model-input');
  const baseUrlInput = document.getElementById('llm-base-url-input');
  const feedback = document.getElementById('llm-save-feedback');
  const saveBtn = document.getElementById('btn-save-key');

  const key = (keyInput?.value || '').trim();
  const model = (modelInput?.value || '').trim();
  const baseUrl = provider === 'anthropic' ? '' : (baseUrlInput?.value || '').trim();

  if (feedback) {
    feedback.textContent = 'Saving...';
    feedback.classList.remove('is-error');
  }
  if (saveBtn) saveBtn.disabled = true;

  try {
    const payload = {
      provider,
      llm_mode: provider === 'ollama' ? 'local' : 'api',
      llm_base_url: baseUrl,
      ...(model ? { llm_model: model } : {}),
      ...(key ? { llm_api_key: key } : {}),
    };
    const res = await fetch('/api/config/llm', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      if (feedback) {
        feedback.textContent = data.detail || `Error (${res.status})`;
        feedback.classList.add('is-error');
      }
      return;
    }
    if (keyInput) keyInput.value = '';
    if (modelInput) delete modelInput.dataset.dirty;
    if (baseUrlInput) delete baseUrlInput.dataset.dirty;
    state.llmMode = provider === 'ollama' ? 'local' : 'api';
    state.selectedProvider = null;
    applyLlmStatus(data.llm || {});
    if (feedback) feedback.textContent = 'Saved';
    setTimeout(() => {
      const pop = document.getElementById('api-popover');
      if (pop) pop.classList.add('hidden');
      document.getElementById('ollama-pill')?.setAttribute('aria-expanded', 'false');
      if (feedback) feedback.textContent = '';
    }, 450);
  } catch (err) {
    console.error('Failed to save LLM config:', err);
    if (feedback) {
      feedback.textContent = 'Connection error';
      feedback.classList.add('is-error');
    }
  } finally {
    if (saveBtn) saveBtn.disabled = false;
  }
}

async function openConfigureLlmPopover() {
  const pop = document.getElementById('api-popover');
  if (!pop) return;
  const histPop = document.getElementById('history-popover');
  if (histPop) {
    histPop.classList.add('hidden');
    document.getElementById('history-btn')?.setAttribute('aria-expanded', 'false');
  }
  state.selectedProvider = null;
  await fetchSystemStatus();
  pop.classList.remove('hidden');
  document.getElementById('ollama-pill')?.setAttribute('aria-expanded', 'true');
  document.getElementById('llm-provider-select')?.focus();
}

async function toggleApiPopover() {
  const pop = document.getElementById('api-popover');
  if (!pop) return;
  const histPop = document.getElementById('history-popover');
  if (histPop) {
    histPop.classList.add('hidden');
    document.getElementById('history-btn')?.setAttribute('aria-expanded', 'false');
  }
  const willShow = pop.classList.contains('hidden');
  if (willShow) {
    state.selectedProvider = null;
    await fetchSystemStatus();
    pop.classList.remove('hidden');
    document.getElementById('ollama-pill')?.setAttribute('aria-expanded', 'true');
  } else {
    pop.classList.add('hidden');
    document.getElementById('ollama-pill')?.setAttribute('aria-expanded', 'false');
  }
}

// ============================================================================
// 3-Mode Segmented Control (Agent | RAG | Sky Vision) & Suggestions
// ============================================================================
function handleHomeEngineClick() {
  openCorpusExplorer();
}

function setMode(mode) {
  if (!['agent', 'rag', 'vision'].includes(mode)) return;
  const changed = state.mode !== mode;
  state.mode = mode;

  ['seg-agent', 'chat-seg-agent'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) {
      const active = mode === 'agent';
      el.classList.toggle('active', active);
      el.setAttribute('aria-selected', String(active));
    }
  });
  ['seg-rag', 'chat-seg-rag'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) {
      const active = mode === 'rag';
      el.classList.toggle('active', active);
      el.setAttribute('aria-selected', String(active));
    }
  });
  ['seg-vision', 'chat-seg-vision'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) {
      const active = mode === 'vision';
      el.classList.toggle('active', active);
      el.setAttribute('aria-selected', String(active));
    }
  });

  document.querySelectorAll('.segmented-pill').forEach((pill) => {
    pill.classList.toggle('mode-rag', mode === 'rag');
    pill.classList.toggle('mode-vision', mode === 'vision');
  });

  const textBox = document.getElementById('home-text-mode-box');
  const visionBox = document.getElementById('home-vision-mode-box');
  const heroHeading = document.getElementById('hero-title-heading');

  if (mode === 'vision') {
    if (textBox) textBox.classList.add('hidden');
    if (visionBox) visionBox.classList.remove('hidden');
    if (heroHeading) {
      heroHeading.textContent = 'Plate-solve a sky photo.';
    }
  } else {
    if (textBox) textBox.classList.remove('hidden');
    if (visionBox) visionBox.classList.add('hidden');
    if (heroHeading) {
      heroHeading.textContent = "Plan tonight's observing session.";
    }
  }

  applyLlmStatus(state.llmHealth || {});
  renderSuggestions();

  if (changed && !prefersReducedMotion()) {
    document.querySelectorAll('.prompt-card').forEach((card) => {
      card.classList.add('mode-ripple');
      clearTimeout(card._rippleTimer);
      card._rippleTimer = setTimeout(() => card.classList.remove('mode-ripple'), 280);
    });
  }
}

function openVisionFromChat() {
  resetToHome();
  setMode('vision');
}

function renderSuggestions() {
  const list = document.getElementById('suggestions-list');
  if (!list) return;

  if (state.mode === 'vision') {
    list.innerHTML = state.visionPresets
      .map((vp) => `
        <button type="button" class="suggestion-row" onclick="selectVisionPresetAndRun('${escapeJsAttr(vp.id)}')">
          <span>${escapeHtml(vp.label)}</span>
          <span class="suggestion-meta">${escapeHtml(vp.badge || 'WCS')}</span>
        </button>
      `)
      .join('');
    return;
  }

  const items = state.presets.slice(0, 4);
  list.innerHTML = items
    .map((sc) => `
      <button type="button" class="suggestion-row" onclick="selectPresetScenario('${escapeJsAttr(sc.id)}')">
        <span>${escapeHtml(sc.label)}</span>
        <span class="suggestion-meta">${escapeHtml(sc.subtitle)}</span>
      </button>
    `)
    .join('');
}

// ============================================================================
// Vision Studio File Upload & Preset Helpers
// ============================================================================
function applyVisionPresetToInputs(vp) {
  if (!vp) return;
  state.selectedVisionPresetId = vp.id;
  state.uploadedVisionFile = null;

  const raEl = document.getElementById('vis-ra');
  const decEl = document.getElementById('vis-dec');
  const focalEl = document.getElementById('vis-focal');
  const sensorEl = document.getElementById('vis-sensor');
  const fovEl = document.getElementById('vis-fov');
  const labelEl = document.getElementById('vision-file-label');
  const subEl = document.getElementById('vision-file-sub');
  const badgeEl = document.getElementById('vision-selected-badge');

  if (raEl) raEl.value = vp.ra_hint_deg;
  if (decEl) decEl.value = vp.dec_hint_deg;
  if (focalEl) focalEl.value = vp.focal_length_mm;
  if (sensorEl) sensorEl.value = vp.sensor_width_mm;
  if (fovEl) fovEl.value = vp.field_width_deg;
  if (labelEl) {
    labelEl.innerHTML = `Preset Ready: <strong>${escapeHtml(vp.label)}</strong> (or drop your own photo)`;
  }
  if (subEl) {
    subEl.textContent = `${vp.telescope} · ${vp.camera}`;
  }
  if (badgeEl) {
    badgeEl.textContent = vp.badge || 'Preset Active';
  }
}

function handleVisionDragOver(e) {
  e.preventDefault();
  const dz = document.getElementById('vision-dropzone');
  if (dz) dz.classList.add('dragover');
}

function handleVisionDragLeave(e) {
  e.preventDefault();
  const dz = document.getElementById('vision-dropzone');
  if (dz) dz.classList.remove('dragover');
}

function handleVisionDrop(e) {
  e.preventDefault();
  const dz = document.getElementById('vision-dropzone');
  if (dz) dz.classList.remove('dragover');
  const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) loadUploadedVisionFile(file);
}

function handleVisionFileSelect(e) {
  const file = e.target && e.target.files && e.target.files[0];
  if (file) loadUploadedVisionFile(file);
}

function loadUploadedVisionFile(file) {
  const labelEl = document.getElementById('vision-file-label');
  const subEl = document.getElementById('vision-file-sub');
  const badgeEl = document.getElementById('vision-selected-badge');
  const fileInputEl = document.getElementById('vision-file-input');

  if (file.size > MAX_VISION_UPLOAD_BYTES) {
    state.uploadedVisionFile = null;
    if (fileInputEl) fileInputEl.value = '';
    const maxMb = Math.round(MAX_VISION_UPLOAD_BYTES / (1024 * 1024));
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    if (labelEl) {
      labelEl.innerHTML = `<span style="color:var(--red)">File exceeds ${maxMb} MB upload limit</span> (<span class="mono">${escapeHtml(file.name)}</span>)`;
    }
    if (subEl) {
      subEl.textContent = `Selected file (${sizeMb} MB) exceeds the ${maxMb} MB maximum upload size. Please crop, compress, or convert before uploading.`;
    }
    if (badgeEl) {
      badgeEl.textContent = `Too Large (>${maxMb} MB)`;
    }
    return;
  }

  const reader = new FileReader();
  reader.onload = () => {
    state.uploadedVisionFile = {
      name: file.name,
      base64: String(reader.result || ''),
    };
    state.selectedVisionPresetId = null;

    const hasLocalAstrometry = Boolean(state.llmHealth && state.llmHealth.has_local_astrometry === true);
    if (hasLocalAstrometry) {
      // Clear leftover preset hints only when local Astrometry.net (`solve-field`) is available for blind solving
      ['vis-ra', 'vis-dec', 'vis-focal', 'vis-sensor', 'vis-fov'].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.value = '';
      });
    }

    const isFits = file.name.toLowerCase().endsWith('.fits') || file.name.toLowerCase().endsWith('.fit');
    if (isFits) {
      const trustEl = document.getElementById('vis-trust-wcs');
      if (trustEl) trustEl.checked = true;
    }

    if (labelEl) {
      labelEl.innerHTML = `Uploaded file: <span class="mono">${escapeHtml(file.name)}</span>`;
    }
    if (subEl) {
      subEl.textContent = hasLocalAstrometry
        ? `${(file.size / 1024).toFixed(1)} KB · Blind Astrometry.net plate-solve ready (optional hints cleared)`
        : isFits
        ? `${(file.size / 1024).toFixed(1)} KB · FITS WCS enabled (verify RA/Dec & FOV hints below if header has no WCS)`
        : `${(file.size / 1024).toFixed(1)} KB · Verify RA/Dec & FOV pointing hints below (local solve-field not detected)`;
    }
    if (badgeEl) {
      badgeEl.textContent = hasLocalAstrometry ? 'Custom Photo · Auto Solve' : 'Custom Photo · Hints Ready';
    }
  };
  reader.readAsDataURL(file);
}

async function selectVisionPresetAndRun(presetId) {
  if (document.body.classList.contains('is-thinking')) return;
  const vp = state.visionPresets.find((p) => p.id === presetId);
  if (!vp) return;
  applyVisionPresetToInputs(vp);
  await submitVisionFromHome();
}

async function submitVisionFromHome() {
  if (document.body.classList.contains('is-thinking')) return;

  const raVal = parseFloat(document.getElementById('vis-ra')?.value || '');
  const decVal = parseFloat(document.getElementById('vis-dec')?.value || '');
  const focalVal = parseFloat(document.getElementById('vis-focal')?.value || '');
  const sensorVal = parseFloat(document.getElementById('vis-sensor')?.value || '');
  const fovVal = parseFloat(document.getElementById('vis-fov')?.value || '');
  const trustWcs = Boolean(document.getElementById('vis-trust-wcs')?.checked);

  const payload = {
    preset_id: state.uploadedVisionFile ? null : (state.selectedVisionPresetId || 'andromeda_widefield'),
    image_base64: state.uploadedVisionFile ? state.uploadedVisionFile.base64 : null,
    filename: state.uploadedVisionFile ? state.uploadedVisionFile.name : null,
    ra_hint_deg: Number.isFinite(raVal) ? raVal : null,
    dec_hint_deg: Number.isFinite(decVal) ? decVal : null,
    focal_length_mm: Number.isFinite(focalVal) ? focalVal : null,
    sensor_width_mm: Number.isFinite(sensorVal) ? sensorVal : null,
    field_width_deg: Number.isFinite(fovVal) ? fovVal : null,
    trust_fits_wcs: trustWcs,
  };

  const presetObj = state.visionPresets.find((p) => p.id === payload.preset_id);
  const titleText = state.uploadedVisionFile
    ? `Sky Vision · ${state.uploadedVisionFile.name} (RA ${payload.ra_hint_deg ?? '-'}°, Dec ${payload.dec_hint_deg ?? '-'}°)`
    : `Sky Vision · ${presetObj ? presetObj.label : payload.preset_id}`;

  await executeVisionTurn(titleText, payload);
}

// ============================================================================
// Controls, In-Flight Request Lifecycle & Persistent Session Chat History
// ============================================================================
function setThinkingUiState(active) {
  document.body.classList.toggle('is-thinking', active);
  ['home-send-btn', 'chat-send-btn', 'vision-submit-btn'].forEach((id) => {
    const btn = document.getElementById(id);
    if (btn) btn.disabled = active;
  });
  ['home-stop-btn', 'chat-stop-btn', 'vision-stop-btn'].forEach((id) => {
    const btn = document.getElementById(id);
    if (btn) {
      btn.classList.toggle('hidden', !active);
      btn.disabled = !active;
    }
  });
}

function clearActiveTimer() {
  if (state.timerInterval) {
    clearInterval(state.timerInterval);
    state.timerInterval = null;
  }
}

function abortActiveRequest() {
  if (state.activeAbortController) {
    state.activeAbortController.abort();
    state.activeAbortController = null;
  }
  clearActiveTimer();
  setThinkingUiState(false);
  document.querySelectorAll('.trace-dot.running').forEach((d) => d.classList.remove('running'));
}

function isCurrentlyOnEmptyChat() {
  const homeStage = document.getElementById('home-stage');
  return state.activeChatId === null && homeStage && !homeStage.classList.contains('hidden');
}

function updateNewChatButtonState() {
  const btn = document.getElementById('new-chat-btn');
  if (!btn) return;
  btn.classList.toggle('is-empty-chat', isCurrentlyOnEmptyChat());
}

function handleNewChatClick() {
  const histPop = document.getElementById('history-popover');
  if (histPop) {
    histPop.classList.add('hidden');
    document.getElementById('history-btn')?.setAttribute('aria-expanded', 'false');
  }
  if (isCurrentlyOnEmptyChat()) {
    const homeInput = document.getElementById('home-input');
    if (homeInput && state.mode !== 'vision') homeInput.focus();
    return;
  }
  resetToHome();
}

function resetToHome() {
  if (state.activeAbortController) {
    state.activeAbortController.abort();
    state.activeAbortController = null;
  }
  clearActiveTimer();
  setThinkingUiState(false);

  state.activeChatId = null;
  state.currentTrace = null;
  state.activeTurns = [];
  const turnsList = document.getElementById('chat-turns-list');
  if (turnsList) turnsList.innerHTML = '';
  const homeStage = document.getElementById('home-stage');
  if (homeStage) {
    homeStage.classList.remove('is-launching', 'hidden');
  }
  document.body.classList.remove('is-launching', 'is-thinking');
  document.getElementById('chat-view').classList.add('hidden');
  closeSourcePanel();
  const homeInput = document.getElementById('home-input');
  if (homeInput) homeInput.value = '';
  const chatInput = document.getElementById('chat-input');
  if (chatInput) chatInput.value = '';
  if (state.mode !== 'agent') {
    setMode('agent');
  }
  updateNewChatButtonState();
  renderHistoryList();
}

function loadSessionHistory() {
  try {
    let raw = localStorage.getItem(SESSION_HISTORY_KEY);
    if (!raw) {
      // Seamless one-time migration from legacy sessionStorage if present
      const legacy = sessionStorage.getItem(SESSION_HISTORY_KEY);
      if (legacy) {
        raw = legacy;
        try {
          localStorage.setItem(SESSION_HISTORY_KEY, legacy);
          sessionStorage.removeItem(SESSION_HISTORY_KEY);
        } catch (migErr) {
          // ignore quota error during migration; saveSessionHistory handles compaction
        }
      }
    }
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        state.chatHistory = parsed.filter(
          (item) => item && item.question && Array.isArray(item.turns) && item.turns.length > 0
        );
      }
    }
  } catch (e) {
    state.chatHistory = [];
  }
  renderHistoryList();
}

function _stripVisionImagesFromTurn(turn, stripImages) {
  if (!turn || turn.turn_type !== 'vision' || !stripImages) {
    return turn;
  }
  // Never overwrite original_image_data_url with annotated_image_data_url; omit heavy base64 when over quota
  const { annotated_image_data_url, original_image_data_url, ...lightTurn } = turn;
  return {
    ...lightTurn,
    annotated_image_data_url: null,
    original_image_data_url: null,
  };
}

function saveSessionHistory() {
  const entries = state.chatHistory.slice(0, 12);
  try {
    localStorage.setItem(SESSION_HISTORY_KEY, JSON.stringify(entries));
  } catch (quotaErr1) {
    try {
      // Retry 1: keep full distinct original + annotated images for newest session, strip base64 on older sessions
      const medium = entries.map((entry, idx) => ({
        ...entry,
        turns: (entry.turns || []).map((t) => _stripVisionImagesFromTurn(t, idx > 0)),
      }));
      localStorage.setItem(SESSION_HISTORY_KEY, JSON.stringify(medium));
    } catch (quotaErr2) {
      try {
        // Retry 2: store lightweight metadata for all sessions (in-memory state.activeTurns keeps full images)
        const light = entries.slice(0, 8).map((entry) => ({
          ...entry,
          turns: (entry.turns || []).map((t) => _stripVisionImagesFromTurn(t, true)),
        }));
        localStorage.setItem(SESSION_HISTORY_KEY, JSON.stringify(light));
      } catch (quotaErr3) {
        // Ignore storage write failure if browser storage is disabled
      }
    }
  }
  renderHistoryList();
}

function recordCompletedTurn(turnData, { isFollowUp = false } = {}) {
  const now = new Date();
  const timeStr = now.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });

  if (isFollowUp && state.activeChatId) {
    const existingIdx = state.chatHistory.findIndex((c) => c.id === state.activeChatId);
    if (existingIdx !== -1) {
      const existing = state.chatHistory[existingIdx];
      const updated = {
        ...existing,
        mode: turnData.mode || state.mode,
        time: timeStr,
        turns: [...(existing.turns || []), turnData],
      };
      state.chatHistory.splice(existingIdx, 1);
      state.chatHistory.unshift(updated);
      updateNewChatButtonState();
      saveSessionHistory();
      return;
    }
  }

  const chatId = `astro_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const entry = {
    id: chatId,
    question: turnData.question,
    mode: turnData.mode || state.mode,
    time: timeStr,
    turns: [turnData],
  };

  state.chatHistory.unshift(entry);
  if (state.chatHistory.length > 20) {
    state.chatHistory = state.chatHistory.slice(0, 20);
  }
  state.activeChatId = chatId;
  updateNewChatButtonState();
  saveSessionHistory();
}

function toggleHistoryPopover() {
  const pop = document.getElementById('history-popover');
  if (!pop) return;
  const apiPop = document.getElementById('api-popover');
  if (apiPop) {
    apiPop.classList.add('hidden');
    document.getElementById('ollama-pill')?.setAttribute('aria-expanded', 'false');
  }
  const willOpen = pop.classList.contains('hidden');
  pop.classList.toggle('hidden', !willOpen);
  document.getElementById('history-btn')?.setAttribute('aria-expanded', String(willOpen));
  if (willOpen) {
    renderHistoryList();
  }
}

function renderHistoryList() {
  const listEl = document.getElementById('history-list');
  const badgeEl = document.getElementById('history-count-badge');
  const clearBtn = document.getElementById('history-clear-btn');

  const count = state.chatHistory.length;
  if (badgeEl) {
    badgeEl.textContent = String(count);
    badgeEl.classList.toggle('hidden', count === 0);
  }
  if (clearBtn) {
    clearBtn.classList.toggle('hidden', count === 0);
  }
  if (!listEl) return;

  if (count === 0) {
    listEl.innerHTML = `<div class="history-empty">No session history yet.<br/>Ask a sky question or run Sky Vision to save it here.</div>`;
    return;
  }

  listEl.innerHTML = state.chatHistory
    .map((item) => {
      const isActive = item.id === state.activeChatId;
      const modeLabel = (item.mode || 'agent').toUpperCase();
      const turnCount = Array.isArray(item.turns) ? item.turns.length : 1;
      const turnsBadge = turnCount > 1 ? `<span>· ${turnCount} turns</span>` : '';
      return `
        <div class="history-item${isActive ? ' active' : ''}" onclick="openHistoryChat('${escapeJsAttr(item.id)}')">
          <div class="history-item-main">
            <div class="history-item-q">${escapeHtml(item.question)}</div>
            <div class="history-item-meta">
              <span class="history-mode-badge">${escapeHtml(modeLabel)}</span>
              ${turnsBadge}
              <span>· ${escapeHtml(item.time || '')}</span>
            </div>
          </div>
          <button type="button" class="history-delete-btn" onclick="deleteHistoryChat(event, '${escapeJsAttr(item.id)}')" title="Delete" aria-label="Delete session">×</button>
        </div>
      `;
    })
    .join('');
}

function openHistoryChat(chatId) {
  const item = state.chatHistory.find((c) => c.id === chatId);
  if (!item || !item.turns || item.turns.length === 0) return;

  if (state.activeAbortController) {
    state.activeAbortController.abort();
    state.activeAbortController = null;
  }
  clearActiveTimer();
  setThinkingUiState(false);

  state.activeChatId = item.id;
  state.activeTurns = [...item.turns];
  state.currentTrace = state.activeTurns[state.activeTurns.length - 1];

  const histPop = document.getElementById('history-popover');
  if (histPop) {
    histPop.classList.add('hidden');
    document.getElementById('history-btn')?.setAttribute('aria-expanded', 'false');
  }

  document.getElementById('home-stage').classList.add('hidden');
  document.getElementById('chat-view').classList.remove('hidden');

  const turnsList = document.getElementById('chat-turns-list');
  if (turnsList) {
    turnsList.innerHTML = '';
    state.activeTurns.forEach((turnData, idx) => {
      appendTurnElement(idx, turnData.question || '');
      if (turnData.turn_type === 'vision') {
        renderVisionTurn(turnData, idx, { autoOpenPanel: idx === state.activeTurns.length - 1 });
      } else {
        renderConversationTurn(turnData, idx, { autoOpenPanel: idx === state.activeTurns.length - 1 });
      }
    });
  }

  updateNewChatButtonState();
  renderHistoryList();
}

function deleteHistoryChat(event, chatId) {
  if (event) event.stopPropagation();
  state.chatHistory = state.chatHistory.filter((c) => c.id !== chatId);
  if (state.activeChatId === chatId) {
    resetToHome();
  }
  saveSessionHistory();
}

function clearSessionHistory() {
  state.chatHistory = [];
  try {
    localStorage.removeItem(SESSION_HISTORY_KEY);
    sessionStorage.removeItem(SESSION_HISTORY_KEY);
  } catch (e) {
    // ignore
  }
  renderHistoryList();
}

function toggleTraceSteps(turnIdx = 0) {
  const drawer = document.getElementById(`trace-accordion-${turnIdx}`);
  const hint = document.getElementById(`trace-toggle-hint-${turnIdx}`);
  if (!drawer) return;
  const isCollapsed = drawer.classList.toggle('collapsed');
  if (hint) {
    hint.textContent = isCollapsed ? 'Details' : 'Hide';
  }
}

function autoGrow(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 100) + 'px';
}

function appendTurnElement(turnIdx, questionText) {
  const turnsList = document.getElementById('chat-turns-list');
  if (!turnsList) return null;

  const existing = document.getElementById(`chat-turn-${turnIdx}`);
  if (existing) existing.remove();

  const wrapper = document.createElement('div');
  wrapper.className = 'chat-turn';
  wrapper.id = `chat-turn-${turnIdx}`;
  wrapper.dataset.turnIndex = String(turnIdx);
  wrapper.innerHTML = `
    <div class="user-row">
      <div class="user-pill" id="user-question-text-${turnIdx}">${escapeHtml(questionText)}</div>
    </div>

    <div class="assistant-card">
      <div class="trace-drawer collapsed" id="trace-accordion-${turnIdx}">
        <button type="button" class="trace-pill-trigger" onclick="toggleTraceSteps(${turnIdx})" title="Click to inspect tool calls, arguments, and telemetry">
          <div class="trace-trigger-left">
            <span class="trace-dot" id="trace-dot-${turnIdx}"></span>
            <span class="trace-label" id="trace-summary-text-${turnIdx}">Reasoning &amp; tools</span>
            <div class="trace-chips" id="trace-chips-${turnIdx}"></div>
          </div>
          <div class="trace-trigger-right">
            <span class="trace-hint" id="trace-toggle-hint-${turnIdx}">Details</span>
            <svg class="trace-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <path d="M6 9l6 6 6-6" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
        </button>

        <div class="trace-details-panel" id="trace-steps-body-${turnIdx}"></div>
      </div>

      <div class="answer-body" id="answer-body-${turnIdx}"></div>
      <div id="turn-extra-widget-${turnIdx}"></div>

      <div class="answer-footer" id="answer-footer-${turnIdx}">
        <div class="source-pills-row" id="source-pills-row-${turnIdx}"></div>
        <div class="meta-line" id="meta-line-${turnIdx}"></div>
      </div>
    </div>
  `;
  turnsList.appendChild(wrapper);
  return wrapper;
}

// ============================================================================
// Live Execution: SSE Streaming Agent & RAG Queries (`/api/chat/stream`)
// ============================================================================
const STREAM_STAGE_DEFAULTS = {
  guard: {
    title: 'Evaluating astronomical scope & safety guardrails',
    detail: 'Checking query domain, coordinates & optical parameters…',
  },
  intent: {
    title: 'Parsing astronomical intent & coordinates',
    detail: 'Extracting target IDs, observing location, date & rig constraints…',
  },
  retrieve: {
    title: 'Hybrid RAG retrieval (BM25 + Qdrant + CrossEncoder)',
    detail: 'Searching sky catalog documents & encyclopedia chunks…',
  },
  agent: {
    title: 'Planning astronomical reasoning & ephemeris workflow',
    detail: 'Selecting tools for twilight, altitude curves & catalog grounding…',
  },
  tools: {
    title: 'Executing astronomical & ephemeris tools',
    detail: 'Computing twilight windows, Moon phase, weather & target altitudes…',
  },
  compose: {
    title: 'Synthesizing grounded astronomical response',
    detail: 'Drafting answer with explicit [doc_id] corpus citations…',
  },
  validate: {
    title: 'Verifying citations & numerical grounding',
    detail: 'Checking [doc_id] references against retrieved corpus chunks…',
  },
};

function describeStreamStage(evt) {
  const key = String(evt.stage || '').toLowerCase();
  const mapped = STREAM_STAGE_DEFAULTS[key];
  const title =
    evt.title ||
    evt.label ||
    (mapped && mapped.title) ||
    (key ? `Running ${key} stage` : 'Processing astronomical query');
  const detail =
    evt.detail ||
    evt.message ||
    (mapped && mapped.detail) ||
    `Searching ${state.corpusDocs} sky objects & ${state.indexedChunks.toLocaleString('en-US')} chunks…`;
  return { key: key || title, title: String(title), detail: String(detail) };
}

function buildConversationHistoryPayload(turns) {
  if (!Array.isArray(turns) || turns.length === 0) return [];
  const items = [];
  for (const t of turns) {
    if (!t || !t.question) continue;
    if (t.turn_type === 'vision') {
      const objs = Array.isArray(t.vision?.objects) ? t.vision.objects : [];
      const docIds = objs.map((o) => o.doc_id).filter(Boolean);
      const excerpt =
        docIds.length > 0
          ? `Identified ${docIds.join(', ')} in sky photo via WCS plate-solving.`
          : 'Analyzed sky photo via WCS plate-solving.';
      items.push({
        question: String(t.question),
        answer_excerpt: excerpt,
        sources: docIds.slice(0, 12),
        location_name: null,
        obs_date: null,
      });
    } else if (t.answer && typeof t.answer.answer === 'string' && t.answer.answer.trim()) {
      items.push({
        question: String(t.question),
        answer_excerpt: t.answer.answer.trim().slice(0, 500),
        sources: Array.isArray(t.answer.sources) ? t.answer.sources.slice(0, 12) : [],
        location_name: (t.intent && t.intent.location_name) || null,
        obs_date:
          (t.intent && (t.intent.target_date || t.intent.obs_date)) ||
          (t.night && t.night.date) ||
          null,
      });
    }
  }
  return items.slice(-10);
}

function formatBackendErrorDetail(errBody, status) {
  if (errBody && errBody.detail != null) {
    if (typeof errBody.detail === 'string') {
      return errBody.detail;
    }
    if (Array.isArray(errBody.detail)) {
      return errBody.detail
        .map((item) => {
          if (typeof item === 'string') return item;
          const loc = Array.isArray(item?.loc) ? item.loc.slice(1).join('.') : '';
          const msg = item?.msg || JSON.stringify(item);
          return loc ? `${loc}: ${msg}` : msg;
        })
        .join(' • ');
    }
    if (typeof errBody.detail === 'object') {
      return errBody.detail.message || JSON.stringify(errBody.detail);
    }
  }
  if (errBody && typeof errBody.message === 'string') {
    return errBody.message;
  }
  return `Server returned HTTP ${status || 500}`;
}

function renderTurnErrorHtml(detailMessage, status = 500) {
  const is503 = Number(status) === 503;
  const title = is503
    ? 'LLM Engine Unavailable (HTTP 503)'
    : Number(status) === 422 || Number(status) === 400
    ? `Invalid Request Parameters (HTTP ${status})`
    : `Request Error${status ? ` (HTTP ${status})` : ''}`;
  const actionHtml = is503
    ? `
      <div class="turn-error-actions">
        <button type="button" class="configure-llm-error-btn" onclick="openConfigureLlmPopover()">
          <span>Configure Model &amp; API Key</span>
        </button>
      </div>
    `
    : '';
  return `
    <div class="turn-error-card" role="alert">
      <div class="turn-error-title">${escapeHtml(title)}</div>
      <div class="turn-error-detail">${escapeHtml(detailMessage)}</div>
      ${actionHtml}
    </div>
  `;
}

async function selectPresetScenario(scenarioId) {
  if (document.body.classList.contains('is-thinking')) return;
  const sc = state.presets.find((s) => s.id === scenarioId);
  if (!sc) return;
  const runMode = sc.mode || state.mode || 'agent';
  await executeQuery({ question: sc.query, mode: runMode, isFollowUp: false });
}

async function submitFromHome() {
  if (document.body.classList.contains('is-thinking')) return;
  if (state.mode === 'vision') {
    await submitVisionFromHome();
    return;
  }
  const input = document.getElementById('home-input');
  const q = (input ? input.value : '').trim();
  if (!q) return;
  input.value = '';
  await executeQuery({ question: q, mode: state.mode, isFollowUp: false });
}

async function submitFromChat() {
  if (document.body.classList.contains('is-thinking')) return;
  const input = document.getElementById('chat-input');
  const q = (input ? input.value : '').trim();
  if (!q) return;
  input.value = '';
  input.style.height = 'auto';
  const runMode = state.mode === 'vision' ? 'agent' : state.mode;
  await executeQuery({ question: q, mode: runMode, isFollowUp: true });
}

async function launchFromHomeIfNeeded(isFollowUp) {
  const homeStage = document.getElementById('home-stage');
  const chatView = document.getElementById('chat-view');
  const turnsList = document.getElementById('chat-turns-list');

  if (!isFollowUp) {
    state.activeTurns = [];
    state.activeChatId = null;
    if (turnsList) turnsList.innerHTML = '';
    closeSourcePanel();
  }

  if (!isFollowUp && homeStage && !homeStage.classList.contains('hidden')) {
    if (prefersReducedMotion()) {
      homeStage.classList.add('hidden');
      homeStage.classList.remove('is-launching');
    } else {
      homeStage.classList.add('is-launching');
      document.body.classList.add('is-launching');
      setTimeout(() => document.body.classList.remove('is-launching'), 1150);
      await new Promise((resolve) => setTimeout(resolve, 680));
      homeStage.classList.add('hidden');
      homeStage.classList.remove('is-launching');
    }
  }
  if (chatView) chatView.classList.remove('hidden');
}

async function executeQuery(payload) {
  const qText = payload.question || '';
  const isFollowUp = Boolean(payload.isFollowUp && state.activeTurns.length > 0);
  const historyPayload = isFollowUp ? buildConversationHistoryPayload(state.activeTurns) : [];

  // Lock UI & initialize AbortController immediately BEFORE the 680ms home launch transition
  if (state.activeAbortController) {
    state.activeAbortController.abort();
  }
  clearActiveTimer();
  const controller = new AbortController();
  state.activeAbortController = controller;
  setThinkingUiState(true);

  await launchFromHomeIfNeeded(isFollowUp);
  if (controller.signal.aborted) {
    return;
  }

  const turnIdx = state.activeTurns.length;
  const turnWrapper = appendTurnElement(turnIdx, qText);
  if (isFollowUp && turnWrapper) {
    setTimeout(() => {
      turnWrapper.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'end' });
    }, 40);
  }

  const dot = document.getElementById(`trace-dot-${turnIdx}`);
  const summaryText = document.getElementById(`trace-summary-text-${turnIdx}`);
  const chipsEl = document.getElementById(`trace-chips-${turnIdx}`);
  const stepsEl = document.getElementById(`trace-steps-body-${turnIdx}`);
  const answerEl = document.getElementById(`answer-body-${turnIdx}`);

  if (dot) dot.classList.add('running');
  const startTs = performance.now();
  const timerChipId = `live-timer-chip-${turnIdx}`;

  const liveStages = [
    {
      key: 'init',
      title: 'Connecting to AstroPilote pipeline',
      detail: `Preparing ${payload.mode || state.mode || 'agent'} workflow…`,
    },
  ];
  const liveTools = [];
  let streamedText = '';
  let hasStartedStreamingTokens = false;
  let rafId = null;

  const getElapsedStr = () => `${((performance.now() - startTs) / 1000).toFixed(1)}s`;

  const renderLiveHeaderAndActivity = () => {
    const activeStage = liveStages[liveStages.length - 1];
    if (summaryText && activeStage) {
      summaryText.textContent = `${activeStage.title}…`;
    }
    if (chipsEl) {
      const toolBadges = liveTools
        .slice(-3)
        .map((t) => `<span class="trace-chip active-tool">${escapeHtml(t.name)}</span>`)
        .join('');
      const stageBadge =
        liveTools.length === 0 && activeStage
          ? `<span class="trace-chip active-tool">${escapeHtml(activeStage.key)}</span>`
          : '';
      chipsEl.innerHTML = `${toolBadges || stageBadge}<span class="trace-chip" id="${timerChipId}">${getElapsedStr()}</span>`;
    }
    if (!hasStartedStreamingTokens && answerEl) {
      answerEl.innerHTML = `
        <div class="live-activity-box">
          ${liveStages
            .map((st, idx) => {
              const isRunning = idx === liveStages.length - 1;
              return `
                <div class="live-activity-row ${isRunning ? 'running' : 'done'}">
                  ${isRunning ? '<span class="live-step-spinner"></span>' : '<span class="live-step-check">✓</span>'}
                  <div class="live-activity-text">
                    <div class="live-activity-title"><span>${escapeHtml(st.title)}</span></div>
                    <div class="live-activity-detail">${escapeHtml(st.detail)}</div>
                  </div>
                </div>
              `;
            })
            .join('')}
        </div>
      `;
    }
  };

  const flushStreamedAnswer = () => {
    rafId = null;
    if (!answerEl || !hasStartedStreamingTokens) return;
    answerEl.innerHTML = formatAnswerWithCitations(streamedText, turnIdx, { streaming: true });
  };

  const scheduleTokenRender = () => {
    if (rafId != null) return;
    rafId = requestAnimationFrame(flushStreamedAnswer);
  };

  renderLiveHeaderAndActivity();
  state.timerInterval = setInterval(() => {
    const chip = document.getElementById(timerChipId);
    if (chip) chip.textContent = getElapsedStr();
  }, 100);

  const finalizeCompletedTurn = (donePayload) => {
    if (rafId != null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    const { event: _ignoredEvent, ...rest } = donePayload || {};
    const turnData = {
      turn_type: 'chat',
      question: qText,
      mode: rest.mode || payload.mode || 'agent',
      ...rest,
    };
    state.activeTurns[turnIdx] = turnData;
    state.currentTrace = turnData;
    recordCompletedTurn(turnData, { isFollowUp });
    renderConversationTurn(turnData, turnIdx, { autoOpenPanel: true });
  };

  try {
    const prof = state.equipmentProfile && state.equipmentProfile.enabled ? state.equipmentProfile : null;
    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream, application/json',
      },
      signal: controller.signal,
      body: JSON.stringify({
        question: qText,
        mode: payload.mode || state.mode || 'agent',
        llm_mode: state.llmMode,
        focal_length_mm: prof ? prof.focal_length_mm : null,
        aperture_mm: prof ? prof.aperture_mm : null,
        equipment_profile: prof,
        history: historyPayload,
      }),
    });

    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      const msg = formatBackendErrorDetail(errBody, res.status);
      if (summaryText) summaryText.textContent = `Error (HTTP ${res.status})`;
      if (chipsEl) chipsEl.innerHTML = `<span class="trace-chip unverified">HTTP ${res.status}</span>`;
      if (answerEl) answerEl.innerHTML = renderTurnErrorHtml(msg, res.status);
      return;
    }

    const contentType = String(res.headers.get('content-type') || '').toLowerCase();
    if (!res.body || typeof res.body.getReader !== 'function' || contentType.includes('application/json')) {
      const data = await res.json();
      finalizeCompletedTurn(data);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let sseBuffer = '';
    let receivedTerminalEvent = false;

    const handleSsePayload = (evt) => {
      if (!evt || typeof evt !== 'object') return;
      const kind = evt.event;

      if (kind === 'stage') {
        const desc = describeStreamStage(evt);
        if (liveStages.length === 1 && liveStages[0].key === 'init') {
          liveStages[0] = desc;
        } else {
          const existingIdx = liveStages.findIndex((s) => s.key === desc.key);
          if (existingIdx !== -1) {
            liveStages[existingIdx] = desc;
          } else {
            liveStages.push(desc);
          }
        }
        renderLiveHeaderAndActivity();
      } else if (kind === 'tool') {
        const toolName = String(evt.name || evt.tool || 'tool_call');
        const latencyMs =
          evt.latency_ms != null
            ? Number(evt.latency_ms)
            : evt.duration_ms != null
            ? Number(evt.duration_ms)
            : evt.duration_s != null
            ? Number(evt.duration_s) * 1000
            : null;
        const tc = {
          step: liveTools.length + 1,
          name: toolName,
          arguments: evt.arguments || {},
          latency_ms: latencyMs,
          result: evt.result || '',
        };
        liveTools.push(tc);
        if (stepsEl) {
          stepsEl.innerHTML = liveTools.map((item, i) => renderToolStepCard(item, i + 1)).join('');
        }
        const toolStageTitle = `Executed ${toolName}`;
        const toolStageDetail =
          latencyMs != null && Number.isFinite(latencyMs)
            ? `Completed in ${latencyMs.toFixed(1)} ms`
            : 'Tool observation recorded';
        if (liveStages.length === 1 && liveStages[0].key === 'init') {
          liveStages[0] = { key: `tool_${liveTools.length}`, title: toolStageTitle, detail: toolStageDetail };
        } else {
          liveStages.push({ key: `tool_${liveTools.length}`, title: toolStageTitle, detail: toolStageDetail });
        }
        renderLiveHeaderAndActivity();
      } else if (kind === 'token') {
        const chunk = String(evt.token ?? evt.text ?? evt.delta ?? '');
        if (chunk) {
          hasStartedStreamingTokens = true;
          streamedText += chunk;
          scheduleTokenRender();
        }
      } else if (kind === 'done') {
        receivedTerminalEvent = true;
        finalizeCompletedTurn(evt);
      } else if (kind === 'error') {
        receivedTerminalEvent = true;
        if (rafId != null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        const errStatus = Number(evt.status || 503);
        const msg = formatBackendErrorDetail(evt, errStatus);
        if (summaryText) summaryText.textContent = `Error (HTTP ${errStatus})`;
        if (chipsEl) chipsEl.innerHTML = `<span class="trace-chip unverified">HTTP ${errStatus}</span>`;
        if (answerEl) answerEl.innerHTML = renderTurnErrorHtml(msg, errStatus);
      } else if (evt.answer && !kind) {
        // Fallback if a single plain JSON ChatResponse object was sent over stream
        receivedTerminalEvent = true;
        finalizeCompletedTurn(evt);
      }
    };

    const processLineBlock = (block) => {
      const trimmed = block.trim();
      if (!trimmed) return;
      const dataLines = [];
      for (const line of trimmed.split(/\r?\n/)) {
        if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
      if (dataLines.length === 0) return;
      const jsonStr = dataLines.join('\n').trim();
      if (!jsonStr || jsonStr === '[DONE]') return;
      try {
        handleSsePayload(JSON.parse(jsonStr));
      } catch (parseErr) {
        // Ignore malformed partial comment/keepalive frame
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      sseBuffer += decoder.decode(value, { stream: true });
      const parts = sseBuffer.split(/\r?\n\r?\n/);
      sseBuffer = parts.pop() || '';
      for (const block of parts) {
        processLineBlock(block);
      }
    }
    sseBuffer += decoder.decode();
    if (sseBuffer.trim()) {
      processLineBlock(sseBuffer);
    }

    if (!receivedTerminalEvent && streamedText.trim() && answerEl) {
      answerEl.innerHTML = formatAnswerWithCitations(streamedText, turnIdx, { streaming: false });
    }
  } catch (err) {
    if (rafId != null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (err?.name === 'AbortError' || controller.signal.aborted) {
      if (summaryText) summaryText.textContent = 'Generation stopped';
      if (chipsEl) chipsEl.innerHTML = `<span class="trace-chip">stopped</span>`;
      if (answerEl) {
        const partialHtml = streamedText.trim()
          ? formatAnswerWithCitations(streamedText, turnIdx, { streaming: false })
          : '';
        answerEl.innerHTML = `${partialHtml}<p class="generation-stopped-note">Generation stopped.</p>`;
      }
      return;
    }
    if (summaryText) summaryText.textContent = 'Connection error';
    if (answerEl) {
      answerEl.innerHTML = renderTurnErrorHtml(err?.message || 'Network request failed', 0);
    }
  } finally {
    if (rafId != null) {
      cancelAnimationFrame(rafId);
    }
    if (dot) dot.classList.remove('running');
    if (state.activeAbortController === controller) {
      state.activeAbortController = null;
      clearActiveTimer();
      setThinkingUiState(false);
    }
  }
}

// ============================================================================
// Live Execution: Sky Vision Turn (`/api/vision/identify`)
// ============================================================================
async function executeVisionTurn(titleText, visionPayload) {
  const isFollowUp = Boolean(state.activeTurns.length > 0 && !isCurrentlyOnEmptyChat());

  // Lock UI & initialize AbortController immediately BEFORE the 680ms home launch transition
  if (state.activeAbortController) {
    state.activeAbortController.abort();
  }
  clearActiveTimer();
  const controller = new AbortController();
  state.activeAbortController = controller;
  setThinkingUiState(true);

  await launchFromHomeIfNeeded(isFollowUp);
  if (controller.signal.aborted) {
    return;
  }

  const turnIdx = state.activeTurns.length;
  const turnWrapper = appendTurnElement(turnIdx, titleText);
  if (isFollowUp && turnWrapper) {
    setTimeout(() => {
      turnWrapper.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'end' });
    }, 40);
  }

  const dot = document.getElementById(`trace-dot-${turnIdx}`);
  const summaryText = document.getElementById(`trace-summary-text-${turnIdx}`);
  const chipsEl = document.getElementById(`trace-chips-${turnIdx}`);
  const answerEl = document.getElementById(`answer-body-${turnIdx}`);
  const startTs = performance.now();
  const timerChipId = `live-vision-timer-${turnIdx}`;

  if (dot) dot.classList.add('running');
  if (summaryText) summaryText.textContent = 'Running WCS plate projection & catalog overlay…';
  if (chipsEl) {
    chipsEl.innerHTML = `<span class="trace-chip active-tool">Astropy WCS</span><span class="trace-chip active-tool">Catalog Overlay</span><span class="trace-chip" id="${timerChipId}">0.0s</span>`;
  }
  if (answerEl) {
    answerEl.innerHTML = `
      <div class="live-activity-box">
        <div class="live-activity-row running">
          <span class="live-step-spinner"></span>
          <div class="live-activity-text">
            <div class="live-activity-title"><span>Projecting ${state.localizableDocs} J2000 catalog centres onto image WCS</span></div>
            <div class="live-activity-detail">Computing spherical gnomonic TAN coordinates &amp; rendering cyan overlay markers…</div>
          </div>
        </div>
      </div>
    `;
  }

  state.timerInterval = setInterval(() => {
    const chip = document.getElementById(timerChipId);
    if (chip) chip.textContent = `${((performance.now() - startTs) / 1000).toFixed(1)}s`;
  }, 100);

  try {
    const res = await fetch('/api/vision/identify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify(visionPayload),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      const msg = formatBackendErrorDetail(errBody, res.status);
      if (summaryText) summaryText.textContent = `Vision error (HTTP ${res.status})`;
      if (chipsEl) chipsEl.innerHTML = `<span class="trace-chip unverified">HTTP ${res.status}</span>`;
      if (answerEl) answerEl.innerHTML = renderTurnErrorHtml(msg, res.status);
      return;
    }
    const data = await res.json();

    const turnData = {
      turn_type: 'vision',
      question: titleText,
      mode: 'vision',
      ...data,
    };

    state.activeTurns[turnIdx] = turnData;
    state.currentTrace = turnData;
    recordCompletedTurn(turnData, { isFollowUp });
    renderVisionTurn(turnData, turnIdx, { autoOpenPanel: true });
  } catch (err) {
    if (err?.name === 'AbortError' || controller.signal.aborted) {
      if (summaryText) summaryText.textContent = 'Vision solve stopped';
      if (chipsEl) chipsEl.innerHTML = `<span class="trace-chip">stopped</span>`;
      if (answerEl) answerEl.innerHTML = `<p class="generation-stopped-note">Generation stopped.</p>`;
      return;
    }
    if (summaryText) summaryText.textContent = 'Vision error';
    if (answerEl) {
      answerEl.innerHTML = renderTurnErrorHtml(err?.message || 'Vision plate-solve request failed', 0);
    }
  } finally {
    if (dot) dot.classList.remove('running');
    if (state.activeAbortController === controller) {
      state.activeAbortController = null;
      clearActiveTimer();
      setThinkingUiState(false);
    }
  }
}

// ============================================================================
// Render Conversation Turn (Agent & RAG)
// ============================================================================
function renderConversationTurn(data, turnIdx = 0, { autoOpenPanel = true } = {}) {
  const ans = data.answer || {};
  const tel = data.telemetry || {};
  const toolObs = Array.isArray(data.tool_observations) ? data.tool_observations : [];
  const sources = Array.isArray(data.sources_full) ? data.sources_full : [];
  const verErrors = Array.isArray(ans.verification_errors) ? ans.verification_errors : [];
  const isUnverified = !ans.abstained && ans.verified === false;

  // 1. Discreet Summary Pill
  const summaryEl = document.getElementById(`trace-summary-text-${turnIdx}`);
  if (summaryEl) {
    if (ans.abstained) {
      summaryEl.textContent = `Scope & prudence guardrail (${tel.stop_reason || 'abstain'})`;
    } else if (data.mode === 'rag') {
      summaryEl.textContent = 'Hybrid RAG retrieval';
    } else {
      summaryEl.textContent = `${toolObs.length} tool${toolObs.length === 1 ? '' : 's'} called`;
    }
  }

  const chipsEl = document.getElementById(`trace-chips-${turnIdx}`);
  if (chipsEl) {
    const uniqueTools = [...new Set(toolObs.map((t) => t.name))];
    const toolChips = uniqueTools.map((t) => `<span class="trace-chip">${escapeHtml(t)}</span>`).join('');
    let verChip = '';
    if (ans.abstained) {
      verChip = `<span class="trace-chip abstained">guardrail ✓</span>`;
    } else if (isUnverified) {
      const hoverHint = verErrors.join(' • ') || 'Verification warning';
      verChip = `<span class="trace-chip unverified" title="${escapeHtml(hoverHint)}" onclick="event.stopPropagation(); toggleTraceSteps(${turnIdx})">unverified</span>`;
    } else {
      verChip = `<span class="trace-chip verified">verified ✓</span>`;
    }
    chipsEl.innerHTML = toolChips + verChip;
  }

  // 2. Detailed Tool Step Cards (+ LangGraph ReAct & Harness Card + Verification Warning Card) inside Expandable Drawer
  const stepsEl = document.getElementById(`trace-steps-body-${turnIdx}`);
  if (stepsEl) {
    const harnessInfo = data.harness || {};
    const reactThoughts = Array.isArray(harnessInfo.react_thoughts) ? harnessInfo.react_thoughts : [];
    const harnessEvents = Array.isArray(harnessInfo.events) ? harnessInfo.events : [];
    const harnessCardHtml =
      reactThoughts.length > 0 || harnessEvents.length > 0
        ? `
          <div class="trace-step-card">
            <div class="trace-step-top">
              <span class="trace-step-name">LangGraph · ReAct &amp; Agent Harness (${Number(harnessInfo.steps || 0)} steps${harnessInfo.budget_tripped ? ` · tripped: ${escapeHtml(harnessInfo.budget_tripped)}` : ''})</span>
              <span class="trace-step-dur">${escapeHtml(harnessInfo.engine || 'langgraph')}</span>
            </div>
            ${
              reactThoughts.length > 0
                ? `<div class="trace-step-args">${reactThoughts
                    .map((th, idx) => `<div><strong>Thought ${idx + 1}:</strong> ${escapeHtml(th)}</div>`)
                    .join('')}</div>`
                : ''
            }
            ${
              harnessEvents.length > 0
                ? `<div class="trace-step-out">${harnessEvents.map((ev) => `• ${escapeHtml(ev)}`).join('\n')}</div>`
                : ''
            }
          </div>
        `
        : '';
    const errorItems =
      verErrors.length > 0
        ? verErrors
        : ['One or more citations or figures could not be strictly verified against retrieved corpus chunks.'];
    const verWarningCardHtml = isUnverified
      ? `
        <div class="trace-verification-warning-card">
          <div class="trace-verification-warning-title">Citation &amp; Grounding Verification Warning</div>
          <ul class="trace-verification-warning-list">
            ${errorItems.map((errText) => `<li>${escapeHtml(errText)}</li>`).join('')}
          </ul>
        </div>
      `
      : '';
    stepsEl.innerHTML =
      verWarningCardHtml + harnessCardHtml + toolObs.map((tc, i) => renderToolStepCard(tc, i + 1)).join('');
  }

  // 3. Staggered Answer Prose with Clickable [M031] Citation Buttons
  const answerEl = document.getElementById(`answer-body-${turnIdx}`);
  if (answerEl) {
    const errorItems =
      verErrors.length > 0
        ? verErrors
        : ['Verification check reported an ungrounded citation or numerical claim.'];
    const inlineVerWarningHtml = isUnverified
      ? `
        <details class="verification-warning-note" title="${escapeHtml(errorItems.join(' • '))}">
          <summary>Verification warning (${errorItems.length} issue${errorItems.length === 1 ? '' : 's'}, click to inspect)</summary>
          <ul>
            ${errorItems.map((errText) => `<li>${escapeHtml(errText)}</li>`).join('')}
          </ul>
        </details>
      `
      : '';
    answerEl.innerHTML = inlineVerWarningHtml + formatAnswerWithCitations(ans.answer || '', turnIdx);
  }

  // 4. Optional Observation Session Plan & Altitude Curve Widget
  const extraEl = document.getElementById(`turn-extra-widget-${turnIdx}`);
  if (extraEl) {
    extraEl.innerHTML = '';
    if (!ans.abstained && Array.isArray(ans.plan) && ans.plan.length > 0) {
      extraEl.innerHTML = buildSessionPlanHtml(data, turnIdx);
      renderTurnAltitudeChart(data.visibility_objects || {}, ans.plan, turnIdx);
    }
  }

  // 5. Footer Source Pills & Telemetry Line
  const cited = sources.filter((s) => s.is_cited);
  const displaySources = cited.length > 0 ? cited : sources.slice(0, 6);
  const pillsRow = document.getElementById(`source-pills-row-${turnIdx}`);
  if (pillsRow) {
    pillsRow.innerHTML = displaySources
      .map(
        (s) => `
        <button type="button" class="src-pill" data-doc-id="${escapeHtml(s.doc_id)}" onclick="openSourcePanel('${escapeJsAttr(s.doc_id)}', ${turnIdx})">
          <span class="src-dot"></span>
          <span>${escapeHtml(s.doc_id)} · ${escapeHtml(shortTitle(s.title))}</span>
        </button>
      `
      )
      .join('');
  }

  const metaEl = document.getElementById(`meta-line-${turnIdx}`);
  if (metaEl) {
    const secs = Number(tel.latency_s || 0).toFixed(2);
    const cCount = (ans.sources || []).length;
    if (ans.abstained) {
      metaEl.textContent = `stop='${tel.stop_reason || 'abstain'}' · ${secs}s`;
    } else if (isUnverified) {
      metaEl.textContent = `unverified · ${secs}s · ${toolObs.length} tools`;
    } else {
      metaEl.textContent = `${cCount}/${cCount} citations verified · ${secs}s · ${toolObs.length} tools`;
    }
  }

  if (autoOpenPanel && shouldAutoOpenDesktopPanel()) {
    if (displaySources.length > 0 && !ans.abstained) {
      openSourcePanel(displaySources[0].doc_id, turnIdx);
    } else if (turnIdx === 0) {
      closeSourcePanel();
    }
  }
}

// ============================================================================
// Render Sky Vision Turn (Astropy WCS Projection & Annotated Overlay)
// ============================================================================
function renderVisionTurn(data, turnIdx = 0, { autoOpenPanel = true } = {}) {
  const vis = data.vision || {};
  const objects = Array.isArray(vis.objects) ? vis.objects : [];
  const traceSteps = Array.isArray(data.trace_steps) ? data.trace_steps : [];
  const sources = Array.isArray(data.sources_full) ? data.sources_full : [];

  const safeAnnotatedUrl = sanitizeImageDataUrl(data.annotated_image_data_url);
  const safeOriginalUrl = sanitizeImageDataUrl(data.original_image_data_url);
  const initialImgUrl = safeAnnotatedUrl || safeOriginalUrl;

  // 1. Discreet Trace Header
  const summaryEl = document.getElementById(`trace-summary-text-${turnIdx}`);
  if (summaryEl) {
    summaryEl.textContent = `WCS & catalog projection (${objects.length} object${objects.length === 1 ? '' : 's'} matched)`;
  }

  const chipsEl = document.getElementById(`trace-chips-${turnIdx}`);
  if (chipsEl) {
    const methodLabel = vis.astrometry?.method === 'astap_local'
      ? 'ASTAP Blind Solve'
      : vis.astrometry?.method === 'nova_astrometry_net'
        ? 'Astrometry.net Solve'
        : vis.astrometry?.method === 'fits_wcs'
          ? 'FITS WCS'
          : 'TAN Framing Overlay';
    chipsEl.innerHTML = `
      <span class="trace-chip">${escapeHtml(methodLabel)}</span>
      <span class="trace-chip verified">WCS Verified ✓</span>
    `;
  }

  const stepsEl = document.getElementById(`trace-steps-body-${turnIdx}`);
  if (stepsEl) {
    stepsEl.innerHTML = traceSteps.map((tc, i) => renderToolStepCard(tc, i + 1)).join('');
  }

  // 2. Concise Summary Paragraph above the Annotated Sky Image
  const centerRa = Number(vis.astrometry?.centre_icrs_deg?.ra || 0).toFixed(4);
  const centerDec = Number(vis.astrometry?.centre_icrs_deg?.dec || 0).toFixed(4);
  const imgW = vis.image?.width_px || 960;
  const imgH = vis.image?.height_px || 640;
  const cdelt = Math.abs(Number(vis.astrometry?.wcs_header?.CDELT1 || 0.005));
  const fovW = (cdelt * imgW).toFixed(2);
  const fovH = (cdelt * imgH).toFixed(2);
  const scaleArcsec = (cdelt * 3600).toFixed(2);
  const foundBadges = objects
    .map(
      (o) =>
        `<button type="button" class="cite-btn" onclick="openSourcePanel('${escapeJsAttr(o.doc_id)}', ${turnIdx})" onmouseenter="highlightSourceById('${escapeJsAttr(o.doc_id)}', true)" onmouseleave="highlightSourceById('${escapeJsAttr(o.doc_id)}', false)">${escapeHtml(o.doc_id)}</button>`
    )
    .join(' ');

  const answerEl = document.getElementById(`answer-body-${turnIdx}`);
  if (answerEl) {
    answerEl.innerHTML = `
      <p>
        Projected <strong>${escapeHtml(String(vis.catalogue?.eligible_documents || state.localizableDocs))}</strong> J2000 catalog objects onto the
        <span class="mono">${escapeHtml(String(imgW))}×${escapeHtml(String(imgH))} px</span> celestial WCS footprint centered at
        <span class="mono">RA ${escapeHtml(centerRa)}°, Dec ${escapeHtml(centerDec)}°</span>
        (field of view <span class="mono">${escapeHtml(fovW)}° × ${escapeHtml(fovH)}°</span>, pixel scale <span class="mono">${escapeHtml(scaleArcsec)}"/px</span>).
        Identified <strong>${objects.length}</strong> catalogued deep-sky object centre${objects.length === 1 ? '' : 's'} inside the frame:
        ${foundBadges || '<span class="mono">none</span>'}.
      </p>
    `;
  }

  // 3. Annotated Sky Photo Showcase + Detected Objects Table
  const extraEl = document.getElementById(`turn-extra-widget-${turnIdx}`);
  if (extraEl) {
    const rowsHtml = objects
      .map((obj) => {
        const meta = obj.metadata || {};
        const px = obj.pixel || {};
        const otype = String(meta.object_type || 'object').replace(/_/g, ' ');
        return `
          <tr onclick="openSourcePanel('${escapeJsAttr(obj.doc_id)}', ${turnIdx})" style="cursor:pointer">
            <td>
              <button type="button" class="cite-btn" onclick="event.stopPropagation();openSourcePanel('${escapeJsAttr(obj.doc_id)}', ${turnIdx})">${escapeHtml(obj.doc_id)}</button>
            </td>
            <td>
              <strong>${escapeHtml(obj.title)}</strong><br/>
              <span style="font-size:0.72rem;color:var(--text-muted)">${escapeHtml(otype)} · ${escapeHtml(meta.constellation || '')}</span>
            </td>
            <td class="mono">(${Number(px.x).toFixed(1)}, ${Number(px.y).toFixed(1)})</td>
            <td class="mono">${Number(px.distance_to_edge_px).toFixed(1)} px</td>
            <td class="mono">${escapeHtml(String(meta.magnitude ?? '-'))}</td>
            <td class="mono">${Number(meta.ra_deg).toFixed(3)}°, ${Number(meta.dec_deg).toFixed(3)}°</td>
          </tr>
        `;
      })
      .join('');

    const downloadPngHtml = safeAnnotatedUrl
      ? `<a class="vision-act-btn" href="${safeAnnotatedUrl}" download="astropilote_${turnIdx}_annotated.png">Annotated PNG</a>`
      : '';

    const canvasInnerHtml = initialImgUrl
      ? `
          <img
            id="vision-img-${turnIdx}"
            src="${initialImgUrl}"
            alt="Annotated sky photo with cyan catalog markers"
            onclick="openVisionLightbox(${turnIdx})"
          />
          <div class="vision-hud-strip">
            <span><span class="vision-hud-pill">● WCS ${escapeHtml(vis.astrometry?.method || 'TAN')}</span> · Center (${escapeHtml(centerRa)}°, ${escapeHtml(centerDec)}°)</span>
            <span>FOV ${escapeHtml(fovW)}° × ${escapeHtml(fovH)}° · ${escapeHtml(scaleArcsec)}"/px · Click image to zoom</span>
          </div>
        `
      : `
          <div class="mono" style="padding:24px;text-align:center;color:var(--text-muted);font-size:0.78rem;">
            Full-resolution image preview omitted in compact browser storage. WCS catalog table &amp; CSV preserved below.
          </div>
        `;

    extraEl.innerHTML = `
      <div class="vision-showcase-card">
        <div class="vision-toolbar">
          <div class="vision-view-toggle">
            <button type="button" class="vision-toggle-btn ${safeAnnotatedUrl ? 'active' : ''}" id="vis-btn-ann-${turnIdx}" ${safeAnnotatedUrl ? '' : 'disabled'} onclick="switchVisionImage(${turnIdx}, 'annotated')">
              Annotated Overlay
            </button>
            <button type="button" class="vision-toggle-btn ${!safeAnnotatedUrl && safeOriginalUrl ? 'active' : ''}" id="vis-btn-orig-${turnIdx}" ${safeOriginalUrl ? '' : 'disabled'} onclick="switchVisionImage(${turnIdx}, 'original')">
              Original Sky Photo
            </button>
          </div>

          <div class="vision-action-group">
            ${downloadPngHtml}
            <button type="button" class="vision-act-btn" onclick="downloadVisionCsv(${turnIdx})">
              Objects CSV
            </button>
            ${
              objects.length > 0
                ? `<button type="button" class="vision-act-btn primary" onclick="planSessionFromVision(${turnIdx})">
                    Plan Session for These Objects
                  </button>`
                : ''
            }
          </div>
        </div>

        <div class="vision-canvas-frame">
          ${canvasInnerHtml}
        </div>

        ${
          objects.length > 0
            ? `
            <div class="plan-table-wrap">
              <table class="plan-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Catalog Object &amp; Type</th>
                    <th>Pixel (x, y)</th>
                    <th>Edge Margin</th>
                    <th>Mag</th>
                    <th>J2000 (RA, Dec)</th>
                  </tr>
                </thead>
                <tbody>${rowsHtml}</tbody>
              </table>
            </div>
          `
            : ''
        }
      </div>
    `;
  }

  // 4. Footer Source Pills & Telemetry Line
  const pillsRow = document.getElementById(`source-pills-row-${turnIdx}`);
  if (pillsRow) {
    pillsRow.innerHTML = sources
      .map(
        (s) => `
        <button type="button" class="src-pill" data-doc-id="${escapeHtml(s.doc_id)}" onclick="openSourcePanel('${escapeJsAttr(s.doc_id)}', ${turnIdx})">
          <span class="src-dot" style="background:var(--blue)"></span>
          <span>${escapeHtml(s.doc_id)} · ${escapeHtml(shortTitle(s.title))}</span>
        </button>
      `
      )
      .join('');
  }

  const metaEl = document.getElementById(`meta-line-${turnIdx}`);
  if (metaEl) {
    metaEl.textContent = `${objects.length} catalog centre${objects.length === 1 ? '' : 's'} · ${imgW}×${imgH} px · ${Number(vis.elapsed_seconds || 0).toFixed(3)}s`;
  }

  if (autoOpenPanel && shouldAutoOpenDesktopPanel() && sources.length > 0) {
    openSourcePanel(sources[0].doc_id, turnIdx);
  }
}

function switchVisionImage(turnIdx, which) {
  const turnData = state.activeTurns[turnIdx];
  if (!turnData) return;
  const imgEl = document.getElementById(`vision-img-${turnIdx}`);
  const btnAnn = document.getElementById(`vis-btn-ann-${turnIdx}`);
  const btnOrig = document.getElementById(`vis-btn-orig-${turnIdx}`);
  if (!imgEl) return;

  const isAnn = which === 'annotated';
  const nextSrc = sanitizeImageDataUrl(
    isAnn ? turnData.annotated_image_data_url : turnData.original_image_data_url
  );
  if (!nextSrc) return;
  imgEl.src = nextSrc;
  if (btnAnn) btnAnn.classList.toggle('active', isAnn);
  if (btnOrig) btnOrig.classList.toggle('active', !isAnn);
}

function downloadVisionCsv(turnIdx) {
  const turnData = state.activeTurns[turnIdx];
  if (!turnData || !turnData.csv_content) return;
  const blob = new Blob([turnData.csv_content], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `astropilote_vision_objects_${turnIdx}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function openVisionLightbox(turnIdx) {
  const turnData = state.activeTurns[turnIdx];
  if (!turnData) return;
  const dlg = document.getElementById('source-dialog');
  const badge = document.getElementById('modal-doc-id');
  const title = document.getElementById('modal-doc-title');
  const body = document.getElementById('modal-doc-body');
  if (!dlg || !body) return;

  const currentImgEl = document.getElementById(`vision-img-${turnIdx}`);
  const currentSrc =
    sanitizeImageDataUrl(currentImgEl?.getAttribute('src')) ||
    sanitizeImageDataUrl(turnData.annotated_image_data_url) ||
    sanitizeImageDataUrl(turnData.original_image_data_url);
  if (!currentSrc) return;

  if (badge) badge.textContent = 'WCS OVERLAY · VISUALIZE.PY';
  if (title) title.textContent = turnData.question || 'Annotated Sky Image';
  body.innerHTML = `<img src="${currentSrc}" alt="Full resolution annotated sky photo" />`;
  dlg.showModal();
}

async function planSessionFromVision(turnIdx) {
  const turnData = state.activeTurns[turnIdx];
  if (!turnData || !turnData.vision) return;
  const ids = (turnData.vision.objects || []).map((o) => o.doc_id);
  if (ids.length === 0) return;
  const focal = turnData.vision.input_metadata?.focal_length_mm || 480;
  let knownLoc = '';
  for (let i = state.activeTurns.length - 1; i >= 0; i--) {
    const loc = state.activeTurns[i]?.intent?.location_name;
    if (loc && String(loc).trim()) {
      knownLoc = String(loc).trim();
      break;
    }
  }
  const followUpQ = knownLoc
    ? `I just identified ${ids.join(', ')} in my sky photo (${focal}mm focal length). Plan an observation session for these objects from ${knownLoc} tonight and tell me when and how to observe each of them.`
    : `I just identified ${ids.join(', ')} in my sky photo (${focal}mm focal length). Plan an observation session for these objects tonight and tell me when and how to observe each of them.`;
  setMode('agent');
  await executeQuery({ question: followUpQ, mode: 'agent', isFollowUp: true });
}

// ============================================================================
// Tool Step Cards, Answer Citations & Session Plan Builder
// ============================================================================
function renderToolStepCard(tc, index) {
  const fnName = tc.name || 'tool_call';
  const stepLabel = `STEP ${tc.step || index}`;
  const latNum = tc.latency_ms != null ? Number(tc.latency_ms) : NaN;
  const latencyBadge = Number.isFinite(latNum)
    ? `<span class="trace-step-latency">${latNum.toFixed(1)} ms</span>`
    : '';

  let argsHtml = '';
  if (tc.arguments && typeof tc.arguments === 'object') {
    const entries = Object.entries(tc.arguments);
    if (entries.length > 0) {
      argsHtml = `<div class="trace-args-row">${entries
        .map(
          ([k, v]) =>
            `<span class="trace-arg-pill"><span class="trace-arg-key">${escapeHtml(k)}:</span> ${escapeHtml(
              JSON.stringify(v)
            )}</span>`
        )
        .join('')}</div>`;
    }
  }

  const obsText = String(tc.result || '').trim();
  const obsClass = tc.is_error ? 'trace-step-obs is-error' : 'trace-step-obs';
  const obsHtml = obsText ? `<div class="${obsClass}">${escapeHtml(obsText)}</div>` : '';

  return `
    <div class="trace-step-card">
      <div class="trace-step-top">
        <div class="trace-step-title">
          <span class="trace-step-num">${escapeHtml(stepLabel)}</span>
          <span class="trace-step-fn">${escapeHtml(fnName)}()</span>
        </div>
        ${latencyBadge}
      </div>
      ${argsHtml}
      ${obsHtml}
    </div>
  `;
}

function normalizeCatalogCitationId(rawId) {
  const cleaned = String(rawId || '').trim().replace(/\s+/g, ' ');
  if (!cleaned) return '';
  let m = cleaned.match(/^(?:Messier|M)\s*(\d{1,3})$/i);
  if (m) {
    return `M${String(Number(m[1])).padStart(3, '0')}`;
  }
  m = cleaned.match(/^(?:Caldwell|C)\s*(\d{1,3})$/i);
  if (m) {
    return `C${String(Number(m[1])).padStart(3, '0')}`;
  }
  m = cleaned.match(/^(NGC|IC)\s*(\d{1,4})$/i);
  if (m) {
    return `${m[1].toUpperCase()}${m[2]}`;
  }
  if (/^(?:CON_[A-Z]{3}|GUIDE_[A-Z0-9_]+)$/i.test(cleaned)) {
    return cleaned.toUpperCase();
  }
  return cleaned;
}

function formatInlineMarkdown(rawStr, turnIdx = 0, delay = 0, { streaming = false } = {}) {
  // Single placeholder table using \u0000PH{n}\u0000 (no underscores or asterisks so italic regexes never collide)
  const placeholders = [];
  const putPlaceholder = (fragmentHtml) => {
    const idx = placeholders.length;
    placeholders.push(fragmentHtml);
    return `\u0000PH${idx}\u0000`;
  };

  // 1. Protect inline `code` spans first
  let working = String(rawStr || '').replace(/`([^`\n]+)`/g, (_, code) =>
    putPlaceholder(`<code class="md-inline-code mono">${escapeHtml(code)}</code>`)
  );

  // 2. Extract Markdown links [label](https://...) supporting balanced parentheses in URLs (e.g. Wikipedia disambiguations)
  working = working.replace(
    /\[([^\]]+)\]\((https?:\/\/(?:[^\s()]+|\([^\s()]*\))+)\)/g,
    (fullMatch, label, rawUrl) => {
      const safeHref = sanitizeHttpUrl(rawUrl);
      if (!safeHref) return fullMatch;
      return putPlaceholder(
        `<a href="${escapeHtml(safeHref)}" target="_blank" rel="noopener noreferrer" class="md-link">${escapeHtml(label)} ↗</a>`
      );
    }
  );

  // 3. Escape remaining untrusted HTML
  let html = escapeHtml(working);

  // 4. Extract bracketed corpus citations BEFORE _italic_ so underscores in CON_AND / GUIDE_BORTLE are never italicized
  const idPat = '(?:Messier\\s+|Caldwell\\s+|M\\s?|C\\s?|NGC\\s*|IC\\s*)\\d{1,4}|CON_[A-Z]{3}|GUIDE_[A-Z0-9_]+';
  const multiCiteRegex = new RegExp(`\\[((?:${idPat})(?:\\s*[,;/]\\s*(?:${idPat}))*)\\]`, 'g');
  const citeStyle = streaming || prefersReducedMotion() ? '' : ` style="animation-delay:${delay + 60}ms"`;
  html = html.replace(multiCiteRegex, (_, group) => {
    const buttonsHtml = group
      .split(/\s*[,;/]\s*/)
      .map((rawId) => {
        const displayLabel = rawId.trim();
        const normDocId = normalizeCatalogCitationId(displayLabel);
        const safeDocId = escapeJsAttr(normDocId);
        const safeLabel = escapeHtml(displayLabel);
        return `<button type="button" class="cite-btn"${citeStyle} onclick="openSourcePanel('${safeDocId}', ${turnIdx})" onmouseenter="highlightSourceById('${safeDocId}', true)" onmouseleave="highlightSourceById('${safeDocId}', false)">${safeLabel}</button>`;
      })
      .join(' ');
    return putPlaceholder(buttonsHtml);
  });

  // 5. Bold + italic, Bold, *italic*, and _italique_
  html = html
    .replace(/\*\*\*(.+?)\*\*\*/g, '<strong><em>$1</em></strong>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/__(.+?)__/g, '<strong>$1</strong>')
    .replace(/(^|[\s(])\*([^*\n]+?)\*(?=[\s.,;:!?)—-]|$)/g, '$1<em>$2</em>')
    .replace(/(^|[\s(])_([^_\n]+?)_(?=[\s.,;:!?)—-]|$)/g, '$1<em>$2</em>');

  // 6. Restore protected placeholders
  html = html.replace(/\u0000PH(\d+)\u0000/g, (_, idx) => placeholders[Number(idx)] || '');
  return html;
}

function formatAnswerWithCitations(rawText, turnIdx = 0, { streaming = false } = {}) {
  const cleaned = String(rawText || '').replace(/\r\n/g, '\n').trim();
  if (!cleaned) return streaming ? '' : '<p>No response generated.</p>';

  const lines = cleaned.split('\n');
  const htmlParts = [];
  let listType = null; // 'ul' | 'ol' | null
  let blockCounter = 0;
  const noAnim = streaming || prefersReducedMotion();
  const blockCls = noAnim ? '' : ' md-block';
  const blockStyle = (d) => (noAnim ? '' : ` style="animation-delay:${d}ms"`);

  const closeList = () => {
    if (listType) {
      htmlParts.push(`</${listType}>`);
      listType = null;
    }
  };

  const nextDelay = () => {
    const d = Math.min(blockCounter * 40, 360);
    blockCounter += 1;
    return d;
  };

  let i = 0;
  while (i < lines.length) {
    const rawLine = lines[i];
    const line = rawLine.trim();

    // 1. Empty line
    if (!line) {
      closeList();
      i += 1;
      continue;
    }

    // 2. Fenced code block ```...```
    if (line.startsWith('```')) {
      closeList();
      const codeLines = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith('```')) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      const d = nextDelay();
      htmlParts.push(
        `<pre class="md-code-block${blockCls}"${blockStyle(d)}><code class="mono">${escapeHtml(
          codeLines.join('\n')
        )}</code></pre>`
      );
      continue;
    }

    // 3. Horizontal rule (---, ***, ___)
    if (/^(?:---+|\*\*\*+|___+)\s*$/.test(line)) {
      closeList();
      htmlParts.push('<hr class="md-hr" />');
      i += 1;
      continue;
    }

    // 4. Headings (#, ##, ###, ####)
    const headingMatch = line.match(/^(#{1,4})\s+(.+?)\s*#*$/);
    if (headingMatch) {
      closeList();
      const level = headingMatch[1].length;
      const tag = level === 1 ? 'h2' : level === 2 ? 'h3' : 'h4';
      const cls = level === 1 ? 'md-h2' : level === 2 ? 'md-h3' : 'md-h4';
      const d = nextDelay();
      htmlParts.push(
        `<${tag} class="${cls}${blockCls}"${blockStyle(d)}>${formatInlineMarkdown(
          headingMatch[2],
          turnIdx,
          d,
          { streaming }
        )}</${tag}>`
      );
      i += 1;
      continue;
    }

    // 5. Markdown Table (| ... | followed by | --- |)
    if (
      line.startsWith('|') &&
      line.endsWith('|') &&
      i + 1 < lines.length &&
      /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])
    ) {
      closeList();
      const parseCells = (rowStr) =>
        rowStr
          .trim()
          .replace(/^\||\|$/g, '')
          .split('|')
          .map((c) => c.trim());

      const headers = parseCells(line);
      i += 2; // Skip header and separator rows
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().startsWith('|') && lines[i].trim().endsWith('|')) {
        bodyRows.push(parseCells(lines[i]));
        i += 1;
      }
      const d = nextDelay();
      const theadHtml = headers
        .map((h) => `<th>${formatInlineMarkdown(h, turnIdx, d, { streaming })}</th>`)
        .join('');
      const tbodyHtml = bodyRows
        .map(
          (row) =>
            `<tr>${row
              .map((cell) => `<td>${formatInlineMarkdown(cell, turnIdx, d, { streaming })}</td>`)
              .join('')}</tr>`
        )
        .join('');
      htmlParts.push(
        `<div class="plan-table-wrap md-table-wrap${blockCls}"${blockStyle(d)}><table class="plan-table"><thead><tr>${theadHtml}</tr></thead><tbody>${tbodyHtml}</tbody></table></div>`
      );
      continue;
    }

    // 6. Blockquote (> ...)
    if (line.startsWith('>')) {
      closeList();
      const quoteLines = [];
      while (i < lines.length && lines[i].trim().startsWith('>')) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ''));
        i += 1;
      }
      const d = nextDelay();
      htmlParts.push(
        `<blockquote class="md-quote${blockCls}"${blockStyle(d)}>${formatInlineMarkdown(
          quoteLines.join(' '),
          turnIdx,
          d,
          { streaming }
        )}</blockquote>`
      );
      continue;
    }

    // 7. Unordered list (- ..., * ..., • ...)
    const ulMatch = line.match(/^[-*•]\s+(.+)$/);
    if (ulMatch) {
      if (listType !== 'ul') {
        closeList();
        htmlParts.push('<ul class="md-list">');
        listType = 'ul';
      }
      const d = nextDelay();
      htmlParts.push(
        `<li class="${noAnim ? '' : 'md-block'}"${blockStyle(d)}>${formatInlineMarkdown(
          ulMatch[1],
          turnIdx,
          d,
          { streaming }
        )}</li>`
      );
      i += 1;
      continue;
    }

    // 8. Ordered list (1. ..., 2) ...)
    const olMatch = line.match(/^(\d+)[.)]\s+(.+)$/);
    if (olMatch) {
      if (listType !== 'ol') {
        closeList();
        htmlParts.push('<ol class="md-list md-ol">');
        listType = 'ol';
      }
      const d = nextDelay();
      htmlParts.push(
        `<li value="${escapeHtml(olMatch[1])}" class="${noAnim ? '' : 'md-block'}"${blockStyle(
          d
        )}>${formatInlineMarkdown(olMatch[2], turnIdx, d, { streaming })}</li>`
      );
      i += 1;
      continue;
    }

    // 9. Standard paragraph (join consecutive plain text lines)
    closeList();
    const paraLines = [line];
    i += 1;
    while (i < lines.length) {
      const nextL = lines[i].trim();
      if (
        !nextL ||
        nextL.startsWith('```') ||
        nextL.startsWith('#') ||
        nextL.startsWith('>') ||
        nextL.startsWith('|') ||
        /^(?:---+|\*\*\*+|___+)\s*$/.test(nextL) ||
        /^[-*•]\s+/.test(nextL) ||
        /^\d+[.)]\s+/.test(nextL)
      ) {
        break;
      }
      paraLines.push(nextL);
      i += 1;
    }
    const d = nextDelay();
    htmlParts.push(
      `<p class="md-p${blockCls}"${blockStyle(d)}>${formatInlineMarkdown(paraLines.join(' '), turnIdx, d, {
        streaming,
      })}</p>`
    );
  }

  closeList();
  return htmlParts.join('');
}

function buildSessionPlanHtml(data, turnIdx) {
  const ans = data.answer || {};
  const night = data.night || {};
  const weather = data.weather || {};
  const plan = ans.plan || [];

  const hasAstroDark = night.has_astronomical_darkness !== false;
  const darkWindow =
    night.astronomical_dark_start && night.astronomical_dark_end
      ? `${night.astronomical_dark_start} → ${night.astronomical_dark_end}`
      : !hasAstroDark
      ? 'No astro. darkness'
      : `${night.astronomical_dark_start || '-'} to ${night.astronomical_dark_end || '-'}`;
  const darkSub = !hasAstroDark
    ? 'Twilight persists above -18° at this latitude/date'
    : 'Sun below -18° altitude';

  const hasMoon = night.moon_illumination_pct != null && Number.isFinite(Number(night.moon_illumination_pct));
  const moonPct = hasMoon ? Math.round(Number(night.moon_illumination_pct)) : null;
  const moonVal = moonPct != null ? `${moonPct}% lit` : '-';
  const moonSub =
    moonPct == null
      ? 'Lunar ephemeris unavailable'
      : moonPct <= 35
      ? 'Dark sky, ideal for faint galaxies and nebulae'
      : 'Bright Moon, prioritize clusters and narrowband';

  const hasWeather = Boolean(weather && weather.available !== false && weather.cloud_cover_pct != null);
  const cloudNum = hasWeather ? Math.round(Number(weather.cloud_cover_pct)) : null;
  const userBortle =
    (data.equipment_profile && data.equipment_profile.bortle_class) ||
    (state.equipmentProfile && state.equipmentProfile.enabled ? state.equipmentProfile.bortle_class : null) ||
    (weather && weather.bortle != null ? weather.bortle : null);

  let weatherMainVal = hasWeather ? `${cloudNum}% clouds` : 'Weather forecast unavailable';
  if (userBortle != null) {
    weatherMainVal += ` · Bortle ${userBortle}`;
  }
  const weatherSub = hasWeather
    ? cloudNum <= 30
      ? 'Clear observation window'
      : cloudNum <= 65
      ? 'Partly cloudy, monitor clear sky gaps'
      : 'Heavy cloud cover forecast'
    : userBortle != null
    ? `Configured sky darkness: Bortle ${userBortle}`
    : 'No live cloud forecast for this date/location';

  const rowsHtml = plan
    .map((item) => {
      const startStr = String(item.start || '').slice(0, 5);
      const endStr = String(item.end || '').slice(0, 5);
      const dirFull = COMPASS_LABELS[item.direction] || item.direction;
      return `
        <tr onclick="openSourcePanel('${escapeJsAttr(item.object_id)}', ${turnIdx})" style="cursor:pointer">
          <td class="mono">${escapeHtml(startStr)} – ${escapeHtml(endStr)}</td>
          <td>
            <strong>${escapeHtml(item.name)}</strong>
            <button type="button" class="cite-btn" onclick="event.stopPropagation();openSourcePanel('${escapeJsAttr(item.object_id)}', ${turnIdx})">${escapeHtml(item.object_id)}</button>
          </td>
          <td>${escapeHtml(dirFull)} · <span class="mono">${Number(item.altitude_deg).toFixed(0)}°</span></td>
          <td style="color:var(--text-secondary)">${escapeHtml(item.imaging_notes || '')}</td>
        </tr>
      `;
    })
    .join('');

  return `
    <div class="session-plan-card">
      <div class="night-telemetry-grid">
        <div class="night-metric-box">
          <span class="night-metric-label">Astronomical Darkness</span>
          <span class="night-metric-val">${escapeHtml(darkWindow)}</span>
          <span class="night-metric-sub">${escapeHtml(darkSub)}</span>
        </div>
        <div class="night-metric-box">
          <span class="night-metric-label">Moon Illumination</span>
          <span class="night-metric-val">${escapeHtml(moonVal)}</span>
          <span class="night-metric-sub">${escapeHtml(moonSub)}</span>
        </div>
        <div class="night-metric-box">
          <span class="night-metric-label">Cloud &amp; Bortle Forecast</span>
          <span class="night-metric-val">${escapeHtml(weatherMainVal)}</span>
          <span class="night-metric-sub">${escapeHtml(weatherSub)}</span>
        </div>
      </div>

      <div class="plan-table-wrap">
        <table class="plan-table">
          <thead>
            <tr>
              <th>Window</th>
              <th>Target Object</th>
              <th>Sky Direction &amp; Peak Alt</th>
              <th>Equipment &amp; Framing Notes</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>

      <div class="plan-export-bar">
        <span class="plan-export-label mono">Export Night Session</span>
        <div class="plan-export-actions">
          <button type="button" class="obs-panel-act" onclick="exportSessionPlan(${turnIdx}, 'ics')">
            Calendar (.ics)
          </button>
          <button type="button" class="obs-panel-act" onclick="exportSessionPlan(${turnIdx}, 'csv')">
            N.I.N.A. Targets (.csv)
          </button>
          <button type="button" class="obs-panel-act" onclick="exportSessionPlan(${turnIdx}, 'stellarium')">
            Stellarium (.json)
          </button>
        </div>
      </div>

      <div class="altitude-chart-box" id="altitude-box-${turnIdx}">
        <div class="altitude-chart-header">
          <span>Target Altitude Tonight (0° Horizon · 90° Zenith · Dashed = 20° threshold)</span>
          <div class="altitude-legend" id="altitude-legend-${turnIdx}"></div>
        </div>
        <svg id="altitude-svg-${turnIdx}" viewBox="0 0 680 185" style="width:100%;height:auto;display:block"></svg>
      </div>
    </div>
  `;
}

function renderTurnAltitudeChart(visObjects, planItems, turnIdx) {
  const svg = document.getElementById(`altitude-svg-${turnIdx}`);
  const legend = document.getElementById(`altitude-legend-${turnIdx}`);
  const box = document.getElementById(`altitude-box-${turnIdx}`);
  if (!svg || !legend || !box) return;

  const keys = (planItems || [])
    .map((p) => p.object_id)
    .filter((id) => visObjects[id] && Array.isArray(visObjects[id].slots));

  if (keys.length === 0) {
    box.classList.add('hidden');
    return;
  }

  const W = 680;
  const H = 185;
  const padL = 38;
  const padR = 16;
  const padT = 14;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const yForAlt = (alt) => padT + plotH * (1 - Math.max(0, Math.min(90, alt)) / 90);

  [0, 20, 45, 90].forEach((alt) => {
    const y = yForAlt(alt);
    const isFloor = alt === 20;
    svg.insertAdjacentHTML(
      'beforeend',
      `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}"
        stroke="${isFloor ? '#FBBF24' : 'rgba(148, 163, 184, 0.18)'}"
        stroke-dasharray="${isFloor ? '5,4' : 'none'}" stroke-width="1" />
       <text x="${padL - 6}" y="${y + 3}" text-anchor="end" fill="#94A3B8" font-size="9.5" font-family="JetBrains Mono">${alt}°</text>`
    );
  });

  const sampleSlots = visObjects[keys[0]].slots;
  const nSlots = sampleSlots.length;
  const xForIdx = (i) => padL + (i / Math.max(1, nSlots - 1)) * plotW;

  sampleSlots.forEach((slot, i) => {
    if (i % 3 === 0 || i === nSlots - 1) {
      const x = xForIdx(i);
      svg.insertAdjacentHTML(
        'beforeend',
        `<text x="${x}" y="${H - 6}" text-anchor="middle" fill="#94A3B8" font-size="9.5" font-family="JetBrains Mono">${escapeHtml(slot.time)}</text>`
      );
    }
  });

  keys.slice(0, 5).forEach((oid, idx) => {
    const color = CHART_COLORS[idx % CHART_COLORS.length];
    const obj = visObjects[oid];
    const pts = obj.slots
      .map((s, i) => `${xForIdx(i).toFixed(1)},${yForAlt(s.altitude_deg).toFixed(1)}`)
      .join(' ');
    svg.insertAdjacentHTML(
      'beforeend',
      `<polyline fill="none" stroke="${color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" points="${pts}" />`
    );

    const chip = document.createElement('span');
    chip.className = 'legend-chip';
    chip.innerHTML = `<span class="legend-dot" style="background:${color}"></span>${escapeHtml(oid)}`;
    chip.addEventListener('click', () => openSourcePanel(oid, turnIdx));
    legend.appendChild(chip);
  });
}

// ============================================================================
// Right-Side Floating Deep-Sky Encyclopedia, Wikipedia & WCS Inspector Panel
// ============================================================================
function _resolveSourcesForTurn(turnIdx) {
  const turnTrace =
    turnIdx != null && state.activeTurns[turnIdx] ? state.activeTurns[turnIdx] : state.currentTrace;
  const turnSources = (turnTrace && Array.isArray(turnTrace.sources_full) && turnTrace.sources_full) || [];
  const seen = new Set(turnSources.map((s) => s.doc_id));
  const extra = [];
  for (const t of state.activeTurns) {
    for (const s of (t && t.sources_full) || []) {
      if (s && s.doc_id && !seen.has(s.doc_id)) {
        seen.add(s.doc_id);
        extra.push(s);
      }
    }
  }
  return { turnTrace: turnTrace || state.currentTrace, sources: [...turnSources, ...extra] };
}

function highlightSourceById(docId, active) {
  const normId = normalizeCatalogCitationId(docId);
  document.querySelectorAll('.src-pill').forEach((p) => {
    if (p.dataset.docId === docId || p.dataset.docId === normId) {
      p.classList.toggle('pulse-highlight', active);
    }
  });
  const panel = document.getElementById('source-panel');
  if (panel && !panel.classList.contains('hidden')) {
    panel.classList.toggle('pulse-highlight', active);
  }
}

async function openSourcePanel(docId, turnIdx = null) {
  if (!docId) return;
  const lookupId = normalizeCatalogCitationId(docId);
  const { turnTrace, sources } = _resolveSourcesForTurn(turnIdx);
  if (turnTrace) state.currentTrace = turnTrace;

  let target = sources.find(
    (s) =>
      s.doc_id &&
      (s.doc_id.toUpperCase() === lookupId.toUpperCase() || s.doc_id.toUpperCase() === String(docId).toUpperCase())
  );
  const prof = state.equipmentProfile || DEFAULT_EQUIPMENT_PROFILE;
  if (!target || !target.wikipedia_url || !target.shooting_guide) {
    try {
      const qs = new URLSearchParams({
        focal_length_mm: String(prof.focal_length_mm || 480),
        aperture_mm: String(prof.aperture_mm || 80),
        sensor_format: String(prof.sensor_format || 'APS-C'),
        mount_type: String(prof.mount_type || 'equatorial_goto'),
        has_autoguiding: String(Boolean(prof.has_autoguiding)),
      });
      const resp = await fetch(`/api/catalog/${encodeURIComponent(lookupId)}?${qs.toString()}`);
      if (resp.ok) {
        const fetched = await resp.json();
        target = target
          ? {
              ...fetched,
              ...target,
              wikipedia_url: fetched.wikipedia_url,
              wikipedia_page: fetched.wikipedia_page,
              chunks: fetched.chunks,
              shooting_guide: fetched.shooting_guide || target.shooting_guide,
              framing_advice: fetched.framing_advice || target.framing_advice,
            }
          : fetched;
      }
    } catch (e) {
      // ignore
    }
  }
  if (!target) return;

  document.querySelectorAll('.src-pill').forEach((p) => {
    p.classList.toggle('active', p.dataset.docId === target.doc_id);
  });

  const panel = document.getElementById('source-panel');
  panel.classList.remove('hidden');

  const eyebrowEl = document.getElementById('panel-eyebrow');
  if (eyebrowEl) {
    eyebrowEl.textContent = target.vision_pixel
      ? 'ASTROPILOTE · WCS VISION & WIKIPEDIA'
      : 'ASTROPILOTE · DEEP-SKY CATALOG';
  }
  document.getElementById('panel-title').textContent = target.title || target.doc_id;

  const cited = sources.filter((s) => s.is_cited);
  const tabList = cited.length > 0 ? cited : sources.slice(0, 6);
  const turnArg = turnIdx != null ? `, ${turnIdx}` : '';
  const tabsEl = document.getElementById('panel-tabs');
  tabsEl.innerHTML =
    tabList.length > 1
      ? tabList
          .map(
            (s) => `
          <button type="button" class="panel-tab ${s.doc_id === target.doc_id ? 'active' : ''}" onclick="openSourcePanel('${escapeJsAttr(s.doc_id)}'${turnArg})">
            ${escapeHtml(s.doc_id)}
          </button>
        `
          )
          .join('')
      : '';

  const widgetEl = document.getElementById('panel-widget');
  widgetEl.classList.remove('hidden');
  const magStr = target.magnitude != null ? `${target.magnitude}` : '-';
  const sizeStr = target.size_major_arcmin != null ? `${target.size_major_arcmin}'` : '-';
  const raStr = target.ra_deg != null ? `${Number(target.ra_deg).toFixed(2)}°` : '-';
  const decStr = target.dec_deg != null ? `${Number(target.dec_deg).toFixed(2)}°` : '-';
  const constStr = target.constellation || '-';

  const visionBanner = target.vision_pixel
    ? `
      <div class="mono" style="font-size:0.68rem;font-weight:700;color:var(--blue);background:var(--blue-pill);padding:5px 8px;border-radius:8px;margin-bottom:8px;">
        ◎ WCS PIXEL (${Number(target.vision_pixel.x).toFixed(1)}, ${Number(target.vision_pixel.y).toFixed(1)}) · Edge ${Number(target.vision_pixel.distance_to_edge_px).toFixed(1)} px
      </div>
    `
    : `
      <div class="mono" style="font-size:0.67rem;font-weight:600;color:var(--blue);margin-bottom:6px;">
        ASTROMETRY · J2000 (RA ${escapeHtml(raStr)}, Dec ${escapeHtml(decStr)})
      </div>
    `;

  widgetEl.innerHTML = `
    ${visionBanner}
    <table class="astro-mini-grid">
      <thead>
        <tr>
          <th>Visual Mag</th>
          <th>Angular Size</th>
          <th>Constellation</th>
          <th>Chunks</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="active-cell">${escapeHtml(magStr)}</td>
          <td>${escapeHtml(sizeStr)}</td>
          <td>${escapeHtml(constStr)}</td>
          <td>${escapeHtml(String(target.num_chunks || 4))}</td>
        </tr>
      </tbody>
    </table>
  `;

  const badgeClass = target.vision_pixel ? 'vision' : 'corpus-active';
  const badgeLabel = target.vision_pixel
    ? 'WCS IN-FRAME'
    : (target.chunks && target.chunks.length > 0 ? 'OPENNGC + WIKIPEDIA' : 'OPENNGC CATALOG');
  const hierarchyText =
    target.hierarchy ||
    `${target.catalog || 'Catalog'} › ${target.constellation || 'Sky'} › ${(target.object_type || 'object').replace(/_/g, ' ')}`;

  const wikiPage = target.wikipedia_page || target.title || target.doc_id;
  const safeWikiUrl = sanitizeWikipediaUrl(target.wikipedia_url, wikiPage);

  const wikiBannerHtml = `
    <div class="wiki-source-card">
      <div class="wiki-source-info">
        <span class="wiki-source-kicker">WIKIPEDIA ARTICLE SOURCE</span>
        <span class="wiki-source-page" title="${escapeHtml(wikiPage)}">${escapeHtml(wikiPage)}</span>
      </div>
      <a href="${escapeHtml(safeWikiUrl)}" target="_blank" rel="noopener noreferrer" class="wiki-open-btn">
        <span>Wikipedia</span>
        <span>↗</span>
      </a>
    </div>
  `;

  const clausesHtml = formatCatalogDocumentBody(target);
  const sg = target.shooting_guide || {};
  const sgOri = sg.orientation || {};
  const sgApp = sg.appearance || {};
  const sgCam = sg.camera_settings || {};
  const isDso = !String(target.doc_id || '').startsWith('CON_') && !String(target.doc_id || '').startsWith('GUIDE_');

  const shootingGuideHtml =
    isDso && (sgOri.how_to_find || target.framing_advice)
      ? `
      <div class="panel-nota-card shooting-guide-card">
        <div class="panel-nota-title">Shooting &amp; Star-Hopping Guide (${escapeHtml(sgCam.focal_length_mm ? `${Math.round(sgCam.focal_length_mm)}mm ${sgCam.f_ratio || ''} · ${sgCam.sensor_format || 'APS-C'}` : '480mm f/6 APS-C')})</div>
        <div class="sg-section">
          <strong class="sg-kicker">How to Orient &amp; Locate</strong>
          <div>Constellation <strong>${escapeHtml(sgOri.constellation_name || target.constellation || '-')}</strong> (${escapeHtml(sgOri.ra_hms || '')}, ${escapeHtml(sgOri.dec_dms || '')}) · Size: ${escapeHtml(sgOri.size_vs_full_moon || '-')}.</div>
          <div style="margin-top:3px;color:var(--text-secondary)">${escapeHtml(sgOri.how_to_find || '')}</div>
        </div>
        <div class="sg-section">
          <strong class="sg-kicker">Visual &amp; Photographic Appearance</strong>
          <div style="color:var(--text-secondary)">${escapeHtml(sgApp.visual_and_photo_look || '')}</div>
        </div>
        <div class="sg-section">
          <strong class="sg-kicker">Recommended Camera Settings</strong>
          <div>• <strong>Framing:</strong> ${escapeHtml(target.framing_advice || sgCam.fov_arcmin || '-')}</div>
          <div>• <strong>Sub-exposure:</strong> ${escapeHtml(sgCam.recommended_sub_exposure || '-')}</div>
          <div>• <strong>ISO / Gain:</strong> ${escapeHtml(sgCam.recommended_iso_or_gain || '-')}</div>
          <div>• <strong>Filter:</strong> ${escapeHtml(sgCam.filter_recommendation || '-')}</div>
        </div>
      </div>
    `
      : target.framing_advice
      ? `
      <div class="panel-nota-card">
        <div class="panel-nota-title">Optical FOV Framing</div>
        <div>${escapeHtml(target.framing_advice)}</div>
      </div>
    `
      : '';

  const hasChunks = Array.isArray(target.chunks) && target.chunks.length > 0;
  document.getElementById('panel-content').innerHTML = `
    ${wikiBannerHtml}
    <div class="panel-meta-badges">
      <span class="status-badge ${badgeClass}">${escapeHtml(badgeLabel)}</span>
      <span class="docid-chip">${escapeHtml(target.doc_id)}</span>
    </div>
    <div class="panel-hierarchy">${escapeHtml(hierarchyText)}</div>
    ${shootingGuideHtml}
    ${
      hasChunks
        ? `
      <div class="catalog-section-label">
        <span>Reference Notes</span>
        <span>${escapeHtml(target.doc_id)}</span>
      </div>
      <div class="catalog-chunks-list">
        ${clausesHtml}
      </div>
    `
        : ''
    }
  `;
  panel.scrollTop = 0;
}

function closeSourcePanel() {
  const panel = document.getElementById('source-panel');
  if (panel) panel.classList.add('hidden');
  document.querySelectorAll('.src-pill').forEach((p) => p.classList.remove('active'));
}

function renderChunkCard(heading, badge, bodyHtml) {
  return `
    <div class="catalog-chunk-card">
      <div class="catalog-chunk-header">
        <strong class="catalog-chunk-title">${escapeHtml(heading)}</strong>
        <span class="chunk-num-badge" title="${escapeHtml(badge)}">${escapeHtml(badge)}</span>
      </div>
      <div class="catalog-chunk-body">${bodyHtml}</div>
    </div>
  `;
}

function stripChunkHeader(text) {
  // Drop the retrieval-only "[DOC_ID | title | Type … | Aliases …]\nSection: X" prefix of every indexed chunk
  return String(text || '').replace(/^\[[^\]]*\]\s*(?:Section:[^\n]*\n?)?/, '').trim();
}

function formatCatalogDocumentBody(target) {
  if (Array.isArray(target.chunks) && target.chunks.length > 0) {
    return target.chunks
      .map((ch, idx) =>
        renderChunkCard(
          ch.section || `Section ${idx + 1}`,
          ch.chunk_id || `${idx + 1}`,
          decorateAstroInline(stripChunkHeader(ch.text))
        )
      )
      .join('');
  }

  const raw = String(target.full_text || '').trim();
  if (!raw) {
    return `<div class="catalog-chunk-card"><div class="catalog-chunk-body">${escapeHtml(target.title || target.doc_id)}</div></div>`;
  }

  const sections = raw
    .split(/^###?\s+/m)
    .map((s) => s.trim())
    .filter(Boolean);

  return sections
    .slice(0, 4)
    .map((sec, idx) => {
      const lines = sec.split('\n').map((l) => l.trim()).filter(Boolean);
      const heading = (lines[0] || `Section ${idx + 1}`).replace(/^#\s*/, '');
      const bodyText = lines
        .slice(1)
        .filter((l) => !l.startsWith('# '))
        .join(' ')
        .slice(0, 460);
      return renderChunkCard(heading, `§${idx + 1}`, decorateAstroInline(bodyText || heading));
    })
    .join('');
}

// ============================================================================
// Full OpenNGC Deep-Sky Catalog Explorer Modal (13,372 Objects + Guides)
// ============================================================================
const CATALOG_PAGE_SIZE = 60;

async function openCorpusExplorer() {
  const dlg = document.getElementById('corpus-dialog');
  if (!dlg) return;
  dlg.showModal();
  await fetchCatalogPage({ reset: true });
}

function handleCorpusSearchInput() {
  clearTimeout(state.corpusSearchTimer);
  state.corpusSearchTimer = setTimeout(() => {
    fetchCatalogPage({ reset: true });
  }, 160);
}

function setCorpusCatalogFilter(cat) {
  state.corpusFilterCat = cat || 'ALL';
  document.querySelectorAll('#corpus-filter-tabs .corpus-tab').forEach((btn) => {
    const active = btn.dataset.cat === state.corpusFilterCat;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', String(active));
  });
  fetchCatalogPage({ reset: true });
}

async function fetchCatalogPage({ reset = true } = {}) {
  const grid = document.getElementById('corpus-grid');
  const metaEl = document.getElementById('corpus-results-meta');
  const loadMoreWrap = document.getElementById('corpus-load-more-wrap');
  const q = (document.getElementById('corpus-search-input')?.value || '').trim();
  const cat = state.corpusFilterCat || 'ALL';
  const offset = reset ? 0 : state.corpusOffset;

  if (reset && grid && state.corpusItems.length === 0) {
    grid.innerHTML = `<div class="mono" style="color:var(--text-secondary);padding:20px;">Loading OpenNGC catalog...</div>`;
  }

  try {
    const qs = new URLSearchParams({
      q,
      category: cat,
      limit: String(CATALOG_PAGE_SIZE),
      offset: String(offset),
    });
    const res = await fetch(`/api/catalog?${qs.toString()}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const incoming = Array.isArray(data.items) ? data.items : [];

    state.corpusItems = reset ? incoming : [...state.corpusItems, ...incoming];
    state.corpusTotal = Number(data.total || 0);
    state.corpusOffset = state.corpusItems.length;
    if (data.counts) {
      state.corpusCounts = data.counts;
      updateCatalogTabCounts(data.counts, data.total_openngc);
    }

    if (metaEl) {
      metaEl.textContent = q
        ? `Showing ${state.corpusItems.length.toLocaleString()} of ${state.corpusTotal.toLocaleString()} matches for "${q}"`
        : `Showing ${state.corpusItems.length.toLocaleString()} of ${state.corpusTotal.toLocaleString()} objects`;
    }
    if (loadMoreWrap) {
      loadMoreWrap.classList.toggle('hidden', state.corpusItems.length >= state.corpusTotal);
    }
    renderCorpusList();
  } catch (err) {
    console.error('Failed to query OpenNGC catalog:', err);
    if (grid) {
      grid.innerHTML = `<div class="mono" style="color:var(--text-secondary);padding:18px;">Could not load catalog objects.</div>`;
    }
  }
}

async function loadMoreCatalogItems() {
  const btn = document.getElementById('corpus-load-more-btn');
  if (btn) btn.disabled = true;
  await fetchCatalogPage({ reset: false });
  if (btn) btn.disabled = false;
}

function updateCatalogTabCounts(counts, totalOpenngc) {
  const titleEl = document.getElementById('corpus-modal-title');
  if (titleEl && totalOpenngc) {
    titleEl.textContent = `${Number(totalOpenngc).toLocaleString()} Deep-Sky Objects & Guides`;
  }
  const labels = {
    ALL: 'All',
    Messier: 'Messier',
    NGC: 'NGC',
    IC: 'IC',
    Galaxies: 'Galaxies',
    Nebulae: 'Nebulae',
    Clusters: 'Clusters',
    Guides: 'Guides',
  };
  document.querySelectorAll('#corpus-filter-tabs .corpus-tab').forEach((btn) => {
    const key = btn.dataset.cat;
    if (key && labels[key] && counts[key] != null) {
      btn.textContent = `${labels[key]} (${Number(counts[key]).toLocaleString()})`;
    }
  });
}

function renderCorpusList() {
  const grid = document.getElementById('corpus-grid');
  if (!grid) return;
  const q = (document.getElementById('corpus-search-input')?.value || '').trim();
  const items = state.corpusItems || [];

  if (items.length === 0) {
    grid.innerHTML = `<div class="mono" style="color:var(--text-secondary);padding:18px;">No matching objects${q ? ` for "${escapeHtml(q)}"` : ''}.</div>`;
    return;
  }

  grid.innerHTML = items
    .map((item) => {
      const magBadge = item.magnitude != null ? `Mag ${Number(item.magnitude).toFixed(1)}` : item.catalog;
      const sizeBadge = item.size_major_arcmin != null ? ` · ${Number(item.size_major_arcmin).toFixed(1)}'` : '';
      const constBadge = item.constellation ? ` · ${item.constellation}` : '';
      const otype = String(item.object_type || '').replace(/_/g, ' ');
      const coords =
        item.ra_deg != null && item.dec_deg != null
          ? `RA ${Number(item.ra_deg).toFixed(2)}°, Dec ${Number(item.dec_deg).toFixed(2)}°`
          : '';
      const wikiLabel = item.wikipedia_page || item.title || item.doc_id;
      const safeWikiUrl = sanitizeWikipediaUrl(item.wikipedia_url, wikiLabel);
      return `
        <div class="corpus-card">
          <div>
            <div class="corpus-card-top">
              <span class="corpus-doc-id">${escapeHtml(item.doc_id)}</span>
              <span class="corpus-meta-line">${escapeHtml(magBadge)}${escapeHtml(sizeBadge)}${escapeHtml(constBadge)}</span>
            </div>
            <div class="corpus-card-title">${escapeHtml(item.title)}</div>
            <div class="corpus-meta-line" style="margin:3px 0 6px;">${escapeHtml(otype)}${coords ? ` · ${escapeHtml(coords)}` : ''}</div>
            ${item.excerpt ? `<p class="corpus-card-excerpt">${escapeHtml(item.excerpt)}</p>` : ''}
          </div>
          <div class="corpus-card-actions">
            <a
              href="${escapeHtml(safeWikiUrl)}"
              target="_blank"
              rel="noopener noreferrer"
              class="corpus-wiki-link"
              title="Open Wikipedia: ${escapeHtml(wikiLabel)}"
            >
              <span>Wikipedia</span>
              <span>↗</span>
            </a>
            <button
              type="button"
              class="corpus-inspect-btn"
              onclick="inspectFromCorpus('${escapeJsAttr(item.doc_id)}')"
            >
              Inspect
            </button>
          </div>
        </div>
      `;
    })
    .join('');
}

function inspectFromCorpus(docId) {
  const dlg = document.getElementById('corpus-dialog');
  if (dlg && dlg.open) dlg.close();
  openSourcePanel(docId, null);
}

// ============================================================================
// Interactive 60fps Deep-Space Starfield, Nebula & Constellation Canvas
// (With Scotopic Red Night-Vision Tint, Visibility Pause & Reduced Motion)
// ============================================================================
function initSpaceCanvas() {
  const canvas = document.getElementById('space-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  let W = (canvas.width = window.innerWidth);
  let H = (canvas.height = window.innerHeight);

  // Realistic stellar spectral palette vs Scotopic Red Night-Vision palette
  const SPECTRAL_COLORS = ['#93c5fd', '#e0f2fe', '#f8fafc', '#fef08a', '#fed7aa'];
  const RED_NIGHT_COLORS = ['#ff3b30', '#ff594f', '#d93228', '#b8251c', '#ff6b4a'];
  const NUM_STARS = 340;
  const stars = Array.from({ length: NUM_STARS }, () => {
    const layer = Math.random() < 0.15 ? 3 : Math.random() < 0.45 ? 2 : 1;
    const colorIdx = Math.floor(Math.random() * SPECTRAL_COLORS.length);
    return {
      x: Math.random() * W,
      y: Math.random() * H,
      r: layer === 3 ? 1.5 + Math.random() * 1.1 : layer === 2 ? 0.9 + Math.random() * 0.6 : 0.45 + Math.random() * 0.4,
      colorIdx,
      alpha: 0.35 + Math.random() * 0.65,
      twinkleSpeed: 0.008 + Math.random() * 0.025,
      twinklePhase: Math.random() * Math.PI * 2,
      layer,
      vx: (Math.random() - 0.5) * 0.06 * layer,
      vy: -0.04 * layer,
    };
  });

  let mouseX = W * 0.5;
  let mouseY = H * 0.5;
  let targetMouseX = mouseX;
  let targetMouseY = mouseY;

  window.addEventListener('mousemove', (e) => {
    targetMouseX = e.clientX;
    targetMouseY = e.clientY;
  });

  let shootingStar = null;
  function maybeSpawnShootingStar() {
    if (!shootingStar && Math.random() < 0.004) {
      shootingStar = {
        x: Math.random() * W * 0.8 + W * 0.1,
        y: Math.random() * H * 0.35,
        vx: 7 + Math.random() * 5,
        vy: 3.5 + Math.random() * 3,
        len: 75 + Math.random() * 45,
        life: 1.0,
      };
    }
  }

  const reducedMotionMql = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
  let rafHandle = null;

  function drawScene(isStaticReducedMotion) {
    ctx.clearRect(0, 0, W, H);
    const isRedNight = document.documentElement.classList.contains('red-night');
    const palette = isRedNight ? RED_NIGHT_COLORS : SPECTRAL_COLORS;
    const isWarping = !isStaticReducedMotion && document.body.classList.contains('is-thinking');
    const speedMult = isWarping ? 12.0 : 1.0;

    if (!isStaticReducedMotion) {
      mouseX += (targetMouseX - mouseX) * 0.04;
      mouseY += (targetMouseY - mouseY) * 0.04;
    }
    const parallaxX = isStaticReducedMotion ? 0 : (mouseX - W * 0.5) * 0.018;
    const parallaxY = isStaticReducedMotion ? 0 : (mouseY - H * 0.5) * 0.018;

    const brightStars = [];

    for (let i = 0; i < stars.length; i++) {
      const s = stars[i];
      if (!isStaticReducedMotion) {
        s.twinklePhase += s.twinkleSpeed;
        s.x += s.vx * speedMult;
        s.y += s.vy * speedMult;

        if (s.x < 0) s.x += W;
        if (s.x > W) s.x -= W;
        if (s.y < 0) s.y += H;
        if (s.y > H) s.y -= H;
      }

      const px = (s.x + parallaxX * s.layer + W) % W;
      const py = (s.y + parallaxY * s.layer + H) % H;
      const twinkle = isStaticReducedMotion ? 0.85 : 0.65 + 0.35 * Math.sin(s.twinklePhase);
      const a = Math.min(1, s.alpha * twinkle * (isRedNight ? 0.88 : 1.0));
      const starColor = palette[s.colorIdx % palette.length];

      if (s.layer === 3) {
        brightStars.push({ px, py });
      }

      ctx.save();
      ctx.globalAlpha = a;
      ctx.fillStyle = starColor;
      ctx.beginPath();
      if (isWarping && s.layer >= 2) {
        ctx.strokeStyle = starColor;
        ctx.lineWidth = s.r * 0.95;
        ctx.moveTo(px, py);
        ctx.lineTo(px - s.vx * 18, py - s.vy * 28);
        ctx.stroke();
      } else {
        ctx.arc(px, py, s.r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Draw subtle astronomical constellation lines between nearby bright stars
    ctx.save();
    ctx.strokeStyle = isRedNight ? 'rgba(255, 59, 48, 0.14)' : 'rgba(56, 189, 248, 0.11)';
    ctx.lineWidth = 0.75;
    for (let i = 0; i < brightStars.length; i++) {
      for (let j = i + 1; j < brightStars.length; j++) {
        const dx = brightStars[i].px - brightStars[j].px;
        const dy = brightStars[i].py - brightStars[j].py;
        const dist = Math.hypot(dx, dy);
        if (dist < 135) {
          ctx.globalAlpha = (1 - dist / 135) * 0.22;
          ctx.beginPath();
          ctx.moveTo(brightStars[i].px, brightStars[i].py);
          ctx.lineTo(brightStars[j].px, brightStars[j].py);
          ctx.stroke();
        }
      }
    }
    ctx.restore();

    if (!isStaticReducedMotion) {
      maybeSpawnShootingStar();
      if (shootingStar) {
        ctx.save();
        const grad = ctx.createLinearGradient(
          shootingStar.x,
          shootingStar.y,
          shootingStar.x - shootingStar.vx * 8,
          shootingStar.y - shootingStar.vy * 8
        );
        if (isRedNight) {
          grad.addColorStop(0, `rgba(255, 89, 79, ${shootingStar.life})`);
          grad.addColorStop(1, 'rgba(255, 59, 48, 0)');
        } else {
          grad.addColorStop(0, `rgba(224, 242, 254, ${shootingStar.life})`);
          grad.addColorStop(1, 'rgba(56, 189, 248, 0)');
        }
        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(shootingStar.x, shootingStar.y);
        ctx.lineTo(shootingStar.x - shootingStar.vx * 8, shootingStar.y - shootingStar.vy * 8);
        ctx.stroke();
        ctx.restore();

        shootingStar.x += shootingStar.vx;
        shootingStar.y += shootingStar.vy;
        shootingStar.life -= 0.028;
        if (shootingStar.life <= 0 || shootingStar.x > W || shootingStar.y > H) {
          shootingStar = null;
        }
      }
    } else {
      shootingStar = null;
    }
  }

  function frame() {
    rafHandle = null;
    if (document.hidden) {
      return;
    }
    if (reducedMotionMql && reducedMotionMql.matches) {
      drawScene(true);
      return;
    }
    drawScene(false);
    rafHandle = requestAnimationFrame(frame);
  }

  function startOrRefreshLoop() {
    if (document.hidden) {
      if (rafHandle != null) {
        cancelAnimationFrame(rafHandle);
        rafHandle = null;
      }
      return;
    }
    if (reducedMotionMql && reducedMotionMql.matches) {
      if (rafHandle != null) {
        cancelAnimationFrame(rafHandle);
        rafHandle = null;
      }
      drawScene(true);
      return;
    }
    if (rafHandle == null) {
      rafHandle = requestAnimationFrame(frame);
    }
  }

  window.addEventListener('resize', () => {
    W = canvas.width = window.innerWidth;
    H = canvas.height = window.innerHeight;
    if (reducedMotionMql && reducedMotionMql.matches && !document.hidden) {
      drawScene(true);
    }
  });

  document.addEventListener('visibilitychange', () => {
    startOrRefreshLoop();
  });

  if (reducedMotionMql && typeof reducedMotionMql.addEventListener === 'function') {
    reducedMotionMql.addEventListener('change', () => startOrRefreshLoop());
  }

  state._redrawSpaceCanvas = () => {
    if (reducedMotionMql && reducedMotionMql.matches && !document.hidden) {
      drawScene(true);
    }
  };

  startOrRefreshLoop();
}

function decorateAstroInline(text) {
  let html = escapeHtml(text);
  // Highlight catalog IDs (M31, NGC 224, IC 434, C14)
  html = html.replace(
    /\b(M\s?\d{1,3}|NGC\s?\d{1,4}|IC\s?\d{1,4}|C\s?\d{1,3}|Caldwell\s+\d{1,3}|Messier\s+\d{1,3})\b/g,
    '<span class="astro-highlight-ref">$1</span>'
  );
  // Highlight magnitudes, arcminutes, degrees, and focal lengths
  html = html.replace(
    /\b(\d+(?:\.\d+)?\s*(?:arcmin|'|°|mm|mag|light-years))\b/gi,
    '<span class="astro-highlight-num">$1</span>'
  );
  return html;
}

function shortTitle(title) {
  const s = String(title || '');
  return s.replace(/\s*\(.*?\)\s*/g, '').trim() || s;
}

function sanitizeImageDataUrl(url) {
  const raw = String(url ?? '').trim();
  if (!raw) return '';
  return /^data:image\/(?:png|jpeg);base64,[A-Za-z0-9+/=\s]+$/.test(raw) ? raw : '';
}

function sanitizeHttpUrl(url) {
  const raw = String(url ?? '').trim();
  if (!raw) return '';
  try {
    const parsed = new URL(raw);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.href;
    }
  } catch (e) {
    return '';
  }
  return '';
}

function sanitizeWikipediaUrl(url, fallbackPage = '') {
  const raw = String(url ?? '').trim();
  if (raw) {
    try {
      const parsed = new URL(raw);
      const host = parsed.hostname.toLowerCase();
      if (parsed.protocol === 'https:' && (host === 'wikipedia.org' || host.endsWith('.wikipedia.org'))) {
        return parsed.href;
      }
    } catch (e) {
      // fall through to safe Wikipedia fallback URL
    }
  }
  const slug = encodeURIComponent(String(fallbackPage || 'Astronomy').trim().replace(/\s+/g, '_'));
  return `https://en.wikipedia.org/wiki/${slug}`;
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

// For values placed inside a quoted JS string of an inline handler (onclick="fn('...')").
// The browser HTML-decodes the attribute before running it as JS, so `escapeHtml` alone
// would let a quote in the value end the string: the JS escaping has to come first.
function escapeJsAttr(val) {
  return escapeHtml(
    String(val ?? '')
      .replace(/\\/g, '\\\\')
      .replace(/'/g, "\\'")
      .replace(/\r?\n/g, ' ')
  );
}

async function _downloadFromPost(url, payload, fallbackFilename) {
  const resp = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    const errBody = await resp.json().catch(() => ({}));
    throw new Error(formatBackendErrorDetail(errBody, resp.status));
  }
  const blob = await resp.blob();
  const disp = resp.headers.get('Content-Disposition') || '';
  const match = disp.match(/filename="([^"]+)"/i);
  const filename = match ? match[1] : fallbackFilename;
  const href = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = href;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(href), 1500);
}

async function exportSessionPlan(turnIdx, format = 'ics') {
  const turn = state.activeTurns[turnIdx] || state.currentTrace;
  if (!turn) return;
  const night = turn.night || {};
  const intent = turn.intent || {};
  const rawDate = String(intent.target_date || night.date || '').slice(0, 10);
  const fmt = format === 'csv' ? 'csv' : format === 'stellarium' ? 'stellarium' : 'ics';
  const payload = {
    format: fmt,
    obs_date: /^\d{4}-\d{2}-\d{2}$/.test(rawDate) ? rawDate : null,
    location_name: intent.location_name || night.location_name || 'Observation Site',
    timezone: night.timezone || null,
    night,
    weather: turn.weather || {},
    plan: (turn.answer && Array.isArray(turn.answer.plan) ? turn.answer.plan : []).map((p) => {
      const alt = p.altitude_deg != null && p.altitude_deg !== '' ? Number(p.altitude_deg) : NaN;
      return {
        object_id: String(p.object_id || ''),
        name: String(p.name || ''),
        start: String(p.start || ''),
        end: String(p.end || ''),
        altitude_deg: Number.isFinite(alt) && alt >= 0 && alt <= 90 ? alt : null,
        direction: String(p.direction || ''),
        imaging_notes: p.imaging_notes ? String(p.imaging_notes) : null,
      };
    }),
  };
  try {
    const ext = fmt === 'stellarium' ? 'json' : fmt;
    await _downloadFromPost(
      '/api/export/session',
      payload,
      `astropilote_session.${ext}`
    );
  } catch (err) {
    console.error('Session export failed:', err);
  }
}

