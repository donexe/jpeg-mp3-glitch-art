/* MP3 Glitch — интерфейс веб-версии.

   Логика повторяет настольную программу (gui.py):
     • превью считается на уменьшенной копии, экспорт — на полном кадре;
     • пока тянут ползунок, пересчёт не запускается — ждём отпускания;
     • после установки параметра снимается подсветка пресета;
     • зависимые ручки гаснут, пока их эффект выключен.

   Движок живёт в воркере (worker.js): Pyodide + ffmpeg.wasm. Обмен
   сообщениями — через класс Engine. Кадры едут бинарником, без base64. */

import { SECTIONS, GROUP_COLORS } from './controls.js';

const PREVIEW_SIDE = 900;
const PREVIEW_QUALITY = 0.92;
const DEBOUNCE_MS = 260;
const STORAGE_PRESETS = 'mg.presets.v1';
const STORAGE_LAST = 'mg.last.v1';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

/* ------------------------------------------------------------ утилиты --- */

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function fmtValue(v, item) {
  if (item.fmt === 'db') return (v > 0 ? '+' : '') + Math.round(v) + ' дБ';
  if (item.fmt === 'plus') return (v > 0 ? '+' : '') + Math.round(v);
  const dec = item.dec || 0;
  return dec ? Number(v).toFixed(dec) : String(Math.round(v));
}

function fmtBytes(n) {
  if (!n) return '—';
  if (n < 1024) return n + ' Б';
  if (n < 1024 * 1024) return Math.round(n / 1024) + ' КБ';
  return (n / (1024 * 1024)).toFixed(1) + ' МБ';
}

function toast(text, kind = '', ms = 2600) {
  const host = $('#toasts');
  const el = document.createElement('div');
  el.className = 'toast' + (kind ? ' is-' + kind : '');
  el.textContent = text;
  host.appendChild(el);
  setTimeout(() => {
    el.classList.add('is-out');
    setTimeout(() => el.remove(), 220);
  }, ms);
}

/* ============================================================== движок === */

class Engine {
  constructor() {
    this.worker = null;
    this.seq = 0;
    this.pending = new Map();
    this.onLog = null;
    this.onReady = null;
    this.onError = null;
    this.ready = false;
  }

  start() {
    return new Promise((resolve, reject) => {
      this.readyResolve = resolve;
      this.readyReject = reject;
      try {
        this.worker = new Worker('./worker.js', { type: 'module' });
      } catch (err) {
        reject(new Error('не удалось запустить воркер: ' + err.message));
        return;
      }
      this.worker.onerror = (e) => {
        const msg = (e && e.message) || 'ошибка воркера';
        this.fail('worker: ' + msg);
      };
      this.worker.onmessage = (ev) => this.handle(ev.data);
      this.send({ type: 'init' });
    });
  }

  fail(message) {
    if (this.readyReject) this.readyReject(new Error(message));
    for (const [, p] of this.pending) p.reject(new Error(message));
    this.pending.clear();
    if (this.onError) this.onError(message);
  }

  send(msg) {
    this.worker.postMessage(msg);
  }

  request(msg, transfer) {
    return new Promise((resolve, reject) => {
      const id = ++this.seq;
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...msg, id }, transfer || []);
    });
  }

  handle(msg) {
    if (msg.type === 'log') { if (this.onLog) this.onLog(msg.text); return; }
    if (msg.type === 'ready') {
      this.ready = true;
      this.info = JSON.parse(msg.info);
      if (this.onReady) this.onReady(this.info);
      if (this.readyResolve) this.readyResolve(this.info);
      return;
    }
    if (msg.type === 'error') {
      if (msg.id && this.pending.has(msg.id)) {
        const p = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        p.reject(new Error(msg.message));
      } else {
        this.fail(msg.message);
      }
      return;
    }
    if (msg.type === 'result') {
      const p = this.pending.get(msg.id);
      if (!p) return;
      this.pending.delete(msg.id);
      p.resolve(msg.value);
    }
  }

  putFile(name, bytes) {
    return this.request({ type: 'file', name, bytes }, [bytes.buffer]);
  }

  call(fn, arg) {
    return this.request({ type: 'call', fn, arg });
  }

  async read(name) {
    return this.request({ type: 'read', name });
  }
}

/* ============================================================== состояние */

const state = {
  info: null,
  values: {},            // ключ Params -> значение в единицах интерфейса
  activePreset: null,    // имя встроенного пресета
  activeUser: null,      // имя пользовательского
  userPresets: [],       // [{name, params}]
  hasImage: false,
  compare: false,
  zoom: 'fit',
  dragging: false,
  busy: false,
  pendingRun: false,
  showOriginal: false,
};

const engine = new Engine();

/* =========================================================== построение UI */

function buildSections() {
  const host = $('#controls');
  host.textContent = '';

  for (const def of SECTIONS) {
    if (def.type === 'label') {
      const el = document.createElement('div');
      el.className = 'divider-label';
      el.textContent = def.text;
      host.appendChild(el);
      continue;
    }

    if (def.presets) { buildPresetsSection(host, def); continue; }

    const sec = document.createElement('section');
    sec.className = 'sec';
    sec.dataset.open = def.open ? '1' : '0';
    sec.dataset.sec = def.id;

    const head = document.createElement('button');
    head.type = 'button';
    head.className = 'sec-head';
    head.setAttribute('aria-expanded', def.open ? 'true' : 'false');
    head.innerHTML = `
      <span class="sec-arrow" aria-hidden="true"></span>
      <span class="sec-tick" aria-hidden="true"></span>
      <span class="sec-title"></span>
      ${def.sub ? '<span class="sec-sub"></span>' : ''}
      <span class="sec-meta"></span>`;
    $('.sec-title', head).textContent = def.title;
    if (def.sub) $('.sec-sub', head).textContent = def.sub;
    $('.sec-tick', head).style.setProperty('--tick', GROUP_COLORS[def.group] || 'var(--dim)');
    head.addEventListener('click', () => toggleSection(sec, head));

    const body = document.createElement('div');
    body.className = 'sec-body';

    for (const item of def.items || []) {
      const el = buildItem(item);
      if (el) body.appendChild(el);
    }

    sec.append(head, body);
    host.appendChild(sec);
  }
}

function toggleSection(sec, head) {
  const open = sec.dataset.open !== '1';
  sec.dataset.open = open ? '1' : '0';
  head.setAttribute('aria-expanded', String(open));
  try {
    const saved = JSON.parse(localStorage.getItem('mg.sections') || '{}');
    saved[sec.dataset.sec] = open;
    localStorage.setItem('mg.sections', JSON.stringify(saved));
  } catch (e) { /* приватный режим */ }
}

function buildItem(item) {
  if (item.type === 'note') {
    const p = document.createElement('p');
    p.className = 'note';
    p.textContent = item.text;
    return p;
  }

  if (item.type === 'slider') {
    const wrap = document.createElement('div');
    wrap.className = 'slider';
    wrap.dataset.key = item.key;

    const head = document.createElement('div');
    head.className = 'slider-head';
    const label = document.createElement('label');
    label.className = 'slider-label';
    label.textContent = item.label;
    const val = document.createElement('span');
    val.className = 'slider-val';
    head.append(label, val);

    const input = document.createElement('input');
    input.type = 'range';
    input.min = item.min;
    input.max = item.max;
    input.step = item.step;
    input.id = 'f-' + item.key;
    input.setAttribute('aria-label', item.label);
    label.htmlFor = input.id;

    if (item.hint) {
      const hint = document.createElement('p');
      hint.className = 'slider-hint';
      hint.id = input.id + '-hint';
      hint.textContent = item.hint;
      input.setAttribute('aria-describedby', hint.id);
      wrap.append(head, input, hint);
    } else {
      wrap.append(head, input);
    }

    wrap._item = item;
    wrap._input = input;
    wrap._val = val;

    input.addEventListener('pointerdown', () => { state.dragging = true; });
    const release = () => {
      if (!state.dragging) return;
      state.dragging = false;
      schedulePreview(0);
    };
    input.addEventListener('pointerup', release);
    input.addEventListener('pointercancel', release);
    input.addEventListener('change', release);

    input.addEventListener('input', () => {
      setValue(item.key, parseFloat(input.value), { fromInput: true });
    });
    input.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'ArrowUp' || e.key === 'ArrowDown' || e.key === 'Home' || e.key === 'End' || e.key === 'PageUp' || e.key === 'PageDown') {
        clearTimeout(input._kd);
        input._kd = setTimeout(() => schedulePreview(0), 220);
      }
    });

    return wrap;
  }

  if (item.type === 'select') {
    const row = document.createElement('div');
    row.className = 'field';
    row.dataset.key = item.key;
    const label = document.createElement('label');
    label.className = 'field-label';
    label.textContent = item.label;
    const sel = document.createElement('select');
    sel.id = 'f-' + item.key;
    sel.setAttribute('aria-label', item.label);
    label.htmlFor = sel.id;
    row.append(label, sel);
    row._item = item;
    row._input = sel;

    sel.addEventListener('change', () => {
      const raw = sel.value;
      let value = raw;
      if (item.numeric) value = Number(raw);
      else if (item.options === 'layouts' || item.options === 'modes' || item.options === 'routes') {
        value = raw === '' ? (item.emptyOption ? '' : null) : raw;
      }
      setValue(item.key, value, { fromInput: true });
    });
    return row;
  }

  if (item.type === 'check') {
    const label = document.createElement('label');
    label.className = 'check';
    label.dataset.key = item.key;
    const input = document.createElement('input');
    input.type = 'checkbox';
    const box = document.createElement('span');
    box.className = 'box';
    const text = document.createElement('span');
    text.textContent = item.label;
    label.append(input, box, text);
    label._item = item;
    label._input = input;
    input.addEventListener('change', () => setValue(item.key, input.checked, { fromInput: true }));
    return label;
  }

  return null;
}

function fillOptions() {
  const info = state.info;
  const table = {
    modes: Object.entries(info.modes).map(([value, label]) => ({ value, label })),
    layouts: Object.entries(info.layouts).map(([value, label]) => ({ value, label })),
    routes: Object.entries(info.routes).map(([value, label]) => ({ value, label })),
    subsamplings: Object.entries(info.subsamplings).map(([value, label]) => ({ value: Number(value), label })),
  };

  for (const row of $$('.field')) {
    const item = row._item;
    const sel = row._input;
    let opts = item.options;
    if (typeof opts === 'string') opts = table[opts] || [];
    sel.textContent = '';
    if (item.emptyOption) {
      const o = document.createElement('option');
      o.value = '';
      o.textContent = item.emptyOption;
      sel.appendChild(o);
    }
    for (const o of opts) {
      const el = document.createElement('option');
      el.value = String(o.value);
      el.textContent = o.label;
      sel.appendChild(el);
    }
  }
}

/* -------------------------------------------------------------- диалог --- */

let modalResolve = null;

function ask({ title, text = '', value = '', okText = 'Сохранить', input = true }) {
  return new Promise((resolve) => {
    modalResolve = resolve;
    $('#modal-title').textContent = title;
    $('#modal-text').textContent = text;
    const field = $('#modal-input');
    field.hidden = !input;
    field.value = value;
    $('#modal-ok').textContent = okText;
    $('#modal').hidden = false;
    if (input) {
      setTimeout(() => { field.focus(); field.select(); }, 0);
    } else {
      setTimeout(() => $('#modal-ok').focus(), 0);
    }
  });
}

function closeModal(result) {
  const box = $('#modal');
  if (box.hidden) return;
  box.hidden = true;
  const done = modalResolve;
  modalResolve = null;
  if (done) done(result);
}

/* ------------------------------------------------------------- пресеты --- */

function buildPresetsSection(host, def) {
  const sec = document.createElement('section');
  sec.className = 'sec sec-presets';
  sec.dataset.open = '1';
  sec.dataset.sec = 'presets';

  const head = document.createElement('button');
  head.type = 'button';
  head.className = 'sec-head';
  head.setAttribute('aria-expanded', 'true');
  head.innerHTML = `
    <span class="sec-arrow" aria-hidden="true"></span>
    <span class="sec-tick" aria-hidden="true" style="--tick:${GROUP_COLORS.stream}"></span>
    <span class="sec-title">Пресеты</span>
    <span class="sec-meta" id="preset-count"></span>`;
  head.addEventListener('click', () => toggleSection(sec, head));

  const body = document.createElement('div');
  body.className = 'sec-body';
  body.innerHTML = `
    <div class="presets" id="presets" role="group" aria-label="Встроенные пресеты"></div>
    <div class="row-2">
      <button class="btn btn-sm" id="btn-preset-save" type="button">Сохранить пресет</button>
      <button class="btn btn-sm" id="btn-preset-import2" type="button">Загрузить пресет</button>
    </div>
    <p class="hint" id="hint-user"></p>
    <div class="user-presets" id="user-presets" role="group" aria-label="Мои пресеты"></div>`;

  sec.append(head, body);
  host.appendChild(sec);

  const grid = $('#presets', body);
  const names = Object.keys(state.info.presets);
  for (const name of names) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'preset';
    b.textContent = name;
    b.dataset.preset = name;
    b.title = name;
    b.addEventListener('click', () => applyPreset(name));
    grid.appendChild(b);
  }
  $('#preset-count').textContent = names.length;

  $('#btn-preset-save', body).addEventListener('click', saveUserPreset);
  $('#btn-preset-import2', body).addEventListener('click', () => $('#preset-file').click());
  $('#btn-preset-import').addEventListener('click', () => $('#preset-file').click());
  renderUserPresets();
}

function renderUserPresets() {
  const host = $('#user-presets');
  if (!host) return;
  host.textContent = '';
  const hint = $('#hint-user');

  if (!state.userPresets.length) {
    hint.textContent = 'Свои пресеты появятся здесь. Настройте ползунки и нажмите «Сохранить пресет» — файл ляжет в браузер, его можно будет скачать и отдать другому.';
    hint.hidden = false;
    return;
  }
  hint.hidden = true;

  const head = document.createElement('div');
  head.className = 'user-head';
  head.textContent = 'Мои пресеты';
  host.appendChild(head);

  state.userPresets.forEach((preset, idx) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'preset';
    b.textContent = preset.name;
    b.title = preset.name;
    b.dataset.user = preset.name;
    const x = document.createElement('span');
    x.className = 'preset-x';
    x.setAttribute('role', 'button');
    x.setAttribute('aria-label', 'Удалить пресет ' + preset.name);
    x.textContent = '×';
    x.addEventListener('click', (e) => {
      e.stopPropagation();
      deleteUserPreset(idx);
    });
    b.appendChild(x);
    b.addEventListener('click', () => applyUserPreset(idx));
    host.appendChild(b);
  });
}

function highlightPreset(name) {
  for (const b of $$('.preset[data-preset]')) {
    const on = b.dataset.preset === name;
    b.classList.toggle('is-on', on);
    b.setAttribute('aria-pressed', String(on));
  }
  if (name) state.activeUser = null;
  for (const b of $$('.preset[data-user]')) {
    const on = b.dataset.user === name;
    b.classList.toggle('is-on', on);
    b.setAttribute('aria-pressed', String(on));
  }
  state.activePreset = name;
}

function clearHighlight() {
  highlightPreset(null);
}

/* ----------------------------------------------------------- значения --- */

function setValue(key, value, opts = {}) {
  const item = findItem(key);
  state.values[key] = value;
  syncControl(key);

  if (opts.fromInput) {
    if (!opts.keepPreset) clearHighlight();
    depsChanged(key);
    if (!state.dragging) schedulePreview(DEBOUNCE_MS);
  }
  if (key === 'sample_rate' || key === 'vbr') adjustBitrate();
}

function findItem(key) {
  for (const sec of SECTIONS) {
    for (const item of sec.items || []) {
      if (item.key === key) return item;
    }
  }
  return null;
}

function syncControl(key) {
  const item = findItem(key);
  if (!item) return;
  const host = $(`[data-key="${key}"]`);
  if (!host) return;
  const v = state.values[key];

  if (item.type === 'slider') {
    const input = host._input;
    const raw = Number(v);
    input.value = raw;
    host._val.textContent = fmtValue(v, item);
    const pct = ((raw - item.min) / (item.max - item.min)) * 100;
    input.style.setProperty('--pct', clamp(pct, 0, 100) + '%');
  } else if (item.type === 'select') {
    host._input.value = v === null || v === undefined ? '' : String(v);
  } else if (item.type === 'check') {
    host._input.checked = !!v;
  }
}

function readControls() {
  const out = {};
  for (const sec of SECTIONS) {
    for (const item of sec.items || []) {
      if (!item.key) continue;
      out[item.key] = state.values[item.key];
    }
  }
  return out;
}

/* ---------------------------------------------------- зависимые ручки --- */

function depsChanged() {
  for (const sec of SECTIONS) {
    for (const item of sec.items || []) {
      if (!item.key || !item.dep) continue;
      const host = $(`[data-key="${item.key}"]`);
      if (!host) continue;
      const active = isDepActive(item.dep);
      host.classList.toggle('is-off', !active);
    }
  }
  for (const sec of SECTIONS) {
    if (!sec.id || sec.presets) continue;
    const el = document.querySelector(`.sec[data-sec="${sec.id}"]`);
    if (!el) continue;
    const meta = $('.sec-meta', el);
    if (!meta) continue;
    const changed = (sec.items || []).filter(it => it.key && !isDefault(it));
    meta.textContent = changed.length ? String(changed.length) : '';
    meta.classList.toggle('is-on', changed.length > 0);
  }
}

function isDefault(item) {
  const d = state.info.defaults[item.key];
  const v = state.values[item.key];
  const a = item.unitScale ? v / item.unitScale : v;
  if (typeof d === 'number' && typeof a === 'number') return Math.abs(a - d) < 1e-6;
  return String(a) === String(d);
}

function isDepActive(dep) {
  if (Array.isArray(dep)) {
    const [key, target, op] = dep;
    const v = state.values[key];
    if (op === '>=') return Number(v) >= target;
    return v === target;
  }
  const v = state.values[dep];
  return typeof v === 'boolean' ? v : Number(v) > 0.0001;
}

function adjustBitrate() {
  const sr = Number(state.values.sample_rate);
  const table = state.info.bitrates[String(sr)];
  if (!table) return;
  if (state.values.vbr) return;
  const cur = Number(state.values.bitrate);
  if (!table.includes(cur)) {
    const near = table.reduce((a, b) => Math.abs(b - cur) < Math.abs(a - cur) ? b : a, table[0]);
    state.values.bitrate = near;
    syncControl('bitrate');
  }
}

/* ------------------------------------------------ применение параметров --- */

/* Пресет — это словарь части параметров поверх ЗНАЧЕНИЙ ПО УМОЛЧАНИЮ,
   как в настольной программе: {**Params(), **preset}. Не «поверх текущих
   ползунков»: иначе эффекты прошлого пресета остались бы включёнными и
   наложились бы на новый. */
function presetBase() {
  const defaults = state.info.defaults;
  const base = {};
  for (const sec of SECTIONS) {
    for (const item of sec.items || []) {
      if (!item.key) continue;
      if (defaults[item.key] !== undefined) base[item.key] = defaults[item.key];
    }
  }
  return base;
}

function applyParams(dict, { keepHighlight = false } = {}) {
  const merged = { ...presetBase(), ...(dict || {}) };
  for (const sec of SECTIONS) {
    for (const item of sec.items || []) {
      if (!item.key) continue;
      if (merged[item.key] === undefined) continue;
      state.values[item.key] = item.unitScale ? merged[item.key] * item.unitScale : merged[item.key];
      syncControl(item.key);
    }
  }
  adjustBitrate();
  depsChanged();
  if (!keepHighlight) clearHighlight();
}

function applyPreset(name) {
  const preset = state.info.presets[name];
  if (!preset) return;
  applyParams(preset, { keepHighlight: true });
  highlightPreset(name);
  state.activeUser = null;
  schedulePreview(0);
}

function applyUserPreset(idx) {
  const preset = state.userPresets[idx];
  if (!preset) return;
  applyParams(preset.params);
  highlightPreset(preset.name);
  state.activeUser = preset.name;
  schedulePreview(0);
}

/* --------------------------------------------- свои пресеты (.json) --- */
function loadUserPresets() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_PRESETS) || '[]');
    if (Array.isArray(raw)) state.userPresets = raw.filter(p => p && p.name && p.params);
  } catch (e) { state.userPresets = []; }
}

function storeUserPresets() {
  try {
    localStorage.setItem(STORAGE_PRESETS, JSON.stringify(state.userPresets));
  } catch (e) {
    toast('Браузер не дал сохранить пресет: хранилище переполнено', 'err');
  }
}

function presetPayload(name) {
  return {
    format: 'mp3glitch-preset',
    version: 1,
    name,
    created: new Date().toISOString().slice(0, 19),
    params: currentSpec(),
  };
}

async function saveUserPreset() {
  const name = (await ask({
    title: 'Сохранить пресет',
    text: 'Пресет ляжет в браузер и скачается файлом .json — его можно отдать другому.',
    value: 'Мой пресет',
  }) || '').trim();
  if (!name) return;
  const existing = state.userPresets.findIndex(p => p.name === name);
  if (existing >= 0) {
    const ok = await ask({
      title: 'Заменить пресет?',
      text: `Пресет «${name}» уже есть. Заменить его новым?`,
      okText: 'Заменить', input: false,
    });
    if (!ok) return;
    state.userPresets[existing] = { name, params: currentSpec() };
  } else {
    state.userPresets.push({ name, params: currentSpec() });
  }
  storeUserPresets();
  renderUserPresets();
  highlightPreset(name);
  state.activeUser = name;
  // файл сразу отдаём скачать: так его можно передать другому
  const blob = new Blob([JSON.stringify(presetPayload(name), null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_') + '.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  toast('Пресет сохранён и скачан как .json', 'ok');
}

async function deleteUserPreset(idx) {
  const preset = state.userPresets[idx];
  if (!preset) return;
  const ok = await ask({
    title: 'Удалить пресет?',
    text: `Пресет «${preset.name}» будет удалён из браузера.`,
    okText: 'Удалить', input: false,
  });
  if (!ok) return;
  state.userPresets.splice(idx, 1);
  storeUserPresets();
  renderUserPresets();
  if (state.activeUser === preset.name) clearHighlight();
  toast('Пресет удалён');
}

function importPresetFile(file) {
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const meta = JSON.parse(String(reader.result));
      const raw = meta && typeof meta.params === 'object' && meta.params ? meta.params : meta;
      if (!raw || typeof raw !== 'object') throw new Error('в файле нет параметров');
      // как presets.load_preset: чужие ключи игнорируются, остальное — из умолчаний
      const known = state.info.defaults;
      const params = {};
      for (const k of Object.keys(known)) {
        if (raw[k] !== undefined) params[k] = raw[k];
      }
      applyParams(params);
      const name = (meta && typeof meta.name === 'string' && meta.name) || file.name.replace(/\.json$/i, '');
      if (meta && typeof meta.name === 'string' && meta.name) {
        // пришедший извне пресет кладём и в «свои»; карта полная (умолчания + файл)
        const idx = state.userPresets.findIndex(p => p.name === name);
        const item = { name, params: currentSpec() };
        if (idx >= 0) state.userPresets[idx] = item; else state.userPresets.push(item);
        storeUserPresets();
        renderUserPresets();
        highlightPreset(name);
        state.activeUser = name;
      }
      schedulePreview(0);
      toast('Пресет загружен: ' + name, 'ok');
    } catch (err) {
      toast('Не удалось загрузить пресет: ' + err.message, 'err', 4000);
    }
  };
  reader.onerror = () => toast('Не удалось прочитать файл', 'err');
  reader.readAsText(file);
}

/* ============================================================ превью ====== */

let previewTimer = null;
let previewSeq = 0;

function schedulePreview(delay = DEBOUNCE_MS) {
  if (!state.hasImage || !engine.ready) { state.pendingRun = true; return; }
  clearTimeout(previewTimer);
  previewTimer = setTimeout(() => runPreview(), delay);
}

async function runPreview() {
  if (!state.hasImage || !engine.ready) return;
  if (state.dragging) return;

  const seq = ++previewSeq;
  state.busy = true;
  document.body.classList.add('busy');
  setStatus('считаю превью…');

  try {
    const specs = JSON.stringify(currentSpec());
    const res = JSON.parse(await engine.call('preview', specs));
    if (seq !== previewSeq) return;   // пришёл устаревший результат
    const bytes = await engine.read('result.bin');
    drawFrame(bytes, res.w, res.h);
    state.busy = false;
    document.body.classList.remove('busy');
    updateInfo(res);
    const warn = res.warns && res.warns.length ? ' · ' + res.warns.join('; ') : '';
    setStatus(`готово · превью ${res.w}×${res.h} за ${res.ms} мс${warn}`, warn ? 'warn' : 'ok');
    $('#btn-export').disabled = false;
  } catch (err) {
    if (seq !== previewSeq) return;
    state.busy = false;
    document.body.classList.remove('busy');
    showError(err);
  }
}

function showError(err) {
  const text = String(err && err.message || err);
  setStatus(text.slice(0, 200), 'err');
  toast(text.slice(0, 240), 'err', 5000);
  console.error(err);
}

function currentSpec() {
  const spec = {};
  for (const sec of SECTIONS) {
    for (const item of sec.items || []) {
      if (!item.key) continue;
      if (state.values[item.key] === undefined) continue;
      spec[item.key] = item.unitScale ? state.values[item.key] / item.unitScale : state.values[item.key];
    }
  }
  return spec;
}

/* ------------------------------------------------------------- канвас --- */

const canvas = $('#canvas');
const ctx = canvas.getContext('2d');
// Каждый кадр хранит свои размеры: иначе при загрузке новой картинки
// старый буфер результата примерялся бы к новым w×h и putImageData падал.
let frameCache = { processed: null, original: null };

function drawFrame(rgba, w, h) {
  frameCache.processed = { rgba, w, h };
  paintCanvas();
}

function drawOriginal(rgba, w, h) {
  frameCache.original = { rgba, w, h };
  paintCanvas();
}

let _off = document.createElement('canvas');

function paintCanvas() {
  const frame = state.compare ? frameCache.original : frameCache.processed;
  if (!frame) return;
  const { rgba: src, w, h } = frame;
  _off.width = w;
  _off.height = h;
  const octx = _off.getContext('2d');
  octx.putImageData(new ImageData(new Uint8ClampedArray(src.buffer, src.byteOffset, src.byteLength), w, h), 0, 0);

  const box = $('#viewport').getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(box.width * dpr));
  canvas.height = Math.max(1, Math.round(box.height * dpr));

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, box.width, box.height);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  const pad = 22;
  const availW = Math.max(10, box.width - pad * 2);
  const availH = Math.max(10, box.height - pad * 2);

  let dw, dh, dx, dy;
  if (state.zoom === '100') {
    dw = w; dh = h;
    dx = (box.width - dw) / 2;
    dy = (box.height - dh) / 2;
  } else {
    const scale = Math.min(availW / w, availH / h);
    dw = w * scale; dh = h * scale;
    dx = (box.width - dw) / 2;
    dy = (box.height - dh) / 2;
  }
  ctx.drawImage(_off, dx, dy, dw, dh);

  canvas.classList.add('is-shown');
  canvas.classList.toggle('is-100', state.zoom === '100');
  document.body.classList.toggle('busy', state.busy);
}

function updateInfo(res) {
  const bits = [];
  const frame = frameCache.processed;
  if (frame) bits.push(`<b>${frame.w}×${frame.h}</b>`);
  bits.push(`mp3 <b>${fmtBytes(res.mp3Bytes)}</b>`);
  bits.push(`Δ <b>${res.delta}</b>`);
  bits.push(`${res.ms} мс`);
  $('#info').innerHTML = bits.join('<span class="sep"></span>');
}

/* ============================================================ файл ======= */

let imageFile = null;

function acceptFile(file) {
  if (!file) return;
  if (!/^image\//.test(file.type) && !/\.(jpe?g|png|webp|bmp|tiff?)$/i.test(file.name)) {
    toast('Это не похоже на изображение', 'err');
    return;
  }
  imageFile = file;
  loadImage(file);
}

async function loadImage(file) {
  if (!engine.ready) {
    toast('Движок ещё грузится — загружу кадр, как будет готов', '', 3000);
    state.pendingFile = file;
    return;
  }
  setStatus('читаю изображение…');
  try {
    const buf = await file.arrayBuffer();
    await engine.putFile('input', new Uint8Array(buf));
    const seq = ++previewSeq;       // старые превью больше не нужны
    const meta = JSON.parse(await engine.call('prepare', PREVIEW_SIDE));
    state.hasImage = true;
    $('#empty').hidden = true;
    $('#viewport').classList.add('is-empty');
    $('#canvas').classList.remove('is-shown');

    // Новый кадр: прошлый результат и сравнение сбрасываем, иначе на канвас
    // попал бы буфер от предыдущей картинки с чужими размерами.
    frameCache.processed = null;
    frameCache.original = null;
    state.compare = false;
    $('#btn-compare').setAttribute('aria-pressed', 'false');
    $('#btn-compare').textContent = 'Оригинал';
    $('#viewport').classList.remove('is-compare');
    $('#btn-export').disabled = true;

    const original = await engine.read('original.bin');
    if (seq !== previewSeq) return;
    drawOriginal(original, meta.w, meta.h);
    $('#btn-export').disabled = false;

    document.title = `MP3 Glitch — ${file.name} (${meta.fullW || meta.w}×${meta.fullH || meta.h})`;
    setStatus(`кадр ${file.name} · превью ${meta.w}×${meta.h} · полный ${meta.fullW || meta.w}×${meta.fullH || meta.h}`);
    schedulePreview(0);
  } catch (err) {
    showError(err);
    setStatus('не удалось открыть изображение', 'err');
  }
}

/* -------------------------------------------------------------- экспорт --- */

async function exportJpeg() {
  if (!state.hasImage || !engine.ready) return;
  const btn = $('#btn-export');
  if (btn.classList.contains('is-busy')) return;
  btn.classList.add('is-busy');
  btn.disabled = true;
  setStatus('экспорт в полном размере…');

  try {
    const specs = JSON.stringify(currentSpec());
    const res = JSON.parse(await engine.call('export', specs));
    const data = await engine.read('result.bin');
    const blob = new Blob([data], { type: 'image/jpeg' });
    const stem = (imageFile ? imageFile.name.replace(/\.[^.]+$/, '') : 'image');
    const name = `${stem}_mp3glitch.jpg`;
    downloadBlob(blob, name);
    setStatus(`сохранено ${name} · ${res.w}×${res.h} · ${fmtBytes(res.bytes)} за ${res.ms} мс`, 'ok');
    toast(`${name} · ${fmtBytes(res.bytes)} · ${res.ms} мс`, 'ok', 3200);
    openLightbox(blob, `${name} · ${res.w}×${res.h} · ${fmtBytes(res.bytes)}`);
  } catch (err) {
    showError(err);
    setStatus('экспорт не удался', 'err');
  } finally {
    btn.classList.remove('is-busy');
    btn.disabled = false;
  }
}

function downloadBlob(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

/* --------------------------------------------------------- лайтбокс --- */

function openLightbox(blob, caption) {
  const box = $('#lightbox');
  const img = $('#lightbox-img');
  const dl = $('#lightbox-dl');
  const url = URL.createObjectURL(blob);
  img.src = url;
  dl.href = url;
  dl.download = caption.split(' · ')[0];
  $('#lightbox-cap').textContent = caption;
  box.hidden = false;
  $('#lightbox-close').focus();
  box._url = url;
}

function closeLightbox() {
  const box = $('#lightbox');
  if (box.hidden) return;
  box.hidden = true;
  if (box._url) { URL.revokeObjectURL(box._url); box._url = null; }
  $('#btn-export').focus();
}

/* ------------------------------------------------------------- статус --- */

function setStatus(text, kind = '') {
  const el = $('#status');
  el.textContent = text;
  el.className = 'foot-status' + (kind ? ' is-' + kind : '');
}

/* =========================================================== загрузка ==== */

const BOOT_STEPS = ['pyodide', 'packages', 'ffmpeg', 'engine'];

function setBootStep(id, stateName, note) {
  const el = $(`.boot-step[data-step="${id}"]`);
  if (!el) return;
  el.classList.remove('is-run', 'is-done', 'is-fail');
  if (stateName) el.classList.add('is-' + stateName);
  if (note) $('.bs-note', el).textContent = note;
}

function setBootProgress(fraction) {
  $('#boot-bar').style.width = Math.round(clamp(fraction, 0, 1) * 100) + '%';
}

function finishBoot() {
  const boot = $('#boot');
  if (boot.hidden) return;
  boot.classList.add('is-gone');
  setTimeout(() => { boot.hidden = true; }, 300);
  const p = $('#panel-foot');
  if (p && state.info) p.textContent = `Движок mp3glitch ${state.info.version} · считается в вашем браузере, изображение не покидает устройство.`;
  setStatus('движок готов', 'ok');
}

async function boot() {
  loadUserPresets();

  engine.onLog = (text) => {
    if (text.includes('pyodide: загрузка')) { setBootStep('pyodide', 'run'); setBootProgress(0.12); }
    if (text.includes('pyodide: numpy')) { setBootStep('pyodide', 'done'); setBootStep('packages', 'done'); setBootProgress(0.34); }
    if (text.includes('ffmpeg.wasm: загрузка')) { setBootStep('ffmpeg', 'run'); setBootProgress(0.5); }
    if (text.includes('ffmpeg.wasm: ядро')) { setBootStep('ffmpeg', 'done'); setBootStep('engine', 'done'); setBootProgress(0.98); }
  };

  engine.onError = (message) => {
    const box = $('#boot');
    box.hidden = false;
    box.classList.remove('is-gone');
    $('#boot-err').hidden = false;
    $('#boot-err').textContent = message;
    $('#boot-title').textContent = 'Движок не собрался';
    $('#boot-note').textContent = 'Проверьте, что сеть пускает jsDelivr CDN, и обновите страницу.';
    setStatus('движок не собрался', 'err');
  };

  // показываем шаг «движок» сразу после ffmpeg: это мгновенно
  setBootStep('pyodide', 'run');
  setBootProgress(0.05);

  try {
    const info = await engine.start();
    state.info = info;
    state.values = expandDefaults(info.defaults);
    buildSections();
    fillOptions();
    for (const key of Object.keys(state.values)) syncControl(key);
    depsChanged();
    restoreSections();
    const v = $('#ver');
    if (v) v.textContent = info.version;
    finishBoot();
    if (state.pendingRun || state.pendingFile) {
      const f = state.pendingFile;
      state.pendingFile = null;
      if (f) acceptFile(f);
    }
    if (!state.hasImage) setStatus('движок готов — откройте изображение', 'ok');
  } catch (err) {
    engine.onError(err.message);
  }
}

function expandDefaults(defaults) {
  const values = {};
  for (const sec of SECTIONS) {
    for (const item of sec.items || []) {
      if (!item.key) continue;
      const d = defaults[item.key];
      if (d === undefined) continue;
      values[item.key] = item.unitScale ? d * item.unitScale : d;
    }
  }
  return values;
}

function restoreSections() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem('mg.sections') || '{}'); } catch (e) { saved = {}; }
  for (const sec of $$('.sec[data-sec]')) {
    const id = sec.dataset.sec;
    if (saved[id] === undefined) continue;
    const open = !!saved[id];
    sec.dataset.open = open ? '1' : '0';
    const head = $('.sec-head', sec);
    if (head) head.setAttribute('aria-expanded', String(open));
  }
}

/* ============================================================ события ==== */

function wire() {
  $('#btn-open').addEventListener('click', () => $('#file').click());
  $('#dropzone').addEventListener('click', () => $('#file').click());
  $('#file').addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) acceptFile(f);
    e.target.value = '';
  });

  $('#btn-demo').addEventListener('click', () => loadDemo());

  $('#btn-export').addEventListener('click', exportJpeg);
  $('#btn-compare').addEventListener('click', toggleCompare);
  $('#btn-fit').addEventListener('click', () => setZoom('fit'));
  $('#btn-100').addEventListener('click', () => setZoom('100'));

  $('#preset-file').addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) importPresetFile(f);
    e.target.value = '';
  });

  $('#boot-hide').addEventListener('click', finishBoot);
  $('#lightbox-close').addEventListener('click', closeLightbox);
  $('#lightbox').addEventListener('click', (e) => {
    if (e.target.id === 'lightbox') closeLightbox();
  });

  $('#modal-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = $('#modal-input');
    closeModal(input.hidden ? true : input.value);
  });
  $('#modal-cancel').addEventListener('click', () => closeModal(null));
  $('#modal').addEventListener('mousedown', (e) => {
    if (e.target.id === 'modal') closeModal(null);
  });

  // drag & drop картинки в любое место окна
  let dragDepth = 0;
  const dz = $('#dropzone');
  window.addEventListener('dragenter', (e) => {
    if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes('Files')) return;
    e.preventDefault();
    dragDepth++;
    dz.classList.add('is-drag');
  });
  window.addEventListener('dragover', (e) => {
    if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files')) e.preventDefault();
  });
  window.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) dz.classList.remove('is-drag');
  });
  window.addEventListener('drop', (e) => {
    if (!e.dataTransfer) return;
    const files = e.dataTransfer.files;
    if (!files || !files.length) return;
    e.preventDefault();
    dragDepth = 0;
    dz.classList.remove('is-drag');
    const f = files[0];
    if (/\.json$/i.test(f.name) || f.type === 'application/json') importPresetFile(f);
    else acceptFile(f);
  });

  window.addEventListener('keydown', (e) => {
    if (!$('#modal').hidden) {
      if (e.key === 'Escape') closeModal(null);
      return;
    }
    if (e.target && /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) {
      if (e.key === 'Escape') e.target.blur();
      return;
    }
    if (e.key === ' ' && state.hasImage) { e.preventDefault(); toggleCompare(); }
    else if ((e.key === 'z' || e.key === 'Z') && state.hasImage) setZoom(state.zoom === 'fit' ? '100' : 'fit');
    else if (e.key === 'Escape') closeLightbox();
  });

  window.addEventListener('resize', () => { if (state.hasImage) paintCanvas(); });

  $('#panel-handle').addEventListener('click', () => {
    const p = $('.panel');
    p.classList.toggle('is-collapsed');
  });

  // закрытие раздела меняет высоту панели — канвас перерисовывается при resize окна,
  // но не при скролле панели; это ок
}

function toggleCompare() {
  if (!state.hasImage) return;
  state.compare = !state.compare;
  const btn = $('#btn-compare');
  btn.setAttribute('aria-pressed', String(state.compare));
  btn.textContent = state.compare ? 'Результат' : 'Оригинал';
  $('#viewport').classList.toggle('is-compare', state.compare);
  paintCanvas();
}

function setZoom(mode) {
  state.zoom = mode;
  $('#btn-fit').classList.toggle('is-on', mode === 'fit');
  $('#btn-100').classList.toggle('is-on', mode === '100');
  if (state.hasImage) paintCanvas();
}

/* ------------------------------------------------------------ демо-кадр --- */

let demoImage = null;

async function loadDemo() {
  if (!engine.ready) {
    toast('Движок ещё грузится', '', 2400);
    return;
  }
  try {
    setStatus('загружаю демо-кадр…');
    if (!demoImage) {
      // синтетический демо-кадр: не зависит от сети и весит ноль
      const w = 960, h = 720;
      const c = document.createElement('canvas');
      c.width = w; c.height = h;
      const g = c.getContext('2d');
      const grad = g.createLinearGradient(0, 0, w, h);
      grad.addColorStop(0, '#f6e7c8');
      grad.addColorStop(0.35, '#e86a7a');
      grad.addColorStop(0.68, '#3b5bd9');
      grad.addColorStop(1, '#0b1030');
      g.fillStyle = grad;
      g.fillRect(0, 0, w, h);
      const g2 = g.createLinearGradient(0, 0, 0, h);
      g2.addColorStop(0, 'rgba(255,255,255,.7)');
      g2.addColorStop(0.6, 'rgba(255,255,255,0)');
      g.fillStyle = g2;
      g.fillRect(0, 0, w, h * 0.65);
      g.fillStyle = '#0a0d18';
      g.beginPath();
      g.arc(w * 0.70, h * 0.42, h * 0.24, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = 'rgba(255,255,255,.86)';
      for (let i = 0; i < 14; i++) {
        const x = 70 + i * 58;
        g.beginPath();
        g.arc(x, h * 0.82 + Math.sin(i * 0.9) * 30, 12 + (i % 3) * 5, 0, Math.PI * 2);
        g.fill();
      }
      g.strokeStyle = 'rgba(255,255,255,.75)';
      g.lineWidth = 3;
      for (let i = 0; i < 7; i++) {
        g.beginPath();
        g.moveTo(60, 90 + i * 26);
        g.bezierCurveTo(240, 60 + i * 28, 420, 150 + i * 16, 640, 100 + i * 20);
        g.stroke();
      }
      g.font = '700 62px Onest, sans-serif';
      g.fillStyle = 'rgba(255,255,255,.94)';
      g.fillText('MP3', 62, 150 + 40);
      g.fillStyle = 'rgba(255,255,255,.55)';
      g.font = '500 22px Onest, sans-serif';
      g.fillText('demo frame · 960×720', 66, 222 + 40);
      const blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.9));
      demoImage = new File([blob], 'demo.jpg', { type: 'image/jpeg' });
    }
    acceptFile(demoImage);
  } catch (err) {
    showError(err);
  }
}

/* ============================================================= старт ==== */

wire();
boot();

// отладочные ручки для проверки в браузере
window.__mg = { state, engine, runPreview, applyPreset, loadDemo, exportJpeg };
