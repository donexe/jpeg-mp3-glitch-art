/* Воркер: Pyodide (numpy + Pillow) и ffmpeg.wasm в одном потоке.

   Интерфейс общается с ним сообщениями:
     {type:'init'}                    → {type:'log', text}… {type:'ready', info}
     {type:'file', name, bytes}       → положить файл в ФС Python (/work/<name>)
     {type:'call', fn, arg, id}       → {type:'result', id, value} | {type:'error', id, message}

   Ядро mp3glitch лежит рядом: worker.js, glitchapp.py и файлы mp3glitch/*.
   Откуда берётся wasm, задаёт web/config.js. */

import cfg from './config.js';

const CFG = {
  pyodideIndex: 'https://cdn.jsdelivr.net/pyodide/v0.28.3/full/',
  ffmpegBase: 'https://cdn.jsdelivr.net/npm/@ffmpeg/core@0.12.10/dist/esm/',
  ...cfg.default,
};

/* ffmpeg.wasm 0.12.10 копит память в wasm-куче и через десятки запусков
   падает с «memory access out of bounds». Поэтому ядро пересоздаётся:
   планово, не дожидаясь падения, и аварийно — с автоповтором вызова. */
const MAX_CORE_EXECS = 16;
const MAX_RETRIES = 2;

let py = null;
let core = null;
let coreDir = '';
let logBuf = [];
let ready = false;
let coreExecs = 0;
let coreDead = false;
let queue = Promise.resolve();

const post = (msg, transfer) => self.postMessage(msg, transfer || []);
const log = (text) => post({ type: 'log', text });
const textOf = (e) => String((e && e.message) || e);

function b64ToU8(s) {
  const bin = atob(s);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8;
}

function u8ToB64(u8) {
  let s = '';
  const CH = 0x8000;
  for (let i = 0; i < u8.length; i += CH) {
    s += String.fromCharCode.apply(null, u8.subarray(i, i + CH));
  }
  return btoa(s);
}

/* ------------------------------------------------------------- ffmpeg.wasm */

let ff = null;

async function bootFFmpeg() {
  if (ff) return;
  const base = CFG.ffmpegBase.endsWith('/') ? CFG.ffmpegBase : CFG.ffmpegBase + '/';
  const mod = await import(base + 'ffmpeg-core.js');
  const createFFmpegCore = mod.default;
  const coreURL = base + 'ffmpeg-core.js';
  const wasmURL = base + 'ffmpeg-core.wasm';
  ff = await createFFmpegCore({
    // ядро читает конфиг из хеша URL скрипта: так оно находит .wasm и
    // понимает, что не нужно спавнить отдельный воркер
    mainScriptUrlOrBlob: coreURL + '#' + btoa(JSON.stringify({ wasmURL, workerURL: '' })),
  });
  ff.setLogger((d) => {
    if (d.type === 'stderr') logBuf.push(d.message);
  });
  coreDir = '/';
  coreExecs = 0;
  coreDead = false;
}

async function reloadCore(reason) {
  log('ffmpeg.wasm: ' + reason + ' — перезапускаю ядро');
  ff = null;
  coreDead = false;
  coreExecs = 0;
  await bootFFmpeg();
}

function mkdirp(dir) {
  let cur = '';
  for (const part of dir.split('/').filter(Boolean)) {
    cur += '/' + part;
    try { ff.FS.mkdir(cur); } catch (e) { /* уже есть */ }
  }
}

/* Мост для ffmpeg.py (Python): синхронные вызовы в MEMFS ядра. */
const ffBridge = {
  setInput(b64) { ff.FS.writeFile('/in.bin', b64ToU8(b64)); },
  mkdirs(path) { mkdirp(path); return ''; },
  fileExists(path) { return ff.FS.analyzePath(path).exists ? '1' : '0'; },
  writeFile(path, b64) {
    if (!path.startsWith('/')) path = coreDir + path;
    const i = path.lastIndexOf('/');
    mkdirp(i > 0 ? path.slice(0, i) : '/');
    try { ff.FS.unlink(path); } catch (e) { /* не было */ }
    ff.FS.writeFile(path, b64ToU8(b64));
    return '';
  },
  readFile(path) {
    if (!path.startsWith('/')) path = coreDir + path;
    if (!ff.FS.analyzePath(path).exists) return '';
    return u8ToB64(ff.FS.readFile(path));
  },
  /* Убирает файл (и опустевшую папку) из MEMFS: иначе временные mp3 копятся
     в wasm-памяти ядра от запуска к запуску. */
  remove(path) {
    if (!path.startsWith('/')) path = coreDir + path;
    try { ff.FS.unlink(path); } catch (e) { /* не было */ }
    const i = path.lastIndexOf('/');
    if (i > 0) { try { ff.FS.rmdir(path.slice(0, i)); } catch (e) { /* не пусто */ } }
    return '';
  },
  exec(argsJson, hasInput) {
    const args = JSON.parse(argsJson);
    const mapped = args.map((a) => (a === 'pipe:0' ? '/in.bin' : a === 'pipe:1' ? '/out.bin' : a));
    logBuf = [];
    try { ff.FS.unlink('/out.bin'); } catch (e) { /* не было */ }
    coreExecs++;
    try {
      ff.exec(...mapped);
    } catch (e) {
      // ядро после трапа непригодно: следующий вызов его пересоздаст
      coreDead = true;
      throw e;
    }
    const code = ff.ret;
    ff.reset();
    let out = '';
    if (code === 0 && ff.FS.analyzePath('/out.bin').exists) {
      out = u8ToB64(ff.FS.readFile('/out.bin'));
    }
    if (hasInput) { try { ff.FS.unlink('/in.bin'); } catch (e) { /* не было */ } }
    try { ff.FS.unlink('/out.bin'); } catch (e) { /* не было */ }
    return JSON.stringify([code, out, logBuf.join('\n')]);
  },
};

/* ---------------------------------------------------------------- Pyodide */

async function bootPyodide() {
  const pyMod = await import(CFG.pyodideIndex + 'pyodide.mjs');
  const indexURL = CFG.pyodideIndex.endsWith('/') ? CFG.pyodideIndex : CFG.pyodideIndex + '/';
  py = await pyMod.loadPyodide({ indexURL });
  await py.loadPackage(['numpy', 'pillow']);
  await installPackage();
}

async function installPackage() {
  const pkg = '/mp3glitch';
  try { py.FS.mkdir(pkg); } catch (e) { /* уже есть */ }
  const files = ['__init__.py', 'params.py', 'presets.py', 'engine.py', 'glitchapp.py', 'ffmpeg.py'];
  for (const name of files) {
    const r = await fetch('./mp3glitch/' + name);
    if (!r.ok) throw new Error('не загрузился модуль движка: ' + name);
    py.FS.writeFile(pkg + '/' + name, await r.text());
  }
  try { py.FS.mkdir('/work'); } catch (e) { /* уже есть */ }
  self.glitchFF = ffBridge;              // Python читает мост как js.glitchFF
  await py.runPythonAsync(`
import sys
sys.path.insert(0, '/')
from mp3glitch import glitchapp as _app
`);
}

/* ------------------------------------------------------------------ init */

async function init() {
  if (ready) return;
  log('pyodide: загрузка модуля');
  await bootPyodide();
  log('pyodide: numpy и Pillow готовы');
  log('ffmpeg.wasm: загрузка ядра');
  await bootFFmpeg();
  log('ffmpeg.wasm: ядро готово');
  const info = await py.runPythonAsync('_app.info()');
  ready = true;
  post({ type: 'ready', info });
}

/* --------------------------------------------------- вызовы Python с retry */

async function runCall(fn, arg) {
  for (let attempt = 0; ; attempt++) {
    if (!ff || coreDead || coreExecs >= MAX_CORE_EXECS) {
      await reloadCore(coreDead ? 'сбой ядра' : 'плановая перезагрузка');
    }
    try {
      // аргумент кладём в глобус Python: Pyodide сам приведёт JS-строку
      // или число к Python-типу, без ручной сборки литерала
      py.globals.set('_glitch_arg', arg === undefined ? null : arg);
      const code = arg === undefined
        ? `_app.${fn}()`
        : `_app.${fn}(_glitch_arg)`;
      return await py.runPythonAsync(code);
    } catch (e) {
      // падение ffmpeg.wasm не ломает ни Pyodide, ни состояние движка
      // (он без состояния) — пересоздаём ядро и повторяем вызов
      if (coreDead && attempt < MAX_RETRIES) continue;
      if (coreDead) {
        throw new Error('ядро ffmpeg.wasm упало (memory access out of bounds) '
          + 'даже после перезапуска — попробуйте ещё раз или обновите страницу');
      }
      throw e;
    }
  }
}

/* ------------------------------------------------------------- сообщения */

async function handleMessage(msg) {
  if (msg.type === 'init') {
    try {
      await init();
    } catch (e) {
      post({ type: 'error', message: textOf(e) });
    }
    return;
  }
  if (!ready) {
    post({ type: 'error', id: msg.id, message: 'движок ещё не готов' });
    return;
  }
  try {
    if (msg.type === 'file') {
      const i = msg.name.lastIndexOf('/');
      if (i > 0) {
        const dir = '/work/' + msg.name.slice(0, i);
        try { py.FS.mkdir(dir, { recursive: true }); } catch (e) { /* есть */ }
      }
      py.FS.writeFile('/work/' + msg.name, msg.bytes);
      post({ type: 'result', id: msg.id, value: msg.bytes.length });
    } else if (msg.type === 'call') {
      const value = await runCall(msg.fn, msg.arg);
      post({ type: 'result', id: msg.id, value });
    } else if (msg.type === 'read') {
      const data = py.FS.readFile('/work/' + msg.name);
      const copy = new Uint8Array(data);        // копия: буфер уедет в окно
      post({ type: 'result', id: msg.id, value: copy }, [copy.buffer]);
    }
  } catch (e) {
    post({ type: 'error', id: msg.id, message: textOf(e) });
  }
}

/* Сообщения выполняем строго по очереди: перезапуск ядра — асинхронный,
   и без очереди следующий вызов мог бы влезть в середину. */
self.onmessage = (ev) => {
  const msg = ev.data;
  queue = queue.then(() => handleMessage(msg));
};
