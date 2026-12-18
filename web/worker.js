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
const log = (text) => { post({ type: 'log', text }); };
const textOf = (e) => String((e && e.message) || e);

function b64ToU8(s) {
  const bin = atob(s);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8;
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

/* Мост для ffmpeg.py (Python): синхронные вызовы в MEMFS ядра.
   Большие потоки (PCM полного кадра — сотни мегабайт) идут частями:
   одну гигантскую base64-строку Pyodide сконвертировать не может
   (JS RangeError: Invalid array length при ~100+ млн символов). */
let writeBuf = null;
const writtenHash = new Map();

function resolvePath(path) {
  return path.startsWith('/') ? path : coreDir + path;
}

function fileSize(path) {
  if (!ff.FS.analyzePath(path).exists) return -1;
  return ff.FS.stat(path).size;
}

function fnv1a(u8) {
  let h = 0x811c9dc5;
  for (let i = 0; i < u8.length; i++) {
    h ^= u8[i];
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function putWhole(path, u8) {
  try { ff.FS.unlink(path); } catch (e) { /* не было */ }
  ff.FS.writeFile(path, u8);
  writtenHash.set(path, fnv1a(u8));
}

const ffBridge = {
  mkdirs(path) { mkdirp(path); return ''; },
  fileExists(path) { return ff.FS.analyzePath(resolvePath(path)).exists ? '1' : '0'; },
  statSize(path) { return fileSize(resolvePath(path)); },
  /* Запись файла из Python частями (beginWrite → writePart* → endWrite).
     Копим куски в JS-памяти и отдаём в MEMFS одним Uint8Array. */
  beginWrite(path) {
    const p = resolvePath(path);
    const i = p.lastIndexOf('/');
    mkdirp(i > 0 ? p.slice(0, i) : '/');
    writeBuf = { path: p, parts: [], size: 0 };
    return '';
  },
  writePart(b64) {
    const u8 = b64ToU8(b64);
    writeBuf.parts.push(u8);
    writeBuf.size += u8.length;
    return '';
  },
  endWrite() {
    const all = new Uint8Array(writeBuf.size);
    let off = 0;
    for (const p of writeBuf.parts) { all.set(p, off); off += p.length; }
    const path = writeBuf.path;
    writeBuf = null;
    putWhole(path, all);
    return '';
  },
  /* Кусок файла MEMFS как Uint8Array — Python забирает его через bytes(). */
  readChunk(path, offset, size) {
    const p = resolvePath(path);
    const total = fileSize(p);
    if (total < 0) return new Uint8Array(0);
    const len = Math.max(0, Math.min(size, total - offset));
    if (!len) return new Uint8Array(0);
    const buf = new Uint8Array(len);
    const stream = ff.FS.open(p, 0);
    try { ff.FS.read(stream, buf, 0, len, offset); } finally { ff.FS.close(stream); }
    return buf;
  },
  /* Изменился ли файл с момента записи из Python (ядро его переписало или
     создало с нуля). Сравниваем содержимое, а не размер. */
  changed(path) {
    const p = resolvePath(path);
    const total = fileSize(p);
    if (total < 0) return '0';
    const before = writtenHash.get(p);
    if (before === undefined) return '1';
    const stream = ff.FS.open(p, 0);
    const buf = new Uint8Array(total);
    try { ff.FS.read(stream, buf, 0, total, 0); } finally { ff.FS.close(stream); }
    return fnv1a(buf) === before ? '0' : '1';
  },
  /* Убирает файл (и опустевшую папку) из MEMFS: иначе временные mp3 копятся
     в wasm-памяти ядра от запуска к запуску. */
  remove(path) {
    const p = resolvePath(path);
    try { ff.FS.unlink(p); } catch (e) { /* не было */ }
    writtenHash.delete(p);
    const i = p.lastIndexOf('/');
    if (i > 0) { try { ff.FS.rmdir(p.slice(0, i)); } catch (e) { /* не пусто */ } }
    return '';
  },
  /* Запуск ядра. Возвращает [код возврата, размер /out.bin или -1, stderr].
     Сам /out.bin остаётся в MEMFS — Python забирает его через readChunk. */
  exec(argsJson, hasInput) {
    const args = JSON.parse(argsJson);
    const mapped = args.map((a) => (a === 'pipe:0' ? '/in.bin' : a === 'pipe:1' ? '/out.bin' : a));
    logBuf = [];
    try { ff.FS.unlink('/out.bin'); } catch (e) { /* не было */ }
    writtenHash.delete('/out.bin');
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
    if (hasInput) { try { ff.FS.unlink('/in.bin'); } catch (e) { /* не было */ } }
    writtenHash.delete('/in.bin');
    return JSON.stringify([code, fileSize('/out.bin'), logBuf.join('\n')]);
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
