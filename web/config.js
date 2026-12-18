/* Откуда берутся Pyodide и ffmpeg.wasm.
   По умолчанию — CDN, интерфейс сам скачает шрифты и ядро.
   Если нужно зеркало или офлайн-хостинг рядом с сайтом, поменяйте пути:
     pyodideIndex: './vendor/pyodide/'
     ffmpegBase:   './vendor/ffmpeg/' */
export default {
  pyodideIndex: 'https://cdn.jsdelivr.net/pyodide/v0.28.3/full/',
  ffmpegBase: 'https://cdn.jsdelivr.net/npm/@ffmpeg/core@0.12.10/dist/esm/',
};
