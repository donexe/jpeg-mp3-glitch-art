"""Параметры конвейера: что именно делает mp3-кодек с пикселями."""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace, fields

# ---------------------------------------------------------------- битрейты ---
# Набор CBR-битрейтов MP3 зависит от семейства частот дискретизации.
MPEG1_RATES = (32000, 44100, 48000)
SAMPLE_RATES = (8000, 11025, 16000, 22050, 32000, 44100, 48000)

_MPEG1_BR = (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
_LOW_BR = (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
VBR_QUALITIES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

MODES = {
    "value": "значение канала → сэмпл",
    "raw16": "сырые байты → int16",
}
LAYOUTS = {
    "interleaved": "RGB подряд",
    "planar": "по каналам",
    "columns": "по столбцам",
    "blocks": "блоками",
}
SUBSAMPLINGS = {0: "4:4:4 (без потерь цвета)", 2: "4:2:0 (как обычный JPEG)"}


def allowed_bitrates(sample_rate: int) -> tuple[int, ...]:
    return _MPEG1_BR if sample_rate in MPEG1_RATES else _LOW_BR


def nearest_bitrate(sample_rate: int, bitrate: int) -> int:
    table = allowed_bitrates(sample_rate)
    return min(table, key=lambda b: abs(b - bitrate))


def frame_samples(sample_rate: int) -> int:
    """Сэмплов на канал в одном MP3-кадре для данного семейства частот."""
    return 1152 if sample_rate in MPEG1_RATES else 576


# ------------------------------------------------------------------ данные ---
@dataclass(frozen=True)
class Params:
    # --- аудиопоток
    sample_rate: int = 44100
    channels: int = 1
    bitrate: int = 96
    vbr: bool = False
    vbr_quality: int = 6
    # --- раскладка пикселей в поток
    mode: str = "value"
    layout: str = "interleaved"
    block_side: float = 6.0   # размер плитки для layout="blocks", % ширины
    # --- до кодека
    posterize: int = 0        # уровней на канал (0 = выкл, 2-8)
    dither: float = 0.0       # дизеринг при постеризации, 0-100 %
    noise: float = 0.0        # шум перед кодированием, в уровнях
    gain: float = 1.0         # амплитуда PCM (меньше — тише и мягче)
    # --- сам кодек
    stream_cut: float = 0.0   # обрезка хвоста mp3, доля файла
    corrupt: float = 0.0      # доля повреждённых байт в mp3
    split_spread: float = 0.0 # разброс битрейтов по каналам R/G/B, %
    passes: int = 1           # повторных mp3-циклов
    # --- аудио-эффекты до кодека (сигнал = пиксели как PCM)
    fx_distortion: float = 0.0     # драйв дисторшна, 0-100 %
    fx_delay: float = 0.0          # уровень эха, 0-100 %
    fx_delay_time: float = 40.0    # задержка эха, мс
    fx_delay_feedback: float = 40.0  # повторы эха, 0-90 %
    fx_reverb: float = 0.0         # уровень реверба, 0-100 %
    fx_reverb_size: float = 45.0   # длина/густота реверба, 0-100 %
    fx_pitch: float = 0.0          # сдвиг высоты, полутона (-24..24)
    fx_comp: float = 0.0           # сила компрессии, 0-100 %
    fx_comp_threshold: float = 50.0  # порог компрессора, 0-100 %
    fx_chorus: float = 0.0         # уровень хоруса, 0-100 %
    fx_chorus_rate: float = 30.0   # скорость LFO хоруса, 0-100 %
    fx_ring: float = 0.0           # глубина ринг-модуляции, 0-100 %
    fx_ring_freq: float = 55.0     # частота несущей, Гц
    # --- эквалайзер (6 полос, усиление в дБ, -18..18)
    eq_60: float = 0.0
    eq_170: float = 0.0
    eq_400: float = 0.0
    eq_1000: float = 0.0
    eq_3000: float = 0.0
    eq_8000: float = 0.0
    # --- геометрия после кодека
    shift: float = 0.0        # сдвиг блока строк, % ширины
    block: float = 2.0        # высота блока строк, % высоты
    jitter: float = 0.0       # случайный разброс сдвига, % ширины
    wave_amp: float = 0.0     # амплитуда волны, % ширины
    wave_freq: float = 2.0    # периодов волны по высоте
    chroma: float = 0.0       # сдвиг R и B в разные стороны, % ширины
    ghost: float = 0.0        # сила призрака 0-100 %
    ghost_delay: float = 2.0  # задержка призрака, % ширины
    scan: int = 0             # вертикальный сдвиг блоков, строк
    scan_block: float = 4.0   # высота блока для scan, % высоты
    mosaic: float = 0.0       # размер плитки после кодека, % ширины (0 = выкл)
    mosaic_shift: float = 0.0 # разброс сдвига плиток, % ширины
    # --- цвет
    sort_amount: float = 0.0  # доля строк с сортировкой, %
    sort_threshold: float = 55.0  # порог яркости для сортировки
    crush_bits: int = 8       # бит на канал после кодека (8 = выкл)
    solarize: float = 0.0     # соляризация ярких участков, %
    solarize_at: float = 50.0 # порог яркости для соляризации, %
    invert: float = 0.0       # инверсия, %
    blend: float = 1.0        # смешивание с исходником
    seed: int = 1234
    # --- финальный jpeg
    jpeg_quality: int = 90
    jpeg_subsampling: int = 0
    jpeg_passes: int = 1
    jpeg_progressive: bool = False

    def validated(self) -> "Params":
        """Приводит значения к комбинациям, которые libmp3lame реально примет."""
        sr = self.sample_rate if self.sample_rate in SAMPLE_RATES else 44100
        return replace(
            self,
            sample_rate=sr,
            bitrate=128 if self.vbr else nearest_bitrate(sr, self.bitrate),
            channels=1 if self.channels == 1 else 2,
            mode=self.mode if self.mode in MODES else "value",
            layout=self.layout if self.layout in LAYOUTS else "interleaved",
            block_side=_clamp(self.block_side, 0.5, 50.0),
            posterize=0 if int(self.posterize) < 2 else min(8, int(self.posterize)),
            dither=_clamp(self.dither, 0.0, 100.0),
            noise=_clamp(self.noise, 0.0, 100.0),
            gain=_clamp(self.gain, 0.05, 1.0),
            stream_cut=_clamp(self.stream_cut, 0.0, 0.95),
            corrupt=_clamp(self.corrupt, 0.0, 20.0),
            split_spread=_clamp(self.split_spread, 0.0, 100.0),
            passes=_clamp_int(self.passes, 1, 8),
            fx_distortion=_clamp(self.fx_distortion, 0.0, 100.0),
            fx_delay=_clamp(self.fx_delay, 0.0, 100.0),
            fx_delay_time=_clamp(self.fx_delay_time, 1.0, 500.0),
            fx_delay_feedback=_clamp(self.fx_delay_feedback, 0.0, 90.0),
            fx_reverb=_clamp(self.fx_reverb, 0.0, 100.0),
            fx_reverb_size=_clamp(self.fx_reverb_size, 0.0, 100.0),
            fx_pitch=_clamp(self.fx_pitch, -24.0, 24.0),
            fx_comp=_clamp(self.fx_comp, 0.0, 100.0),
            fx_comp_threshold=_clamp(self.fx_comp_threshold, 0.0, 100.0),
            fx_chorus=_clamp(self.fx_chorus, 0.0, 100.0),
            fx_chorus_rate=_clamp(self.fx_chorus_rate, 0.0, 100.0),
            fx_ring=_clamp(self.fx_ring, 0.0, 100.0),
            fx_ring_freq=_clamp(self.fx_ring_freq, 1.0, 2000.0),
            eq_60=_clamp(self.eq_60, -18.0, 18.0),
            eq_170=_clamp(self.eq_170, -18.0, 18.0),
            eq_400=_clamp(self.eq_400, -18.0, 18.0),
            eq_1000=_clamp(self.eq_1000, -18.0, 18.0),
            eq_3000=_clamp(self.eq_3000, -18.0, 18.0),
            eq_8000=_clamp(self.eq_8000, -18.0, 18.0),
            shift=_clamp(self.shift, -100.0, 100.0),
            block=_clamp(self.block, 0.05, 100.0),
            jitter=_clamp(self.jitter, 0.0, 50.0),
            wave_amp=_clamp(self.wave_amp, 0.0, 50.0),
            wave_freq=_clamp(self.wave_freq, 0.2, 40.0),
            chroma=_clamp(self.chroma, -20.0, 20.0),
            ghost=_clamp(self.ghost, 0.0, 100.0),
            ghost_delay=_clamp(self.ghost_delay, 0.2, 30.0),
            scan=_clamp_int(self.scan, -64, 64),
            scan_block=_clamp(self.scan_block, 0.5, 50.0),
            mosaic=_clamp(self.mosaic, 0.0, 40.0),
            mosaic_shift=_clamp(self.mosaic_shift, 0.0, 40.0),
            sort_amount=_clamp(self.sort_amount, 0.0, 100.0),
            sort_threshold=_clamp(self.sort_threshold, 0.0, 100.0),
            crush_bits=_clamp_int(self.crush_bits, 1, 8),
            solarize=_clamp(self.solarize, 0.0, 100.0),
            solarize_at=_clamp(self.solarize_at, 0.0, 100.0),
            invert=_clamp(self.invert, 0.0, 100.0),
            blend=_clamp(self.blend, 0.0, 1.0),
            jpeg_quality=_clamp_int(self.jpeg_quality, 1, 100),
            jpeg_subsampling=(self.jpeg_subsampling
                              if self.jpeg_subsampling in SUBSAMPLINGS else 0),
            jpeg_passes=_clamp_int(self.jpeg_passes, 1, 8),
            vbr_quality=_clamp_int(self.vbr_quality, 0, 9),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def apply_dict(self, data: dict) -> "Params":
        """Наложение словаря параметров поверх текущих значений.

        Незнакомые ключи игнорируются, поэтому чужие/старые пресеты
        применяются без падений."""
        known = {f.name for f in fields(self)}
        payload = {k: v for k, v in dict(data).items() if k in known}
        return replace(self, **payload)


def _clamp(value, lo, hi):
    return max(lo, min(hi, float(value)))


def _clamp_int(value, lo, hi):
    return max(lo, min(hi, int(value)))


# ------------------------------------------------------------------ пресеты ---
PRESETS: dict[str, dict] = {
    # --- мягкие потёки: цвет сохраняется, контуры плывут ---
    "Потёк": dict(bitrate=96, sample_rate=44100, channels=1, mode="value",
                  layout="planar", shift=0, block=1, noise=0.0, gain=1.0,
                  stream_cut=0.0, passes=1, jpeg_quality=94, jpeg_subsampling=0,
                  jpeg_passes=1),
    # --- цветной мрамор: сырые байты как int16, структура рассыпается ---
    "Мрамор": dict(bitrate=128, sample_rate=44100, channels=1, mode="raw16",
                   layout="interleaved", shift=0, block=1, noise=0.0, gain=1.0,
                   stream_cut=0.0, passes=1, jpeg_quality=92, jpeg_subsampling=0,
                   jpeg_passes=1),
    # --- диагональный срыв строк: узкие блоки, крупный сдвиг ---
    "Срыв строк": dict(bitrate=96, sample_rate=44100, channels=1, mode="value",
                       layout="interleaved", shift=9.0, block=3.0, jitter=0.0,
                       noise=0.0, gain=1.0, stream_cut=0.0, passes=1,
                       jpeg_quality=74, jpeg_subsampling=2, jpeg_passes=1),
    # --- широкие полосы: блоки по четверти кадра, сдвиг копится ---
    "Полосы": dict(bitrate=64, sample_rate=44100, channels=1, mode="value",
                   layout="interleaved", shift=2.5, block=25.0, jitter=0.0,
                   noise=0.0, gain=1.0, stream_cut=0.0, passes=1,
                   jpeg_quality=78, jpeg_subsampling=2, jpeg_passes=1),
    # --- рваные полосы: случайный сдвиг каждого блока ---
    "Рвань": dict(bitrate=64, sample_rate=44100, channels=2, mode="value",
                  layout="interleaved", shift=0.0, block=7.0, jitter=12.0,
                  noise=0.0, gain=1.0, stream_cut=0.0, passes=2,
                  jpeg_quality=76, jpeg_subsampling=2, jpeg_passes=1),
    # --- кодирование в серое: интерлив при низком битрейте режет цвет ---
    "В серое": dict(bitrate=32, sample_rate=44100, channels=1, mode="value",
                    layout="interleaved", shift=0, block=1, noise=0.0, gain=1.0,
                    stream_cut=0.0, passes=1, jpeg_quality=92, jpeg_subsampling=0,
                    jpeg_passes=1),
    # --- плашки: хвост потока обрезан, декодер теряет синхронизацию ---
    "Плашки": dict(bitrate=32, sample_rate=44100, channels=1, mode="value",
                   layout="interleaved", shift=0, block=1, noise=0.0, gain=1.0,
                   stream_cut=0.15, passes=1, jpeg_quality=85, jpeg_subsampling=2,
                   jpeg_passes=1),
    # --- зерно: шум до кодека перераспределяет биты ---
    "Зерно": dict(bitrate=48, sample_rate=22050, channels=1, mode="value",
                  layout="interleaved", shift=1, block=1, noise=6.0, gain=1.0,
                  stream_cut=0.0, passes=1, jpeg_quality=86, jpeg_subsampling=2,
                  jpeg_passes=1),

    # ============ новые артефакты ============
    # --- пиксельная сортировка: полосы вытянутого цвета ---
    "Сортировка": dict(bitrate=96, sample_rate=44100, layout="planar",
                       sort_amount=100.0, sort_threshold=58.0,
                       jpeg_quality=94, jpeg_subsampling=0),
    # --- вертикальная волна, как поплывшая кассета ---
    "Кассета": dict(bitrate=64, sample_rate=44100, layout="interleaved",
                    wave_amp=4.0, wave_freq=3.0, chroma=0.6,
                    jpeg_quality=88, jpeg_subsampling=2),
    # --- призрак: засвеченные шлейфы вправо ---
    "Призрак": dict(bitrate=80, sample_rate=44100, layout="planar",
                    ghost=70.0, ghost_delay=3.0, jpeg_quality=92,
                    jpeg_subsampling=0),
    # --- хроматическая аберрация: каналы разъезжаются ---
    "Аберация": dict(bitrate=128, sample_rate=44100, layout="planar",
                     chroma=4.5, jpeg_quality=94, jpeg_subsampling=0),
    # --- плитка: блоки сдвинуты, картинка рассыпается на квадраты ---
    "Плитка": dict(bitrate=64, sample_rate=44100, layout="blocks",
                   block_side=4.0, mosaic=2.5, mosaic_shift=3.5,
                   jpeg_quality=84, jpeg_subsampling=0),
    # --- вертикальный сбой синхронизации ---
    "Вертикаль": dict(bitrate=64, sample_rate=44100, layout="interleaved",
                      scan=9, scan_block=4.0, jpeg_quality=80,
                      jpeg_subsampling=2),
    "Битый поток": dict(bitrate=48, sample_rate=22050, layout="interleaved",
                        corrupt=1.5, jpeg_quality=82, jpeg_subsampling=2),
    # --- раздельные битрейты каналов: цвет разваливается послойно ---
    "Разнослой": dict(bitrate=16, sample_rate=44100, layout="planar",
                      mode="value", split_spread=100.0, posterize=4,
                      dither=30.0, jpeg_quality=92, jpeg_subsampling=0),
    # --- плакат: постеризация и дизеринг перед кодеком ---
    "Плакат": dict(bitrate=64, sample_rate=44100, layout="planar",
                   posterize=3, dither=45.0, jpeg_quality=92,
                   jpeg_subsampling=0),
    # --- биткруш: грубая лестница уровней ---
    "Биткруш": dict(bitrate=96, sample_rate=44100, layout="planar",
                    crush_bits=3, jpeg_quality=90, jpeg_subsampling=0),
    # --- неон: соляризация яркой части, ядовитые контуры ---
    "Неон": dict(bitrate=96, sample_rate=44100, layout="planar",
                 solarize=100.0, solarize_at=42.0, jpeg_quality=92,
                 jpeg_subsampling=0),
    # --- всё сразу ---
    "Полный треш": dict(bitrate=16, sample_rate=8000, channels=2, mode="raw16",
                        layout="interleaved", shift=1.5, block=2.0, jitter=0.0,
                        noise=8.0, gain=1.0, stream_cut=0.0, passes=2,
                        jpeg_quality=80, jpeg_subsampling=2, jpeg_passes=2,
                        crush_bits=5, corrupt=0.4, sort_amount=40.0),

    # ============ аудио-эффекты ============
    # --- октава вверх: содержимое строки ужимается вдвое и повторяется ---
    "Октава вверх": dict(bitrate=96, sample_rate=44100, layout="planar",
                         fx_pitch=12.0, jpeg_quality=92, jpeg_subsampling=0),
    # --- октава вниз: строка растягивается вдвое, кадр «зумится» ---
    "Октава вниз": dict(bitrate=96, sample_rate=44100, layout="planar",
                        fx_pitch=-12.0, jpeg_quality=92, jpeg_subsampling=0),
    # --- низ поднят, верх срезан: цвет уплотняется в пятна ---
    "Бас-буст": dict(bitrate=80, sample_rate=44100, layout="planar",
                     eq_60=15.0, eq_170=12.0, eq_3000=-9.0, eq_8000=-12.0,
                     jpeg_quality=90, jpeg_subsampling=0),
    # --- верх поднят: контуры дребезжат, цвет уходит в звон ---
    "Верх-буст": dict(bitrate=80, sample_rate=44100, layout="planar",
                      eq_170=-10.0, eq_3000=14.0, eq_8000=16.0,
                      jpeg_quality=90, jpeg_subsampling=0),
    # --- ринг-модуляция: интерференция полосами, «металл» ---
    "Металл": dict(bitrate=96, sample_rate=44100, layout="planar",
                   fx_ring=45.0, fx_ring_freq=40.0, fx_chorus=25.0,
                   jpeg_quality=92, jpeg_subsampling=0),
    # --- компрессор + дисторшн: плотный контраст, как печатный оттиск ---
    "Плотный тон": dict(bitrate=96, sample_rate=44100, layout="planar",
                        fx_comp=90.0, fx_comp_threshold=35.0,
                        fx_distortion=45.0, jpeg_quality=90,
                        jpeg_subsampling=0),
}