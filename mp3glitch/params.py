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
    "snake": "змейкой",
    "morton": "Morton / Z-порядок",
    "skew": "косой обход",
    "parity": "по чётности (шахматы)",
    "rgb_routes": "R/G/B разными маршрутами",
}
# Маршруты-«слои» для раскладки rgb_routes: у каждого канала свой порядок обхода.
RGB_ROUTE_CHOICES = ("interleaved", "planar", "snake", "morton", "skew",
                     "parity", "columns")
RGB_ROUTE_LABELS = {
    "interleaved": "построчно",
    "planar": "построчно (слой)",
    "snake": "змейкой",
    "morton": "Morton",
    "skew": "косой",
    "parity": "чётности",
    "columns": "по столбцам",
}
# Раскладки, которые не меняют длину потока, — только их можно чередовать
# между проходами (блоки дополняют кадр и сбили бы длину PCM).
SWAP_LAYOUTS = ("", "interleaved", "planar", "columns", "snake", "morton",
                "skew", "parity", "rgb_routes")
# Размеры гранулы для зерновой петли: 96, 192, 384 сэмпла.
GRAIN_SIZES = (96, 192, 384)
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
    skew_step: float = 4.0    # шаг косого обхода, % ширины на строку
    layout_alt: str = ""      # раскладка для второго прохода ("" — не менять)
    route_r: str = "interleaved"   # маршруты каналов для layout="rgb_routes"
    route_g: str = "snake"
    route_b: str = "skew"
    # --- до кодека
    posterize: int = 0        # уровней на канал (0 = выкл, 2-8)
    dither: float = 0.0       # дизеринг при постеризации, 0-100 %
    noise: float = 0.0        # шум перед кодированием, в уровнях
    gain: float = 1.0         # амплитуда PCM (меньше — тише и мягче)
    crush_bits: int = 8       # бит на канал до кодека (8 = выкл)
    # --- сам кодек
    stream_cut: float = 0.0   # обрезка хвоста mp3, доля файла
    corrupt: float = 0.0      # доля повреждённых байт в mp3
    split_spread: float = 0.0 # разброс битрейтов по каналам R/G/B, %
    passes: int = 1           # повторных mp3-циклов
    # --- аудио-эффекты до кодека (сигнал = пиксели как PCM)
    fx_distortion: float = 0.0     # драйв дисторшна, 0-100 %
    fx_saturator: float = 0.0      # мягкая асимметричная сатурация, 0-100 %
    fx_delay: float = 0.0          # уровень эха, 0-100 %
    fx_delay_time: float = 40.0    # задержка эха, мс
    fx_delay_feedback: float = 40.0  # повторы эха, 0-90 %
    fx_reverb: float = 0.0         # уровень реверба, 0-100 %
    fx_reverb_size: float = 45.0   # длина/густота реверба, 0-100 %
    fx_formant: float = 0.0        # сдвиг формант (спектральной оболочки), %
    fx_comp: float = 0.0           # сила компрессии, 0-100 %
    fx_comp_threshold: float = 50.0  # порог компрессора, 0-100 %
    fx_chorus: float = 0.0         # уровень хоруса, 0-100 %
    fx_chorus_rate: float = 30.0   # скорость LFO хоруса, 0-100 %
    fx_phaser: float = 0.0         # глубина фейзера, 0-100 %
    fx_phaser_rate: float = 30.0   # скорость LFO фейзера, 0-100 %
    fx_flanger: float = 0.0        # глубина фленжера, 0-100 %
    fx_flanger_rate: float = 20.0  # скорость LFO фленжера, 0-100 %
    fx_ring: float = 0.0           # глубина ринг-модуляции, 0-100 %
    fx_ring_freq: float = 55.0     # частота несущей, Гц
    # --- спектральные эффекты (фаза и магнитуды считаются построчно)
    fx_phase_glass: float = 0.0    # фазовое стекло: глубина 0-100 % (до 3 рад)
    fx_snapshot: float = 0.0       # спектральный слепок: чужая фактура, 0-100 %
    fx_bin_shift: float = 0.0      # сдвиг спектра по частоте, 0-100 %
    # --- транспорт и гранулы
    fx_grain_loop: float = 0.0     # зерновая петля: доля гранул, 0-100 %
    fx_grain_size: float = 192.0   # гранула в сэмплах: 96/192/384
    fx_transport: float = 0.0      # неровный транспорт: глубина 0-100 %
    # --- нелинейности
    fx_wavefold: float = 0.0       # складки напряжения, 0-100 %
    fx_hysteresis: float = 0.0     # магнитная память: направленные хвосты
    # --- взаимные эффекты между каналами и уровнями
    fx_vocoder: float = 0.0        # межполосный паразит: R→G→B→R
    fx_convolution: float = 0.0    # чужая свёртка: кусок кадра как ядро
    fx_haar: float = 0.0           # лестница масштабов (Haar), 0-100 %
    fx_bitfloor: float = 0.0       # микшер битовых этажей, 0-100 %
    fx_predict: float = 0.0        # предсказатель с утечкой: 0-100 %
    fx_predict_leak: float = 94.0  # коэффициент утечки a, 90-99 %
    # --- эквалайзер (6 полос, усиление в дБ, -18..18)
    eq_60: float = 0.0
    eq_170: float = 0.0
    eq_400: float = 0.0
    eq_1000: float = 0.0
    eq_3000: float = 0.0
    eq_8000: float = 0.0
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
            skew_step=_clamp(self.skew_step, 0.0, 40.0),
            layout_alt=(self.layout_alt if self.layout_alt in SWAP_LAYOUTS
                        else ""),
            route_r=self.route_r if self.route_r in RGB_ROUTE_CHOICES
            else "planar",
            route_g=self.route_g if self.route_g in RGB_ROUTE_CHOICES
            else "snake",
            route_b=self.route_b if self.route_b in RGB_ROUTE_CHOICES
            else "skew",
            posterize=0 if int(self.posterize) < 2 else min(8, int(self.posterize)),
            dither=_clamp(self.dither, 0.0, 100.0),
            noise=_clamp(self.noise, 0.0, 100.0),
            gain=_clamp(self.gain, 0.05, 1.0),
            crush_bits=_clamp_int(self.crush_bits, 1, 8),
            stream_cut=_clamp(self.stream_cut, 0.0, 0.95),
            corrupt=_clamp(self.corrupt, 0.0, 20.0),
            split_spread=_clamp(self.split_spread, 0.0, 100.0),
            passes=_clamp_int(self.passes, 1, 8),
            fx_distortion=_clamp(self.fx_distortion, 0.0, 100.0),
            fx_saturator=_clamp(self.fx_saturator, 0.0, 100.0),
            fx_delay=_clamp(self.fx_delay, 0.0, 100.0),
            fx_delay_time=_clamp(self.fx_delay_time, 1.0, 500.0),
            fx_delay_feedback=_clamp(self.fx_delay_feedback, 0.0, 90.0),
            fx_reverb=_clamp(self.fx_reverb, 0.0, 100.0),
            fx_reverb_size=_clamp(self.fx_reverb_size, 0.0, 100.0),
            fx_formant=_clamp(self.fx_formant, -100.0, 100.0),
            fx_comp=_clamp(self.fx_comp, 0.0, 100.0),
            fx_comp_threshold=_clamp(self.fx_comp_threshold, 0.0, 100.0),
            fx_chorus=_clamp(self.fx_chorus, 0.0, 100.0),
            fx_chorus_rate=_clamp(self.fx_chorus_rate, 0.0, 100.0),
            fx_phaser=_clamp(self.fx_phaser, 0.0, 100.0),
            fx_phaser_rate=_clamp(self.fx_phaser_rate, 0.0, 100.0),
            fx_flanger=_clamp(self.fx_flanger, 0.0, 100.0),
            fx_flanger_rate=_clamp(self.fx_flanger_rate, 0.0, 100.0),
            fx_ring=_clamp(self.fx_ring, 0.0, 100.0),
            fx_ring_freq=_clamp(self.fx_ring_freq, 1.0, 2000.0),
            fx_phase_glass=_clamp(self.fx_phase_glass, 0.0, 100.0),
            fx_snapshot=_clamp(self.fx_snapshot, 0.0, 100.0),
            fx_bin_shift=_clamp(self.fx_bin_shift, 0.0, 100.0),
            fx_grain_loop=_clamp(self.fx_grain_loop, 0.0, 100.0),
            fx_grain_size=float(min(GRAIN_SIZES,
                                    key=lambda g: abs(g - self.fx_grain_size))),
            fx_transport=_clamp(self.fx_transport, 0.0, 100.0),
            fx_wavefold=_clamp(self.fx_wavefold, 0.0, 100.0),
            fx_hysteresis=_clamp(self.fx_hysteresis, 0.0, 100.0),
            fx_vocoder=_clamp(self.fx_vocoder, 0.0, 100.0),
            fx_convolution=_clamp(self.fx_convolution, 0.0, 100.0),
            fx_haar=_clamp(self.fx_haar, 0.0, 100.0),
            fx_bitfloor=_clamp(self.fx_bitfloor, 0.0, 100.0),
            fx_predict=_clamp(self.fx_predict, 0.0, 100.0),
            fx_predict_leak=_clamp(self.fx_predict_leak, 90.0, 99.0),
            eq_60=_clamp(self.eq_60, -18.0, 18.0),
            eq_170=_clamp(self.eq_170, -18.0, 18.0),
            eq_400=_clamp(self.eq_400, -18.0, 18.0),
            eq_1000=_clamp(self.eq_1000, -18.0, 18.0),
            eq_3000=_clamp(self.eq_3000, -18.0, 18.0),
            eq_8000=_clamp(self.eq_8000, -18.0, 18.0),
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
                  layout="planar", block_side=6.0, noise=0.0, gain=1.0,
                  stream_cut=0.0, passes=1, jpeg_quality=94, jpeg_subsampling=0,
                  jpeg_passes=1),
    # --- цветной мрамор: сырые байты как int16, структура рассыпается ---
    "Мрамор": dict(bitrate=128, sample_rate=44100, channels=1, mode="raw16",
                   layout="interleaved", jpeg_quality=92, jpeg_subsampling=0),
    # --- кодирование в серое: интерлив при низком битрейте режет цвет ---
    "В серое": dict(bitrate=32, sample_rate=44100, channels=1, mode="value",
                    layout="interleaved", jpeg_quality=92, jpeg_subsampling=0),
    # --- шум до кодека перераспределяет биты ---
    "Зерно": dict(bitrate=48, sample_rate=22050, channels=1, mode="value",
                  layout="interleaved", noise=6.0, jpeg_quality=86,
                  jpeg_subsampling=2),
    # --- постеризация и дизеринг перед кодеком ---
    "Плакат": dict(bitrate=64, sample_rate=44100, layout="planar",
                   posterize=3, dither=45.0, jpeg_quality=92,
                   jpeg_subsampling=0),
    # --- раздельные битрейты каналов: цвет разваливается послойно ---
    "Разнослой": dict(bitrate=16, sample_rate=44100, layout="planar",
                      mode="value", split_spread=100.0, posterize=4,
                      dither=30.0, jpeg_quality=92, jpeg_subsampling=0),

    # ============ разрушение потока и цвет ============
    # --- чёрно-белый глитч: raw16 + шум + два прохода глушат цвет ---
    "ЧБ Глитч": dict(sample_rate=44100, channels=2, bitrate=32, mode="raw16",
                     layout="interleaved", noise=8.0, passes=2,
                     jpeg_quality=80, jpeg_subsampling=2, jpeg_passes=2),
    # --- битый поток: обрезка и порча байт mp3 ---
    "Битый поток": dict(sample_rate=22050, channels=1, bitrate=48,
                        mode="value", layout="interleaved", stream_cut=0.04,
                        corrupt=0.2, passes=1, jpeg_quality=82,
                        jpeg_subsampling=2),
    # --- RGB-глитч: raw16 по каналам с поднятым верхом эквалайзера ---
    "RGB-Глитч": dict(sample_rate=48000, channels=2, bitrate=32, mode="raw16",
                      layout="planar", block_side=13.0, gain=0.5,
                      eq_60=-8.0, eq_170=-4.0, eq_3000=4.0, eq_8000=8.0,
                      jpeg_quality=92, jpeg_subsampling=0),

    # ============ эквалайзер ============
    # --- низ поднят, верх срезан: цвет уплотняется в пятна ---
    "Бас-буст": dict(bitrate=80, sample_rate=44100, layout="planar",
                     eq_60=15.0, eq_170=12.0, eq_3000=-9.0, eq_8000=-12.0,
                     jpeg_quality=90, jpeg_subsampling=0),
    # --- верх поднят: контуры дребезжат, цвет уходит в звон ---
    "Верх-буст": dict(bitrate=80, sample_rate=44100, layout="planar",
                      eq_170=-10.0, eq_3000=14.0, eq_8000=16.0,
                      jpeg_quality=90, jpeg_subsampling=0),
    # --- V-образная кривая: середина вырезана, края подняты ---
    "Контур": dict(bitrate=80, sample_rate=44100, layout="planar",
                   eq_60=12.0, eq_170=-8.0, eq_400=-10.0, eq_1000=-6.0,
                   eq_3000=12.0, eq_8000=10.0, jpeg_quality=92,
                   jpeg_subsampling=0),

    # ============ форманта ============
    # --- оболочка спектра сдвинута вверх: цвет «сушится», растёт зерно ---
    "Формант вверх": dict(bitrate=96, sample_rate=44100, layout="planar",
                          fx_formant=55.0, jpeg_quality=92,
                          jpeg_subsampling=0),
    # --- оболочка вниз: цвет «мокрый», переходы размазаны ---
    "Формант вниз": dict(bitrate=96, sample_rate=44100, layout="planar",
                         fx_formant=-55.0, jpeg_quality=92,
                         jpeg_subsampling=0),

    # ============ динамика ============
    # --- компрессор + дисторшн: плотный контраст, как печатный оттиск ---
    "Плотный тон": dict(bitrate=96, sample_rate=44100, layout="planar",
                        fx_comp=90.0, fx_comp_threshold=35.0,
                        fx_distortion=45.0, jpeg_quality=90,
                        jpeg_subsampling=0),
    # --- сатурация: тёплый мягкий перегруз, цвет густеет ---
    "Лампа": dict(bitrate=96, sample_rate=44100, layout="planar",
                  fx_saturator=65.0, jpeg_quality=92, jpeg_subsampling=0),

    # ============ модуляция ============
    # --- ринг-модуляция: интерференция полосами, «металл» ---
    "Металл": dict(bitrate=96, sample_rate=44100, layout="planar",
                   fx_ring=45.0, fx_ring_freq=40.0, fx_chorus=25.0,
                   jpeg_quality=92, jpeg_subsampling=0),
    # --- хорус: контуры двоятся с плавающей задержкой ---
    "Двойник": dict(bitrate=96, sample_rate=44100, layout="planar",
                    fx_chorus=85.0, fx_chorus_rate=35.0, jpeg_quality=92,
                    jpeg_subsampling=0),
    # --- фейзер: бегущие провалы в спектре, цвет плывёт ---
    "Фейзер": dict(bitrate=96, sample_rate=44100, layout="planar",
                   fx_phaser=85.0, fx_phaser_rate=25.0, jpeg_quality=92,
                   jpeg_subsampling=0),
    # --- VHS-Like: компрессор + медленный фейзер + кривой эквалайзер ============
    # --- плёнка с выцветшим верхом и «плывущим» цветом ---
    "VHS-Like": dict(sample_rate=22050, channels=1, bitrate=48, noise=6.0,
                     layout="interleaved", fx_formant=10.0, fx_comp=67.0,
                     fx_comp_threshold=14.0, fx_phaser=100.0,
                     fx_phaser_rate=1.0, eq_60=4.0, eq_170=-4.0, eq_400=10.0,
                     eq_1000=-8.0, eq_3000=6.0, eq_8000=-7.0,
                     jpeg_quality=86, jpeg_subsampling=2),

    # ============ время ============
    # --- эхо: сигнал повторяется со сдвигом, двойные контуры ---
    "Эхо": dict(bitrate=80, sample_rate=44100, layout="planar",
                fx_delay=55.0, fx_delay_time=60.0, fx_delay_feedback=55.0,
                jpeg_quality=92, jpeg_subsampling=0),
    # --- реверб: диффузный хвост, размытие и «стекло» ---
    "Стекло": dict(bitrate=80, sample_rate=44100, layout="planar",
                   fx_reverb=100.0, fx_reverb_size=100.0,
                   fx_formant=45.0, jpeg_quality=92, jpeg_subsampling=0),

    # ============ комбинации ============
    # --- поплывшая плёнка: хорус, сатурация и срезанный верх ---
    "Плёнка": dict(bitrate=80, sample_rate=44100, layout="planar",
                   fx_chorus=55.0, fx_chorus_rate=12.0, fx_saturator=40.0,
                   eq_8000=-8.0, jpeg_quality=90, jpeg_subsampling=0),
    # --- кислота: сатурация, широкие полосы фейзера, верх в плюс ---
    "Кислота": dict(bitrate=80, sample_rate=44100, layout="planar",
                    fx_saturator=50.0, fx_phaser=60.0, fx_phaser_rate=10.0,
                    eq_3000=8.0, eq_8000=10.0, jpeg_quality=92,
                    jpeg_subsampling=0),

    # ==================== раскладки: как читается кадр ====================
    # --- змейка: кадровые границы mp3 режут строки с разных сторон ---
    # Битрейт низкий специально: на 64 кбит/с кодек переживает перестановку
    # почти без потерь и разница не видна, а на 24 кбит/с у него нет выбора.
    "Змейка": dict(bitrate=24, sample_rate=44100, layout="snake",
                   jpeg_quality=92, jpeg_subsampling=0),
    # --- Morton: кодек тратит биты на квадратики, а не на строки ---
    "Мортон": dict(bitrate=16, sample_rate=44100, layout="morton",
                   block_side=20.0, jpeg_quality=92, jpeg_subsampling=0),
    # --- косой обход: вертикали перестают быть вертикалями в потоке ---
    "Косой": dict(bitrate=24, sample_rate=44100, layout="skew",
                  skew_step=12.0, jpeg_quality=92, jpeg_subsampling=0),
    # --- чётности: горизонтальная частота удваивается, шахматная сетка ---
    "Шахматы": dict(bitrate=24, sample_rate=44100, layout="parity",
                    jpeg_quality=92, jpeg_subsampling=0),
    # --- разные маршруты R/G/B: каналы читаются несогласованно ---
    "Три маршрута": dict(bitrate=16, sample_rate=44100, layout="rgb_routes",
                         route_r="morton", route_g="snake", route_b="skew",
                         skew_step=14.0, block_side=18.0, jpeg_quality=92,
                         jpeg_subsampling=0),
    # --- смена раскладки между проходами: некоммутирующая пара ---
    "Двойной обход": dict(bitrate=24, sample_rate=44100, layout="snake",
                          layout_alt="columns", passes=2, jpeg_quality=90,
                          jpeg_subsampling=0),

    # ==================== спектр ====================
    # --- фазовое стекло: фаза крутится, магнитуды и бюджет целы ---
    "Стеклянная фаза": dict(bitrate=80, sample_rate=44100, layout="planar",
                            fx_phase_glass=100.0, jpeg_quality=92,
                            jpeg_subsampling=0),
    # --- слепок: чужая фактура внутри объекта ---
    "Слепок": dict(bitrate=64, sample_rate=44100, layout="planar",
                   fx_snapshot=100.0, jpeg_quality=92, jpeg_subsampling=0),
    # --- биения: цветовые полосы от сложения спектра с его сдвигом ---
    "Биения": dict(bitrate=80, sample_rate=44100, layout="planar",
                   fx_bin_shift=100.0, jpeg_quality=92, jpeg_subsampling=0),

    # ==================== транспорт ====================
    # --- зерновая петля: пересыпанная фактура, ровные ряды срывов ---
    "Гранулы": dict(bitrate=64, sample_rate=44100, layout="planar",
                    fx_grain_loop=55.0, fx_grain_size=192.0, jpeg_quality=92,
                    jpeg_subsampling=0),
    # --- неровный транспорт: строки «дышат», вертикали гуляют ---
    "Неровный ход": dict(bitrate=80, sample_rate=44100, layout="planar",
                         fx_transport=100.0, jpeg_quality=92,
                         jpeg_subsampling=0),

    # ==================== нелинейности ====================
    # --- складки: пересветы получают структуру вместо заливки ---
    "Складки": dict(bitrate=80, sample_rate=44100, layout="planar",
                    fx_wavefold=40.0, jpeg_quality=92, jpeg_subsampling=0),
    # --- магнитная память: направленные хвосты по яркости ---
    "Магнит": dict(bitrate=80, sample_rate=44100, layout="planar",
                   fx_hysteresis=100.0, jpeg_quality=92, jpeg_subsampling=0),

    # ==================== взаимные ====================
    # --- вокодер: цвета протекают друг в друга по кругу ---
    "Протечка": dict(bitrate=64, sample_rate=44100, channels=2,
                     layout="planar", fx_vocoder=100.0, jpeg_quality=92,
                     jpeg_subsampling=0),
    # --- своя свёртка: ядро — кусок этого же кадра, второй контур ---
    "Отражение": dict(bitrate=80, sample_rate=44100, layout="planar",
                      fx_convolution=100.0, jpeg_quality=92,
                      jpeg_subsampling=0),
    # --- лестница масштабов: крупное и мелкое меняются деталями ---
    "Лестница": dict(bitrate=80, sample_rate=44100, layout="planar",
                     fx_haar=85.0, jpeg_quality=92, jpeg_subsampling=0),
    # --- битовые этажи: младшие разряды уезжают отдельно ---
    "Этажи": dict(bitrate=80, sample_rate=44100, layout="planar",
                  fx_bitfloor=100.0, jpeg_quality=92, jpeg_subsampling=0),
    # --- предсказатель: ошибка предсказания уходит в mp3 ---
    "Предсказатель": dict(bitrate=48, sample_rate=44100, layout="planar",
                          fx_predict=100.0, fx_predict_leak=96.0,
                          jpeg_quality=92, jpeg_subsampling=0),
}