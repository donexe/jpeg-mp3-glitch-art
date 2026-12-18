/* Описание ручек интерфейса — один в один с настольной версией (gui.py).

   Каждый элемент несёт `key` — имя поля `Params` (или служебное имя), по
   которому значение читается и пишется в словарь параметров. Поэтому здесь
   нет ничего от движка: если в params.py добавят поле, оно появится в
   словаре пресета, а интерфейс подхватит его сам.

   Типы элементов:
     slider  { key, label, min, max, step, dec, unit, hint, fmt, dep }
     select  { key, label, options: [{value, label}], dep }
     check   { key, label, dep }
     note    { text }
     label   { text }        — заголовок раздела «эффекты до кодека»

   `dep` — имя другого ключа: поле активно, только когда тот не ноль/включён.
   Формат значения: fmt(v) -> строка; dec — знаков после запятой для округления. */

export const SECTIONS = [
  {
    id: 'presets', title: 'Пресеты', group: 'stream', open: true, presets: true,
  },
  {
    id: 'stream', title: 'Поток mp3', group: 'stream', open: true,
    items: [
      { type: 'slider', key: 'bitrate', label: 'Битрейт, кбит/с', min: 8, max: 320, step: 8,
        hint: 'Меньше — сильнее разрушение' },
      { type: 'select', key: 'sample_rate', label: 'Частота, Гц', numeric: true,
        options: [8000, 11025, 16000, 22050, 32000, 44100, 48000].map(v => ({ value: v, label: String(v) })) },
      { type: 'select', key: 'channels', label: 'Каналы', numeric: true,
        options: [{ value: 1, label: 'моно' }, { value: 2, label: 'стерео' }] },
      { type: 'slider', key: 'split_spread', label: 'Разброс битрейтов каналов, %', min: 0, max: 100, step: 1,
        hint: 'R, G и B кодируются разными битрейтами — цвет разваливается послойно' },
      { type: 'check', key: 'vbr', label: 'переменный битрейт (VBR)' },
      { type: 'slider', key: 'vbr_quality', label: 'Качество VBR, 0–9', min: 0, max: 9, step: 1, dep: 'vbr',
        hint: 'Работает при VBR: 0 — лучшее качество, 9 — хуже' },
    ],
  },
  {
    id: 'layout', title: 'Раскладка пикселей', group: 'stream', open: true,
    items: [
      { type: 'select', key: 'mode', label: 'Режим', options: 'modes' },
      { type: 'select', key: 'layout', label: 'Порядок', options: 'layouts' },
      { type: 'slider', key: 'block_side', label: 'Сторона плитки / квадранта, % ширины', min: 1, max: 30, step: 1,
        hint: 'Работает при порядке «блоками» и в Morton: артефакты локализуются в квадратах' },
      { type: 'slider', key: 'skew_step', label: 'Шаг косого обхода, % ширины', min: 0, max: 40, step: 1, dep: ['layout', 'skew'],
        hint: 'Работает при порядке «косой обход»: каждая строка начинается со сдвигом, кадровые границы идут по диагонали' },
      { type: 'select', key: 'layout_alt', label: 'Второй проход', options: 'layouts', emptyOption: '—' },
      { type: 'select', key: 'route_r', label: 'Маршрут R', options: 'routes', dep: ['layout', 'rgb_routes'] },
      { type: 'select', key: 'route_g', label: 'Маршрут G', options: 'routes', dep: ['layout', 'rgb_routes'] },
      { type: 'select', key: 'route_b', label: 'Маршрут B', options: 'routes', dep: ['layout', 'rgb_routes'] },
      { type: 'note', text: 'Порядок обхода решает, выживет ли цвет: «по каналам» его сохраняет, «RGB подряд» уводит в серый. Змейка, Morton, косой обход и чётности переставляют соседство — кодек видит вместо строк совсем другие области кадра. Второй проход берёт другую раскладку: перестановки до и после mp3 не коммутируют.' },
    ],
  },
  {
    id: 'prep', title: 'Подготовка сигнала', group: 'stream', open: true,
    items: [
      { type: 'slider', key: 'posterize', label: 'Постеризация, уровней', min: 0, max: 8, step: 1,
        hint: '0 — выкл. Мало уровней — плакат' },
      { type: 'slider', key: 'dither', label: 'Дизеринг, %', min: 0, max: 100, step: 1, dep: ['posterize', 2, '>='],
        hint: 'Разбивает ступени постеризации в зерно' },
      { type: 'slider', key: 'crush_bits', label: 'Бит на канал', min: 1, max: 8, step: 1,
        hint: 'Меньше — грубее лестница уровней' },
      { type: 'slider', key: 'gain', label: 'Амплитуда, %', min: 5, max: 100, step: 1, unitScale: 100,
        hint: 'Тише сигнал — мягче звон кодека' },
      { type: 'slider', key: 'noise', label: 'Шум перед кодеком', min: 0, max: 40, step: 1,
        hint: 'Кодек тратит биты на зерно, детали уходят' },
    ],
  },

  { type: 'label', text: 'Эффекты до кодека' },

  {
    id: 'eq', title: 'Эквалайзер', sub: '6 полос', group: 'tone', open: true,
    items: [
      { type: 'note', text: 'Усиление в дБ на полосе. Плюс — подчёркивает частоту, минус — убирает. Крайние полосы сильнее всего меняют картинку.' },
      { type: 'slider', key: 'eq_60', label: '60 Гц', min: -18, max: 18, step: 1, fmt: 'db' },
      { type: 'slider', key: 'eq_170', label: '170 Гц', min: -18, max: 18, step: 1, fmt: 'db' },
      { type: 'slider', key: 'eq_400', label: '400 Гц', min: -18, max: 18, step: 1, fmt: 'db' },
      { type: 'slider', key: 'eq_1000', label: '1 кГц', min: -18, max: 18, step: 1, fmt: 'db' },
      { type: 'slider', key: 'eq_3000', label: '3 кГц', min: -18, max: 18, step: 1, fmt: 'db' },
      { type: 'slider', key: 'eq_8000', label: '8 кГц', min: -18, max: 18, step: 1, fmt: 'db' },
    ],
  },
  {
    id: 'dyn', title: 'Динамика', group: 'tone', open: false,
    items: [
      { type: 'note', text: 'Компрессор прижимает громкое, сатуратор добавляет тёплый перегруз, дисторшн — жёсткий.' },
      { type: 'slider', key: 'fx_comp', label: 'Компрессия, %', min: 0, max: 100, step: 1,
        hint: 'Прижимает громкое, подтягивает тихое — ровнее тон' },
      { type: 'slider', key: 'fx_comp_threshold', label: 'Порог компрессора, %', min: 0, max: 100, step: 1, dep: 'fx_comp',
        hint: 'Ниже порог — сильнее прижимает' },
      { type: 'slider', key: 'fx_saturator', label: 'Сатурация, %', min: 0, max: 100, step: 1,
        hint: 'Мягкий асимметричный перегруз — цвет густеет' },
      { type: 'slider', key: 'fx_distortion', label: 'Дисторшн, %', min: 0, max: 100, step: 1,
        hint: 'Драйв и жёсткое ограничение — контраст и грязь' },
    ],
  },
  {
    id: 'formant', title: 'Форманта', group: 'tone', open: false,
    items: [
      { type: 'note', text: 'Сдвиг спектральной оболочки: меняет масштаб зерна, не растягивая картинку. Минус — цвет «мокрый», плюс — сухой и зернистый.' },
      { type: 'slider', key: 'fx_formant', label: 'Сдвиг форманты, %', min: -100, max: 100, step: 1, fmt: 'plus',
        hint: '±100 — сдвиг на октаву' },
    ],
  },
  {
    id: 'mod', title: 'Модуляция', group: 'time', open: false,
    items: [
      { type: 'note', text: 'Всё «плавающее»: хорус двоит контуры, фленжер даёт гребёнку, фейзер — бегущие провалы, ринг — интерференцию полосами.' },
      { type: 'slider', key: 'fx_chorus', label: 'Хорус, %', min: 0, max: 100, step: 1,
        hint: 'Дрожание и двоение линий' },
      { type: 'slider', key: 'fx_chorus_rate', label: 'Скорость хоруса, %', min: 0, max: 100, step: 1, dep: 'fx_chorus' },
      { type: 'slider', key: 'fx_flanger', label: 'Фленжер, %', min: 0, max: 100, step: 1,
        hint: 'Короткая плавающая задержка — поперечные полосы' },
      { type: 'slider', key: 'fx_flanger_rate', label: 'Скорость фленжера, %', min: 0, max: 100, step: 1, dep: 'fx_flanger' },
      { type: 'slider', key: 'fx_phaser', label: 'Фейзер, %', min: 0, max: 100, step: 1,
        hint: 'Бегущие провалы в спектре — цвет плывёт' },
      { type: 'slider', key: 'fx_phaser_rate', label: 'Скорость фейзера, %', min: 0, max: 100, step: 1, dep: 'fx_phaser' },
      { type: 'slider', key: 'fx_ring', label: 'Ринг-модуляция, %', min: 0, max: 100, step: 1,
        hint: 'Металлический тон и цветовые искажения' },
      { type: 'slider', key: 'fx_ring_freq', label: 'Несущая, Гц', min: 1, max: 500, step: 1, dep: 'fx_ring',
        hint: 'Низкие частоты — широкие полосы, высокие — рябь' },
    ],
  },
  {
    id: 'space', title: 'Пространство', group: 'time', open: false,
    items: [
      { type: 'note', text: 'Дилей повторяет сигнал со сдвигом во времени, реверб размазывает его в диффузный хвост.' },
      { type: 'slider', key: 'fx_delay', label: 'Дилей, %', min: 0, max: 100, step: 1,
        hint: 'Эхо: сигнал повторяется со сдвигом — двойные контуры' },
      { type: 'slider', key: 'fx_delay_time', label: 'Время дилея, мс', min: 5, max: 200, step: 1, dep: 'fx_delay' },
      { type: 'slider', key: 'fx_delay_feedback', label: 'Повторы дилея, %', min: 0, max: 90, step: 1, dep: 'fx_delay' },
      { type: 'slider', key: 'fx_reverb', label: 'Реверб, %', min: 0, max: 100, step: 1,
        hint: 'Диффузный хвост отражений — размытие и «стекло»' },
      { type: 'slider', key: 'fx_reverb_size', label: 'Размер реверба, %', min: 0, max: 100, step: 1, dep: 'fx_reverb' },
    ],
  },
  {
    id: 'spec', title: 'Спектр', group: 'spectrum', open: false,
    items: [
      { type: 'note', text: 'Три способа соврать кодеку о содержимом строки. Магнитуды — это «сколько» каждой частоты, фаза — «где» она стоит; mp3 распределяет биты по магнитудам.' },
      { type: 'slider', key: 'fx_phase_glass', label: 'Фазовое стекло, %', min: 0, max: 100, step: 1,
        hint: 'Крутится только фаза: магнитуды целы, бюджет кодека тот же, а детали внутри строки съезжают' },
      { type: 'slider', key: 'fx_snapshot', label: 'Спектральный слепок, %', min: 0, max: 100, step: 1,
        hint: 'Магнитуды берутся от другого участка потока — внутри объекта появляется чужая фактура' },
      { type: 'slider', key: 'fx_bin_shift', label: 'Сдвиг частот, %', min: 0, max: 100, step: 1,
        hint: 'Весь спектр строки переезжает вверх: цветовые биения полосами' },
    ],
  },
  {
    id: 'transport', title: 'Транспорт и гранулы', group: 'scan', open: false,
    items: [
      { type: 'note', text: 'Как читается сигнал: кусками или с неровной скоростью. Длина потока при этом не меняется.' },
      { type: 'slider', key: 'fx_grain_loop', label: 'Зерновая петля, %', min: 0, max: 100, step: 1,
        hint: 'Куски читаются повторно, часть задом наперёд' },
      { type: 'slider', key: 'fx_grain_size', label: 'Гранула, сэмплов', min: 96, max: 384, step: 96, dep: 'fx_grain_loop',
        hint: '96 / 192 / 384 — чем крупнее, тем грубее срывы' },
      { type: 'slider', key: 'fx_transport', label: 'Неровный транспорт, %', min: 0, max: 100, step: 1,
        hint: 'Скорость чтения гуляет, период не кратен строке — строки съезжают друг относительно друга' },
    ],
  },
  {
    id: 'nonlin', title: 'Неравномерность', group: 'scan', open: false,
    items: [
      { type: 'note', text: 'Кривые, которые не просто обрезают сигнал, а помнят его историю.' },
      { type: 'slider', key: 'fx_wavefold', label: 'Складки напряжения, %', min: 0, max: 100, step: 1,
        hint: 'Wavefolding: пересветы складываются внутрь и получают структуру вместо ровной заливки' },
      { type: 'slider', key: 'fx_hysteresis', label: 'Магнитная память, %', min: 0, max: 100, step: 1,
        hint: 'Разные пороги вверх и вниз — направленные хвосты' },
    ],
  },
  {
    id: 'mutual', title: 'Взаимные', group: 'spectrum', open: false,
    items: [
      { type: 'note', text: 'Эффекты, которым нужен не один сигнал, а несколько: каналы друг друга, кусок кадра как ядро, разряды по отдельности.' },
      { type: 'slider', key: 'fx_vocoder', label: 'Межполосный паразит, %', min: 0, max: 100, step: 1,
        hint: 'Огибающая R управляет G, G — B, B — R: цвета протекают друг в друга' },
      { type: 'slider', key: 'fx_convolution', label: 'Чужая свёртка, %', min: 0, max: 100, step: 1,
        hint: 'Ядро фильтра — кусок этого же кадра' },
      { type: 'slider', key: 'fx_haar', label: 'Лестница масштабов, %', min: 0, max: 100, step: 1,
        hint: 'Haar: крупное и мелкое обмениваются деталями' },
      { type: 'slider', key: 'fx_bitfloor', label: 'Битовые этажи, %', min: 0, max: 100, step: 1,
        hint: 'Младшие разряды уезжают по потоку отдельно от старших' },
      { type: 'slider', key: 'fx_predict', label: 'Предсказатель, %', min: 0, max: 100, step: 1,
        hint: 'В mp3 уходит ошибка предсказания, после декода разворачивается обратно' },
      { type: 'slider', key: 'fx_predict_leak', label: 'Утечка предсказателя, %', min: 90, max: 99, step: 1, dep: 'fx_predict',
        hint: 'a: ближе к 99 — предсказание точнее, плавные участки почти бесплатны' },
    ],
  },
  {
    id: 'codec', title: 'Кодек', group: 'stream', open: true,
    items: [
      { type: 'note', text: 'Сигнал уже собран: здесь он уходит в mp3, а эти ручки ломают сжатый поток на выходе.' },
      { type: 'slider', key: 'passes', label: 'Проходов mp3', min: 1, max: 6, step: 1,
        hint: 'Каждый проход наращивает разрушение' },
      { type: 'slider', key: 'stream_cut', label: 'Обрезка потока, %', min: 0, max: 90, step: 1, unitScale: 100,
        hint: 'Ломает синхронизацию декодера — «плашки»' },
      { type: 'slider', key: 'corrupt', label: 'Повредить байты mp3, %', min: 0, max: 10, step: 0.1, dec: 1,
        hint: 'Портит случайные байты сжатого потока' },
    ],
  },
  {
    id: 'general', title: 'Общее', group: 'flat', open: true,
    items: [
      { type: 'slider', key: 'seed', label: 'Seed', min: 0, max: 9999, step: 1,
        hint: 'Фиксирует случайный разброс' },
    ],
  },
  {
    id: 'jpeg', title: 'Финальный jpeg', group: 'out', open: true,
    items: [
      { type: 'slider', key: 'jpeg_quality', label: 'Качество', min: 10, max: 100, step: 1 },
      { type: 'slider', key: 'jpeg_passes', label: 'Перекодирований', min: 1, max: 6, step: 1,
        hint: 'Свои артефакты поверх mp3' },
      { type: 'select', key: 'jpeg_subsampling', label: 'Цвет', numeric: true, options: 'subsamplings' },
      { type: 'check', key: 'jpeg_progressive', label: 'прогрессивный JPEG' },
    ],
  },
];

/* Группы нужны только для цветной метки секции — по ней видно, что за чем. */
export const GROUP_COLORS = {
  stream: 'var(--g-stream)',
  flat: 'var(--g-flat)',
  tone: 'var(--g-tone)',
  spectrum: 'var(--g-spectrum)',
  time: 'var(--g-time)',
  scan: 'var(--g-scan)',
  out: 'var(--g-out)',
};

/* Единицы интерфейса: поля, которые движок хранит долями (0…1), а человек
   видит в процентах. `unitScale` объявлен прямо на ручке. */
