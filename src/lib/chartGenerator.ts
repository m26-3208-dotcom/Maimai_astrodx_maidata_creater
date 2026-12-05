import type { AudioAnalysis } from './audioAnalyzer';

export type DifficultyKey = 'basic' | 'advanced' | 'expert' | 'master';

export interface ParsedNoteEvent {
  time: number;
  raw: string;
  buttons: number[];
  isEach: boolean;
  isBreak: boolean;
  isEx: boolean;
  isHold: boolean;
  isSlide: boolean;
  slideTargets: number[];
  isCenterTouch: boolean;
}

export interface ChartFeatureStats {
  totalBeats: number;
  holds: number;
  slides: number;
  breaks: number;
  ex: number;
  each: number;
}

export interface ChartEntry {
  level: number;
  label: string;
  body: string;
  noteCount: number;
  stats: ChartFeatureStats;
  events: ParsedNoteEvent[];
}

export interface GeneratedChartResult {
  maidataText: string;
  charts: Record<DifficultyKey, ChartEntry>;
}

const SLIDE_OP_REGEX = /[-^><vVpqszw*]/;

function parseSimaiToken(raw: string, time: number): ParsedNoteEvent {
  const parts = raw.split('/');
  const buttons: number[] = [];
  const slideTargets: number[] = [];
  let isBreak = false;
  let isEx = false;
  let isHold = false;
  let isSlide = false;
  let isCenterTouch = false;

  for (const part of parts) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    if (trimmed.includes('C')) isCenterTouch = true;
    if (trimmed.includes('b')) isBreak = true;
    if (trimmed.includes('x')) isEx = true;
    if (trimmed.includes('h')) isHold = true;

    if (SLIDE_OP_REGEX.test(trimmed)) {
      isSlide = true;
      const startMatch = trimmed.match(/^([1-8])/);
      if (startMatch) buttons.push(Number(startMatch[1]));

      // Extract destination button numbers after slide operators
      const targetMatches = trimmed.matchAll(/(?:--|\^\^|pp|qq|[-^><vVpqszw*])([1-8]+)/g);
      for (const m of targetMatches) {
        const digits = m[1];
        slideTargets.push(Number(digits[digits.length - 1]));
      }
    } else {
      const btnMatch = trimmed.match(/^([1-8])/);
      if (btnMatch) {
        buttons.push(Number(btnMatch[1]));
      }
    }
  }

  return {
    time,
    raw,
    buttons,
    isEach: parts.length > 1,
    isBreak,
    isEx,
    isHold,
    isSlide,
    slideTargets,
    isCenterTouch,
  };
}

/**
 * Full Simai chart parser supporting mid-chart `(BPM)` and `{division}` switches,
 * Holds, Slides (- ^ > < v V p q pp qq s z w *), Breaks (b), EX (x), Each (/), and Touch (C).
 */
export function parseSimaiChartBody(
  body: string,
  initialBpm: number,
  firstBeatTime: number
): { events: ParsedNoteEvent[]; stats: ChartFeatureStats } {
  const events: ParsedNoteEvent[] = [];
  const stats: ChartFeatureStats = {
    totalBeats: 0,
    holds: 0,
    slides: 0,
    breaks: 0,
    ex: 0,
    each: 0,
  };

  let currentBpm = initialBpm;
  let currentDiv = 4;
  let currentTime = firstBeatTime;
  let buffer = '';

  const flushSlot = (slotRaw: string) => {
    const trimmed = slotRaw.trim();
    if (trimmed && trimmed !== 'E') {
      stats.totalBeats += 1;
      if (trimmed.includes('h')) stats.holds += 1;
      if (SLIDE_OP_REGEX.test(trimmed)) stats.slides += 1;
      if (trimmed.includes('b')) stats.breaks += 1;
      if (trimmed.includes('x')) stats.ex += 1;
      if (trimmed.includes('/')) stats.each += 1;
      events.push(parseSimaiToken(trimmed, currentTime));
    }
    const stepDuration = (60 / currentBpm) * (4 / currentDiv);
    currentTime += stepDuration;
  };

  for (let i = 0; i < body.length; i++) {
    const ch = body[i];
    if (ch === '\n' || ch === '\r' || ch === ' ') continue;

    if (ch === '(') {
      const endIdx = body.indexOf(')', i);
      if (endIdx !== -1) {
        const bpmVal = Number(body.slice(i + 1, endIdx));
        if (Number.isFinite(bpmVal) && bpmVal > 0) currentBpm = bpmVal;
        i = endIdx;
        continue;
      }
    }

    if (ch === '{') {
      const endIdx = body.indexOf('}', i);
      if (endIdx !== -1) {
        const divVal = Number(body.slice(i + 1, endIdx));
        if (Number.isFinite(divVal) && divVal > 0) currentDiv = divVal;
        i = endIdx;
        continue;
      }
    }

    if (ch === ',') {
      flushSlot(buffer);
      buffer = '';
    } else if (ch === 'E') {
      if (buffer.trim()) flushSlot(buffer);
      break;
    } else {
      buffer += ch;
    }
  }

  return { events, stats };
}

export function buildMaidataFromGeminiCharts(
  title: string,
  artist: string,
  analysis: AudioAnalysis,
  rawCharts: { inote_2: string; inote_3: string; inote_4: string; inote_5: string }
): GeneratedChartResult {
  const { bpm, firstBeatTime } = analysis;

  const parsedBasic = parseSimaiChartBody(rawCharts.inote_2, bpm, firstBeatTime);
  const parsedAdv = parseSimaiChartBody(rawCharts.inote_3, bpm, firstBeatTime);
  const parsedExp = parseSimaiChartBody(rawCharts.inote_4, bpm, firstBeatTime);
  const parsedMas = parseSimaiChartBody(rawCharts.inote_5, bpm, firstBeatTime);

  const maidataText = [
    `&title=${title.trim()}`,
    `&artist=${artist.trim()}`,
    `&wholebpm=${bpm.toFixed(2)}`,
    `&bpm=${bpm.toFixed(2)}`,
    `&offset=${firstBeatTime.toFixed(3)}`,
    `&first=${firstBeatTime.toFixed(3)}`,
    '&des_2=Gemini + librosa',
    '&lv_2=4',
    `&inote_2=${rawCharts.inote_2}`,
    '&des_3=Gemini + librosa',
    '&lv_3=7',
    `&inote_3=${rawCharts.inote_3}`,
    '&des_4=Gemini + librosa',
    '&lv_4=9',
    `&inote_4=${rawCharts.inote_4}`,
    '&des_5=Gemini + librosa',
    '&lv_5=13',
    `&inote_5=${rawCharts.inote_5}`,
    '',
  ].join('\n');

  return {
    maidataText,
    charts: {
      basic: {
        level: 4,
        label: 'Basic',
        body: rawCharts.inote_2,
        noteCount: parsedBasic.stats.totalBeats,
        stats: parsedBasic.stats,
        events: parsedBasic.events,
      },
      advanced: {
        level: 7,
        label: 'Advanced',
        body: rawCharts.inote_3,
        noteCount: parsedAdv.stats.totalBeats,
        stats: parsedAdv.stats,
        events: parsedAdv.events,
      },
      expert: {
        level: 9,
        label: 'Expert',
        body: rawCharts.inote_4,
        noteCount: parsedExp.stats.totalBeats,
        stats: parsedExp.stats,
        events: parsedExp.events,
      },
      master: {
        level: 13,
        label: 'Master',
        body: rawCharts.inote_5,
        noteCount: parsedMas.stats.totalBeats,
        stats: parsedMas.stats,
        events: parsedMas.events,
      },
    },
  };
}

// ---------------------------------------------------------------------------
// Local DSP Algorithmic Fallback Builder (when running quick offline preview)
// ---------------------------------------------------------------------------
function timeToStep(timestamp: number, firstBeat: number, bpm: number, division: number): number {
  const stepsPerBeat = division / 4;
  return Math.round((timestamp - firstBeat) * (bpm / 60) * stepsPerBeat);
}

function stepRingButton(current: number, delta = 1): number {
  return ((((current - 1 + delta) % 8) + 8) % 8) + 1;
}

function renderSlots(bpm: number, division: number, totalSteps: number, slots: Map<number, string>): string {
  const lines: string[] = [`(${bpm.toFixed(2)}){${division}}`];
  let measure: string[] = [];
  for (let step = 0; step <= totalSteps; step++) {
    measure.push(`${slots.get(step) ?? ''},`);
    if (measure.length === division) {
      lines.push(measure.join(''));
      measure = [];
    }
  }
  if (measure.length > 0) lines.push(measure.join(''));
  lines.push('E');
  return lines.join('\n');
}

export function generateDspPreviewPackage(
  title: string,
  artist: string,
  analysis: AudioAnalysis
): GeneratedChartResult {
  const { bpm, firstBeatTime, duration, beatTimes, onsetTimes, onsetStrengths } = analysis;

  // Basic (Lv.4): simple Taps, very occasional Hold
  const basicDiv = 4;
  const basicTotal = Math.max(4, timeToStep(duration, firstBeatTime, bpm, basicDiv));
  const basicSlots = new Map<number, string>();
  let lastBasic = -2;
  let btn = 1;
  beatTimes.forEach((t, idx) => {
    if (t < firstBeatTime - 0.05) return;
    const step = timeToStep(t, firstBeatTime, bpm, basicDiv);
    if (step < 0 || step > basicTotal || step - lastBasic < (bpm >= 135 ? 2 : 1)) return;
    basicSlots.set(step, idx > 0 && idx % 10 === 0 ? `${btn}h[4:1]` : String(btn));
    lastBasic = step;
    btn = stepRingButton(btn, 1);
  });

  // Advanced (Lv.7): basic Holds + basic Slides + occasional Each/Break
  const advDiv = 8;
  const advTotal = Math.max(8, timeToStep(duration, firstBeatTime, bpm, advDiv));
  const advSlots = new Map<number, string>();
  btn = 1;
  beatTimes.forEach((t, idx) => {
    if (t < firstBeatTime - 0.05) return;
    const step = timeToStep(t, firstBeatTime, bpm, advDiv);
    if (step < 0 || step > advTotal) return;
    if (idx % 6 === 0) {
      advSlots.set(step, `${btn}-${stepRingButton(btn, 4)}[4:1]`);
    } else if (idx % 5 === 0) {
      advSlots.set(step, `${btn}h[8:2]`);
    } else if (idx % 8 === 0) {
      advSlots.set(step, `${btn}b/${stepRingButton(btn, 4)}`);
    } else {
      advSlots.set(step, String(btn));
    }
    btn = stepRingButton(btn, 1);
  });

  // Expert (Lv.9): onset-driven Slides (-, ^, v, p, q), EX (x), Break (b)
  const expDiv = 16;
  const expTotal = Math.max(16, timeToStep(duration, firstBeatTime, bpm, expDiv));
  const expSlots = new Map<number, string>();
  let lastExp = -4;
  btn = 1;
  onsetTimes.forEach((t, idx) => {
    if (t < firstBeatTime - 0.05 || (onsetStrengths[idx] ?? 0) < 0.25) return;
    const step = timeToStep(t, firstBeatTime, bpm, expDiv);
    if (step < 0 || step > expTotal || step - lastExp < 2) return;
    if (idx % 7 === 0) {
      const shapes = ['-', '^', 'v', 'p', 'q'];
      const shape = shapes[idx % shapes.length];
      expSlots.set(step, `${btn}${shape}${stepRingButton(btn, 4)}[8:2]/${stepRingButton(btn, 2)}`);
    } else if (idx % 5 === 0) {
      expSlots.set(step, `${btn}xh[8:2]`);
    } else if (idx % 9 === 0) {
      expSlots.set(step, `${btn}b/${stepRingButton(btn, 4)}x`);
    } else {
      expSlots.set(step, idx % 3 === 0 ? `${btn}x` : String(btn));
    }
    lastExp = step;
    btn = stepRingButton(btn, idx % 4 === 0 ? -1 : 1);
  });

  // Master (Lv.13): high-density streams, V/pp/w/* slides, bx, Touch C
  const masDiv = 16;
  const masTotal = Math.max(16, timeToStep(duration, firstBeatTime, bpm, masDiv));
  const masSlots = new Map<number, string>();
  let lastMas = -2;
  btn = 1;
  onsetTimes.forEach((t, idx) => {
    if (t < firstBeatTime - 0.05 || (onsetStrengths[idx] ?? 0) < 0.14) return;
    const step = timeToStep(t, firstBeatTime, bpm, masDiv);
    if (step < 0 || step > masTotal || step - lastMas < 1) return;
    if (idx % 6 === 0) {
      masSlots.set(
        step,
        `${btn}-${stepRingButton(btn, 4)}[8:2]*-${stepRingButton(btn, 2)}[8:2]`
      );
    } else if (idx % 9 === 0) {
      masSlots.set(step, `${btn}V${stepRingButton(btn, 2)}${stepRingButton(btn, 4)}[8:2]/${stepRingButton(btn, -2)}x`);
    } else if (idx % 11 === 0) {
      masSlots.set(step, `${btn}bx/${stepRingButton(btn, 4)}bx`);
    } else if (idx % 13 === 0) {
      masSlots.set(step, `C/${btn}/${stepRingButton(btn, 4)}`);
    } else if (idx % 4 === 0) {
      masSlots.set(step, `${btn}xh[16:4]`);
    } else {
      masSlots.set(step, idx % 2 === 0 ? `${btn}/${stepRingButton(btn, 3)}` : `${btn}x`);
    }
    lastMas = step;
    btn = stepRingButton(btn, idx % 5 === 0 ? -1 : 1);
  });

  return buildMaidataFromGeminiCharts(title, artist, analysis, {
    inote_2: renderSlots(bpm, basicDiv, basicTotal, basicSlots),
    inote_3: renderSlots(bpm, advDiv, advTotal, advSlots),
    inote_4: renderSlots(bpm, expDiv, expTotal, expSlots),
    inote_5: renderSlots(bpm, masDiv, masTotal, masSlots),
  });
}
