import type { AudioAnalysis } from './audioAnalyzer';

export type DifficultyKey = 'basic' | 'advanced' | 'expert' | 'master';

export interface TouchSensorTarget {
  zone: 'A' | 'B' | 'C' | 'D' | 'E';
  sector: number;
  isHold: boolean;
  isFirework: boolean;
}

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
  touches: TouchSensorTarget[];
}

export interface ChartFeatureStats {
  totalBeats: number;
  holds: number;
  slides: number;
  breaks: number;
  ex: number;
  touches: number;
  touchHolds: number;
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
const TOUCH_TOKEN_REGEX = /(?<![a-zA-Z0-9])(C[12]?|[ABDE][1-8])/;
const TOUCH_HOLD_REGEX = /(C[12]?|[ABDE][1-8])(?:f?h|hf)\[/;

function parseTouchSensor(part: string): TouchSensorTarget | null {
  const match = part.match(/^(C[12]?|[ABDE][1-8])(.*)$/);
  if (!match) return null;
  const sensor = match[1];
  const suffix = match[2] ?? '';
  const zone = sensor[0] as TouchSensorTarget['zone'];
  const sector = zone === 'C' ? 0 : Number(sensor.slice(1));
  return {
    zone,
    sector,
    isHold: suffix.includes('h['),
    isFirework: suffix.includes('f'),
  };
}

function parseSimaiToken(raw: string, time: number): ParsedNoteEvent {
  const parts = raw.split('/');
  const buttons: number[] = [];
  const slideTargets: number[] = [];
  const touches: TouchSensorTarget[] = [];
  let isBreak = false;
  let isEx = false;
  let isHold = false;
  let isSlide = false;

  for (const part of parts) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    if (trimmed.includes('b')) isBreak = true;
    if (trimmed.includes('x')) isEx = true;
    if (trimmed.includes('h')) isHold = true;

    const touchParsed = parseTouchSensor(trimmed);
    if (touchParsed) {
      touches.push(touchParsed);
      continue;
    }

    if (SLIDE_OP_REGEX.test(trimmed)) {
      isSlide = true;
      const startMatch = trimmed.match(/^([1-8])/);
      if (startMatch) buttons.push(Number(startMatch[1]));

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
    touches,
  };
}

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
    touches: 0,
    touchHolds: 0,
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
      if (TOUCH_TOKEN_REGEX.test(trimmed)) stats.touches += 1;
      if (TOUCH_HOLD_REGEX.test(trimmed)) stats.touchHolds += 1;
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

function timeToStep(timestamp: number, firstBeat: number, bpm: number, division: number): number {
  const stepsPerBeat = division / 4;
  return Math.round((timestamp - firstBeat) * (bpm / 60) * stepsPerBeat);
}

function stepToTime(step: number, firstBeat: number, bpm: number, division: number): number {
  const stepsPerBeat = division / 4;
  return firstBeat + (step / stepsPerBeat) * (60 / bpm);
}

function stepRingButton(current: number, delta = 1): number {
  return ((((current - 1 + delta) % 8) + 8) % 8) + 1;
}

function oppositeButton(btn: number): number {
  return stepRingButton(btn, 4);
}

function isInHighlight(t: number, highlights: Array<[number, number]>): boolean {
  return highlights.some(([s, e]) => t >= s && t <= e);
}

function isNearAny(t: number, targets: number[], tol = 0.25): boolean {
  return targets.some((target) => Math.abs(t - target) <= tol);
}

function isStrongBeatStep(step: number, division: number): boolean {
  const halfMeasure = Math.max(1, Math.floor(division / 2));
  return step >= 0 && step % halfMeasure === 0;
}

function pickFlowTouch(
  btn: number,
  nextBtn: number,
  variantIdx: number,
  inHighlight = false,
  pairWithTap = false
): string {
  if (inHighlight && variantIdx % 3 === 0) {
    return variantIdx % 2 === 0 ? 'Cf' : 'C';
  }
  if (pairWithTap) {
    const opp = oppositeButton(btn);
    const zones = [`A${opp}`, `B${opp}`, `D${opp}`, `E${opp}`];
    return zones[variantIdx % zones.length];
  }
  const zones = [`B${btn}`, `A${nextBtn}`, `D${nextBtn}`, `E${btn}`];
  return zones[variantIdx % zones.length];
}

function composeVariedSlide(
  startBtn: number,
  variantIdx: number,
  durationTag: string,
  allowAdvancedShapes = true,
  allowStarSplit = false,
  inHighlight = false
): { token: string; nextBtn: number } {
  const cw = variantIdx % 2 === 0;
  const stepDir = cw ? 1 : -1;

  if (!allowAdvancedShapes) {
    const mode = variantIdx % 4;
    if (mode === 0) {
      const endBtn = stepRingButton(startBtn, 4);
      return { token: `${startBtn}-${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
    }
    if (mode === 1) {
      const endBtn = stepRingButton(startBtn, 3 * stepDir);
      return { token: `${startBtn}^${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
    }
    if (mode === 2) {
      const endBtn = stepRingButton(startBtn, 4);
      const arc = cw ? '>' : '<';
      return { token: `${startBtn}${arc}${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
    }
    const endBtn = stepRingButton(startBtn, 2 * stepDir);
    return { token: `${startBtn}v${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
  }

  if (allowStarSplit && (inHighlight ? variantIdx % 4 === 0 : variantIdx % 6 === 0)) {
    const endA = stepRingButton(startBtn, 4);
    const endB = stepRingButton(startBtn, 2 * stepDir);
    if (inHighlight && variantIdx % 8 === 0) {
      return {
        token: `${startBtn}p${endA}${durationTag}*q${endA}${durationTag}`,
        nextBtn: stepRingButton(endA, stepDir),
      };
    }
    const arc = cw ? '>' : '<';
    return {
      token: `${startBtn}-${endA}${durationTag}*${arc}${endB}${durationTag}`,
      nextBtn: stepRingButton(endA, stepDir),
    };
  }

  if (allowStarSplit && variantIdx % 7 === 0) {
    const midBtn = stepRingButton(startBtn, 3 * stepDir);
    const endBtn = stepRingButton(startBtn, 6 * stepDir);
    return { token: `${startBtn}-${midBtn}>${endBtn}[4:2]`, nextBtn: stepRingButton(endBtn, stepDir) };
  }

  if (inHighlight) {
    const hlCycle = variantIdx % 6;
    if (hlCycle === 0) {
      const endBtn = stepRingButton(startBtn, 4);
      return { token: `${startBtn}s${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, 1) };
    }
    if (hlCycle === 1) {
      const endBtn = stepRingButton(startBtn, 4);
      return { token: `${startBtn}z${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, -1) };
    }
    if (hlCycle === 2) {
      const endBtn = stepRingButton(startBtn, 2 * stepDir);
      return { token: `${startBtn}pp${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, 1) };
    }
    if (hlCycle === 3) {
      const endBtn = stepRingButton(startBtn, 2 * stepDir);
      return { token: `${startBtn}qq${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, -1) };
    }
    if (hlCycle === 4) {
      const endBtn = stepRingButton(startBtn, 3 * stepDir);
      return { token: `${startBtn}p${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
    }
    const endBtn = stepRingButton(startBtn, 3 * stepDir);
    return { token: `${startBtn}q${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
  }

  const shapeCycle = variantIdx % 8;
  if (shapeCycle === 0) {
    const endBtn = stepRingButton(startBtn, 3 * stepDir);
    return { token: `${startBtn}^${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
  }
  if (shapeCycle === 1) {
    const endBtn = stepRingButton(startBtn, 4);
    const arc = cw ? '>' : '<';
    return { token: `${startBtn}${arc}${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
  }
  if (shapeCycle === 2) {
    const midBtn = stepRingButton(startBtn, 2 * stepDir);
    const endBtn = stepRingButton(startBtn, 4);
    return { token: `${startBtn}V${midBtn}${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
  }
  if (shapeCycle === 3) {
    const endBtn = stepRingButton(startBtn, 4);
    return { token: `${startBtn}s${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, 1) };
  }
  if (shapeCycle === 4) {
    const endBtn = stepRingButton(startBtn, 3 * stepDir);
    return { token: `${startBtn}p${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
  }
  if (shapeCycle === 5) {
    const endBtn = stepRingButton(startBtn, 4);
    return { token: `${startBtn}z${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, -1) };
  }
  if (shapeCycle === 6) {
    const endBtn = stepRingButton(startBtn, 3 * stepDir);
    return { token: `${startBtn}q${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
  }

  const endBtn = stepRingButton(startBtn, 2 * stepDir);
  return { token: `${startBtn}v${endBtn}${durationTag}`, nextBtn: stepRingButton(endBtn, stepDir) };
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

export function generateChartPackage(
  title: string,
  artist: string,
  analysis: AudioAnalysis
): GeneratedChartResult {
  const {
    bpm,
    firstBeatTime,
    duration,
    beatTimes,
    onsetTimes,
    onsetStrengths,
    highlightWindows,
    inflectionTimes,
    hookAccentTimes,
    sustainedTimes,
    slideAnchorTimes,
  } = analysis;

  // 1. Basic (Lv.4): Tap + rare short Hold + rare strong-beat straight Slide + 0-2 C touch max
  const basicDiv = 4;
  const basicTotal = Math.max(4, timeToStep(duration, firstBeatTime, bpm, basicDiv));
  const basicSlots = new Map<number, string>();
  let lastBasic = -2;
  let lastBasicSlide = -16;
  let btn = 1;
  const targetTouchSteps =
    inflectionTimes.length > 0
      ? inflectionTimes.slice(0, 2).map((t) => timeToStep(t, firstBeatTime, bpm, basicDiv))
      : [Math.floor(basicTotal / 2)];
  let basicTouchUsed = 0;
  const maxBasicTouches = duration >= 50 ? 2 : 1;

  beatTimes.forEach((t, idx) => {
    if (t < firstBeatTime - 0.05) return;
    const step = timeToStep(t, firstBeatTime, bpm, basicDiv);
    if (step < 0 || step > basicTotal || step - lastBasic < (bpm >= 135 ? 2 : 1)) return;

    const atTargetTouch = targetTouchSteps.some((ts) => Math.abs(step - ts) <= 1);
    if (basicTouchUsed < maxBasicTouches && atTargetTouch && isStrongBeatStep(step, basicDiv)) {
      basicSlots.set(step, 'C');
      basicTouchUsed += 1;
    } else if (
      idx > 0 &&
      isStrongBeatStep(step, basicDiv) &&
      step % 16 === 0 &&
      step - lastBasicSlide >= 16 &&
      step + 2 <= basicTotal
    ) {
      const opp = oppositeButton(btn);
      basicSlots.set(step, `${btn}-${opp}[4:2]`);
      lastBasicSlide = step;
      btn = stepRingButton(opp, 1);
    } else if (idx > 0 && idx % 10 === 0 && step + 2 <= basicTotal) {
      basicSlots.set(step, `${btn}h[4:1]`);
      btn = stepRingButton(btn, 2);
    } else {
      basicSlots.set(step, String(btn));
      btn = stepRingButton(btn, step % 4 !== 0 ? 1 : 2);
    }
    lastBasic = step;
  });

  // 2. Advanced (Lv.7): Basic Holds & strong-beat Slides + sparse single C Touch hits
  const advDiv = 8;
  const advTotal = Math.max(8, timeToStep(duration, firstBeatTime, bpm, advDiv));
  const advEnergy = new Map<number, number>();
  beatTimes.forEach((t) => {
    if (t < firstBeatTime - 0.05) return;
    const s = timeToStep(t, firstBeatTime, bpm, advDiv);
    if (s >= 0 && s <= advTotal) advEnergy.set(s, Math.max(advEnergy.get(s) ?? 0, 0.9));
  });
  onsetTimes.forEach((t, i) => {
    const str = onsetStrengths[i] ?? 0;
    if (t < firstBeatTime - 0.05 || str < 0.48) return;
    const s = timeToStep(t, firstBeatTime, bpm, advDiv);
    if (s >= 0 && s <= advTotal) advEnergy.set(s, Math.max(advEnergy.get(s) ?? 0, str));
  });
  const advSteps = Array.from(advEnergy.keys()).sort((a, b) => a - b);
  const advSlots = new Map<number, string>();
  let lastAdv = -2;
  let lastAdvTouch = -32;
  let lastAdvSlide = -24;
  let advSlideVar = 0;
  btn = 1;

  advSteps.forEach((step, idx) => {
    if (step - lastAdv < 1) return;
    if (step - lastAdv === 1 && idx % 3 === 0) return;
    const tSec = stepToTime(step, firstBeatTime, bpm, advDiv);
    const atMajorTrans = isNearAny(tSec, inflectionTimes, 0.35) || (step > 0 && step % 64 === 0);
    const atHook = isNearAny(tSec, hookAccentTimes, 0.14);
    const atSustained = isNearAny(tSec, sustainedTimes, 0.25);
    const isStrong = isStrongBeatStep(step, advDiv);
    const energy = advEnergy.get(step) ?? 0;

    if ((atMajorTrans || (atHook && isStrong)) && step - lastAdvTouch >= 32) {
      advSlots.set(step, 'C');
      lastAdvTouch = step;
      btn = stepRingButton(btn, 1);
    } else if (
      isStrong &&
      (atMajorTrans || atSustained || (step > 0 && step % 24 === 0)) &&
      step - lastAdvSlide >= 16
    ) {
      const { token, nextBtn } = composeVariedSlide(btn, advSlideVar, '[4:2]', false, false, false);
      advSlots.set(step, token);
      advSlideVar += 1;
      lastAdvSlide = step;
      btn = nextBtn;
    } else if (atSustained || idx % 8 === 0) {
      advSlots.set(step, `${btn}h[8:2]`);
      btn = stepRingButton(btn, 2);
    } else if (energy >= 0.92 && step % 8 === 0) {
      advSlots.set(step, `${btn}/${oppositeButton(btn)}`);
      btn = stepRingButton(btn, 1);
    } else {
      advSlots.set(step, String(btn));
      btn = stepRingButton(btn, idx % 5 !== 0 ? 1 : -1);
    }
    lastAdv = step;
  });

  // 3. Expert (Lv.9): Strong-beat varied Slides, flow Touch (A/B/C/D/E), >=2-beat Touch Holds
  const expDiv = 16;
  const expTotal = Math.max(16, timeToStep(duration, firstBeatTime, bpm, expDiv));
  const expEnergy = new Map<number, number>();
  beatTimes.forEach((t) => {
    if (t < firstBeatTime - 0.05) return;
    const s = timeToStep(t, firstBeatTime, bpm, expDiv);
    if (s >= 0 && s <= expTotal) expEnergy.set(s, Math.max(expEnergy.get(s) ?? 0, 0.78));
  });
  onsetTimes.forEach((t, i) => {
    const str = onsetStrengths[i] ?? 0;
    if (t < firstBeatTime - 0.05 || str < 0.25) return;
    const s = timeToStep(t, firstBeatTime, bpm, expDiv);
    if (s >= 0 && s <= expTotal) expEnergy.set(s, Math.max(expEnergy.get(s) ?? 0, str));
  });
  const expSteps = Array.from(expEnergy.keys()).sort((a, b) => a - b);
  const expSlots = new Map<number, string>();
  let lastExp = -4;
  let lastExpTouch = -24;
  let lastExpSlide = -16;
  let expSlideVar = 0;
  let expTouchVar = 0;
  btn = 1;
  let dir = 1;

  expSteps.forEach((step, idx) => {
    const tSec = stepToTime(step, firstBeatTime, bpm, expDiv);
    const inHL = isInHighlight(tSec, highlightWindows);
    const atInf = isNearAny(tSec, inflectionTimes, 0.35);
    const atHook = isNearAny(tSec, hookAccentTimes, 0.14);
    const atSustained = isNearAny(tSec, sustainedTimes, 0.22);
    const atAnchor = isNearAny(tSec, slideAnchorTimes, 0.2);
    const isStrong = isStrongBeatStep(step, expDiv);
    const energy = expEnergy.get(step) ?? 0;
    const minGap = (inHL || energy > 0.78) && idx % 5 === 0 ? 1 : 2;
    if (step - lastExp < minGap) return;

    if ((atSustained || atInf) && step - lastExpTouch >= 32) {
      const opp = oppositeButton(btn);
      expSlots.set(step, idx % 2 === 0 ? `Ch[4:2]/${opp}` : `B${opp}h[4:2]/${btn}`);
      lastExpTouch = step;
      btn = stepRingButton(btn, dir);
    } else if (isStrong && (atAnchor || (step > 0 && step % 16 === 0)) && step - lastExpSlide >= 16) {
      const { token, nextBtn } = composeVariedSlide(btn, expSlideVar, '[8:2]', true, false, inHL);
      const opp = oppositeButton(btn);
      if (inHL && step - lastExpTouch >= 24 && expSlideVar % 3 === 0) {
        const oppTouch = pickFlowTouch(btn, nextBtn, expTouchVar, false, true);
        expSlots.set(step, `${token}/${oppTouch}`);
        expTouchVar += 1;
        lastExpTouch = step;
      } else if (inHL) {
        expSlots.set(step, `${token}/${opp}`);
      } else {
        expSlots.set(step, token);
      }
      expSlideVar += 1;
      lastExpSlide = step;
      btn = nextBtn;
    } else if (atHook && step - lastExpTouch >= 20) {
      const nextBtn = stepRingButton(btn, dir);
      const tTok = pickFlowTouch(btn, nextBtn, expTouchVar, inHL && isStrong, true);
      expSlots.set(step, `${tTok}/${btn}`);
      expTouchVar += 1;
      lastExpTouch = step;
      btn = nextBtn;
    } else if (idx % 10 === 0) {
      expSlots.set(step, inHL ? `${btn}xh[8:2]` : `${btn}h[8:2]`);
      btn = stepRingButton(btn, dir);
    } else if (energy >= 0.82 && step % 4 === 0) {
      const partner = stepRingButton(btn, idx % 2 === 0 ? 3 : 4);
      expSlots.set(step, inHL ? `${btn}b/${partner}x` : `${btn}x/${partner}`);
      btn = stepRingButton(btn, dir);
    } else {
      expSlots.set(step, inHL && idx % 4 === 0 ? `${btn}x` : String(btn));
      if (idx % 8 === 0) dir *= -1;
      btn = stepRingButton(btn, dir);
    }
    lastExp = step;
  });

  // 4. Master (Lv.13): Rotational/curved star Slides on strong beats, >=2-beat Touch Holds, flow Touch + Break/EX
  const masDiv = 16;
  const masTotal = Math.max(16, timeToStep(duration, firstBeatTime, bpm, masDiv));
  const masEnergy = new Map<number, number>();
  beatTimes.forEach((t) => {
    if (t < firstBeatTime - 0.05) return;
    const s = timeToStep(t, firstBeatTime, bpm, masDiv);
    if (s >= 0 && s <= masTotal) {
      masEnergy.set(s, Math.max(masEnergy.get(s) ?? 0, 0.85));
      if (s + 2 <= masTotal) masEnergy.set(s + 2, Math.max(masEnergy.get(s + 2) ?? 0, 0.55));
    }
  });
  onsetTimes.forEach((t, i) => {
    const str = onsetStrengths[i] ?? 0;
    if (t < firstBeatTime - 0.05 || str < 0.14) return;
    const s = timeToStep(t, firstBeatTime, bpm, masDiv);
    if (s >= 0 && s <= masTotal) masEnergy.set(s, Math.max(masEnergy.get(s) ?? 0, str));
  });
  const masSteps = Array.from(masEnergy.keys()).sort((a, b) => a - b);
  const masSlots = new Map<number, string>();
  let lastMas = -2;
  let lastMasTouch = -20;
  let lastMasSlide = -16;
  let masSlideVar = 0;
  let masTouchVar = 0;
  btn = 1;
  dir = 1;

  masSteps.forEach((step, idx) => {
    if (step - lastMas < 1) return;
    const tSec = stepToTime(step, firstBeatTime, bpm, masDiv);
    const inHL = isInHighlight(tSec, highlightWindows);
    const atInf = isNearAny(tSec, inflectionTimes, 0.35);
    const atHook = isNearAny(tSec, hookAccentTimes, 0.14);
    const atSustained = isNearAny(tSec, sustainedTimes, 0.22);
    const atAnchor = isNearAny(tSec, slideAnchorTimes, 0.2);
    const isStrong = isStrongBeatStep(step, masDiv);
    const energy = masEnergy.get(step) ?? 0;

    if ((atInf || atSustained) && step - lastMasTouch >= 28) {
      if (atInf || !isStrong) {
        const opp = oppositeButton(btn);
        masSlots.set(step, `Chf[4:2]/${btn}bx/${opp}bx`);
      } else {
        const { token, nextBtn } = composeVariedSlide(btn, masSlideVar, '[8:2]', true, false, inHL);
        masSlots.set(step, `Ch[4:2]/${token}`);
        masSlideVar += 1;
        lastMasSlide = step;
        btn = nextBtn;
      }
      lastMasTouch = step;
    } else if (isStrong && (atAnchor || (step > 0 && step % 16 === 0)) && step - lastMasSlide >= 8) {
      const { token, nextBtn } = composeVariedSlide(btn, masSlideVar, '[8:2]', true, true, inHL);
      const opp = oppositeButton(btn);
      if ((atHook || inHL) && step - lastMasTouch >= 20 && masSlideVar % 3 === 0) {
        const oppTouch = pickFlowTouch(btn, nextBtn, masTouchVar, false, true);
        masSlots.set(step, `${token}/${oppTouch}`);
        masTouchVar += 1;
        lastMasTouch = step;
      } else if (!token.includes('*') && idx % 2 === 0) {
        masSlots.set(step, `${token}/${opp}x`);
      } else {
        masSlots.set(step, token);
      }
      masSlideVar += 1;
      lastMasSlide = step;
      btn = nextBtn;
    } else if (atHook && step - lastMasTouch >= 18) {
      const nextBtn = stepRingButton(btn, dir);
      const tTok = pickFlowTouch(btn, nextBtn, masTouchVar, inHL && isStrong, true);
      const opp = oppositeButton(btn);
      masSlots.set(step, inHL ? `${tTok}/${btn}x/${opp}` : `${tTok}/${btn}`);
      masTouchVar += 1;
      lastMasTouch = step;
      btn = nextBtn;
    } else if (energy >= 0.9 && step % 8 === 0) {
      masSlots.set(step, `${btn}bx/${oppositeButton(btn)}bx`);
      btn = stepRingButton(btn, 2 * dir);
    } else if (idx % 9 === 0) {
      masSlots.set(step, `${btn}xh[16:4]`);
      btn = stepRingButton(btn, dir);
    } else if (energy >= 0.68) {
      const p1 = stepRingButton(btn, 3);
      const p2 = stepRingButton(btn, 5);
      masSlots.set(step, inHL ? `${btn}/${p1}/${p2}` : `${btn}/${p1}`);
      if (idx % 7 === 0) dir *= -1;
      btn = stepRingButton(btn, dir);
    } else {
      masSlots.set(step, idx % 4 === 0 ? `${btn}x` : String(btn));
      if (idx % 12 === 0) dir *= -1;
      btn = stepRingButton(btn, dir);
    }
    lastMas = step;
  });

  const inote2 = renderSlots(bpm, basicDiv, basicTotal, basicSlots);
  const inote3 = renderSlots(bpm, advDiv, advTotal, advSlots);
  const inote4 = renderSlots(bpm, expDiv, expTotal, expSlots);
  const inote5 = renderSlots(bpm, masDiv, masTotal, masSlots);

  const parsedBasic = parseSimaiChartBody(inote2, bpm, firstBeatTime);
  const parsedAdv = parseSimaiChartBody(inote3, bpm, firstBeatTime);
  const parsedExp = parseSimaiChartBody(inote4, bpm, firstBeatTime);
  const parsedMas = parseSimaiChartBody(inote5, bpm, firstBeatTime);

  const maidataText = [
    `&title=${title.trim()}`,
    `&artist=${artist.trim()}`,
    `&wholebpm=${bpm.toFixed(2)}`,
    `&bpm=${bpm.toFixed(2)}`,
    `&offset=${firstBeatTime.toFixed(3)}`,
    `&first=${firstBeatTime.toFixed(3)}`,
    '&des_2=librosa-auto',
    '&lv_2=4',
    `&inote_2=${inote2}`,
    '&des_3=librosa-auto',
    '&lv_3=7',
    `&inote_3=${inote3}`,
    '&des_4=librosa-auto',
    '&lv_4=9',
    `&inote_4=${inote4}`,
    '&des_5=librosa-auto',
    '&lv_5=13',
    `&inote_5=${inote5}`,
    '',
  ].join('\n');

  return {
    maidataText,
    charts: {
      basic: {
        level: 4,
        label: 'Basic',
        body: inote2,
        noteCount: parsedBasic.stats.totalBeats,
        stats: parsedBasic.stats,
        events: parsedBasic.events,
      },
      advanced: {
        level: 7,
        label: 'Advanced',
        body: inote3,
        noteCount: parsedAdv.stats.totalBeats,
        stats: parsedAdv.stats,
        events: parsedAdv.events,
      },
      expert: {
        level: 9,
        label: 'Expert',
        body: inote4,
        noteCount: parsedExp.stats.totalBeats,
        stats: parsedExp.stats,
        events: parsedExp.events,
      },
      master: {
        level: 13,
        label: 'Master',
        body: inote5,
        noteCount: parsedMas.stats.totalBeats,
        stats: parsedMas.stats,
        events: parsedMas.events,
      },
    },
  };
}
