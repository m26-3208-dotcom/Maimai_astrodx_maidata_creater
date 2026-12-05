export interface AudioAnalysis {
  bpm: number;
  firstBeatTime: number;
  duration: number;
  beatTimes: number[];
  onsetTimes: number[];
  onsetStrengths: number[];
  waveformPeaks: number[];
  highlightWindows: Array<[number, number]>;
  inflectionTimes: number[];
  hookAccentTimes: number[];
  sustainedTimes: number[];
  slideAnchorTimes: number[];
}

/**
 * Pure Web Audio API DSP analyzer extracting BPM, first beat offset,
 * sparse vocal/snare hooks (>=3.2s spacing), sustained long-note moments,
 * highlight windows, inflections, and slide anchors.
 */
export async function analyzeAudioFile(arrayBuffer: ArrayBuffer): Promise<AudioAnalysis> {
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();

  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const sampleRate = decoded.sampleRate;
    const duration = decoded.duration;
    const length = decoded.length;

    const mono = new Float32Array(length);
    const numChannels = decoded.numberOfChannels;
    for (let ch = 0; ch < numChannels; ch++) {
      const channelData = decoded.getChannelData(ch);
      for (let i = 0; i < length; i++) {
        mono[i] += channelData[i] / numChannels;
      }
    }

    const bucketCount = 160;
    const bucketSize = Math.max(1, Math.floor(length / bucketCount));
    const waveformPeaks: number[] = [];
    for (let b = 0; b < bucketCount; b++) {
      let peak = 0;
      const start = b * bucketSize;
      const end = Math.min(length, start + bucketSize);
      for (let i = start; i < end; i += 4) {
        const val = Math.abs(mono[i]);
        if (val > peak) peak = val;
      }
      waveformPeaks.push(peak);
    }

    const hopSize = Math.max(256, Math.round((sampleRate / 22050) * 512));
    const frameSize = hopSize * 2;
    const numFrames = Math.max(1, Math.floor((length - frameSize) / hopSize));
    const onsetEnv = new Float32Array(numFrames);
    const highRatioEnv = new Float32Array(numFrames);
    const lowBandEnv = new Float32Array(numFrames);
    const rmsEnv = new Float32Array(numFrames);

    let prevEnergy = 0;
    let prevHighBand = 0;
    let lpSample = 0;
    for (let f = 0; f < numFrames; f++) {
      const offset = f * hopSize;
      let energy = 0;
      let highBand = 0;
      let lowEnergy = 0;
      let prevSample = mono[offset] || 0;

      for (let i = 0; i < frameSize; i++) {
        const s = mono[offset + i];
        energy += s * s;
        const diff = s - prevSample;
        highBand += diff * diff;
        lpSample = 0.88 * lpSample + 0.12 * s;
        lowEnergy += lpSample * lpSample;
        prevSample = s;
      }

      rmsEnv[f] = Math.sqrt(energy / frameSize);
      lowBandEnv[f] = Math.sqrt(lowEnergy / frameSize);
      highRatioEnv[f] = energy > 1e-8 ? highBand / energy : 0;
      const logEnergy = Math.log1p(100 * (energy / frameSize));
      const logHigh = Math.log1p(100 * (highBand / frameSize));
      onsetEnv[f] =
        Math.max(0, logEnergy - prevEnergy) * 0.55 + Math.max(0, logHigh - prevHighBand) * 0.45;
      prevEnergy = logEnergy;
      prevHighBand = logHigh;
    }

    const frameRate = sampleRate / hopSize;
    const minLag = Math.max(1, Math.floor((60 / 210) * frameRate));
    const maxLag = Math.min(numFrames - 1, Math.ceil((60 / 75) * frameRate));

    let bestLag = Math.round((60 / 120) * frameRate);
    let bestScore = -1;
    for (let lag = minLag; lag <= maxLag; lag++) {
      let corr = 0;
      const count = numFrames - lag;
      for (let i = 0; i < count; i++) {
        corr += onsetEnv[i] * onsetEnv[i + lag];
      }
      const normCorr = corr / Math.max(1, count);
      const candidateBpm = (60 * frameRate) / lag;
      const prior = Math.exp(-0.5 * Math.pow((candidateBpm - 125) / 48, 2));
      const score = normCorr * (0.7 + 0.3 * prior);
      if (score > bestScore) {
        bestScore = score;
        bestLag = lag;
      }
    }

    let bpm = bestLag > 0 ? (60 * frameRate) / bestLag : 120;
    if (!Number.isFinite(bpm) || bpm <= 0) bpm = 120;
    while (bpm < 75) bpm *= 2;
    while (bpm > 210) bpm /= 2;
    bpm = Math.round(bpm * 100) / 100;

    const beatPeriodFrames = (60 / bpm) * frameRate;
    const phaseSteps = Math.max(8, Math.round(beatPeriodFrames));
    let bestPhase = 0;
    let bestPhaseScore = -1;
    const maxBeatsToCheck = Math.min(64, Math.floor(numFrames / beatPeriodFrames));

    for (let p = 0; p < phaseSteps; p++) {
      let score = 0;
      for (let b = 0; b < maxBeatsToCheck; b++) {
        const idx = Math.round(p + b * beatPeriodFrames);
        if (idx >= 0 && idx < numFrames) score += onsetEnv[idx];
      }
      if (score > bestPhaseScore) {
        bestPhaseScore = score;
        bestPhase = p;
      }
    }

    let firstBeatTime = bestPhase / frameRate;
    const beatPeriodSec = 60 / bpm;
    const beatTimes: number[] = [];
    for (let t = firstBeatTime; t < duration; t += beatPeriodSec) {
      beatTimes.push(t);
    }

    const onsetTimes: number[] = [];
    const onsetFrameIndices: number[] = [];
    const rawStrengths: number[] = [];
    const windowRadius = 3;
    const minWaitFrames = Math.max(2, Math.round(0.055 * frameRate));
    let lastOnsetFrame = -minWaitFrames;

    let globalMean = 0;
    for (let i = 0; i < numFrames; i++) globalMean += onsetEnv[i];
    globalMean /= Math.max(1, numFrames);

    for (let f = windowRadius; f < numFrames - windowRadius; f++) {
      if (f - lastOnsetFrame < minWaitFrames) continue;
      const current = onsetEnv[f];
      if (current <= globalMean * 0.9) continue;

      let isLocalMax = true;
      let localSum = 0;
      for (let k = -windowRadius; k <= windowRadius; k++) {
        const val = onsetEnv[f + k];
        localSum += val;
        if (k !== 0 && val > current) {
          isLocalMax = false;
          break;
        }
      }
      if (!isLocalMax) continue;
      if (current > (localSum / (windowRadius * 2 + 1)) * 1.25) {
        onsetTimes.push(f / frameRate);
        onsetFrameIndices.push(f);
        rawStrengths.push(current);
        lastOnsetFrame = f;
      }
    }

    const maxStrength = rawStrengths.reduce((m, v) => Math.max(m, v), 1e-6);
    const onsetStrengths = rawStrengths.map((v) => Math.min(1, v / maxStrength));

    let maxRms = 1e-6;
    let maxLow = 1e-6;
    for (let i = 0; i < numFrames; i++) {
      if (rmsEnv[i] > maxRms) maxRms = rmsEnv[i];
      if (lowBandEnv[i] > maxLow) maxLow = lowBandEnv[i];
    }

    // 1) Sparse high-salience vocal/snare hook points (min 3.2s gap -> no Touch spam)
    const sortedHigh = [...highRatioEnv].sort((a, b) => a - b);
    const highThresh = sortedHigh.length > 0 ? sortedHigh[Math.floor(sortedHigh.length * 0.72)] : 0.3;
    const hookAccentTimes: number[] = [];
    onsetTimes.forEach((t, idx) => {
      const f = onsetFrameIndices[idx];
      if ((onsetStrengths[idx] ?? 0) >= 0.62 && highRatioEnv[f] >= highThresh) {
        if (hookAccentTimes.length === 0 || t - hookAccentTimes[hookAccentTimes.length - 1] >= 3.2) {
          hookAccentTimes.push(t);
        }
      }
    });

    // 2) Sustained vocal/synth long-note moments (>= 2 beats calm RMS after onset)
    const minSustainedSec = Math.max(0.75, 1.85 * beatPeriodSec);
    const sustainedTimes: number[] = [];
    onsetTimes.forEach((t, idx) => {
      const nextT = idx + 1 < onsetTimes.length ? onsetTimes[idx + 1] : duration;
      const f = onsetFrameIndices[idx];
      if (nextT - t >= minSustainedSec && rmsEnv[f] / maxRms >= 0.28) {
        if (sustainedTimes.length === 0 || t - sustainedTimes[sustainedTimes.length - 1] >= 4.0) {
          sustainedTimes.push(t);
        }
      }
    });

    if (onsetTimes.length === 0) {
      beatTimes.forEach((bt) => {
        onsetTimes.push(bt);
        onsetStrengths.push(1.0);
      });
    }

    const windowSec = 8;
    const sections: Array<{ start: number; end: number; energy: number; onsets: number }> = [];
    for (let t = 0; t < duration; t += windowSec) {
      const tEnd = Math.min(duration, t + windowSec);
      const startFrame = Math.floor(t * frameRate);
      const endFrame = Math.min(numFrames, Math.ceil(tEnd * frameRate));
      let sum = 0;
      for (let f = startFrame; f < endFrame; f++) sum += rmsEnv[f] / maxRms;
      const energy = endFrame > startFrame ? sum / (endFrame - startFrame) : 0;
      const onsets = onsetTimes.filter((ot) => ot >= t && ot < tEnd).length;
      sections.push({
        start: Math.round(t * 100) / 100,
        end: Math.round(tEnd * 100) / 100,
        energy,
        onsets,
      });
    }

    const sortedEnergies = [...sections].map((s) => s.energy).sort((a, b) => a - b);
    const threshold =
      sortedEnergies.length > 0
        ? sortedEnergies[Math.floor(sortedEnergies.length * 0.68)]
        : 0.5;
    const highlightWindows: Array<[number, number]> = sections
      .filter((s) => s.energy >= threshold && s.energy > 0.25)
      .map((s) => [s.start, s.end]);

    const inflectionTimes: number[] = [];
    for (let i = 1; i < sections.length; i++) {
      if (
        sections[i].energy - sections[i - 1].energy >= 0.14 ||
        sections[i].onsets - sections[i - 1].onsets >= 8
      ) {
        inflectionTimes.push(sections[i].start);
      }
    }

    const slideAnchorTimes: number[] = [];
    beatTimes.forEach((bt, idx) => {
      const fIdx = Math.min(numFrames - 1, Math.max(0, Math.round(bt * frameRate)));
      if (idx % 8 === 0 || (idx % 2 === 0 && lowBandEnv[fIdx] / maxLow >= 0.58)) {
        slideAnchorTimes.push(bt);
      }
    });
    sustainedTimes.forEach((st) => slideAnchorTimes.push(st));
    inflectionTimes.forEach((it) => slideAnchorTimes.push(it));

    firstBeatTime = Math.round(firstBeatTime * 1000) / 1000;

    return {
      bpm,
      firstBeatTime,
      duration: Math.round(duration * 100) / 100,
      beatTimes,
      onsetTimes,
      onsetStrengths,
      waveformPeaks,
      highlightWindows,
      inflectionTimes,
      hookAccentTimes,
      sustainedTimes,
      slideAnchorTimes,
    };
  } finally {
    await ctx.close();
  }
}

export function createDemoTrackWav(bpm = 128, durationSec = 16): ArrayBuffer {
  const sampleRate = 22050;
  const numSamples = Math.floor(sampleRate * durationSec);
  const pcm = new Int16Array(numSamples);
  const beatSec = 60 / bpm;
  const firstOffset = 0.25;

  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    let sample = 0;

    if (t >= firstOffset) {
      const rel = t - firstOffset;
      const beatIndex = Math.floor(rel / beatSec);
      const beatPhase = rel - beatIndex * beatSec;
      const eighthPhase = rel - Math.floor(rel / (beatSec / 2)) * (beatSec / 2);

      const isHighlight = t >= 8.0 && t <= 14.0;
      const kickGain = isHighlight ? 0.72 : 0.56;

      if (beatPhase < 0.18) {
        const env = Math.exp(-beatPhase * 22);
        const freq = 52 + 95 * Math.exp(-beatPhase * 35);
        sample += Math.sin(2 * Math.PI * freq * beatPhase) * env * kickGain;
      }

      if (beatIndex % 2 === 1 && beatPhase < 0.12) {
        const env = Math.exp(-beatPhase * 28);
        const noise = Math.sin(i * 12.9898) * 43758.5453;
        const white = (noise - Math.floor(noise)) * 2 - 1;
        sample += white * env * (isHighlight ? 0.4 : 0.28);
      }

      if (eighthPhase < 0.05) {
        const env = Math.exp(-eighthPhase * 65);
        sample += Math.sin(2 * Math.PI * 6200 * eighthPhase) * env * 0.14;
      }

      const sixteenthIdx = Math.floor(rel / (beatSec / 4));
      const sixteenthPhase = rel - sixteenthIdx * (beatSec / 4);
      const scale = [261.63, 329.63, 392.0, 440.0, 523.25, 392.0, 329.63, 293.66];
      const noteFreq = scale[sixteenthIdx % scale.length];
      if (sixteenthPhase < 0.11) {
        const env = Math.exp(-sixteenthPhase * 18);
        sample += Math.sin(2 * Math.PI * noteFreq * sixteenthPhase) * env * (isHighlight ? 0.3 : 0.18);
      }
    }

    const clamped = Math.max(-0.95, Math.min(0.95, sample));
    pcm[i] = Math.round(clamped * 32767);
  }

  const buffer = new ArrayBuffer(44 + pcm.byteLength);
  const view = new DataView(buffer);
  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + pcm.byteLength, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, pcm.byteLength, true);

  new Int16Array(buffer, 44).set(pcm);
  return buffer;
}
