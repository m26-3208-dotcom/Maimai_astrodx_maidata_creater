import { GoogleGenAI, Type } from '@google/genai';
import dotenv from 'dotenv';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const GEMINI_MODEL = 'gemini-4-hydrogen';

const SIMAI_SYSTEM_INSTRUCTION = `
당신은 아케이드 리듬게임 maimai(Simai 포맷) 최상위권 커스텀 채보 제작자(Charter)입니다.
반드시 유효한 Simai 문법만 사용하여 음악의 박자, 하이라이트, 드럼/멜로디 변곡점에 완벽히 어울리는 4개 난이도 채보를 작성해야 합니다.

[Simai 필수 문법 레퍼런스]
- 모든 채보는 반드시 (BPM){분할수}로 시작하고 마지막은 E로 끝납니다.
- 쉼표 , 하나가 {분할수} 기준 1스텝을 진행합니다.
- 곡 중간에 {8}, {16}, {24}, {4} 등을 자유롭게 전환할 수 있습니다.
- 기본 버튼 번호는 1~8입니다.

[적극 활용할 maimai 특수 노트 구문]
1. 일반 탭(Tap): 1, 4, 8
2. 홀드(Hold): 1h[4:1], 2h[8:3], 6h[16:4]
3. 슬라이드(Slide): 직선(1-5[4:1]), 외곽 원호(1>5[4:1], 1<5[4:1]), 커브(1^4[8:2]), V자/굴절(1v5[4:1], 1V35[4:2]), P/Q 루프(1p5[4:2], 1q5[4:2], 1pp4[4:2], 1qq4[4:2]), 번개/부채꼴(1s5[4:1], 1z5[4:1], 1w5[4:2]), 연속(1-4-7[4:2]), 분기(1-5[8:2]*-3[8:2]), 동시 슬라이드(1-5[8:2]/2-6[8:2])
4. 브레이크(Break): 1b, 5b, 1b/5b, 1b-5[4:1]
5. 익스(EX): 1x, 4x, 1x/5x, 2xh[8:2], 1bx
6. 동시치기(Each): 1/5, 2/6, 1/3/5, 1x/5x
7. 터치(Touch): C, B1, E5
`.trim();

function cleanSimaiChart(raw: string, bpm: number, defaultDiv: number): string {
  let cleaned = raw
    .trim()
    .replace(/^```[a-zA-Z]*\s*/, '')
    .replace(/\s*```$/, '')
    .replace(/^&inote_\d+\s*=\s*/, '')
    .trim();

  if (!cleaned.startsWith('(')) {
    cleaned = `(${bpm.toFixed(2)}){${defaultDiv}}\n${cleaned}`;
  }
  if (!cleaned.endsWith('E')) {
    cleaned = `${cleaned}\nE`;
  }
  return cleaned;
}

interface GenerateChartPayload {
  title?: string;
  artist?: string;
  bpm?: number;
  firstBeatTime?: number;
  duration?: number;
  highlightWindows?: Array<[number, number]>;
  inflectionTimes?: number[];
  onsetTimes?: number[];
  audioBase64?: string;
  audioMimeType?: string;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '30mb' }));

  app.post('/api/generate-chart', async (req, res) => {
    const apiKey = process.env.GEMINI_API_KEY?.trim();
    if (!apiKey) {
      res.status(500).json({
        error:
          'GEMINI_API_KEY is not configured. Please add your API key in Settings > Secrets.',
      });
      return;
    }

    const body = (req.body ?? {}) as GenerateChartPayload;
    const title = String(body.title ?? '').trim();
    const artist = String(body.artist ?? '').trim();
    const bpm = Number(body.bpm) || 120;
    const firstBeatTime = Number(body.firstBeatTime) || 0;
    const duration = Number(body.duration) || 16;
    const highlightWindows = Array.isArray(body.highlightWindows) ? body.highlightWindows : [];
    const inflectionTimes = Array.isArray(body.inflectionTimes) ? body.inflectionTimes : [];
    const onsetTimes = Array.isArray(body.onsetTimes) ? body.onsetTimes : [];

    if (!title || !artist) {
      res.status(400).json({ error: 'Both title and artist are required.' });
      return;
    }

    const beatsPerSong = Math.max(8, Math.round((duration - firstBeatTime) * (bpm / 60)));
    const measures = Math.max(4, Math.round(beatsPerSong / 4));
    const highlightStr =
      highlightWindows.length > 0
        ? highlightWindows.map(([s, e]) => `${s.toFixed(1)}s~${e.toFixed(1)}s`).join(', ')
        : '중후반 클라이맥스 구간';
    const inflectionStr =
      inflectionTimes.length > 0
        ? inflectionTimes.map((t) => `${t.toFixed(1)}s`).join(', ')
        : '마디 전환 및 드럼 필인 구간';

    const promptText = `
첨부된 오디오와 DSP 분석 데이터를 바탕으로 maimai 커스텀 채보 4종을 생성해주세요.
- 곡 제목: ${title}
- 아티스트: ${artist}
- BPM: ${bpm.toFixed(2)}
- 첫 박자 오프셋: ${firstBeatTime.toFixed(3)}s
- 전체 길이: ${duration.toFixed(2)}s (약 ${beatsPerSong}박자 / 약 ${measures}마디)
- 하이라이트 구간: ${highlightStr}
- 박자/에너지 변곡점: ${inflectionStr}
- 초반 주요 온셋(초): ${onsetTimes.slice(0, 40).map((t) => t.toFixed(3)).join(', ')}

[난이도별 필수 설계 지침]
1. inote_2 (Basic Lv.4): {4} 중심 단순 Tap 위주, 아주 가끔 짧은 Hold(1h[4:1])만 배치.
2. inote_3 (Advanced Lv.7): {4}/{8} 리듬에 기본 Hold와 기본 Slide(1-5[4:1], 2^5[4:1], 1>5[4:1]), 간단한 Each(1/5)와 소수 Break(1b) 도입.
3. inote_4 (Expert Lv.9): {8}/{16} 복합 리듬, 다채로운 Slide(-, ^, >, <, v, p, q), Slide+Tap 동시치기(1-5[8:2]/3), EX(x), Break(b) 배치.
4. inote_5 (Master Lv.13): {16} 고밀도 스트림, 화려한 입체 Slide(V, pp, qq, s, z, w, 연속 1-4-7[4:2], 분기 1-5[8:2]*-3[8:2], 동시 슬라이드 1-5[8:2]/2-6[8:2]), Break+EX(1bx), 3동시치기, 터치(C, B1) 집중 배치.
`.trim();

    try {
      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build',
          },
        },
      });

      const parts: Array<{ text: string } | { inlineData: { mimeType: string; data: string } }> = [];
      if (body.audioBase64 && body.audioBase64.length > 0) {
        parts.push({
          inlineData: {
            mimeType: body.audioMimeType || 'audio/mpeg',
            data: body.audioBase64,
          },
        });
      }
      parts.push({ text: promptText });

      const response = await ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: [{ role: 'user', parts }],
        config: {
          systemInstruction: SIMAI_SYSTEM_INSTRUCTION,
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              inote_2: { type: Type.STRING },
              inote_3: { type: Type.STRING },
              inote_4: { type: Type.STRING },
              inote_5: { type: Type.STRING },
            },
            required: ['inote_2', 'inote_3', 'inote_4', 'inote_5'],
          },
        },
      });

      const rawJson = (response.text ?? '').trim();
      if (!rawJson) {
        res.status(502).json({ error: 'Gemini returned an empty response.' });
        return;
      }

      const parsed = JSON.parse(rawJson) as Record<string, string>;
      res.json({
        inote_2: cleanSimaiChart(String(parsed.inote_2 ?? ''), bpm, 4),
        inote_3: cleanSimaiChart(String(parsed.inote_3 ?? ''), bpm, 8),
        inote_4: cleanSimaiChart(String(parsed.inote_4 ?? ''), bpm, 16),
        inote_5: cleanSimaiChart(String(parsed.inote_5 ?? ''), bpm, 16),
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      res.status(502).json({ error: `Gemini chart generation failed: ${message}` });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
