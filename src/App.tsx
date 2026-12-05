import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  Code2,
  Copy,
  Download,
  FileAudio,
  Image as ImageIcon,
  Pause,
  Play,
  RotateCcw,
  Upload,
} from 'lucide-react';
import appPySource from '../app.py?raw';
import requirementsSource from '../requirements.txt?raw';
import { RingPreview } from './components/RingPreview';
import { analyzeAudioFile, createDemoTrackWav, type AudioAnalysis } from './lib/audioAnalyzer';
import {
  buildMaidataFromGeminiCharts,
  generateDspPreviewPackage,
  type DifficultyKey,
  type GeneratedChartResult,
} from './lib/chartGenerator';
import { buildZipBlob, createDefaultBgPngBytes } from './lib/zipBuilder';

type WorkspaceTab = 'studio' | 'python';

const DIFFICULTIES: { key: DifficultyKey; label: string; level: number; rule: string }[] = [
  { key: 'basic', label: 'Basic', level: 4, rule: '단순 Tap 위주, 아주 가끔 짧은 Hold (&lv_2=4)' },
  { key: 'advanced', label: 'Advanced', level: 7, rule: '기본 Hold + 기본 Slide(-, ^, >) 도입 (&lv_3=7)' },
  { key: 'expert', label: 'Expert', level: 9, rule: '복합 리듬, 다채로운 Slide, Break/EX (&lv_4=9)' },
  { key: 'master', label: 'Master', level: 13, rule: '고밀도 스트림, 입체 Slide/분기(*), bx/Touch (&lv_5=13)' },
];

function sanitizeFilename(name: string): string {
  const cleaned = name.replace(/[^\w\s-]/g, '').trim().replace(/[-\s]+/g, '_');
  return cleaned || 'maimai_custom_chart';
}

function uint8ToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('studio');

  const [title, setTitle] = useState('Midnight Groove');
  const [artist, setArtist] = useState('Studio Beat');
  const [trackFile, setTrackFile] = useState<{
    name: string;
    mimeType: string;
    bytes: Uint8Array;
    url: string;
  } | null>(null);
  const [bgFile, setBgFile] = useState<{ name: string; bytes: Uint8Array; url: string } | null>(null);

  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string>('');
  const [errors, setErrors] = useState<string[]>([]);
  const [analysis, setAnalysis] = useState<AudioAnalysis | null>(null);
  const [chartResult, setChartResult] = useState<GeneratedChartResult | null>(null);

  const [selectedDiff, setSelectedDiff] = useState<DifficultyKey>('master');
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const rafRef = useRef<number | null>(null);

  const [copiedTarget, setCopiedTarget] = useState<'app' | 'req' | null>(null);

  useEffect(() => {
    return () => {
      if (trackFile?.url) URL.revokeObjectURL(trackFile.url);
      if (bgFile?.url) URL.revokeObjectURL(bgFile.url);
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [trackFile, bgFile]);

  useEffect(() => {
    if (!isPlaying) {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      return;
    }
    const tick = () => {
      if (audioRef.current) setCurrentTime(audioRef.current.currentTime);
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [isPlaying]);

  const handleTrackUpload = async (file: File | null) => {
    if (!file) return;
    const buffer = await file.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    const mimeType = file.type || (file.name.endsWith('.wav') ? 'audio/wav' : 'audio/mpeg');
    const url = URL.createObjectURL(new Blob([bytes], { type: mimeType }));
    setTrackFile((prev) => {
      if (prev?.url) URL.revokeObjectURL(prev.url);
      return { name: file.name, mimeType, bytes, url };
    });
    setErrors([]);
  };

  const handleBgUpload = async (file: File | null) => {
    if (!file) return;
    const buffer = await file.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    const url = URL.createObjectURL(new Blob([bytes], { type: 'image/png' }));
    setBgFile((prev) => {
      if (prev?.url) URL.revokeObjectURL(prev.url);
      return { name: file.name, bytes, url };
    });
    setErrors([]);
  };

  const handleLoadDemoSample = async () => {
    setErrors([]);
    const wavBuffer = createDemoTrackWav(128, 16);
    const wavBytes = new Uint8Array(wavBuffer);
    const wavUrl = URL.createObjectURL(new Blob([wavBytes], { type: 'audio/wav' }));

    const pngBytes = await createDefaultBgPngBytes();
    const pngUrl = URL.createObjectURL(new Blob([pngBytes.slice().buffer], { type: 'image/png' }));

    setTrackFile((prev) => {
      if (prev?.url) URL.revokeObjectURL(prev.url);
      return { name: 'demo_128bpm_track.wav', mimeType: 'audio/wav', bytes: wavBytes, url: wavUrl };
    });
    setBgFile((prev) => {
      if (prev?.url) URL.revokeObjectURL(prev.url);
      return { name: 'bg.png', bytes: pngBytes, url: pngUrl };
    });
    setTitle('Synthesized Beat 128');
    setArtist('DSP Studio');

    const analyzed = await analyzeAudioFile(wavBuffer);
    setAnalysis(analyzed);
    setChartResult(generateDspPreviewPackage('Synthesized Beat 128', 'DSP Studio', analyzed));
  };

  const runGeneration = async (useGemini: boolean) => {
    const missing: string[] = [];
    if (!trackFile) missing.push('음악 파일(track.mp3)을 업로드해주세요.');
    if (!bgFile) missing.push('배경 이미지(bg.png)를 업로드해주세요.');
    if (!title.trim()) missing.push('곡 제목(Title)을 입력해주세요.');
    if (!artist.trim()) missing.push('아티스트명(Artist)을 입력해주세요.');

    if (missing.length > 0) {
      setErrors(missing);
      return;
    }

    if (!trackFile) return;

    setErrors([]);
    setIsAnalyzing(true);
    setIsPlaying(false);
    setCurrentTime(0);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }

    try {
      setStatusMessage('1/2 오디오 BPM · 첫 박자 오프셋 · 하이라이트/변곡점 분석 중...');
      const analyzed = await analyzeAudioFile(trackFile.bytes.slice().buffer);
      setAnalysis(analyzed);

      if (useGemini) {
        setStatusMessage('2/2 Gemini API로 심화 패턴(Hold/Slide/Break/EX) 채보 생성 중...');
        // Include audio inlineData when <= 12MB for responsive browser->server transfer
        const audioBase64 =
          trackFile.bytes.byteLength <= 12 * 1024 * 1024 ? uint8ToBase64(trackFile.bytes) : undefined;

        const resp = await fetch('/api/generate-chart', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            title: title.trim(),
            artist: artist.trim(),
            bpm: analyzed.bpm,
            firstBeatTime: analyzed.firstBeatTime,
            duration: analyzed.duration,
            highlightWindows: analyzed.highlightWindows,
            inflectionTimes: analyzed.inflectionTimes,
            onsetTimes: analyzed.onsetTimes,
            audioBase64,
            audioMimeType: trackFile.mimeType,
          }),
        });

        const payload = (await resp.json()) as {
          error?: string;
          inote_2?: string;
          inote_3?: string;
          inote_4?: string;
          inote_5?: string;
        };

        if (!resp.ok) {
          throw new Error(payload.error || `Server returned ${resp.status}`);
        }

        setChartResult(
          buildMaidataFromGeminiCharts(title, artist, analyzed, {
            inote_2: String(payload.inote_2 ?? ''),
            inote_3: String(payload.inote_3 ?? ''),
            inote_4: String(payload.inote_4 ?? ''),
            inote_5: String(payload.inote_5 ?? ''),
          })
        );
      } else {
        setChartResult(generateDspPreviewPackage(title, artist, analyzed));
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrors([msg]);
    } finally {
      setIsAnalyzing(false);
      setStatusMessage('');
    }
  };

  const handleDownloadZip = () => {
    if (!chartResult || !trackFile || !bgFile) {
      setErrors(['먼저 음원과 이미지를 업로드해 채보를 생성해주세요.']);
      return;
    }
    const encoder = new TextEncoder();
    const maidataBytes = encoder.encode(chartResult.maidataText);
    const zipBlob = buildZipBlob([
      { name: 'maidata.txt', data: maidataBytes },
      { name: 'bg.png', data: bgFile.bytes },
      { name: 'track.mp3', data: trackFile.bytes },
    ]);

    const url = URL.createObjectURL(zipBlob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${sanitizeFilename(title)}.zip`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleTogglePlay = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (isPlaying) {
      audio.pause();
      setIsPlaying(false);
    } else {
      audio.play().then(() => setIsPlaying(true)).catch(() => setIsPlaying(false));
    }
  };

  const handleResetPlayhead = () => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
    setIsPlaying(false);
    setCurrentTime(0);
  };

  const copySource = (target: 'app' | 'req', text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedTarget(target);
    setTimeout(() => setCopiedTarget(null), 1600);
  };

  const downloadTextFile = (filename: string, content: string) => {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const activeChart = useMemo(() => {
    if (!chartResult) return null;
    return chartResult.charts[selectedDiff];
  }, [chartResult, selectedDiff]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="bg-white border-b border-slate-200">
        <div className="max-w-[1280px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            maimai Chart Studio
          </a>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <a
              href="#inputs"
              onClick={() => setActiveTab('studio')}
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Audio &amp; Metadata
            </a>
            <a
              href="#preview"
              onClick={() => setActiveTab('studio')}
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Ring Preview
            </a>
            <a
              href="#maidata"
              onClick={() => setActiveTab('studio')}
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              maidata.txt
            </a>
            <a
              href="#python-source"
              onClick={() => setActiveTab('python')}
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Streamlit Source
            </a>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={() => {
                if (chartResult) {
                  handleDownloadZip();
                } else {
                  setActiveTab('python');
                }
              }}
              className="px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {chartResult ? 'Download .zip' : 'View app.py'}
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-[1280px] mx-auto px-6 py-8">
        {/* Intro + Mode Switch */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 pb-8 border-b border-slate-200">
          <div className="max-w-2xl">
            <p className="text-xs font-medium text-slate-500 mb-2">
              librosa Audio Analysis · Gemini Files API · Simai Hold / Slide / Break / EX
            </p>
            <h1 className="text-3xl font-bold tracking-tight text-slate-900 text-balance">
              Gemini + librosa maimai 커스텀 채보 생성기
            </h1>
            <p className="mt-2 text-sm text-slate-600 leading-relaxed">
              업그레이드된 <code className="font-mono text-slate-800">app.py</code>는
              librosa로 BPM·오프셋·하이라이트·변곡점을 추출한 뒤 Gemini Files API를 통해
              홀드·슬라이드·브레이크·익스·동시치기가 풍부한 4개 난이도 채보를 생성합니다.
            </p>
          </div>

          <div
            role="tablist"
            aria-label="Workspace mode"
            className="inline-flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg self-start md:self-auto shrink-0"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'studio'}
              onClick={() => setActiveTab('studio')}
              className={`px-3.5 py-2 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'studio'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Interactive Studio
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === 'python'}
              onClick={() => setActiveTab('python')}
              className={`px-3.5 py-2 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activeTab === 'python'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Python / Streamlit Source
            </button>
          </div>
        </div>

        {activeTab === 'studio' ? (
          <div className="pt-8 space-y-8">
            {errors.length > 0 && (
              <div
                role="alert"
                className="bg-red-50 border border-red-200 rounded-lg p-4 flex items-start gap-3"
              >
                <AlertCircle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
                <div className="text-sm text-red-800 space-y-1">
                  <p className="font-semibold">오류 또는 누락된 입력이 있습니다</p>
                  <ul className="list-disc pl-4 space-y-0.5">
                    {errors.map((err, i) => (
                      <li key={i}>{err}</li>
                    ))}
                  </ul>
                </div>
              </div>
            )}

            <div id="inputs" className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
              {/* Left Panel */}
              <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-6">
                <div className="flex items-center justify-between gap-4">
                  <h2 className="text-base font-semibold text-slate-900">
                    1. 음원 · 이미지 · 메타데이터
                  </h2>
                  <button
                    type="button"
                    onClick={handleLoadDemoSample}
                    className="text-xs font-semibold text-blue-600 hover:text-blue-700 underline underline-offset-4 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    128 BPM 데모 트랙 불러오기
                  </button>
                </div>

                <div className="space-y-2">
                  <label htmlFor="track-upload" className="block text-xs font-semibold text-slate-700">
                    음악 파일 (track.mp3)
                  </label>
                  <label
                    htmlFor="track-upload"
                    className="flex items-center justify-between gap-3 px-4 py-3 border border-dashed border-slate-300 rounded-lg bg-slate-50/70 hover:bg-slate-100/70 transition-colors cursor-pointer"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <FileAudio className="w-5 h-5 text-slate-500 shrink-0" />
                      <span className="text-sm text-slate-700 truncate">
                        {trackFile ? trackFile.name : 'MP3 파일 선택 (track.mp3)'}
                      </span>
                    </div>
                    <span className="text-xs font-medium text-slate-500 whitespace-nowrap shrink-0 flex items-center gap-1">
                      <Upload className="w-3.5 h-3.5" />
                      Browse
                    </span>
                  </label>
                  <input
                    id="track-upload"
                    type="file"
                    accept=".mp3,audio/mpeg,audio/wav"
                    className="sr-only"
                    onChange={(e) => handleTrackUpload(e.target.files?.[0] ?? null)}
                  />
                </div>

                <div className="space-y-2">
                  <label htmlFor="bg-upload" className="block text-xs font-semibold text-slate-700">
                    배경 이미지 (bg.png)
                  </label>
                  <label
                    htmlFor="bg-upload"
                    className="flex items-center justify-between gap-3 px-4 py-3 border border-dashed border-slate-300 rounded-lg bg-slate-50/70 hover:bg-slate-100/70 transition-colors cursor-pointer"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <ImageIcon className="w-5 h-5 text-slate-500 shrink-0" />
                      <span className="text-sm text-slate-700 truncate">
                        {bgFile ? bgFile.name : 'PNG 이미지 선택 (bg.png)'}
                      </span>
                    </div>
                    <span className="text-xs font-medium text-slate-500 whitespace-nowrap shrink-0 flex items-center gap-1">
                      <Upload className="w-3.5 h-3.5" />
                      Browse
                    </span>
                  </label>
                  <input
                    id="bg-upload"
                    type="file"
                    accept="image/png"
                    className="sr-only"
                    onChange={(e) => handleBgUpload(e.target.files?.[0] ?? null)}
                  />
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div className="space-y-1.5">
                    <label htmlFor="song-title" className="block text-xs font-semibold text-slate-700">
                      곡 제목 (Title)
                    </label>
                    <input
                      id="song-title"
                      type="text"
                      value={title}
                      onChange={(e) => setTitle(e.target.value)}
                      placeholder="Midnight Groove"
                      className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                    />
                  </div>
                  <div className="space-y-1.5">
                    <label htmlFor="song-artist" className="block text-xs font-semibold text-slate-700">
                      아티스트명 (Artist)
                    </label>
                    <input
                      id="song-artist"
                      type="text"
                      value={artist}
                      onChange={(e) => setArtist(e.target.value)}
                      placeholder="Studio Beat"
                      className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-blue-600/20 focus:border-blue-600"
                    />
                  </div>
                </div>

                <div className="pt-2 border-t border-slate-200 space-y-2">
                  <p className="text-xs font-semibold text-slate-700">난이도별 노트 다양성 설계</p>
                  <div className="divide-y divide-slate-100 text-xs">
                    {DIFFICULTIES.map((d) => (
                      <div key={d.key} className="py-2 flex items-baseline justify-between gap-4">
                        <span className="font-semibold text-slate-800 whitespace-nowrap shrink-0">
                          {d.label} (Lv.{d.level})
                        </span>
                        <span className="text-slate-500 text-right">{d.rule}</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="space-y-2.5 pt-2">
                  <button
                    type="button"
                    disabled={isAnalyzing}
                    onClick={() => runGeneration(true)}
                    className="w-full px-4 py-2.5 text-sm font-semibold text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    {isAnalyzing ? statusMessage || '생성 중...' : 'Gemini AI 심화 채보 생성'}
                  </button>
                  <div className="flex flex-col sm:flex-row gap-2.5">
                    <button
                      type="button"
                      disabled={isAnalyzing}
                      onClick={() => runGeneration(false)}
                      className="flex-1 px-3.5 py-2 text-xs font-semibold text-slate-700 bg-slate-100 border border-slate-300 rounded-lg hover:bg-slate-200 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                    >
                      로컬 DSP 빠른 미리보기
                    </button>
                    {chartResult && (
                      <button
                        type="button"
                        onClick={handleDownloadZip}
                        className="flex-1 px-3.5 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors flex items-center justify-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        <Download className="w-3.5 h-3.5" />
                        패키지 (.zip) 다운로드
                      </button>
                    )}
                  </div>
                </div>
              </section>

              {/* Right Panel */}
              <section
                id="preview"
                className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-6"
              >
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <h2 className="text-base font-semibold text-slate-900">
                    2. 분석 결과 · 노트 다양성 · 링 프리뷰
                  </h2>

                  <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
                    {DIFFICULTIES.map((d) => (
                      <button
                        key={d.key}
                        type="button"
                        onClick={() => setSelectedDiff(d.key)}
                        className={`px-3 py-1.5 text-xs font-semibold rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                          selectedDiff === d.key
                            ? 'bg-white text-slate-900 shadow-xs'
                            : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {d.label} {d.level}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Audio Metrics Strip */}
                <div className="grid grid-cols-2 sm:grid-cols-4 border border-slate-200 rounded-lg divide-y sm:divide-y-0 sm:divide-x divide-slate-200 bg-slate-50/50">
                  <div className="p-3.5">
                    <div className="text-xs text-slate-500">추출 BPM</div>
                    <div className="mt-1 text-lg font-bold font-mono tabular-nums text-slate-900">
                      {analysis ? analysis.bpm.toFixed(2) : '—'}
                    </div>
                  </div>
                  <div className="p-3.5">
                    <div className="text-xs text-slate-500">첫 박자 오프셋</div>
                    <div className="mt-1 text-lg font-bold font-mono tabular-nums text-slate-900">
                      {analysis ? `${analysis.firstBeatTime.toFixed(3)}s` : '—'}
                    </div>
                  </div>
                  <div className="p-3.5">
                    <div className="text-xs text-slate-500">하이라이트 구간</div>
                    <div className="mt-1 text-lg font-bold font-mono tabular-nums text-slate-900">
                      {analysis ? analysis.highlightWindows.length : '—'}
                    </div>
                  </div>
                  <div className="p-3.5">
                    <div className="text-xs text-slate-500">변곡점 감지</div>
                    <div className="mt-1 text-lg font-bold font-mono tabular-nums text-slate-900">
                      {analysis ? analysis.inflectionTimes.length : '—'}
                    </div>
                  </div>
                </div>

                {/* Note Diversity Breakdown for Active Difficulty */}
                {activeChart && (
                  <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-600 font-mono tabular-nums">
                    <span className="font-sans font-semibold text-slate-800">
                      {activeChart.label} Lv.{activeChart.level} 구성
                    </span>
                    <span>
                      배치 {activeChart.stats.totalBeats} · Hold {activeChart.stats.holds} · Slide{' '}
                      {activeChart.stats.slides} · Break {activeChart.stats.breaks} · EX{' '}
                      {activeChart.stats.ex} · Each {activeChart.stats.each}
                    </span>
                  </div>
                )}

                {analysis && activeChart && trackFile ? (
                  <div className="space-y-5">
                    <RingPreview
                      events={activeChart.events}
                      currentTime={currentTime}
                      bgUrl={bgFile?.url ?? null}
                      difficultyLabel={activeChart.label}
                      level={activeChart.level}
                    />

                    <div className="space-y-3 pt-2 border-t border-slate-200">
                      <audio
                        ref={audioRef}
                        src={trackFile.url}
                        onEnded={() => setIsPlaying(false)}
                        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                      />

                      <div className="flex items-center gap-3">
                        <button
                          type="button"
                          onClick={handleTogglePlay}
                          className="w-10 h-10 flex items-center justify-center rounded-lg bg-slate-900 text-white hover:bg-slate-800 transition-colors shrink-0 cursor-pointer"
                          aria-label={isPlaying ? 'Pause audio' : 'Play audio'}
                        >
                          {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                        </button>
                        <button
                          type="button"
                          onClick={handleResetPlayhead}
                          className="w-10 h-10 flex items-center justify-center rounded-lg border border-slate-300 bg-white text-slate-700 hover:bg-slate-100 transition-colors shrink-0 cursor-pointer"
                          aria-label="Reset playback"
                        >
                          <RotateCcw className="w-4 h-4" />
                        </button>

                        <input
                          type="range"
                          min={0}
                          max={analysis.duration}
                          step={0.01}
                          value={currentTime}
                          onChange={(e) => {
                            const t = Number(e.target.value);
                            setCurrentTime(t);
                            if (audioRef.current) audioRef.current.currentTime = t;
                          }}
                          className="flex-1 accent-blue-600 cursor-pointer"
                          aria-label="Playback position"
                        />

                        <span className="text-xs font-mono tabular-nums text-slate-600 whitespace-nowrap shrink-0">
                          {currentTime.toFixed(2)}s / {analysis.duration.toFixed(2)}s
                        </span>
                      </div>

                      <div className="h-12 flex items-end gap-[2px] pt-2" aria-hidden="true">
                        {analysis.waveformPeaks.map((peak, idx) => {
                          const bucketTime = (idx / analysis.waveformPeaks.length) * analysis.duration;
                          const passed = bucketTime <= currentTime;
                          return (
                            <div
                              key={idx}
                              className={`flex-1 rounded-t-xs ${
                                passed ? 'bg-blue-600' : 'bg-slate-200'
                              }`}
                              style={{ height: `${Math.max(10, Math.round(peak * 100))}%` }}
                            />
                          );
                        })}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="py-16 px-6 text-center border border-dashed border-slate-200 rounded-lg bg-slate-50/50 space-y-3">
                    <p className="text-sm font-medium text-slate-700">
                      음원과 이미지를 업로드하고 Gemini AI 채보 생성을 실행하면 8버튼 링 프리뷰가 표시됩니다.
                    </p>
                    <p className="text-xs text-slate-500">
                      &ldquo;128 BPM 데모 트랙 불러오기&rdquo;를 클릭하면 즉시 테스트용 음원과 이미지를 생성해 확인할 수 있습니다.
                    </p>
                  </div>
                )}
              </section>
            </div>

            {chartResult && (
              <section
                id="maidata"
                className="bg-white border border-slate-200 rounded-xl p-6 space-y-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <h2 className="text-base font-semibold text-slate-900">
                      3. 생성된 maidata.txt 미리보기
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
                      Basic Lv.4 ({chartResult.charts.basic.noteCount}) · Advanced Lv.7 (
                      {chartResult.charts.advanced.noteCount}) · Expert Lv.9 (
                      {chartResult.charts.expert.noteCount}) · Master Lv.13 (
                      {chartResult.charts.master.noteCount})
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => downloadTextFile('maidata.txt', chartResult.maidataText)}
                    className="px-3.5 py-2 text-xs font-semibold text-slate-700 bg-slate-100 border border-slate-300 rounded-lg hover:bg-slate-200 transition-colors flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    maidata.txt 단독 저장
                  </button>
                </div>

                <pre className="p-4 bg-slate-950 text-slate-100 rounded-lg text-xs font-mono leading-relaxed overflow-x-auto max-h-80">
                  {chartResult.maidataText}
                </pre>
              </section>
            )}
          </div>
        ) : (
          <div id="python-source" className="pt-8 space-y-6">
            <div className="bg-white border border-slate-200 rounded-xl p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div className="space-y-1">
                <h2 className="text-base font-semibold text-slate-900">
                  업그레이드된 Python Streamlit 실행 안내
                </h2>
                <p className="text-sm text-slate-600">
                  <code className="font-mono text-slate-900">GEMINI_API_KEY</code> 환경 변수를 설정한 뒤 아래 명령어로{' '}
                  <code className="font-mono text-slate-900">app.py</code>를 실행하세요.
                </p>
              </div>
              <pre className="px-4 py-2.5 bg-slate-900 text-slate-100 rounded-lg text-xs font-mono whitespace-nowrap shrink-0">
                pip install -r requirements.txt &amp;&amp; streamlit run app.py
              </pre>
            </div>

            <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
              <div className="flex items-center justify-between gap-4">
                <div className="flex items-center gap-2">
                  <Code2 className="w-4 h-4 text-slate-500" />
                  <h3 className="text-sm font-semibold font-mono text-slate-900">requirements.txt</h3>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => copySource('req', requirementsSource)}
                    className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 border border-slate-300 rounded-lg hover:bg-slate-200 transition-colors flex items-center gap-1.5 cursor-pointer"
                  >
                    {copiedTarget === 'req' ? (
                      <Check className="w-3.5 h-3.5 text-emerald-600" />
                    ) : (
                      <Copy className="w-3.5 h-3.5" />
                    )}
                    {copiedTarget === 'req' ? 'Copied' : 'Copy'}
                  </button>
                  <button
                    type="button"
                    onClick={() => downloadTextFile('requirements.txt', requirementsSource)}
                    className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 border border-slate-300 rounded-lg hover:bg-slate-200 transition-colors flex items-center gap-1.5 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download
                  </button>
                </div>
              </div>
              <pre className="p-4 bg-slate-950 text-slate-100 rounded-lg text-xs font-mono leading-relaxed overflow-x-auto">
                {requirementsSource}
              </pre>
            </section>

            <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
              <div className="flex items-center justify-between gap-4">
                <div className="flex items-center gap-2">
                  <Code2 className="w-4 h-4 text-slate-500" />
                  <h3 className="text-sm font-semibold font-mono text-slate-900">app.py</h3>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => copySource('app', appPySource)}
                    className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 border border-slate-300 rounded-lg hover:bg-slate-200 transition-colors flex items-center gap-1.5 cursor-pointer"
                  >
                    {copiedTarget === 'app' ? (
                      <Check className="w-3.5 h-3.5 text-emerald-600" />
                    ) : (
                      <Copy className="w-3.5 h-3.5" />
                    )}
                    {copiedTarget === 'app' ? 'Copied' : 'Copy'}
                  </button>
                  <button
                    type="button"
                    onClick={() => downloadTextFile('app.py', appPySource)}
                    className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 border border-slate-300 rounded-lg hover:bg-slate-200 transition-colors flex items-center gap-1.5 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download
                  </button>
                </div>
              </div>
              <pre className="p-4 bg-slate-950 text-slate-100 rounded-lg text-xs font-mono leading-relaxed overflow-x-auto max-h-[540px]">
                {appPySource}
              </pre>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
