import io
import json
import os
import re
import tempfile
import time
import zipfile
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np
import streamlit as st
from google import genai
from google.genai import types


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="maimai Custom Chart Generator (Gemini + librosa)",
    page_icon="🎵",
    layout="wide",
)

GEMINI_MODEL = "gemini-4-hydrogen"


# ---------------------------------------------------------------------------
# Audio Analysis (librosa + numpy)
# ---------------------------------------------------------------------------
def analyze_audio(audio_bytes: bytes) -> Dict[str, Any]:
    """
    Analyze uploaded MP3 bytes using librosa to extract:
    - bpm: estimated tempo in BPM
    - first_beat_time: timestamp (sec) of the first detected beat
    - duration: total duration (sec)
    - beat_times: detected beat timestamps (sec)
    - onset_times: detected onset timestamps (sec)
    - onset_strengths: normalized strength (0..1) per onset
    - highlight_windows: high-energy highlight time ranges (start, end)
    - inflection_times: timestamps where rhythm/energy shifts markedly
    - section_summary: per-8-second energy & onset density summary for Gemini
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
        tmp_file.write(audio_bytes)
        tmp_path = tmp_file.name

    try:
        y, sr = librosa.load(tmp_path, sr=22050, mono=True)
        if y.size == 0:
            raise ValueError("오디오 파일에 유효한 파형 데이터가 없습니다.")

        duration = float(librosa.get_duration(y=y, sr=sr))
        hop_length = 512

        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
        rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]

        tempo, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=hop_length
        )
        bpm_val = float(np.atleast_1d(tempo)[0])
        if not np.isfinite(bpm_val) or bpm_val <= 0.0:
            bpm_val = 120.0

        while bpm_val < 75.0:
            bpm_val *= 2.0
        while bpm_val > 210.0:
            bpm_val /= 2.0

        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
        if len(beat_times) > 0:
            first_beat_time = float(beat_times[0])
        else:
            first_beat_time = 0.0
            beat_times = np.arange(0.0, duration, 60.0 / bpm_val)

        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_length,
            wait=2,
            pre_avg=3,
            post_avg=3,
            pre_max=3,
            post_max=3,
        )
        onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_length)

        if len(onset_frames) > 0:
            raw_strengths = onset_env[np.clip(onset_frames, 0, len(onset_env) - 1)]
            max_strength = float(np.max(raw_strengths)) if len(raw_strengths) > 0 else 1.0
            if max_strength <= 0.0:
                max_strength = 1.0
            onset_strengths = raw_strengths / max_strength
        else:
            onset_times = beat_times.copy()
            onset_strengths = np.ones_like(onset_times, dtype=float)

        # Segment analysis (8-second windows) to detect highlights & inflection points
        window_sec = 8.0
        section_summary: List[Dict[str, Any]] = []
        rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
        rms_max = float(np.max(rms)) if len(rms) > 0 and float(np.max(rms)) > 0 else 1.0

        t_cursor = 0.0
        while t_cursor < duration:
            t_end = min(duration, t_cursor + window_sec)
            rms_mask = (rms_times >= t_cursor) & (rms_times < t_end)
            avg_energy = float(np.mean(rms[rms_mask]) / rms_max) if np.any(rms_mask) else 0.0
            onset_mask = (onset_times >= t_cursor) & (onset_times < t_end)
            onset_count = int(np.sum(onset_mask))
            section_summary.append(
                {
                    "start": round(t_cursor, 2),
                    "end": round(t_end, 2),
                    "energy": round(avg_energy, 3),
                    "onsets": onset_count,
                }
            )
            t_cursor = t_end

        energies = [s["energy"] for s in section_summary]
        energy_threshold = float(np.percentile(energies, 68)) if energies else 0.5
        highlight_windows = [
            (s["start"], s["end"])
            for s in section_summary
            if s["energy"] >= energy_threshold and s["energy"] > 0.25
        ]

        # Detect sudden energy/rhythm inflections (drops, chorus entries, fills)
        inflection_times: List[float] = []
        for idx in range(1, len(section_summary)):
            prev_e = section_summary[idx - 1]["energy"]
            curr_e = section_summary[idx]["energy"]
            prev_o = section_summary[idx - 1]["onsets"]
            curr_o = section_summary[idx]["onsets"]
            if (curr_e - prev_e >= 0.14) or (curr_o - prev_o >= 8):
                inflection_times.append(section_summary[idx]["start"])

        return {
            "bpm": round(bpm_val, 2),
            "first_beat_time": round(first_beat_time, 3),
            "duration": round(duration, 2),
            "beat_times": beat_times,
            "onset_times": onset_times,
            "onset_strengths": onset_strengths,
            "highlight_windows": highlight_windows,
            "inflection_times": inflection_times,
            "section_summary": section_summary,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ---------------------------------------------------------------------------
# Gemini Prompt Engineering & Files API Chart Generation
# ---------------------------------------------------------------------------
SIMAI_SYSTEM_INSTRUCTION = """
당신은 아케이드 리듬게임 maimai(Simai 포맷) 최상위권 커스텀 채보 제작자(Charter)입니다.
반드시 유효한 Simai 문법만 사용하여 음악의 박자, 하이라이트, 드럼/멜로디 변곡점에 완벽히 어울리는 4개 난이도 채보를 작성해야 합니다.

[Simai 필수 문법 레퍼런스]
- 모든 채보는 반드시 `(BPM){분할수}`로 시작하고 마지막은 `E`로 끝납니다.
- 쉼표 `,` 하나가 `{분할수}` 기준 1스텝을 진행합니다. (예: `{4}`는 4분음표 1박자, `{8}`은 8분음표 반박자, `{16}`은 16분음표)
- 곡 중간에 박자 밀도를 바꾸려면 `{8}`, `{16}`, `{24}`, `{4}` 등을 자유롭게 전환할 수 있습니다.
- 기본 버튼 번호는 원형 링 시계방향 `1`~`8`입니다.

[적극 활용할 maimai 특수 노트 구문]
1. 일반 탭 (Tap): `1`, `4`, `8`
2. 홀드 (Hold): `1h[4:1]`, `2h[8:3]`, `6h[16:4]` (버튼번호 + `h[분할:지속스텝]`)
3. 슬라이드 (Slide & 다양한 궤도 패스):
   - 직선: `1-5[4:1]`, `3-7[8:2]`
   - 외곽 원호: `1>5[4:1]` (시계), `1<5[4:1]` (반시계)
   - 커브: `1^4[8:2]`
   - V자 / 중심 굴절: `1v5[4:1]`, `1V35[4:2]`
   - P / Q 루프: `1p5[4:2]`, `1q5[4:2]`, `1pp4[4:2]`, `1qq4[4:2]`
   - 번개 / 부채꼴: `1s5[4:1]`, `1z5[4:1]`, `1w5[4:2]`
   - 연속 연결 슬라이드: `1-4-7[4:2]`
   - 분기 슬라이드(1개 별에서 2갈래): `1-5[8:2]*-3[8:2]`
   - 동시 슬라이드 / 슬라이드+탭 조합: `1-5[8:2]/2-6[8:2]`, `1-5[8:2]/3`
4. 브레이크 (Break): `1b`, `5b`, `1b/5b`, `1b-5[4:1]` (강렬한 악센트, 드롭, 심벌 크래시)
5. 익스 (EX): `1x`, `4x`, `1x/5x`, `2xh[8:2]`, `1bx` (브레이크+익스)
6. 동시치기 (Each): `1/5`, `2/6`, `1/3/5`, `1x/5x`
7. 터치 노트 (Touch): `C`, `B1`, `E5` (Master/Expert의 입체적 공간 연출)

[절대 금지 사항]
- 단순 탭(`1,2,3,4...`)만 길게 나열하는 단조로운 패턴을 생성하지 마세요.
- JSON 외의 마크다운 코드블록(```)이나 설명 문장을 절대 출력하지 마세요.
- 각 난이도의 채보 길이는 제공된 곡 전체 길이와 BPM에 맞춘 마디 수를 충실히 채워야 합니다.
""".strip()


def build_gemini_chart_prompt(title: str, artist: str, analysis: Dict[str, Any]) -> str:
    bpm = float(analysis["bpm"])
    offset = float(analysis["first_beat_time"])
    duration = float(analysis["duration"])
    beats_per_song = max(8, int(round((duration - offset) * (bpm / 60.0))))
    measures = max(4, int(round(beats_per_song / 4.0)))

    highlights = analysis.get("highlight_windows", [])
    inflections = analysis.get("inflection_times", [])
    sections = analysis.get("section_summary", [])

    highlight_str = (
        ", ".join(f"{s:.1f}s~{e:.1f}s" for s, e in highlights)
        if highlights
        else "중후반 클라이맥스 구간"
    )
    inflection_str = (
        ", ".join(f"{t:.1f}s" for t in inflections)
        if inflections
        else "마디 전환 및 드럼 필인 구간"
    )
    section_lines = "\n".join(
        f"  - {s['start']:.1f}s~{s['end']:.1f}s: 에너지={s['energy']:.2f}, 온셋수={s['onsets']}"
        for s in sections[:24]
    )

    sample_onsets = [round(float(t), 3) for t in analysis["onset_times"][:45]]

    return f"""
첨부된 오디오 파일과 librosa 음향 분석 데이터를 바탕으로 아래 곡의 maimai 커스텀 채보 4종을 생성해주세요.

[곡 메타데이터 및 오디오 분석]
- 곡 제목: {title.strip()}
- 아티스트: {artist.strip()}
- BPM: {bpm:.2f}
- 첫 박자 오프셋(&first / &offset): {offset:.3f} 초
- 전체 길이: {duration:.2f} 초 (약 {beats_per_song}박자 / 약 {measures}마디)
- 하이라이트(고에너지 클라이맥스) 구간: {highlight_str}
- 박자/에너지 변곡점(드롭·필인 진입 시점): {inflection_str}
- 구간별 에너지 및 온셋 분포:
{section_lines}
- 초반 주요 온셋 타임스탬프(초): {sample_onsets}

[난이도별 필수 설계 지침 — 반드시 밀도와 노트 구성을 명확히 차별화할 것]

1. `inote_2` — Basic (레벨 4):
   - `{{4}}` 분할 중심, 1박 또는 2박 간격의 읽기 쉬운 단순 탭(`1`~`8`) 위주.
   - 구간의 마무리나 긴 보컬 음표에만 아주 가끔 짧은 홀드(`1h[4:1]`)를 2~4회 정도만 배치.
   - 슬라이드/브레이크/복잡한 동시치기는 사용하지 않고 초보자 친화적으로 작성.

2. `inote_3` — Advanced (레벨 7):
   - `{{4}}`와 `{{8}}` 분할을 조화롭게 사용.
   - 정박/8분음표 리듬에 맞춰 기본 홀드(`1h[4:1]`, `3h[8:2]`)와 기본 슬라이드(`1-5[4:1]`, `2^5[4:1]`, `1>5[4:1]`)를 적극 도입.
   - 마디의 강박이나 하이라이트 진입 시 간단한 2버튼 동시치기(`1/5`, `2/6`)와 포인트 브레이크(`1b`) 소수 배치.

3. `inote_4` — Expert (레벨 9):
   - `{{8}}`과 `{{16}}` 분할을 넘나드는 복합 리듬(싱코페이션, 16분음표 3~5연타 계단/트릴) 구현.
   - 다채로운 슬라이드 궤도(`-`, `^`, `>`, `<`, `v`, `p`, `q`)와 슬라이드+탭 동시치기(`1-5[8:2]/3`)를 리드미컬하게 배치.
   - 하이라이트 구간({highlight_str})과 변곡점({inflection_str})에는 익스(`x`), 브레이크(`b`), 익스홀드(`2xh[8:2]`)를 배치하여 타격감 극대화.

4. `inote_5` — Master (레벨 13):
   - `{{16}}` 및 하이라이트 24분/16분 고밀도 스트림(회전 난타, 교차 동시치기, 트릴) 배치.
   - 화려하고 입체적인 슬라이드 조합(`V`, `pp`, `qq`, `s`, `z`, `w`, 연속 슬라이드 `1-4-7[4:2]`, 분기 슬라이드 `1-5[8:2]*-3[8:2]`, 대칭 동시 슬라이드 `1-5[8:2]/2-6[8:2]`)을 음악의 신스/보컬 멜로디에 맞춰 촘촘히 구성.
   - 변곡점과 하이라이트에 브레이크+익스(`1bx`, `1b/5b`), 3버튼 동시치기(`1/3/5`), 중앙 터치(`C`, `B1`, `E5`)를 입체적으로 배치.

[출력 형식]
반드시 아래 4개 문자열 키를 가진 JSON 객체로만 응답하세요:
- `inote_2`: `({bpm:.2f}){{4}}...E`
- `inote_3`: `({bpm:.2f}){{8}}...E`
- `inote_4`: `({bpm:.2f}){{16}}...E`
- `inote_5`: `({bpm:.2f}){{16}}...E`
""".strip()


def _clean_simai_chart(raw_chart: str, bpm: float, default_div: int) -> str:
    """Ensure a single Simai chart string starts with (BPM) and ends with E."""
    cleaned = raw_chart.strip()
    # Strip accidental markdown fences or &inote_X= prefixes
    cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = re.sub(r"^&inote_\d+\s*=\s*", "", cleaned).strip()

    if not cleaned.startswith("("):
        cleaned = f"({bpm:.2f}){{{default_div}}}\n{cleaned}"
    if not cleaned.rstrip().endswith("E"):
        cleaned = f"{cleaned.rstrip()}\nE"
    return cleaned


def generate_charts_with_gemini(
    audio_bytes: bytes,
    title: str,
    artist: str,
    analysis: Dict[str, Any],
) -> Dict[str, str]:
    """Upload track.mp3 to Gemini Files API and generate 4 rich Simai charts."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY 환경 변수가 설정되지 않았습니다. "
            "Secrets 패널 또는 환경 변수에 GEMINI_API_KEY를 설정한 뒤 다시 시도해주세요."
        )

    client = genai.Client(api_key=api_key)
    bpm = float(analysis["bpm"])
    prompt = build_gemini_chart_prompt(title, artist, analysis)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
        tmp_file.write(audio_bytes)
        tmp_path = tmp_file.name

    uploaded_file = None
    try:
        uploaded_file = client.files.upload(
            file=tmp_path,
            config=types.UploadFileConfig(
                mime_type="audio/mpeg",
                display_name=sanitize_filename(title),
            ),
        )

        # Wait until Gemini Files API finishes processing the audio file
        deadline = time.time() + 120
        while uploaded_file.state and uploaded_file.state.name == "PROCESSING":
            if time.time() > deadline:
                raise TimeoutError("Gemini Files API 오디오 처리 시간이 초과되었습니다.")
            time.sleep(2.0)
            uploaded_file = client.files.get(name=uploaded_file.name)

        if uploaded_file.state and uploaded_file.state.name == "FAILED":
            raise RuntimeError("Gemini Files API에서 오디오 파일 처리에 실패했습니다.")

        response_schema = types.Schema(
            type=types.Type.OBJECT,
            properties={
                "inote_2": types.Schema(type=types.Type.STRING),
                "inote_3": types.Schema(type=types.Type.STRING),
                "inote_4": types.Schema(type=types.Type.STRING),
                "inote_5": types.Schema(type=types.Type.STRING),
            },
            required=["inote_2", "inote_3", "inote_4", "inote_5"],
        )

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[uploaded_file, prompt],
            config=types.GenerateContentConfig(
                system_instruction=SIMAI_SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=response_schema,
            ),
        )

        raw_text = (response.text or "").strip()
        if not raw_text:
            raise RuntimeError("Gemini API가 빈 응답을 반환했습니다.")

        parsed = json.loads(raw_text)
        return {
            "inote_2": _clean_simai_chart(str(parsed.get("inote_2", "")), bpm, 4),
            "inote_3": _clean_simai_chart(str(parsed.get("inote_3", "")), bpm, 8),
            "inote_4": _clean_simai_chart(str(parsed.get("inote_4", "")), bpm, 16),
            "inote_5": _clean_simai_chart(str(parsed.get("inote_5", "")), bpm, 16),
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        if uploaded_file is not None and getattr(uploaded_file, "name", None):
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass


def count_simai_features(chart_body: str) -> Dict[str, int]:
    """Inspect generated Simai body and count Tap, Hold, Slide, Break, EX, and Each events."""
    body_no_meta = re.sub(r"\([^)]+\)|\{[^}]+\}", "", chart_body)
    tokens = [tok.strip() for tok in body_no_meta.split(",") if tok.strip() and tok.strip() != "E"]

    counts = {
        "total_beats": len(tokens),
        "holds": 0,
        "slides": 0,
        "breaks": 0,
        "ex": 0,
        "each": 0,
    }
    slide_pattern = re.compile(r"[-^><vVpqszw*]")

    for tok in tokens:
        if "h" in tok:
            counts["holds"] += 1
        if slide_pattern.search(tok):
            counts["slides"] += 1
        if "b" in tok:
            counts["breaks"] += 1
        if "x" in tok:
            counts["ex"] += 1
        if "/" in tok:
            counts["each"] += 1

    return counts


def build_maidata(
    title: str,
    artist: str,
    analysis: Dict[str, Any],
    charts: Dict[str, str],
) -> Tuple[str, Dict[str, Dict[str, int]]]:
    """Assemble a complete Simai-compatible `maidata.txt` file."""
    bpm = float(analysis["bpm"])
    offset = float(analysis["first_beat_time"])

    maidata_lines = [
        f"&title={title.strip()}",
        f"&artist={artist.strip()}",
        f"&wholebpm={bpm:.2f}",
        f"&bpm={bpm:.2f}",
        f"&offset={offset:.3f}",
        f"&first={offset:.3f}",
        "&des_2=Gemini + librosa",
        "&lv_2=4",
        f"&inote_2={charts['inote_2']}",
        "&des_3=Gemini + librosa",
        "&lv_3=7",
        f"&inote_3={charts['inote_3']}",
        "&des_4=Gemini + librosa",
        "&lv_4=9",
        f"&inote_4={charts['inote_4']}",
        "&des_5=Gemini + librosa",
        "&lv_5=13",
        f"&inote_5={charts['inote_5']}",
        "",
    ]

    stats = {
        "Basic (Lv.4)": count_simai_features(charts["inote_2"]),
        "Advanced (Lv.7)": count_simai_features(charts["inote_3"]),
        "Expert (Lv.9)": count_simai_features(charts["inote_4"]),
        "Master (Lv.13)": count_simai_features(charts["inote_5"]),
    }
    return "\n".join(maidata_lines), stats


def create_chart_zip(maidata_text: str, bg_bytes: bytes, track_bytes: bytes) -> bytes:
    """Bundle maidata.txt, bg.png, and track.mp3 into a single ZIP archive in memory."""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("maidata.txt", maidata_text.encode("utf-8"))
        zf.writestr("bg.png", bg_bytes)
        zf.writestr("track.mp3", track_bytes)
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", name).strip()
    cleaned = re.sub(r"[-\s]+", "_", cleaned)
    return cleaned or "maimai_custom_chart"


# ---------------------------------------------------------------------------
# Streamlit User Interface
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("maimai 커스텀 채보 자동 생성기 (Gemini + librosa)")
    st.caption(
        "`librosa`로 BPM·첫 박자 오프셋·하이라이트·변곡점을 분석하고, "
        "Gemini Files API로 홀드·슬라이드·브레이크·익스·동시치기가 반영된 `maidata.txt` 패키지를 생성합니다."
    )

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("1. 음원 및 배경 이미지 업로드")
        track_file = st.file_uploader(
            "음악 파일 업로드 (track.mp3)",
            type=["mp3"],
            help="Gemini 오디오 분석 및 ZIP 패키징에 사용할 MP3 음원을 업로드하세요.",
        )
        bg_file = st.file_uploader(
            "배경 이미지 업로드 (bg.png)",
            type=["png"],
            help="채보 배경으로 사용할 PNG 이미지를 업로드하세요.",
        )

        if bg_file is not None:
            st.image(bg_file, caption="업로드된 bg.png 미리보기", use_container_width=True)

    with col_right:
        st.subheader("2. 곡 메타데이터 및 난이도 설계")
        title = st.text_input("곡 제목 (Title)", placeholder="예: Midnight Groove")
        artist = st.text_input("아티스트명 (Artist)", placeholder="예: Studio Beat")

        st.markdown("---")
        st.subheader("난이도별 패턴 차별화 규칙")
        st.markdown(
            "- **Basic (Lv.4)**: 단순 Tap 위주, 아주 가끔 짧은 Hold (`1h[4:1]`) 사용\n"
            "- **Advanced (Lv.7)**: 기본 Hold와 기본 Slide (`-`, `^`, `>`), 간단한 Each(`1/5`) 도입\n"
            "- **Expert (Lv.9)**: 16비트 복합 리듬과 다채로운 Slide (`v`, `p`, `q`), Break(`b`), EX(`x`) 활용\n"
            "- **Master (Lv.13)**: 고밀도 스트림, 입체 Slide (`V`, `pp`, `qq`, `s`, `z`, `w`, `*`), `bx`/Touch(`C`) 조합"
        )

    st.markdown("---")
    generate_clicked = st.button(
        "오디오 분석 및 Gemini 채보 패키지(.zip) 생성",
        type="primary",
        use_container_width=True,
    )

    if generate_clicked:
        missing_errors: List[str] = []
        if track_file is None:
            missing_errors.append("음악 파일(`track.mp3`)이 업로드되지 않았습니다.")
        if bg_file is None:
            missing_errors.append("배경 이미지(`bg.png`)가 업로드되지 않았습니다.")
        if not title.strip():
            missing_errors.append("곡 제목(Title)을 입력해주세요.")
        if not artist.strip():
            missing_errors.append("아티스트명(Artist)을 입력해주세요.")

        if missing_errors:
            for err in missing_errors:
                st.error(err)
            return

        track_bytes = track_file.getvalue()
        bg_bytes = bg_file.getvalue()

        try:
            with st.spinner("1/2 librosa로 BPM, 첫 박자 오프셋, 하이라이트 구간을 추출 중입니다..."):
                analysis = analyze_audio(track_bytes)

            with st.spinner("2/2 Gemini Files API로 음원을 분석하고 4개 난이도 심화 채보를 생성 중입니다..."):
                charts = generate_charts_with_gemini(track_bytes, title, artist, analysis)
                maidata_text, diff_stats = build_maidata(title, artist, analysis, charts)
                zip_bytes = create_chart_zip(maidata_text, bg_bytes, track_bytes)
        except Exception as exc:
            st.error(f"채보 생성 중 오류가 발생했습니다: {exc}")
            return

        st.success("오디오 분석, Gemini 심화 채보 생성 및 ZIP 패키징이 완료되었습니다!")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("추출된 BPM", f"{analysis['bpm']:.2f}")
        m2.metric("첫 박자 오프셋", f"{analysis['first_beat_time']:.3f} s")
        m3.metric("하이라이트 구간 수", f"{len(analysis['highlight_windows'])}")
        m4.metric("박자 변곡점 수", f"{len(analysis['inflection_times'])}")

        st.subheader("난이도별 노트 다양성 통계")
        stat_cols = st.columns(4)
        for col, (label, s) in zip(stat_cols, diff_stats.items()):
            with col:
                st.metric(label, f"{s['total_beats']} 배치")
                st.caption(
                    f"Hold {s['holds']} · Slide {s['slides']} · "
                    f"Break {s['breaks']} · EX {s['ex']} · Each {s['each']}"
                )

        safe_name = sanitize_filename(title)
        st.download_button(
            label=f"채보 패키지 다운로드 ({safe_name}.zip)",
            data=zip_bytes,
            file_name=f"{safe_name}.zip",
            mime="application/zip",
            type="primary",
            use_container_width=True,
        )

        with st.expander("생성된 maidata.txt 미리보기"):
            st.code(
                maidata_text[:6000] + ("\n... (이하 생략)" if len(maidata_text) > 6000 else ""),
                language="text",
            )


if __name__ == "__main__":
    main()
