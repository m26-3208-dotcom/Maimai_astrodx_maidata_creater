import io
import os
import re
import tempfile
import zipfile
from typing import Any, Dict, List, Set, Tuple

import librosa
import numpy as np
import streamlit as st


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="maimai Custom Chart Generator (librosa)",
    page_icon="🎵",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Audio Analysis (librosa + numpy: hooks, sustained pads/vocals, transitions)
# ---------------------------------------------------------------------------
def analyze_audio(audio_bytes: bytes) -> Dict[str, Any]:
    """
    Analyze uploaded MP3 bytes using librosa to extract:
    - bpm, first_beat_time, duration, beat_times, onset_times, onset_strengths
    - highlight_windows: high-energy climax windows
    - inflection_times: major structural transitions / pre-highlight breaks
    - hook_accent_times: sparse, high-salience vocal/snare hook points (>= 3.2s spacing)
    - sustained_times: sustained vocal/synth long-note moments (low flux + steady RMS)
    - slide_anchor_times: bass/string/phrase transition timestamps suited for Slide starts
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
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]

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

        rms_max = float(np.max(rms)) if len(rms) > 0 and float(np.max(rms)) > 0 else 1.0
        rms_norm = rms / rms_max

        if len(onset_frames) > 0:
            clipped_frames = np.clip(onset_frames, 0, len(onset_env) - 1)
            raw_strengths = onset_env[clipped_frames]
            max_strength = float(np.max(raw_strengths)) if len(raw_strengths) > 0 else 1.0
            if max_strength <= 0.0:
                max_strength = 1.0
            onset_strengths = raw_strengths / max_strength

            # 1) Sparse high-salience vocal / snare hook points (min 3.2s gap -> no Touch spam!)
            c_clipped = centroid[np.clip(onset_frames, 0, len(centroid) - 1)]
            centroid_high = float(np.percentile(centroid, 72)) if len(centroid) > 0 else 2400.0
            hook_candidates = [
                (float(t), float(s))
                for t, s, c in zip(onset_times, onset_strengths, c_clipped)
                if s >= 0.62 and c >= centroid_high
            ]
            hook_accent_times: List[float] = []
            for t, _ in hook_candidates:
                if not hook_accent_times or (t - hook_accent_times[-1]) >= 3.2:
                    hook_accent_times.append(t)

            # 2) Sustained vocal/synth long-note moments (strong onset followed by >= 0.75s calm RMS)
            sustained_times: List[float] = []
            for idx_o, t in enumerate(onset_times):
                next_t = float(onset_times[idx_o + 1]) if idx_o + 1 < len(onset_times) else duration
                if next_t - float(t) >= 0.75:
                    f_idx = min(len(rms_norm) - 1, int(onset_frames[idx_o]))
                    if rms_norm[f_idx] >= 0.30 and (not sustained_times or float(t) - sustained_times[-1] >= 4.0):
                        sustained_times.append(float(t))
        else:
            onset_times = beat_times.copy()
            onset_strengths = np.ones_like(onset_times, dtype=float)
            hook_accent_times = []
            sustained_times = []

        # 8-second segment analysis for highlights and structural inflections
        window_sec = 8.0
        section_summary: List[Dict[str, Any]] = []
        rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

        t_cursor = 0.0
        while t_cursor < duration:
            t_end = min(duration, t_cursor + window_sec)
            rms_mask = (rms_times >= t_cursor) & (rms_times < t_end)
            avg_energy = float(np.mean(rms_norm[rms_mask])) if np.any(rms_mask) else 0.0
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

        inflection_times: List[float] = []
        for idx in range(1, len(section_summary)):
            prev_e = section_summary[idx - 1]["energy"]
            curr_e = section_summary[idx]["energy"]
            prev_o = section_summary[idx - 1]["onsets"]
            curr_o = section_summary[idx]["onsets"]
            if (curr_e - prev_e >= 0.14) or (curr_o - prev_o >= 8):
                inflection_times.append(section_summary[idx]["start"])

        # 3) Slide anchor points: 2-bar/4-bar phrase transitions & sustained bass/string beats
        slide_anchor_times: List[float] = []
        for b_idx, bt in enumerate(beat_times):
            if b_idx % 8 == 0:
                slide_anchor_times.append(float(bt))
        for st_t in sustained_times:
            slide_anchor_times.append(st_t)

        return {
            "bpm": round(bpm_val, 2),
            "first_beat_time": round(first_beat_time, 3),
            "duration": round(duration, 2),
            "beat_times": beat_times,
            "onset_times": onset_times,
            "onset_strengths": onset_strengths,
            "highlight_windows": highlight_windows,
            "inflection_times": inflection_times,
            "hook_accent_times": hook_accent_times,
            "sustained_times": sustained_times,
            "slide_anchor_times": slide_anchor_times,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ---------------------------------------------------------------------------
# Professional maimai Simai Chart Generator
# ---------------------------------------------------------------------------
def _time_to_step(timestamp: float, first_beat: float, bpm: float, division: int) -> int:
    steps_per_beat = division / 4.0
    beats_elapsed = (timestamp - first_beat) * (bpm / 60.0)
    return int(round(beats_elapsed * steps_per_beat))


def _step_to_time(step: int, first_beat: float, bpm: float, division: int) -> float:
    steps_per_beat = division / 4.0
    return first_beat + (step / steps_per_beat) * (60.0 / bpm)


def _step_ring_button(current: int, step_delta: int = 1) -> int:
    return ((current - 1 + step_delta) % 8) + 1


def _opposite_button(btn: int) -> int:
    return _step_ring_button(btn, 4)


def _is_in_highlight(timestamp: float, highlights: List[Tuple[float, float]]) -> bool:
    return any(start <= timestamp <= end for start, end in highlights)


def _is_near_any(timestamp: float, targets: List[float], tolerance: float = 0.25) -> bool:
    return any(abs(timestamp - t) <= tolerance for t in targets)


def _build_simai_body(
    bpm: float,
    division: int,
    total_steps: int,
    slot_notes: Dict[int, str],
) -> str:
    lines: List[str] = [f"({bpm:.2f}){{{division}}}"]
    current_measure: List[str] = []

    for step in range(total_steps + 1):
        note = slot_notes.get(step, "")
        current_measure.append(f"{note},")
        if len(current_measure) == division:
            lines.append("".join(current_measure))
            current_measure = []

    if current_measure:
        lines.append("".join(current_measure))

    lines.append("E")
    return "\n".join(lines)


def _compose_varied_slide(
    start_btn: int,
    variant_idx: int,
    duration_tag: str,
    allow_advanced_shapes: bool = True,
    allow_star_split: bool = False,
) -> Tuple[str, int]:
    """
    Compose varied Simai Slide notations avoiding repetitive straight lines or single directions.
    Returns (simai_slide_token, recommended_next_button).
    """
    cw = (variant_idx % 2) == 0
    step_dir = 1 if cw else -1

    if not allow_advanced_shapes:
        # Advanced tier: alternate straight (-), curve (^), and outer arc (> / <)
        mode = variant_idx % 4
        if mode == 0:
            end_btn = _step_ring_button(start_btn, 4)
            return f"{start_btn}-{end_btn}{duration_tag}", _step_ring_button(end_btn, step_dir)
        if mode == 1:
            end_btn = _step_ring_button(start_btn, 3 * step_dir)
            return f"{start_btn}^{end_btn}{duration_tag}", _step_ring_button(end_btn, step_dir)
        if mode == 2:
            end_btn = _step_ring_button(start_btn, 4)
            arc = ">" if cw else "<"
            return f"{start_btn}{arc}{end_btn}{duration_tag}", _step_ring_button(end_btn, step_dir)
        end_btn = _step_ring_button(start_btn, 2 * step_dir)
        return f"{start_btn}v{end_btn}{duration_tag}", _step_ring_button(end_btn, step_dir)

    # Expert / Master: rich alternation of ^, v, <, >, s, z, p, q, pp, qq, V, and star-splits (*)
    if allow_star_split and variant_idx % 5 == 0:
        # Star-note branching: one star splits into two paths across the screen
        end_a = _step_ring_button(start_btn, 4)
        end_b = _step_ring_button(start_btn, 2 * step_dir)
        arc = ">" if cw else "<"
        return (
            f"{start_btn}-{end_a}{duration_tag}*{arc}{end_b}{duration_tag}",
            _step_ring_button(end_a, step_dir),
        )

    if allow_star_split and variant_idx % 7 == 0:
        # Chained 3-point sweep across screen
        mid_btn = _step_ring_button(start_btn, 3 * step_dir)
        end_btn = _step_ring_button(start_btn, 6 * step_dir)
        return f"{start_btn}-{mid_btn}>{end_btn}[4:2]", _step_ring_button(end_btn, step_dir)

    shape_cycle = variant_idx % 9
    if shape_cycle == 0:
        end_btn = _step_ring_button(start_btn, 4)
        return f"{start_btn}s{end_btn}{duration_tag}", _step_ring_button(end_btn, 1)
    if shape_cycle == 1:
        end_btn = _step_ring_button(start_btn, 4)
        return f"{start_btn}z{end_btn}{duration_tag}", _step_ring_button(end_btn, -1)
    if shape_cycle == 2:
        end_btn = _step_ring_button(start_btn, 3 * step_dir)
        return f"{start_btn}p{end_btn}{duration_tag}", _step_ring_button(end_btn, step_dir)
    if shape_cycle == 3:
        end_btn = _step_ring_button(start_btn, 3 * step_dir)
        return f"{start_btn}q{end_btn}{duration_tag}", _step_ring_button(end_btn, step_dir)
    if shape_cycle == 4:
        mid_btn = _step_ring_button(start_btn, 2 * step_dir)
        end_btn = _step_ring_button(start_btn, 4)
        return f"{start_btn}V{mid_btn}{end_btn}{duration_tag}", _step_ring_button(end_btn, step_dir)
    if shape_cycle == 5:
        end_btn = _step_ring_button(start_btn, 4)
        arc = ">" if cw else "<"
        return f"{start_btn}{arc}{end_btn}{duration_tag}", _step_ring_button(end_btn, step_dir)
    if shape_cycle == 6:
        end_btn = _step_ring_button(start_btn, 2 * step_dir)
        return f"{start_btn}pp{end_btn}{duration_tag}", _step_ring_button(end_btn, 1)
    if shape_cycle == 7:
        end_btn = _step_ring_button(start_btn, 2 * step_dir)
        return f"{start_btn}qq{end_btn}{duration_tag}", _step_ring_button(end_btn, -1)

    end_btn = _step_ring_button(start_btn, 3 * step_dir)
    return f"{start_btn}^{end_btn}{duration_tag}", _step_ring_button(end_btn, step_dir)


def generate_basic_chart(analysis: Dict[str, Any]) -> str:
    """
    Basic (Level 4):
    - Predominantly simple Tap notes + occasional short Hold (`1h[4:1]`).
    - Touch note (`C`) appears at most once at the biggest transition/highlight entry. No Slides.
    """
    bpm = float(analysis["bpm"])
    first_beat = float(analysis["first_beat_time"])
    duration = float(analysis["duration"])
    beat_times = np.asarray(analysis["beat_times"], dtype=float)
    inflections = analysis.get("inflection_times", [])

    division = 4
    min_step_gap = 2 if bpm >= 135.0 else 1
    total_steps = max(4, _time_to_step(duration, first_beat, bpm, division))

    slot_notes: Dict[int, str] = {}
    last_step = -min_step_gap
    btn = 1
    target_touch_step = (
        _time_to_step(inflections[0], first_beat, bpm, division)
        if inflections
        else total_steps // 2
    )
    touch_used = 0

    for idx, t in enumerate(beat_times):
        if t < first_beat - 0.05:
            continue
        step = _time_to_step(float(t), first_beat, bpm, division)
        if step < 0 or step > total_steps or step - last_step < min_step_gap:
            continue

        if touch_used < 1 and abs(step - target_touch_step) <= 1:
            slot_notes[step] = "C"
            touch_used += 1
        elif idx > 0 and idx % 10 == 0 and step + 2 <= total_steps:
            slot_notes[step] = f"{btn}h[4:1]"
            btn = _step_ring_button(btn, 2)
        else:
            slot_notes[step] = str(btn)
            btn = _step_ring_button(btn, 1 if (step % 4 != 0) else 2)

        last_step = step

    return _build_simai_body(bpm, division, total_steps, slot_notes)


def generate_advanced_chart(analysis: Dict[str, Any]) -> str:
    """
    Advanced (Level 7):
    - Built primarily on Taps and simple Holds (`1h[8:2]`, `1h[4:1]`).
    - Slides and Touch notes (`C`, `B1`, `D5`) are placed minimally ONLY at major
      measure transitions / structural inflection points (never spammed!).
    """
    bpm = float(analysis["bpm"])
    first_beat = float(analysis["first_beat_time"])
    duration = float(analysis["duration"])
    beat_times = np.asarray(analysis["beat_times"], dtype=float)
    onset_times = np.asarray(analysis["onset_times"], dtype=float)
    onset_strengths = np.asarray(analysis["onset_strengths"], dtype=float)
    inflections = analysis.get("inflection_times", [])
    sustained = analysis.get("sustained_times", [])

    division = 8
    total_steps = max(8, _time_to_step(duration, first_beat, bpm, division))

    step_energy: Dict[int, float] = {}
    for t in beat_times:
        if t < first_beat - 0.05:
            continue
        s = _time_to_step(float(t), first_beat, bpm, division)
        if 0 <= s <= total_steps:
            step_energy[s] = max(step_energy.get(s, 0.0), 0.9)

    for t, strength in zip(onset_times, onset_strengths):
        if t < first_beat - 0.05 or strength < 0.48:
            continue
        s = _time_to_step(float(t), first_beat, bpm, division)
        if 0 <= s <= total_steps:
            step_energy[s] = max(step_energy.get(s, 0.0), float(strength))

    sorted_steps = sorted(step_energy.keys())
    slot_notes: Dict[int, str] = {}
    adv_touches = ["C", "B1", "D5", "E3"]
    last_step = -2
    last_touch_step = -32
    last_slide_step = -24
    slide_variant = 0
    touch_variant = 0
    btn = 1

    for idx, step in enumerate(sorted_steps):
        if step - last_step < 1:
            continue
        if step - last_step == 1 and (idx % 3 == 0):
            continue

        t_sec = _step_to_time(step, first_beat, bpm, division)
        at_major_transition = _is_near_any(t_sec, inflections, 0.35) or (step > 0 and step % 64 == 0)
        at_sustained = _is_near_any(t_sec, sustained, 0.25)
        energy = step_energy[step]

        # Minimal Touch strictly at major section transitions (min 4 measures apart)
        if at_major_transition and (step - last_touch_step >= 32):
            slot_notes[step] = adv_touches[touch_variant % len(adv_touches)]
            touch_variant += 1
            last_touch_step = step
            btn = _step_ring_button(btn, 1)
        # Minimal Slide only at major 4-bar/8-bar phrase turns or sustained bass notes
        elif (at_major_transition or at_sustained or (step > 0 and step % 32 == 0)) and (
            step - last_slide_step >= 24
        ):
            slide_tok, next_btn = _compose_varied_slide(
                btn, slide_variant, "[4:1]", allow_advanced_shapes=False
            )
            slot_notes[step] = slide_tok
            slide_variant += 1
            last_slide_step = step
            btn = next_btn
        elif at_sustained or idx % 8 == 0:
            slot_notes[step] = f"{btn}h[8:2]"
            btn = _step_ring_button(btn, 2)
        elif energy >= 0.92 and (step % 8 == 0):
            opp = _opposite_button(btn)
            slot_notes[step] = f"{btn}/{opp}"
            btn = _step_ring_button(btn, 1)
        else:
            slot_notes[step] = str(btn)
            btn = _step_ring_button(btn, 1 if idx % 5 != 0 else -1)

        last_step = step

    return _build_simai_body(bpm, division, total_steps, slot_notes)


def generate_expert_chart(analysis: Dict[str, Any]) -> str:
    """
    Expert (Level 9):
    - 16th-note rhythmic phrasing with interlocking Tap-Hold-Slide-Touch combos.
    - Touch notes ONLY on high-salience vocal/snare hooks and pre-highlight transitions (>= 16-beat gap).
    - Touch Holds placed specifically on sustained vocal/synth long-note moments.
    - Varied Slide curves (^, v, <, >, s, z, p, q) synced to bass/string/beat transitions.
    """
    bpm = float(analysis["bpm"])
    first_beat = float(analysis["first_beat_time"])
    duration = float(analysis["duration"])
    beat_times = np.asarray(analysis["beat_times"], dtype=float)
    onset_times = np.asarray(analysis["onset_times"], dtype=float)
    onset_strengths = np.asarray(analysis["onset_strengths"], dtype=float)
    highlights = analysis.get("highlight_windows", [])
    inflections = analysis.get("inflection_times", [])
    hooks = analysis.get("hook_accent_times", [])
    sustained = analysis.get("sustained_times", [])
    slide_anchors = analysis.get("slide_anchor_times", [])

    division = 16
    total_steps = max(16, _time_to_step(duration, first_beat, bpm, division))

    step_energy: Dict[int, float] = {}
    for t in beat_times:
        if t < first_beat - 0.05:
            continue
        s = _time_to_step(float(t), first_beat, bpm, division)
        if 0 <= s <= total_steps:
            step_energy[s] = max(step_energy.get(s, 0.0), 0.78)

    for t, strength in zip(onset_times, onset_strengths):
        if t < first_beat - 0.05 or strength < 0.25:
            continue
        s = _time_to_step(float(t), first_beat, bpm, division)
        if 0 <= s <= total_steps:
            step_energy[s] = max(step_energy.get(s, 0.0), float(strength))

    sorted_steps = sorted(step_energy.keys())
    slot_notes: Dict[int, str] = {}
    exp_touches = ["C", "D2", "E5", "B1", "Cf", "D6"]
    last_step = -4
    last_touch_step = -24  # Enforce >= 1.5 measures between Touch placements (no spam)
    last_slide_step = -16
    slide_variant = 0
    touch_variant = 0
    btn = 1
    direction = 1

    for idx, step in enumerate(sorted_steps):
        t_sec = _step_to_time(step, first_beat, bpm, division)
        in_highlight = _is_in_highlight(t_sec, highlights)
        at_inflection = _is_near_any(t_sec, inflections, 0.35)
        at_hook = _is_near_any(t_sec, hooks, 0.12)
        at_sustained = _is_near_any(t_sec, sustained, 0.20)
        at_slide_anchor = _is_near_any(t_sec, slide_anchors, 0.16)

        min_gap = 1 if (in_highlight or step_energy[step] > 0.78) and (idx % 5 == 0) else 2
        if step - last_step < min_gap:
            continue

        energy = step_energy[step]

        # 1) Sustained long vocal/synth pad -> Touch Hold paired with light outer tap/hold
        if (at_sustained or at_inflection) and (step - last_touch_step >= 32):
            opp = _opposite_button(btn)
            slot_notes[step] = f"Ch[4:1]/{opp}" if idx % 2 == 0 else f"B{btn}h[8:2]/{opp}"
            last_touch_step = step
            btn = _step_ring_button(btn, direction)
        # 2) Varied Slide synced to bass/string/beat transition + opposite-side tap/touch interplay
        elif (at_slide_anchor or (step > 0 and step % 16 == 0)) and (step - last_slide_step >= 12):
            slide_tok, next_btn = _compose_varied_slide(
                btn, slide_variant, "[8:2]", allow_advanced_shapes=True, allow_star_split=False
            )
            opp = _opposite_button(btn)
            if in_highlight and (step - last_touch_step >= 24) and slide_variant % 3 == 0:
                # Trace slide on one side while hitting Touch on opposite side
                opposite_touch = f"D{opp}" if slide_variant % 2 == 0 else "C"
                slot_notes[step] = f"{slide_tok}/{opposite_touch}"
                last_touch_step = step
            elif in_highlight:
                slot_notes[step] = f"{slide_tok}/{opp}"
            else:
                slot_notes[step] = slide_tok
            slide_variant += 1
            last_slide_step = step
            btn = next_btn
        # 3) Ear-catching vocal/snare hook -> single purposeful Touch Note (never spammed!)
        elif at_hook and (step - last_touch_step >= 20):
            touch_tok = exp_touches[touch_variant % len(exp_touches)]
            slot_notes[step] = f"{touch_tok}/{btn}"
            touch_variant += 1
            last_touch_step = step
            btn = _step_ring_button(btn, direction)
        # 4) Outer Hold on moderate gaps
        elif idx % 10 == 0:
            slot_notes[step] = f"{btn}xh[8:2]" if in_highlight else f"{btn}h[8:2]"
            btn = _step_ring_button(btn, direction)
        # 5) Break / EX Each on strong downbeats
        elif energy >= 0.82 and (step % 4 == 0):
            partner = _step_ring_button(btn, 3 if idx % 2 == 0 else 4)
            slot_notes[step] = f"{btn}b/{partner}x" if in_highlight else f"{btn}x/{partner}"
            btn = _step_ring_button(btn, direction)
        else:
            slot_notes[step] = f"{btn}x" if (in_highlight and idx % 4 == 0) else str(btn)
            if idx % 8 == 0:
                direction *= -1
            btn = _step_ring_button(btn, direction)

        last_step = step

    return _build_simai_body(bpm, division, total_steps, slot_notes)


def generate_master_chart(analysis: Dict[str, Any]) -> str:
    """
    Master (Level 13):
    - Dense 16th-note phrasing, EX/Break accents, and rich interlocking Tap-Hold-Slide-Touch patterns.
    - Touch notes strictly anchored to vocal/snare hooks & pre-highlight transitions (>= 16-step gap).
    - Touch Holds strictly placed on sustained vocal/synth long notes & inflection climaxes.
    - Varied Slide curves & star-note splits (*) synced to bass/string/phrase anchors.
    """
    bpm = float(analysis["bpm"])
    first_beat = float(analysis["first_beat_time"])
    duration = float(analysis["duration"])
    beat_times = np.asarray(analysis["beat_times"], dtype=float)
    onset_times = np.asarray(analysis["onset_times"], dtype=float)
    onset_strengths = np.asarray(analysis["onset_strengths"], dtype=float)
    highlights = analysis.get("highlight_windows", [])
    inflections = analysis.get("inflection_times", [])
    hooks = analysis.get("hook_accent_times", [])
    sustained = analysis.get("sustained_times", [])
    slide_anchors = analysis.get("slide_anchor_times", [])

    division = 16
    total_steps = max(16, _time_to_step(duration, first_beat, bpm, division))

    step_energy: Dict[int, float] = {}
    for t in beat_times:
        if t < first_beat - 0.05:
            continue
        s = _time_to_step(float(t), first_beat, bpm, division)
        if 0 <= s <= total_steps:
            step_energy[s] = max(step_energy.get(s, 0.0), 0.85)
            if s + 2 <= total_steps:
                step_energy[s + 2] = max(step_energy.get(s + 2, 0.0), 0.55)

    for t, strength in zip(onset_times, onset_strengths):
        if t < first_beat - 0.05 or strength < 0.14:
            continue
        s = _time_to_step(float(t), first_beat, bpm, division)
        if 0 <= s <= total_steps:
            step_energy[s] = max(step_energy.get(s, 0.0), float(strength))

    sorted_steps = sorted(step_energy.keys())
    slot_notes: Dict[int, str] = {}
    mas_touches = ["C", "D2", "E5", "B1", "Cf", "D7", "E3"]
    last_step = -2
    last_touch_step = -20  # Keep Touch intentional & musical rather than beat-spamming
    last_slide_step = -10
    slide_variant = 0
    touch_variant = 0
    btn = 1
    direction = 1

    for idx, step in enumerate(sorted_steps):
        if step - last_step < 1:
            continue

        t_sec = _step_to_time(step, first_beat, bpm, division)
        in_highlight = _is_in_highlight(t_sec, highlights)
        at_inflection = _is_near_any(t_sec, inflections, 0.35)
        at_hook = _is_near_any(t_sec, hooks, 0.12)
        at_sustained = _is_near_any(t_sec, sustained, 0.20)
        at_slide_anchor = _is_near_any(t_sec, slide_anchors, 0.16)
        energy = step_energy[step]

        # 1) Inflection / sustained climax -> Touch Hold + outer Break/Slide interlock
        if (at_inflection or at_sustained) and (step - last_touch_step >= 28):
            if at_inflection:
                opp = _opposite_button(btn)
                slot_notes[step] = f"Chf[8:2]/{btn}bx/{opp}bx"
            else:
                slide_tok, next_btn = _compose_varied_slide(
                    btn, slide_variant, "[8:2]", allow_advanced_shapes=True, allow_star_split=False
                )
                slot_notes[step] = f"Ch[4:1]/{slide_tok}"
                slide_variant += 1
                last_slide_step = step
                btn = next_btn
            last_touch_step = step
        # 2) Diverse Slide + Star-note branching synced to bass/string/beat transitions
        elif (at_slide_anchor or (step > 0 and step % 12 == 0)) and (step - last_slide_step >= 8):
            slide_tok, next_btn = _compose_varied_slide(
                btn,
                slide_variant,
                "[8:2]",
                allow_advanced_shapes=True,
                allow_star_split=True,
            )
            opp = _opposite_button(btn)
            if (at_hook or in_highlight) and (step - last_touch_step >= 20) and slide_variant % 3 == 0:
                # Organic 3D combo: trace slide while tapping opposite Touch sensor
                slot_notes[step] = f"{slide_tok}/D{opp}"
                last_touch_step = step
            elif "*" not in slide_tok and idx % 2 == 0:
                slot_notes[step] = f"{slide_tok}/{opp}x"
            else:
                slot_notes[step] = slide_tok
            slide_variant += 1
            last_slide_step = step
            btn = next_btn
        # 3) High-salience vocal/snare hook -> crisp Touch + outer tap accent
        elif at_hook and (step - last_touch_step >= 18):
            t_tok = mas_touches[touch_variant % len(mas_touches)]
            opp = _opposite_button(btn)
            slot_notes[step] = f"{t_tok}/{btn}x/{opp}" if in_highlight else f"{t_tok}/{btn}"
            touch_variant += 1
            last_touch_step = step
            btn = _step_ring_button(btn, direction)
        # 4) Break + EX peak hits
        elif energy >= 0.90 and (step % 8 == 0):
            opp = _opposite_button(btn)
            slot_notes[step] = f"{btn}bx/{opp}bx"
            btn = _step_ring_button(btn, 2 * direction)
        # 5) Outer EX Holds
        elif idx % 9 == 0:
            slot_notes[step] = f"{btn}xh[16:4]"
            btn = _step_ring_button(btn, direction)
        # 6) High-density Each chords & rotational streams
        elif energy >= 0.68:
            p1 = _step_ring_button(btn, 3)
            p2 = _step_ring_button(btn, 5)
            slot_notes[step] = f"{btn}/{p1}/{p2}" if in_highlight else f"{btn}/{p1}"
            if idx % 7 == 0:
                direction *= -1
            btn = _step_ring_button(btn, direction)
        else:
            slot_notes[step] = f"{btn}x" if idx % 4 == 0 else str(btn)
            if idx % 12 == 0:
                direction *= -1
            btn = _step_ring_button(btn, direction)

        last_step = step

    return _build_simai_body(bpm, division, total_steps, slot_notes)


TOUCH_TOKEN_RE = re.compile(r"(?<![a-zA-Z0-9])(C[12]?|[ABDE][1-8])")
TOUCH_HOLD_RE = re.compile(r"(C[12]?|[ABDE][1-8])(?:f?h|hf)\[")
SLIDE_OP_RE = re.compile(r"[-^><vVpqszw*]")


def count_simai_features(chart_body: str) -> Dict[str, int]:
    body_no_meta = re.sub(r"\([^)]+\)|\{[^}]+\}", "", chart_body)
    tokens = [tok.strip() for tok in body_no_meta.split(",") if tok.strip() and tok.strip() != "E"]

    counts = {
        "total_beats": len(tokens),
        "holds": 0,
        "slides": 0,
        "breaks": 0,
        "ex": 0,
        "touches": 0,
        "touch_holds": 0,
        "each": 0,
    }

    for tok in tokens:
        if "h" in tok:
            counts["holds"] += 1
        if SLIDE_OP_RE.search(tok):
            counts["slides"] += 1
        if "b" in tok:
            counts["breaks"] += 1
        if "x" in tok:
            counts["ex"] += 1
        if TOUCH_TOKEN_RE.search(tok):
            counts["touches"] += 1
        if TOUCH_HOLD_RE.search(tok):
            counts["touch_holds"] += 1
        if "/" in tok:
            counts["each"] += 1

    return counts


def build_maidata(
    title: str,
    artist: str,
    analysis: Dict[str, Any],
) -> Tuple[str, Dict[str, Dict[str, int]]]:
    """Generate all 4 difficulties algorithmically and assemble `maidata.txt`."""
    bpm = float(analysis["bpm"])
    offset = float(analysis["first_beat_time"])

    charts = {
        "inote_2": generate_basic_chart(analysis),
        "inote_3": generate_advanced_chart(analysis),
        "inote_4": generate_expert_chart(analysis),
        "inote_5": generate_master_chart(analysis),
    }

    maidata_lines = [
        f"&title={title.strip()}",
        f"&artist={artist.strip()}",
        f"&wholebpm={bpm:.2f}",
        f"&bpm={bpm:.2f}",
        f"&offset={offset:.3f}",
        f"&first={offset:.3f}",
        "&des_2=librosa-auto",
        "&lv_2=4",
        f"&inote_2={charts['inote_2']}",
        "&des_3=librosa-auto",
        "&lv_3=7",
        f"&inote_3={charts['inote_3']}",
        "&des_4=librosa-auto",
        "&lv_4=9",
        f"&inote_4={charts['inote_4']}",
        "&des_5=librosa-auto",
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
    st.title("maimai 커스텀 채보 자동 생성기 (librosa)")
    st.caption(
        "`librosa`로 보컬/스네어 훅·지속음·마디 전환점을 추출하여 "
        "터치 난사 없는 절제된 터치/터치 홀드와 다채로운 슬라이드(`^`, `v`, `<`, `>`, `s`, `z`, `p`, `q`, `*`) 채보를 생성합니다."
    )

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.subheader("1. 음원 및 배경 이미지 업로드")
        track_file = st.file_uploader(
            "음악 파일 업로드 (track.mp3)",
            type=["mp3"],
            help="오디오 분석 및 ZIP 패키징에 사용할 MP3 음원을 업로드하세요.",
        )
        bg_file = st.file_uploader(
            "배경 이미지 업로드 (bg.png)",
            type=["png"],
            help="채보 배경으로 사용할 PNG 이미지를 업로드하세요.",
        )

        if bg_file is not None:
            st.image(bg_file, caption="업로드된 bg.png 미리보기", use_container_width=True)

    with col_right:
        st.subheader("2. 곡 메타데이터 및 채보 규칙")
        title = st.text_input("곡 제목 (Title)", placeholder="예: Midnight Groove")
        artist = st.text_input("아티스트명 (Artist)", placeholder="예: Studio Beat")

        st.markdown("---")
        st.subheader("난이도별 조화로운 노트 배치")
        st.markdown(
            "- **Basic (Lv.4)**: 단순 Tap + 가끔 짧은 Hold, 큰 전환점에만 0~1회 `C` 터치\n"
            "- **Advanced (Lv.7)**: 기본 Tap/Hold 중심, 주요 마디 전환점에만 최소한의 Slide·Touch 배치\n"
            "- **Expert (Lv.9)**: 16비트 리듬 + 다양한 곡선/루프 Slide, 보컬·스네어 훅에만 절제된 Touch & 지속음 Touch Hold\n"
            "- **Master (Lv.13)**: 입체 스타 분기(`*`) Slide + 반대편 Touch/Tap 연계, 지속음 Touch Hold & Break/EX 복합 패턴"
        )

    st.markdown("---")
    generate_clicked = st.button(
        "오디오 분석 및 채보 패키지(.zip) 생성",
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
            with st.spinner("librosa로 BPM, 오프셋, 보컬/스네어 훅, 지속음, 슬라이드 전환점을 분석 중입니다..."):
                analysis = analyze_audio(track_bytes)
                maidata_text, diff_stats = build_maidata(title, artist, analysis)
                zip_bytes = create_chart_zip(maidata_text, bg_bytes, track_bytes)
        except Exception as exc:
            st.error(f"오디오 분석 또는 채보 생성 중 오류가 발생했습니다: {exc}")
            return

        st.success("오디오 분석 및 전문 채보 ZIP 패키징이 완료되었습니다!")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("추출된 BPM", f"{analysis['bpm']:.2f}")
        m2.metric("첫 박자 오프셋", f"{analysis['first_beat_time']:.3f} s")
        m3.metric("보컬/스네어 훅", f"{len(analysis['hook_accent_times'])}")
        m4.metric("지속음 구간", f"{len(analysis['sustained_times'])}")

        st.subheader("난이도별 노트 · 슬라이드 · 터치 비율 통계")
        stat_cols = st.columns(4)
        for col, (label, s) in zip(stat_cols, diff_stats.items()):
            with col:
                st.metric(label, f"{s['total_beats']} 배치")
                st.caption(
                    f"Touch {s['touches']} (Hold {s['touch_holds']}) · "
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
