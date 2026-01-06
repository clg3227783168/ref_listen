#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Audio Stitching and Post-Processing
ͦBGM
"""

import io
import logging
import numpy as np
from typing import List, Optional, Union, Dict
from pydub import AudioSegment
from pydub.effects import normalize
from pydub.utils import make_chunks

logger = logging.getLogger(__name__)


def stitch(
    wavs: List[bytes],
    gap_ms: int = 220,
    fade_ms: int = 80,
    intro_bgm: Optional[Union[str, bytes, AudioSegment]] = None,
    outro_bgm: Optional[Union[str, bytes, AudioSegment]] = None,
    ambient: Optional[Union[str, bytes, AudioSegment]] = None,
    ducking_db: float = -10,
    target_rms: float = -20.0,
    normalize_audio: bool = True
) -> AudioSegment:
    """
    GBGMͦ

    Args:
        wavs: pnhbytes<	
        gap_ms: 	
        fade_ms: e	
        intro_bgm: :BGMpn	
        outro_bgm: >BGM
        ambient: /l:P
        ducking_db: BGM(}MNEdB	
        target_rms: ͦdBFS	
        normalize_audio: /&Lͦ

    Returns:
        AudioSegment	
    """

    if not wavs:
        raise ValueError("No audio segments provided")

    logger.info(f"Stitching {len(wavs)} audio segments")

    # 1. lbG:AudioSegment
    segments = []
    for i, wav_data in enumerate(wavs):
        try:
            # bytesAudioSegment
            audio = AudioSegment.from_file(io.BytesIO(wav_data), format="mp3")

            # 7024kHzEdge-TTSؤ	
            audio = audio.set_frame_rate(24000)

            # e
            if fade_ms > 0:
                # 2bfade
                fade_in = min(fade_ms, len(audio) // 2)
                fade_out = min(fade_ms, len(audio) // 2)
                audio = audio.fade_in(fade_in).fade_out(fade_out)

            segments.append(audio)

        except Exception as e:
            logger.error(f"Failed to process segment {i}: {e}")
            continue

    if not segments:
        raise ValueError("No valid audio segments after processing")

    # 2. G
    logger.info("Concatenating audio segments...")

    # Y
    gap = AudioSegment.silent(duration=gap_ms)

    # @	G
    combined = segments[0]
    for segment in segments[1:]:
        combined = combined + gap + segment

    # 3. ͦ
    if normalize_audio:
        logger.info(f"Normalizing audio to {target_rms} dBFS...")
        combined = normalize_to_target_rms(combined, target_rms)

    # 4. }vBGM
    if intro_bgm or outro_bgm or ambient:
        logger.info("Processing background music...")
        combined = add_background_music(
            combined,
            intro_bgm=intro_bgm,
            outro_bgm=outro_bgm,
            ambient=ambient,
            ducking_db=ducking_db
        )

    # 5. PEMJ
    if combined.max_dBFS > -0.1:
        logger.info("Applying limiter to prevent clipping...")
        combined = combined.apply_gain(-combined.max_dBFS - 0.1)

    logger.info(f"Stitching complete. Duration: {len(combined)}ms")

    return combined


def normalize_to_target_rms(audio: AudioSegment, target_rms: float) -> AudioSegment:
    """
    ͦt0RMS<

    Args:
        audio: e
        target_rms: RMS<dBFS	

    Returns:
        t
    """
    # SMRMS
    current_rms = audio.rms

    # 
    if current_rms > 0:
        current_dBFS = 20 * np.log10(current_rms / audio.max_possible_amplitude)
        gain_dB = target_rms - current_dBFS

        # P6MǦ>'p
        gain_dB = max(-20, min(20, gain_dB))

        # (
        audio = audio.apply_gain(gain_dB)

        logger.debug(f"RMS normalization: {current_dBFS:.1f} -> {target_rms:.1f} dBFS (gain: {gain_dB:.1f}dB)")

    return audio


def add_background_music(
    dialogue: AudioSegment,
    intro_bgm: Optional[Union[str, bytes, AudioSegment]] = None,
    outro_bgm: Optional[Union[str, bytes, AudioSegment]] = None,
    ambient: Optional[Union[str, bytes, AudioSegment]] = None,
    ducking_db: float = -10
) -> AudioSegment:
    """
    oP

    Args:
        dialogue: 
        intro_bgm: :BGM
        outro_bgm: >BGM
        ambient: 
        ducking_db: duckingMNE

    Returns:
        
    """
    result = dialogue

    # :BGM
    if intro_bgm:
        bgm = load_audio(intro_bgm)
        if bgm:
            # BGMMN15dB\:o
            bgm = bgm.apply_gain(-15)

            # M5\::
            intro_duration = min(5000, len(bgm))
            intro = bgm[:intro_duration]

            # 
            intro = intro.fade_out(1000)

            # (4	
            if len(result) >= intro_duration:
                # }MNducking_db
                intro_ducked = intro.apply_gain(ducking_db)
                result = intro_ducked.overlay(result[:intro_duration]) + result[intro_duration:]
            else:
                result = intro[:len(result)].overlay(result)

    # >BGM
    if outro_bgm:
        bgm = load_audio(outro_bgm)
        if bgm:
            # BGMMN15dB
            bgm = bgm.apply_gain(-15)

            # 5\:>
            outro_duration = min(5000, len(bgm))
            outro = bgm[-outro_duration:]

            # e
            outro = outro.fade_in(1000)

            # (3e
            if len(result) >= 3000:
                start_pos = len(result) - 3000
                result = result[:start_pos] + outro[:3000].overlay(result[start_pos:])

    # hN	
    if ambient:
        amb = load_audio(ambient)
        if amb:
            # MN20dB
            amb = amb.apply_gain(-20)

            # 0
            if len(amb) < len(result):
                loops = (len(result) // len(amb)) + 1
                amb = amb * loops

            amb = amb[:len(result)]

            # UduckingK}
            # ̀EZƄ*
            amb_ducked = amb.apply_gain(ducking_db)

            # 
            result = amb_ducked.overlay(result)

    return result


def load_audio(source: Union[str, bytes, AudioSegment]) -> Optional[AudioSegment]:
    """
    }
e

    Args:
        source: bytespnAudioSegmenta

    Returns:
        AudioSegmentaNone
    """
    try:
        if isinstance(source, AudioSegment):
            return source
        elif isinstance(source, bytes):
            return AudioSegment.from_file(io.BytesIO(source))
        elif isinstance(source, str):
            # ·}
            return AudioSegment.from_file(source)
    except Exception as e:
        logger.warning(f"Failed to load audio: {e}")

    return None


def detect_silence_regions(audio: AudioSegment, min_silence_len: int = 500, silence_thresh: float = -40) -> List[tuple]:
    """
    KY:(zducking	

    Args:
        audio: e
        min_silence_len: Yms	
        silence_thresh: Y<dBFS	

    Returns:
        Y:h [(start_ms, end_ms), ...]
    """
    from pydub.silence import detect_silence

    silence_ranges = detect_silence(
        audio,
        min_silence_len=min_silence_len,
        silence_thresh=silence_thresh
    )

    return silence_ranges


def compress_dialogue_for_duration(dialogue: List[Dict], target_minutes: int = 6) -> List[Dict]:
    """
    )

    Args:
        dialogue: h
        target_minutes: 	

    Returns:
        )h
    """
    # 0SM
    total_chars = sum(len(turn['text']) for turn in dialogue)
    estimated_minutes = total_chars / 250  # 250W/

    if estimated_minutes <= target_minutes * 1.1:
        return dialogue  # )

    logger.info(f"Compressing dialogue from {estimated_minutes:.1f} to {target_minutes} minutes")

    compressed = []
    skip_patterns = [
        "	HeE",
        "",
        "",
        "	",
        "/",
        "n",
        ""
    ]

    i = 0
    while i < len(dialogue):
        turn = dialogue[i]
        text = turn['text']

        # ǗY
        if any(pattern in text for pattern in skip_patterns) and len(text) < 20:
            i += 1
            # _v
            if i < len(dialogue) and len(dialogue[i]['text']) < 50:
                i += 1
            continue

        # 
        if compressed and len(compressed) >= 2:
            # M$n*<
            prev_texts = compressed[-2]['text'] + compressed[-1]['text']
            if text[:20] in prev_texts:
                i += 1
                continue

        compressed.append(turn)
        i += 1

        # 01\b
        current_chars = sum(len(t['text']) for t in compressed)
        if current_chars / 250 >= target_minutes:
            break

    logger.info(f"Compressed from {len(dialogue)} to {len(compressed)} turns")

    return compressed

