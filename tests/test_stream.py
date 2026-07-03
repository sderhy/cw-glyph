"""Streaming decoder tests: offline equivalence, block-size invariance, silence."""

from __future__ import annotations

import numpy as np
import pytest

from morse_char_recognizer.beam_decode import BeamConfig, beam_decode_audio
from morse_char_recognizer.segment import SegmentConfig
from morse_char_recognizer.stream import StreamConfig, StreamingDecoder, replay_wav
from morse_synth import core as synth

SAMPLE_RATE = 8000
MESSAGE = "CQ CQ DE F6ABC F6ABC K"


def _segment_config(center: float = 600.0) -> SegmentConfig:
    return SegmentConfig(
        threshold_mode="hysteresis",
        threshold=0.22,
        hysteresis_low=0.12,
        bandpass_center_hz=center,
        bandpass_width_hz=100.0,
        min_keydown_ms=10.0,
        merge_gap_ms=8.0,
        min_unit_ms=35.0,
        max_unit_ms=140.0,
    )


def _render(text: str, wpm: float = 20.0) -> np.ndarray:
    return synth.render(text, freq=600.0, sample_rate=SAMPLE_RATE, operator=None)


def test_replay_matches_offline_on_clean_audio():
    audio = _render(MESSAGE)
    offline, _regions, _unit = beam_decode_audio(
        audio,
        SAMPLE_RATE,
        segment_config=_segment_config(),
        beam_config=BeamConfig(dot_dash_split=1.8),
    )
    streamed = replay_wav(
        audio,
        SAMPLE_RATE,
        segment_config=_segment_config(),
        beam_config=BeamConfig(dot_dash_split=1.8),
    )
    assert streamed == offline == MESSAGE


@pytest.mark.parametrize("block_ms", [50.0, 250.0, 1000.0])
def test_replay_is_block_size_invariant(block_ms: float):
    audio = _render(MESSAGE)
    streamed = replay_wav(
        audio,
        SAMPLE_RATE,
        block_ms=block_ms,
        segment_config=_segment_config(),
        beam_config=BeamConfig(dot_dash_split=1.8),
    )
    assert streamed == MESSAGE


def test_commit_happens_before_end_of_stream():
    """Text separated by long silence must be committed before flush()."""
    part_one = _render("CQ CQ CQ")
    part_two = _render("DE F6ABC")
    silence = np.zeros(3 * SAMPLE_RATE, dtype=np.float32)
    decoder = StreamingDecoder(
        SAMPLE_RATE,
        segment_config=_segment_config(),
        beam_config=BeamConfig(dot_dash_split=1.8),
    )
    committed_early = ""
    for chunk in (part_one, silence, part_two):
        block = SAMPLE_RATE // 4
        for start in range(0, len(chunk), block):
            committed_early += decoder.feed(chunk[start : start + block])
    assert "CQ CQ CQ" in decoder.state.committed  # committed before the stream ended
    assert committed_early
    decoder.flush()
    assert decoder.state.committed == "CQ CQ CQ DE F6ABC"


def test_pure_silence_produces_no_text():
    decoder = StreamingDecoder(SAMPLE_RATE, segment_config=_segment_config())
    for _ in range(40):
        decoder.feed(np.zeros(SAMPLE_RATE // 4, dtype=np.float32))
    decoder.flush()
    assert decoder.state.committed == ""


def test_pure_noise_with_squelch_produces_no_text():
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.05, size=10 * SAMPLE_RATE).astype(np.float32)
    decoder = StreamingDecoder(
        SAMPLE_RATE,
        stream_config=StreamConfig(squelch_ratio=6.0),
        segment_config=_segment_config(),
    )
    block = SAMPLE_RATE // 4
    for start in range(0, len(noise), block):
        decoder.feed(noise[start : start + block])
    decoder.flush()
    assert decoder.state.committed == ""


def test_signal_survives_squelch():
    audio = _render(MESSAGE)
    streamed = replay_wav(
        audio,
        SAMPLE_RATE,
        stream_config=StreamConfig(squelch_ratio=6.0),
        segment_config=_segment_config(),
        beam_config=BeamConfig(dot_dash_split=1.8),
    )
    assert streamed == MESSAGE


def test_idle_buffer_stays_bounded():
    decoder = StreamingDecoder(SAMPLE_RATE, segment_config=_segment_config())
    for _ in range(100):
        decoder.feed(np.zeros(SAMPLE_RATE // 4, dtype=np.float32))
    assert decoder._buffer.size <= int(
        decoder.stream_config.idle_keep_s * SAMPLE_RATE
    ) + SAMPLE_RATE // 4
