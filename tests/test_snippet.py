"""Tests for quiet-zone snippet capture."""

from __future__ import annotations

import numpy as np

from morse_char_recognizer.snippet import QuietZoneRecorder, SnippetConfig
from morse_synth import core as synth

SAMPLE_RATE = 8000


def _feed(recorder: QuietZoneRecorder, audio: np.ndarray, block_s: float = 0.1):
    block = int(block_s * SAMPLE_RATE)
    result = None
    for start in range(0, len(audio), block):
        result = recorder.feed(audio[start : start + block])
        if result is not None:
            return result
    return result


def test_records_between_quiet_zones():
    signal = synth.render("CQ", freq=600.0, sample_rate=SAMPLE_RATE)
    audio = np.concatenate(
        [
            np.zeros(SAMPLE_RATE, dtype=np.float32),
            signal,
            np.zeros(2 * SAMPLE_RATE, dtype=np.float32),
        ]
    )
    recorder = QuietZoneRecorder(
        SAMPLE_RATE,
        SnippetConfig(
            start_immediately=False,
            pre_quiet_s=0.5,
            post_quiet_s=0.5,
            max_duration_s=10.0,
            preroll_s=0.2,
            activity_level=0.005,
            bandpass_center_hz=600.0,
        ),
    )
    result = _feed(recorder, audio)
    assert result is not None
    assert result.reason == "trailing-quiet"
    assert result.audio.size > signal.size
    assert 0.0 < result.duration_s < 10.0


def test_waits_for_leading_quiet_before_arming():
    first = synth.render("E", freq=600.0, sample_rate=SAMPLE_RATE)
    second = synth.render("T", freq=600.0, sample_rate=SAMPLE_RATE)
    audio = np.concatenate(
        [
            first,
            np.zeros(SAMPLE_RATE, dtype=np.float32),
            second,
            np.zeros(SAMPLE_RATE, dtype=np.float32),
        ]
    )
    recorder = QuietZoneRecorder(
        SAMPLE_RATE,
        SnippetConfig(
            start_immediately=False,
            pre_quiet_s=0.5,
            post_quiet_s=0.5,
            max_duration_s=10.0,
            preroll_s=0.1,
            activity_level=0.005,
            bandpass_center_hz=600.0,
        ),
    )
    result = _feed(recorder, audio)
    assert result is not None
    assert result.reason == "trailing-quiet"
    assert result.duration_s < 2.0


def test_immediate_mode_records_initial_silence_until_signal_finishes():
    signal = synth.render("CQ", freq=600.0, sample_rate=SAMPLE_RATE)
    audio = np.concatenate(
        [
            np.zeros(SAMPLE_RATE, dtype=np.float32),
            signal,
            np.zeros(SAMPLE_RATE, dtype=np.float32),
        ]
    )
    recorder = QuietZoneRecorder(
        SAMPLE_RATE,
        SnippetConfig(
            post_quiet_s=0.5,
            max_duration_s=10.0,
            activity_level=0.005,
            bandpass_center_hz=600.0,
        ),
    )
    result = _feed(recorder, audio)
    assert result is not None
    assert result.reason == "trailing-quiet"
    assert result.duration_s > 1.0
    assert result.audio.size > signal.size + SAMPLE_RATE // 2
