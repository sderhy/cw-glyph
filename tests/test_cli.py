"""Small CLI helper tests."""

from __future__ import annotations

from argparse import Namespace

from morse_char_recognizer.beam_decode import BeamConfig
from morse_char_recognizer.cli import _beam_config, _format_recording_label


def test_format_recording_label_is_one_cat_friendly_line():
    assert (
        _format_recording_label("20260708-223910", " Q CQ TOR DE EA2EXF ")
        == "20260708-223910 : Q CQ TOR DE EA2EXF\n"
    )


def test_beam_config_uses_cli_word_gap_units():
    args = Namespace(
        allowed_class_preset=None,
        allowed_classes=None,
        dot_dash_split=1.8,
        boundary_threshold=1.7,
        word_gap_units=4.0,
        local_unit=True,
        local_unit_split_gap_units=5.0,
    )

    config = _beam_config(args)

    assert isinstance(config, BeamConfig)
    assert config.word_gap_units == 4.0
    assert config.local_unit_split_gap_units == 5.0


def test_live_line_never_wraps_the_terminal(monkeypatch, capsys):
    """A wrapped live line is never cleared by "\\r\\x1b[K": it repeats forever."""
    import re
    from types import SimpleNamespace

    from morse_char_recognizer.cli import _LineRenderer
    from morse_char_recognizer.stream import StreamState

    renderer = _LineRenderer(width=80)
    renderer._tty = True
    state = StreamState(center_hz=592.0, unit_samples=3528, active=True)
    decoder = SimpleNamespace(state=state, sample_rate=44100)
    words = "LINE+ AMP THE SOUND IS VY GUD DE F4HYY K".split()
    run_on = "NRF4HYYDEM0PKDFBSERGESIRURCOLDJMCEIGREAYSKYDL" * 3

    for step in range(1, 120):
        state.committed = " ".join(words * (step // 10 + 1))[: step * 3]
        state.pending = run_on[: step * 2]
        renderer.render(decoder)

    out = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", capsys.readouterr().out)
    for row in re.split(r"[\r\n]", out):
        assert len(row) < 80, row
